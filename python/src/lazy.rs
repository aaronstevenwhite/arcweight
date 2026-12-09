//! Lazy composition: a composition whose states are computed on demand.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc as Shared;

use arcweight::fst::LazyComposeFst;
use arcweight::prelude::*;
use pyo3::prelude::*;

use crate::errors::{AlgorithmError, BudgetExceededError, SemiringError};
use crate::fst::PyFst;
use crate::machine::Machine;
use crate::symbols::{PySymbolTable, check_compatible};

#[derive(Debug)]
enum Operands {
    Tropical(Shared<(VectorFst<TropicalWeight>, VectorFst<TropicalWeight>)>),
    Log(Shared<(VectorFst<LogWeight>, VectorFst<LogWeight>)>),
    Probability(Shared<(VectorFst<ProbabilityWeight>, VectorFst<ProbabilityWeight>)>),
    Real(Shared<(VectorFst<RealWeight>, VectorFst<RealWeight>)>),
    Boolean(Shared<(VectorFst<BooleanWeight>, VectorFst<BooleanWeight>)>),
    Integer(Shared<(VectorFst<IntegerWeight>, VectorFst<IntegerWeight>)>),
    Min(Shared<(VectorFst<MinWeight>, VectorFst<MinWeight>)>),
    Max(Shared<(VectorFst<MaxWeight>, VectorFst<MaxWeight>)>),
}

/// The composition of two machines, expanded on demand.
///
/// Construction copies both operands (later changes to them do not affect the
/// composition) and computes nothing. :meth:`expand` explores the states reachable from
/// the start state, breadth first, and stops with :class:`BudgetExceededError` when more
/// than ``max_states`` states would be created.
///
/// Known defect: the library's lazy composition does not report final weights (KW-15 in
/// the tooling progress log), so :meth:`expand` raises :class:`AlgorithmError` as soon
/// as it reaches a final state instead of returning a machine without final states.
///
/// Each call to :meth:`expand` or :meth:`to_arrays` starts from an empty cache: the
/// library's lazy composition type borrows its operands and cannot be kept between calls
/// from Python. A persistent cache needs an owning lazy type in the core crate (planned).
///
/// Parameters
/// ----------
/// a, b : Fst
///     Machines over one semiring; ``a``'s output tape is identified with ``b``'s input tape.
///
/// Examples
/// --------
/// >>> from arcweight import Fst, LazyComposition
/// >>> a = Fst(); s, t = a.add_state(), a.add_state(); a.start = s
/// >>> a.add_arc(s, 1, 2, 1.0, t); a.set_final(t)
/// >>> lazy = LazyComposition(a, a.copy())
/// >>> lazy.expand(max_states=10).num_states
/// 1
#[pyclass(module = "arcweight", name = "LazyComposition", frozen)]
#[derive(Debug)]
pub struct PyLazyComposition {
    operands: Operands,
    input_symbols: Option<Py<PySymbolTable>>,
    output_symbols: Option<Py<PySymbolTable>>,
}

/// Why an expansion stopped.
enum Stop {
    /// More than this many states are reachable.
    Budget(usize),
    /// A final state was reached whose final weight the library does not report.
    FinalWeightUnavailable,
}

fn expand_typed<W: Semiring>(
    pair: &(VectorFst<W>, VectorFst<W>),
    max_states: usize,
) -> std::result::Result<VectorFst<W>, Stop> {
    let lazy = LazyComposeFst::new(&pair.0, &pair.1);
    let mut out = VectorFst::<W>::new();
    let Some(start) = lazy.start() else {
        return Ok(out);
    };
    let mut ids: HashMap<StateId, StateId> = HashMap::new();
    let mut queue = VecDeque::new();
    ids.insert(start, out.add_state());
    out.set_start(0);
    queue.push_back(start);
    while let Some(s) = queue.pop_front() {
        let from = ids[&s];
        match lazy.final_weight(s) {
            Some(w) => out.set_final(from, w.clone()),
            // `LazyComposeFst::final_weight` returns `None` for every state (KW-15), so a
            // final state cannot be given its weight: refuse rather than drop it
            None if lazy.is_final(s) => return Err(Stop::FinalWeightUnavailable),
            None => {}
        }
        for arc in lazy.arcs(s) {
            let to = match ids.get(&arc.nextstate) {
                Some(&to) => to,
                None => {
                    if ids.len() >= max_states {
                        return Err(Stop::Budget(max_states));
                    }
                    let to = out.add_state();
                    ids.insert(arc.nextstate, to);
                    queue.push_back(arc.nextstate);
                    to
                }
            };
            out.add_arc(
                from,
                Arc::new(arc.ilabel, arc.olabel, arc.weight.clone(), to),
            );
        }
    }
    Ok(out)
}

macro_rules! expand_all {
    ($ops:expr, $max:expr) => {
        match $ops {
            Operands::Tropical(p) => expand_typed(p, $max).map(Machine::Tropical),
            Operands::Log(p) => expand_typed(p, $max).map(Machine::Log),
            Operands::Probability(p) => expand_typed(p, $max).map(Machine::Probability),
            Operands::Real(p) => expand_typed(p, $max).map(Machine::Real),
            Operands::Boolean(p) => expand_typed(p, $max).map(Machine::Boolean),
            Operands::Integer(p) => expand_typed(p, $max).map(Machine::Integer),
            Operands::Min(p) => expand_typed(p, $max).map(Machine::Min),
            Operands::Max(p) => expand_typed(p, $max).map(Machine::Max),
        }
    };
}

impl PyLazyComposition {
    fn expand_machine(&self, py: Python<'_>, max_states: Option<usize>) -> PyResult<PyFst> {
        let max = max_states.unwrap_or(usize::MAX);
        let ops = &self.operands;
        let machine = py
            .detach(|| expand_all!(ops, max))
            .map_err(|stop| match stop {
                Stop::Budget(limit) => BudgetExceededError::new_err(format!(
                    "the composition has more than {limit} reachable states"
                )),
                Stop::FinalWeightUnavailable => AlgorithmError::new_err(
                    "the library's lazy composition does not report final weights (KW-15), so \
                 a reachable final state cannot be expanded; use compose() instead",
                ),
            })?;
        Ok(PyFst::wrap(
            machine,
            self.input_symbols.as_ref().map(|t| t.clone_ref(py)),
            self.output_symbols.as_ref().map(|t| t.clone_ref(py)),
        ))
    }
}

#[pymethods]
impl PyLazyComposition {
    #[new]
    fn new(py: Python<'_>, a: &PyFst, b: &PyFst) -> PyResult<Self> {
        check_compatible(
            "LazyComposition",
            a.output_symbols.as_ref(),
            b.input_symbols.as_ref(),
            py,
        )?;
        use Machine as M;
        let operands = match (&a.machine, &b.machine) {
            (M::Tropical(x), M::Tropical(y)) => {
                Operands::Tropical(Shared::new((x.clone(), y.clone())))
            }
            (M::Log(x), M::Log(y)) => Operands::Log(Shared::new((x.clone(), y.clone()))),
            (M::Probability(x), M::Probability(y)) => {
                Operands::Probability(Shared::new((x.clone(), y.clone())))
            }
            (M::Real(x), M::Real(y)) => Operands::Real(Shared::new((x.clone(), y.clone()))),
            (M::Boolean(x), M::Boolean(y)) => {
                Operands::Boolean(Shared::new((x.clone(), y.clone())))
            }
            (M::Integer(x), M::Integer(y)) => {
                Operands::Integer(Shared::new((x.clone(), y.clone())))
            }
            (M::Min(x), M::Min(y)) => Operands::Min(Shared::new((x.clone(), y.clone()))),
            (M::Max(x), M::Max(y)) => Operands::Max(Shared::new((x.clone(), y.clone()))),
            (x, y) => {
                return Err(SemiringError::new_err(format!(
                    "LazyComposition needs operands over one semiring, got {} and {}",
                    x.kind().name(),
                    y.kind().name()
                )));
            }
        };
        Ok(PyLazyComposition {
            operands,
            input_symbols: a.input_symbols.as_ref().map(|t| t.clone_ref(py)),
            output_symbols: b.output_symbols.as_ref().map(|t| t.clone_ref(py)),
        })
    }

    /// Expands the reachable part of the composition into an :class:`Fst`.
    ///
    /// States are numbered in breadth-first discovery order from the start state (0).
    ///
    /// Parameters
    /// ----------
    /// max_states : int, optional
    ///     The largest number of states to create; unlimited when omitted.
    ///
    /// Raises
    /// ------
    /// BudgetExceededError
    ///     If more than ``max_states`` states are reachable.
    #[pyo3(signature = (*, max_states = None))]
    fn expand(&self, py: Python<'_>, max_states: Option<usize>) -> PyResult<PyFst> {
        self.expand_machine(py, max_states)
    }

    /// Expands the composition and exports it as :class:`MachineArrays`.
    #[pyo3(signature = (*, max_states = None))]
    fn to_arrays(
        &self,
        py: Python<'_>,
        max_states: Option<usize>,
    ) -> PyResult<crate::arrays::PyMachineArrays> {
        let fst = self.expand_machine(py, max_states)?;
        crate::arrays::export(py, &fst)
    }
}
