//! Lazy composition: a composition whose states are computed on demand.

use std::sync::Arc as Shared;

use arcweight::prelude::*;
use pyo3::prelude::*;

use crate::errors::SemiringError;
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
/// Each call to :meth:`expand` or :meth:`to_arrays` builds the library's
/// ``compose::LazyCompose`` over the copied operands and materializes the reachable part;
/// the expansion cache is not kept between calls, because ``LazyCompose`` borrows its
/// operands.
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

/// The state and work budgets of an expansion.
type Budget = (Option<usize>, Option<usize>);

fn expand_typed<W: Semiring>(
    pair: &(VectorFst<W>, VectorFst<W>),
    budget: Budget,
) -> Result<VectorFst<W>> {
    Ok(crate::structure::lazy_materialize(pair, budget)?.0)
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
    fn expand_machine(&self, py: Python<'_>, budget: Budget) -> PyResult<PyFst> {
        let ops = &self.operands;
        let machine = py
            .detach(|| expand_all!(ops, budget))
            .map_err(crate::errors::to_py_err)?;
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
    /// max_work : int, optional
    ///     The largest number of moves to examine; unlimited when omitted.
    ///
    /// Raises
    /// ------
    /// BudgetExceededError
    ///     If more than ``max_states`` states are reachable.
    /// WorkBudgetExceededError
    ///     If more than ``max_work`` moves would be examined.
    #[pyo3(signature = (*, max_states = None, max_work = None))]
    fn expand(
        &self,
        py: Python<'_>,
        max_states: Option<usize>,
        max_work: Option<usize>,
    ) -> PyResult<PyFst> {
        self.expand_machine(py, (max_states, max_work))
    }

    /// Expands the reachable part of the composition and returns it with its provenance
    /// (leaf 0 is the left operand, leaf 1 the right one).
    ///
    /// Raises
    /// ------
    /// BudgetExceededError
    ///     If more than ``max_states`` states are reachable.
    #[pyo3(signature = (*, max_states = None, max_work = None))]
    fn expand_with_provenance(
        &self,
        py: Python<'_>,
        max_states: Option<usize>,
        max_work: Option<usize>,
    ) -> PyResult<(PyFst, crate::provenance::PyProvenanceArrays)> {
        use crate::provenance::PyProvenanceArrays as P;
        use crate::structure::lazy_materialize as lm;
        macro_rules! arm {
            ($p:expr, $v:ident) => {{
                let pair = $p;
                let (f, prov) = py
                    .detach(|| lm(pair, (max_states, max_work)))
                    .map_err(crate::errors::to_py_err)?;
                let arrays = P::build(py, &prov, &[&pair.0, &pair.1])?;
                (Machine::$v(f), arrays)
            }};
        }
        let (machine, arrays) = match &self.operands {
            Operands::Tropical(p) => arm!(p.as_ref(), Tropical),
            Operands::Log(p) => arm!(p.as_ref(), Log),
            Operands::Probability(p) => arm!(p.as_ref(), Probability),
            Operands::Real(p) => arm!(p.as_ref(), Real),
            Operands::Boolean(p) => arm!(p.as_ref(), Boolean),
            Operands::Integer(p) => arm!(p.as_ref(), Integer),
            Operands::Min(p) => arm!(p.as_ref(), Min),
            Operands::Max(p) => arm!(p.as_ref(), Max),
        };
        let fst = PyFst::wrap(
            machine,
            self.input_symbols.as_ref().map(|t| t.clone_ref(py)),
            self.output_symbols.as_ref().map(|t| t.clone_ref(py)),
        );
        Ok((fst, arrays))
    }

    /// Expands the composition and exports it as :class:`MachineArrays`.
    #[pyo3(signature = (*, max_states = None, max_work = None))]
    fn to_arrays(
        &self,
        py: Python<'_>,
        max_states: Option<usize>,
        max_work: Option<usize>,
    ) -> PyResult<crate::arrays::PyMachineArrays> {
        let fst = self.expand_machine(py, (max_states, max_work))?;
        crate::arrays::export(py, &fst)
    }
}
