//! Lazy composition: a composition whose states are computed on demand.

use std::sync::Arc as Shared;

use arcweight::algorithms::ComposeOptions;
use arcweight::algorithms::ReplaceFst;
use arcweight::algorithms::compose::SequenceFilter;
use arcweight::prelude::*;
use pyo3::prelude::*;

use crate::errors::SemiringError;
use crate::fst::PyFst;
use crate::lazy_replace::{Grammar, PyLazyReplace};
use crate::machine::Machine;
use crate::symbols::{PySymbolTable, check_compatible_if};

/// One operand of a lazy composition: a machine, or a grammar expanded on demand by
/// ``arcweight::algorithms::LazyReplace`` with its own state budget.
#[derive(Debug)]
pub enum Operand<W: Semiring> {
    Machine(VectorFst<W>),
    Grammar(Shared<ReplaceFst<W>>, usize),
}

macro_rules! operand_enums {
    ($($v:ident => $w:ty),*) => {
        /// An operand over one of the selectable semirings.
        #[derive(Debug)]
        enum AnyOperand { $($v(Operand<$w>)),* }

        #[derive(Debug)]
        enum Operands { $($v(Shared<(Operand<$w>, Operand<$w>)>)),* }

        impl AnyOperand {
            fn name(&self) -> &'static str {
                match self { $(AnyOperand::$v(_) => crate::weights::SemiringKind::$v.name()),* }
            }
        }

        fn pair(a: AnyOperand, b: AnyOperand) -> PyResult<Operands> {
            match (a, b) {
                $((AnyOperand::$v(x), AnyOperand::$v(y)) => Ok(Operands::$v(Shared::new((x, y)))),)*
                (x, y) => Err(SemiringError::new_err(format!(
                    "LazyComposition needs operands over one semiring, got {} and {}",
                    x.name(),
                    y.name()
                ))),
            }
        }

        fn machine_operand(m: &Machine) -> AnyOperand {
            match m { $(Machine::$v(f) => AnyOperand::$v(Operand::Machine(f.clone()))),* }
        }

        fn grammar_operand(g: &PyLazyReplace) -> AnyOperand {
            match &g.grammar { $(Grammar::$v(r) => AnyOperand::$v(Operand::Grammar(r.clone(), g.max_states))),* }
        }

        macro_rules! expand_all {
            ($ops:expr, $max:expr) => {
                match $ops { $(Operands::$v(p) => expand_typed(p, $max).map(Machine::$v)),* }
            };
        }
    };
}

operand_enums!(
    Tropical => TropicalWeight,
    Log => LogWeight,
    Probability => ProbabilityWeight,
    Real => RealWeight,
    Boolean => BooleanWeight,
    Integer => IntegerWeight,
    Min => MinWeight,
    Max => MaxWeight
);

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
/// a, b : Fst or LazyReplace
///     Operands over one semiring; ``a``'s output tape is identified with ``b``'s input
///     tape. A :class:`LazyReplace` operand is expanded only as far as the composition
///     reads it, within its own ``max_states``, so a grammar whose machine is infinite
///     composes with a machine that restricts it to a finite part.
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

/// The input and output symbol tables of an operand.
type Symbols = (Option<Py<PySymbolTable>>, Option<Py<PySymbolTable>>);

fn expand_typed<W: Semiring>(
    pair: &(Operand<W>, Operand<W>),
    budget: Budget,
) -> Result<VectorFst<W>> {
    use arcweight::algorithms::compose::{LazyCompose, Leaf};
    let options = ComposeOptions {
        max_states: budget.0,
        max_work: budget.1,
        ..ComposeOptions::default()
    };
    macro_rules! go {
        ($a:expr, $b:expr) => {
            LazyCompose::new($a, $b, SequenceFilter::default(), &options)?
                .materialize::<VectorFst<W>>()
                .map(|(f, _)| f)
        };
    }
    match pair {
        (Operand::Machine(a), Operand::Machine(b)) => go!(Leaf(a), Leaf(b)),
        (Operand::Machine(a), Operand::Grammar(g, n)) => go!(Leaf(a), g.lazy(*n)?),
        (Operand::Grammar(g, n), Operand::Machine(b)) => go!(g.lazy(*n)?, Leaf(b)),
        (Operand::Grammar(g, n), Operand::Grammar(h, m)) => go!(g.lazy(*n)?, h.lazy(*m)?),
    }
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
    #[pyo3(signature = (a, b, *, check_symbols = true))]
    fn new(
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        check_symbols: bool,
    ) -> PyResult<Self> {
        let operand = |x: &Bound<'_, PyAny>| -> PyResult<(AnyOperand, Symbols)> {
            if let Ok(f) = x.cast::<PyFst>() {
                let f = f.try_borrow()?;
                Ok((
                    machine_operand(&f.machine),
                    (
                        f.input_symbols.as_ref().map(|t| t.clone_ref(py)),
                        f.output_symbols.as_ref().map(|t| t.clone_ref(py)),
                    ),
                ))
            } else if let Ok(g) = x.cast::<PyLazyReplace>() {
                Ok((grammar_operand(g.get()), (None, None)))
            } else {
                Err(pyo3::exceptions::PyTypeError::new_err(
                    "LazyComposition operands must be Fst or LazyReplace",
                ))
            }
        };
        let (x, (a_in, a_out)) = operand(a)?;
        let (y, (b_in, b_out)) = operand(b)?;
        check_compatible_if(
            check_symbols,
            "LazyComposition",
            a_out.as_ref(),
            b_in.as_ref(),
            py,
        )?;
        Ok(PyLazyComposition {
            operands: pair(x, y)?,
            input_symbols: a_in,
            output_symbols: b_out,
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
                let (Operand::Machine(a), Operand::Machine(b)) = $p else {
                    return Err(crate::errors::InvalidMachineError::new_err(
                        "expand_with_provenance needs two Fst operands: a LazyReplace operand \
                         has no fixed arc numbering for provenance to refer to",
                    ));
                };
                let pair = (a.clone(), b.clone());
                let (f, prov) = py
                    .detach(|| lm(&pair, (max_states, max_work)))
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
