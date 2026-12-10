//! Lazy composition: a composition whose states are computed on demand.

use std::sync::Arc as Shared;

use arcweight::algorithms::ComposeOptions;
use arcweight::algorithms::ReplaceFst;
use arcweight::algorithms::compose::{MatcherKind, SequenceFilter, SpecialMatcher};
use arcweight::prelude::*;
use pyo3::prelude::*;

use crate::errors::SemiringError;
use crate::fst::PyFst;
use crate::lazy_replace::{Grammar, PyLazyReplace};
use crate::machine::Machine;
use crate::special::PySpecialMatcher;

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
            ($ops:expr, $max:expr, $check:expr) => {
                match $ops { $(Operands::$v(p) => expand_typed(p, $max, $check).map(Machine::$v)),* }
            };
        }

        fn check_all(ops: &Operands, matching: Matching) -> Result<()> {
            match ops { $(Operands::$v(p) => check_typed(p, matching)),* }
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
/// composition) and checks them as the library's ``compose::LazyCompose`` does (one
/// semiring; compatible tables on the identified tapes unless ``check_symbols`` is false),
/// expanding nothing. :meth:`expand` explores the states reachable from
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
/// check_symbols : bool, default True
///     Whether to refuse incompatible tables on the identified tapes (see
///     :func:`compose`).
/// special : SpecialMatcher, optional
///     A special label on one operand (see :class:`SpecialMatcher`). Construction refuses
///     a sigma or rho label of 0. No rewrite mode expands an operand ahead of composition:
///     ``"auto"`` decides from what the operand with the special arcs knows of its
///     acceptance without expansion. An :class:`Fst` always knows. A
///     :class:`LazyReplace` operand is known to be an acceptor when every rule is one;
///     otherwise its acceptance is unknown, and composition proceeds on demand and raises
///     :class:`InvalidMachineError` only when it matches a special arc whose other label
///     is also the special label, the one case where the choice changes the result (an
///     acceptor's arc writes the matched label there, a transducer's the special label).
///     ``with_rewrite("always")`` or ``with_rewrite("never")`` states the choice.
/// matcher : {"auto", "sorted"}, default "auto"
///     How a state's arcs are looked up by label (see :func:`compose`).
///
/// Raises
/// ------
/// SemiringError
///     If the operands' semirings differ.
/// IncompatibleSymbolsError
///     If ``check_symbols`` is true and the identified tapes' tables are incompatible.
/// InvalidMachineError
///     If ``special`` is a sigma or rho matcher on label 0.
/// ValueError
///     If ``matcher`` is unknown.
/// TypeError
///     If an operand is neither an :class:`Fst` nor a :class:`LazyReplace`.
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
    /// The table check and the special label of every expansion.
    matching: Matching,
}

/// The composition options a [`PyLazyComposition`] keeps between expansions.
#[derive(Debug, Clone, Copy)]
struct Matching {
    /// Whether the identified tapes' tables are checked (`ComposeOptions::check_symbols`).
    check_symbols: bool,
    /// The special label (`ComposeOptions::special`).
    special: Option<SpecialMatcher>,
    /// The matcher kind (`ComposeOptions::matcher`).
    matcher: MatcherKind,
}

/// The state and work budgets of an expansion.
type Budget = (Option<usize>, Option<usize>);

/// Builds the core crate's `LazyCompose` over a pair of operands as `$lazy` and evaluates
/// `$body` with it, for each pair of operand kinds.
macro_rules! on_lazy {
    ($pair:expr, $options:expr, $lazy:ident => $body:expr) => {{
        use arcweight::algorithms::compose::{LazyCompose, Leaf};
        let seq = SequenceFilter::default();
        match $pair {
            (Operand::Machine(a), Operand::Machine(b)) => {
                let $lazy = LazyCompose::new(Leaf(a), Leaf(b), seq, $options)?;
                $body
            }
            (Operand::Machine(a), Operand::Grammar(g, n)) => {
                let $lazy = LazyCompose::new(Leaf(a), g.lazy(*n)?, seq, $options)?;
                $body
            }
            (Operand::Grammar(g, n), Operand::Machine(b)) => {
                let $lazy = LazyCompose::new(g.lazy(*n)?, Leaf(b), seq, $options)?;
                $body
            }
            (Operand::Grammar(g, n), Operand::Grammar(h, m)) => {
                let $lazy = LazyCompose::new(g.lazy(*n)?, h.lazy(*m)?, seq, $options)?;
                $body
            }
        }
    }};
}

fn options(budget: Budget, matching: Matching) -> ComposeOptions {
    ComposeOptions {
        max_states: budget.0,
        max_work: budget.1,
        check_symbols: matching.check_symbols,
        special: matching.special,
        matcher: matching.matcher,
    }
}

fn expand_typed<W: Semiring>(
    pair: &(Operand<W>, Operand<W>),
    budget: Budget,
    matching: Matching,
) -> Result<VectorFst<W>> {
    let options = options(budget, matching);
    on_lazy!(pair, &options, lazy => lazy.materialize::<VectorFst<W>>().map(|(f, _)| f))
}

/// The constructor's check: builds the core crate's `LazyCompose` (which checks the
/// tables of the identified tapes and the semiring) and expands nothing.
fn check_typed<W: Semiring>(pair: &(Operand<W>, Operand<W>), matching: Matching) -> Result<()> {
    let options = options((None, None), matching);
    on_lazy!(pair, &options, lazy => {
        drop(lazy);
        Ok(())
    })
}

impl PyLazyComposition {
    fn expand_machine(&self, py: Python<'_>, budget: Budget) -> PyResult<PyFst> {
        let ops = &self.operands;
        let machine = py
            .detach(|| expand_all!(ops, budget, self.matching))
            .map_err(crate::errors::to_py_err)?;
        Ok(PyFst::wrap(machine))
    }
}

#[pymethods]
impl PyLazyComposition {
    #[new]
    #[pyo3(signature = (a, b, *, check_symbols = true, special = None, matcher = "auto"))]
    fn new(
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        check_symbols: bool,
        special: Option<&PySpecialMatcher>,
        matcher: &str,
    ) -> PyResult<Self> {
        let matching = Matching {
            check_symbols,
            special: crate::special::core(special),
            matcher: crate::special::matcher_kind(matcher)?,
        };
        let operand = |x: &Bound<'_, PyAny>| -> PyResult<AnyOperand> {
            if let Ok(f) = x.cast::<PyFst>() {
                Ok(machine_operand(&f.try_borrow()?.machine))
            } else if let Ok(g) = x.cast::<PyLazyReplace>() {
                Ok(grammar_operand(g.get()))
            } else {
                Err(pyo3::exceptions::PyTypeError::new_err(
                    "LazyComposition operands must be Fst or LazyReplace",
                ))
            }
        };
        let operands = pair(operand(a)?, operand(b)?)?;
        py.detach(|| check_all(&operands, matching))
            .map_err(crate::errors::to_py_err)?;
        Ok(PyLazyComposition { operands, matching })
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
                    .detach(|| lm(&pair, &options((max_states, max_work), self.matching)))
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
        Ok((PyFst::wrap(machine), arrays))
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
