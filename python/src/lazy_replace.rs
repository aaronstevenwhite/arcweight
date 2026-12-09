//! On-demand replacement: a grammar whose machine is expanded only where it is read
//! (`arcweight::algorithms::LazyReplace`).

use std::collections::HashMap;
use std::sync::Arc as Shared;

use arcweight::algorithms::ReplaceFst;
use arcweight::prelude::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::{SemiringError, to_py_err};
use crate::fst::PyFst;
use crate::machine::Machine;

macro_rules! grammar_enum {
    ($($v:ident => $w:ty),*) => {
        /// A grammar over one of the selectable semirings.
        #[derive(Debug)]
        pub enum Grammar { $($v(Shared<ReplaceFst<$w>>)),* }

        impl Grammar {
            fn kind(&self) -> crate::weights::SemiringKind {
                match self { $(Grammar::$v(_) => crate::weights::SemiringKind::$v),* }
            }

            fn materialize(&self, max_states: usize) -> Result<Machine> {
                match self {
                    $(Grammar::$v(g) => g.lazy(max_states)?.materialize().map(Machine::$v)),*
                }
            }

            fn root(&self) -> u32 {
                match self { $(Grammar::$v(g) => g.root),* }
            }
        }

        fn collect(root: u32, rules: &Bound<'_, PyDict>) -> PyResult<Grammar> {
            let Some((_, first)) = rules.iter().next() else {
                return Err(PyValueError::new_err("LazyReplace needs at least one rule"));
            };
            match &first.cast::<PyFst>()?.try_borrow()?.machine {
                $(Machine::$v(_) => {
                    let mut map = HashMap::new();
                    for (k, v) in rules.iter() {
                        let label: u32 = k.extract()?;
                        let fst = v.cast::<PyFst>()?.try_borrow()?;
                        match &fst.machine {
                            Machine::$v(f) => {
                                map.insert(label, f.clone());
                            }
                            other => {
                                return Err(SemiringError::new_err(format!(
                                    "LazyReplace needs rules over one semiring, got {} and {}",
                                    crate::weights::SemiringKind::$v.name(),
                                    other.kind().name()
                                )));
                            }
                        }
                    }
                    Ok(Grammar::$v(Shared::new(ReplaceFst::new(root, map))))
                })*
            }
        }
    };
}

grammar_enum!(
    Tropical => TropicalWeight,
    Log => LogWeight,
    Probability => ProbabilityWeight,
    Real => RealWeight,
    Boolean => BooleanWeight,
    Integer => IntegerWeight,
    Min => MinWeight,
    Max => MaxWeight
);

/// A grammar (a root non-terminal and one machine per non-terminal) whose machine is
/// expanded on demand (``arcweight::algorithms::LazyReplace``, OpenFst's delayed
/// ``ReplaceFst``).
///
/// The machine is the context-free substitution of the grammar: a path of the root in
/// which every arc whose input label is a non-terminal is replaced by an accepting path of
/// that non-terminal's machine, recursively, as :func:`replace` defines it. Unlike
/// :func:`replace`, recursion that is not right-linear is allowed: the machine is then
/// infinite, and only the part a reader asks for is built. A :class:`LazyReplace` is an
/// operand of :class:`LazyComposition`, which reads it only as far as the composition
/// needs, so composing it with a machine that accepts finitely many strings gives a finite
/// result.
///
/// Construction copies the rules (later changes to them do not affect the grammar) and
/// expands nothing. Each expansion (:meth:`materialize`, or a :class:`LazyComposition`
/// reading it) starts afresh and creates at most ``max_states`` states, refusing with
/// :class:`BudgetExceededError` beyond that; it never truncates.
///
/// Parameters
/// ----------
/// root : int
///     The root non-terminal (a key of ``rules``).
/// rules : Mapping[int, Fst]
///     One machine per non-terminal, all over one semiring.
/// max_states : int, optional
///     The largest number of states one expansion may create; ``None`` means
///     ``plan::DEFAULT_MAX_STATES`` (4,194,304), not unlimited.
///
/// Examples
/// --------
/// >>> import arcweight as aw
/// >>> # S -> 1 S 2 | eps: the strings 1^n 2^n, not right-linear
/// >>> s = aw.Fst("probability"); _ = s.add_states(4); s.start = 0
/// >>> s.set_final(0, 1.0); s.set_final(3, 1.0)
/// >>> s.add_arc(0, 1, 1, 1.0, 1); s.add_arc(1, 100, 100, 1.0, 2); s.add_arc(2, 2, 2, 1.0, 3)
/// >>> grammar = aw.LazyReplace(100, {100: s}, max_states=1000)
/// >>> def word(xs):
/// ...     w = aw.Fst("probability"); _ = w.add_states(len(xs) + 1); w.start = 0
/// ...     w.set_final(len(xs), 1.0)
/// ...     for i, x in enumerate(xs): w.add_arc(i, x, x, 1.0, i + 1)
/// ...     return w
/// >>> # composing with an acceptor reads a finite part: 1 1 2 2 is in the language,
/// >>> # 1 1 2 is not
/// >>> [aw.total_weight(aw.LazyComposition(word(xs), grammar).expand(max_states=1000))
/// ...  for xs in ([1, 1, 2, 2], [1, 1, 2])]
/// [1.0, 0.0]
#[pyclass(module = "arcweight", name = "LazyReplace", frozen)]
#[derive(Debug)]
pub struct PyLazyReplace {
    pub(crate) grammar: Grammar,
    pub(crate) max_states: usize,
}

#[pymethods]
impl PyLazyReplace {
    #[new]
    #[pyo3(signature = (root, rules, *, max_states = None))]
    fn new(root: u32, rules: &Bound<'_, PyDict>, max_states: Option<usize>) -> PyResult<Self> {
        Ok(PyLazyReplace {
            grammar: collect(root, rules)?,
            max_states: max_states.unwrap_or(arcweight::plan::DEFAULT_MAX_STATES),
        })
    }

    /// The root non-terminal.
    #[getter]
    fn root(&self) -> u32 {
        self.grammar.root()
    }

    /// The largest number of states one expansion may create.
    #[getter]
    fn max_states(&self) -> usize {
        self.max_states
    }

    /// The semiring name.
    #[getter]
    fn semiring(&self) -> &'static str {
        self.grammar.kind().name()
    }

    /// Expands the whole machine into an :class:`Fst`, states numbered in breadth-first
    /// discovery order from the start state.
    ///
    /// Raises
    /// ------
    /// BudgetExceededError
    ///     If the machine has more than ``max_states`` states (always, for a grammar with
    ///     recursion that is not right-linear and reachable).
    fn materialize(&self, py: Python<'_>) -> PyResult<PyFst> {
        let (g, n) = (&self.grammar, self.max_states);
        let machine = py.detach(|| g.materialize(n)).map_err(to_py_err)?;
        Ok(PyFst::wrap(machine, None, None))
    }

    fn __repr__(&self) -> String {
        format!(
            "LazyReplace(root={}, semiring={:?}, max_states={})",
            self.grammar.root(),
            self.grammar.kind().name(),
            self.max_states
        )
    }
}
