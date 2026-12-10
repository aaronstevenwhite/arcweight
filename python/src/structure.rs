//! Provenance-carrying forms of the rational operations, composition and the structure
//! passes, with their index maps.
//!
//! Each `*_with_provenance` function returns the result machine and a
//! [`PyProvenanceArrays`] whose leaves are the operands, in order. The GIL is released
//! during the computation.

use arcweight::algorithms::ComposeOptions;
use arcweight::algorithms::compose::{
    AltSequenceFilter, ComposeStats, EpsilonFilter, Leaf, LookaheadFilter, MatchFilter, NullFilter,
    Provenance, PushLabelsFilter, PushWeightsFilter, SequenceFilter, ThreeWayCompose,
    TrivialFilter, compose_chain_materialize, compose_with_provenance as core_compose,
    compose_with_provenance_stats as core_compose_stats,
};
use arcweight::algorithms::rational::{self, ProjectTape};
use arcweight::algorithms::structure::{self, EpsilonTapes, StateMap};
use arcweight::prelude::*;
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::{SemiringError, to_py_err};
use crate::fst::PyFst;
use crate::machine::Machine;
use crate::provenance::{PyComponents, PyProvenanceArrays, PyStateMap};
use crate::special::{PySpecialMatcher, core as special_core, matcher_kind};

type WithProv<W> = (VectorFst<W>, Provenance);

macro_rules! unary_prov {
    ($py:expr, $fst:expr, $f:ident => $call:expr) => {{
        let py = $py;
        let fst: &PyFst = $fst;
        macro_rules! arm {
            ($variant:ident, $inner:expr) => {{
                let $f = $inner;
                let (out, prov): WithProv<_> = py.detach(|| $call).map_err(to_py_err)?;
                let arrays = PyProvenanceArrays::build(py, &prov, &[$f])?;
                (Machine::$variant(out), arrays, prov)
            }};
        }
        match &fst.machine {
            Machine::Tropical(x) => arm!(Tropical, x),
            Machine::Log(x) => arm!(Log, x),
            Machine::Probability(x) => arm!(Probability, x),
            Machine::Real(x) => arm!(Real, x),
            Machine::Boolean(x) => arm!(Boolean, x),
            Machine::Integer(x) => arm!(Integer, x),
            Machine::Min(x) => arm!(Min, x),
            Machine::Max(x) => arm!(Max, x),
        }
    }};
}

macro_rules! binary_prov {
    ($py:expr, $a:expr, $b:expr, $op:literal, $f:ident, $g:ident => $call:expr, [$($v:ident),+], $req:expr) => {{
        let py = $py;
        let (a, b): (&PyFst, &PyFst) = ($a, $b);
        macro_rules! arm {
            ($variant:ident, $x:expr, $y:expr) => {{
                let ($f, $g) = ($x, $y);
                let (out, prov): WithProv<_> = py.detach(|| $call).map_err(to_py_err)?;
                let arrays = PyProvenanceArrays::build(py, &prov, &[$f, $g])?;
                (Machine::$variant(out), arrays)
            }};
        }
        use Machine as M;
        match (&a.machine, &b.machine) {
            $((M::$v(x), M::$v(y)) => arm!($v, x, y),)+
            (x, y) if x.kind() != y.kind() => {
                return Err(SemiringError::new_err(format!(
                    "{} needs operands over one semiring, got {} and {}",
                    $op,
                    x.kind().name(),
                    y.kind().name()
                )));
            }
            (x, _) => {
                return Err(SemiringError::new_err(format!(
                    "{} is not defined for the {} semiring: it requires {}",
                    $op,
                    x.kind().name(),
                    $req
                )));
            }
        }
    }};
    ($py:expr, $a:expr, $b:expr, $op:literal, $f:ident, $g:ident => $call:expr) => {{
        let py = $py;
        let (a, b): (&PyFst, &PyFst) = ($a, $b);
        macro_rules! arm {
            ($variant:ident, $x:expr, $y:expr) => {{
                let ($f, $g) = ($x, $y);
                let (out, prov): WithProv<_> = py.detach(|| $call).map_err(to_py_err)?;
                let arrays = PyProvenanceArrays::build(py, &prov, &[$f, $g])?;
                (Machine::$variant(out), arrays)
            }};
        }
        use Machine as M;
        match (&a.machine, &b.machine) {
            (M::Tropical(x), M::Tropical(y)) => arm!(Tropical, x, y),
            (M::Log(x), M::Log(y)) => arm!(Log, x, y),
            (M::Probability(x), M::Probability(y)) => arm!(Probability, x, y),
            (M::Real(x), M::Real(y)) => arm!(Real, x, y),
            (M::Boolean(x), M::Boolean(y)) => arm!(Boolean, x, y),
            (M::Integer(x), M::Integer(y)) => arm!(Integer, x, y),
            (M::Min(x), M::Min(y)) => arm!(Min, x, y),
            (M::Max(x), M::Max(y)) => arm!(Max, x, y),
            (x, y) => {
                return Err(SemiringError::new_err(format!(
                    "{} needs operands over one semiring, got {} and {}",
                    $op,
                    x.kind().name(),
                    y.kind().name()
                )));
            }
        }
    }};
}

/// Composes two machines and returns the result with its provenance.
///
/// Parameters
/// ----------
/// a, b : Fst
/// method : str, default "default"
///     The composition filter, one of the filters of :func:`compose`: ``"default"``,
///     ``"alt_sequence"``, ``"match"``, ``"trivial"``, ``"null"``, ``"lookahead"``,
///     ``"push_weights"`` (whose provenance is ``reweighted``) or ``"push_labels"``.
/// max_states : int, optional
///     A state budget (:class:`BudgetExceededError` when exceeded).
/// max_work : int, optional
///     A work budget: :class:`WorkBudgetExceededError` when the composition would examine
///     more moves (matching arc pairs and single-sided epsilon moves offered to the
///     filter; ``ComposeOptions.max_work``).
/// check_symbols : bool, default True
///     Whether to refuse incompatible tables on the identified tapes (see
///     :func:`compose`).
/// special : SpecialMatcher, optional
///     A special label on one operand (see :class:`SpecialMatcher`). An output final
///     weight reached through failure arcs lists them in ``final_arc_offsets`` and
///     ``final_arc_indices``.
/// matcher : {"auto", "sorted"}, default "auto"
///     How a state's arcs are looked up by label (see :func:`compose`).
///
/// Returns
/// -------
/// tuple of (Fst, ProvenanceArrays)
///     Leaf 0 is ``a`` and leaf 1 is ``b``.
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::compose_with_provenance``.
///
/// Examples
/// --------
/// >>> from arcweight import Fst, compose_with_provenance
/// >>> a, b = Fst(), Fst()
/// >>> for m, (i, o, w) in ((a, (1, 2, 0.5)), (b, (2, 3, 0.25))):
/// ...     s, t = m.add_state(), m.add_state()
/// ...     m.start = s
/// ...     m.add_arc(s, i, o, w, t)
/// ...     m.set_final(t)
/// >>> out, prov = compose_with_provenance(a, b)
/// >>> prov.state_leaves.tolist()
/// [[0, 0], [1, 1]]
/// >>> # output arc 0 combines arc 0 of a and arc 0 of b
/// >>> prov.arc_source_indices.tolist(), prov.arc_source_kinds.tolist()
/// ([0, 0], [0, 0])
#[pyfunction]
#[pyo3(signature = (a, b, *, method = "default", max_states = None, max_work = None, check_symbols = true, special = None, matcher = "auto"))]
#[allow(clippy::too_many_arguments)]
pub fn compose_with_provenance(
    py: Python<'_>,
    a: &PyFst,
    b: &PyFst,
    method: &str,
    max_states: Option<usize>,
    max_work: Option<usize>,
    check_symbols: bool,
    special: Option<&PySpecialMatcher>,
    matcher: &str,
) -> PyResult<(PyFst, PyProvenanceArrays)> {
    let options = ComposeOptions {
        max_states,
        max_work,
        check_symbols,
        special: special_core(special),
        matcher: matcher_kind(matcher)?,
    };
    let seq = SequenceFilter::default();
    let op = "compose_with_provenance";
    let (machine, arrays) = match method {
        "default" => {
            binary_prov!(py, a, b, "compose_with_provenance", x, y => core_compose(x, y, seq, &options))
        }
        "alt_sequence" => {
            binary_prov!(py, a, b, "compose_with_provenance", x, y => core_compose(x, y, AltSequenceFilter::default(), &options))
        }
        "match" => {
            binary_prov!(py, a, b, "compose_with_provenance", x, y => core_compose(x, y, MatchFilter::default(), &options))
        }
        "trivial" => {
            binary_prov!(py, a, b, "compose_with_provenance", x, y => core_compose(x, y, TrivialFilter, &options))
        }
        "null" => {
            binary_prov!(py, a, b, "compose_with_provenance", x, y => core_compose(x, y, NullFilter, &options))
        }
        "lookahead" => {
            binary_prov!(py, a, b, "compose_with_provenance", x, y => core_compose(x, y, LookaheadFilter::new(seq), &options))
        }
        "push_weights" => {
            binary_prov!(py, a, b, "compose_with_provenance", x, y => core_compose(x, y, PushWeightsFilter::new(seq), &options), [Tropical, Log, Probability, Real], crate::algorithms::PUSH_WEIGHTS_REQUIREMENT)
        }
        "push_labels" => {
            binary_prov!(py, a, b, "compose_with_provenance", x, y => core_compose(x, y, PushLabelsFilter::new(seq), &options))
        }
        other => return Err(crate::algorithms::unknown_filter(op, other, false)),
    };
    let out = PyFst::wrap(machine);
    Ok((out, arrays))
}

/// What a composition expanded: the states it created and the moves it examined, the
/// quantities ``max_states`` and ``max_work`` bound
/// (``arcweight::algorithms::compose::ComposeStats``).
///
/// Attributes
/// ----------
/// visited_states : int
///     Composed states created, before any trimming.
/// examined_arcs : int
///     Moves examined: pairs of matching operand arcs and single-sided epsilon moves
///     offered to the composition filter.
#[pyclass(module = "arcweight", name = "ComposeStats", frozen, eq)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyComposeStats {
    #[pyo3(get)]
    visited_states: usize,
    #[pyo3(get)]
    examined_arcs: usize,
}

impl From<ComposeStats> for PyComposeStats {
    fn from(s: ComposeStats) -> Self {
        PyComposeStats {
            visited_states: s.visited_states,
            examined_arcs: s.examined_arcs,
        }
    }
}

#[pymethods]
impl PyComposeStats {
    fn __repr__(&self) -> String {
        format!(
            "ComposeStats(visited_states={}, examined_arcs={})",
            self.visited_states, self.examined_arcs
        )
    }
}

/// Composes two machines as :func:`compose_with_provenance` does and also returns what
/// the composition expanded.
///
/// Parameters
/// ----------
/// a, b : Fst
///     Machines over one semiring.
/// max_states, max_work : int, optional
///     The state and work budgets (see :func:`compose`).
/// check_symbols : bool, default True
///     Whether to refuse incompatible tables on the identified tapes (see
///     :func:`compose`).
/// special : SpecialMatcher, optional
///     A special label on one operand (see :class:`SpecialMatcher`).
/// matcher : {"auto", "sorted"}, default "auto"
///     How a state's arcs are looked up by label (see :func:`compose`).
///
/// Returns
/// -------
/// tuple of (Fst, ProvenanceArrays, ComposeStats)
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::compose::compose_with_provenance_stats`` with the
/// epsilon-sequencing filter.
///
/// Examples
/// --------
/// >>> import arcweight as aw
/// >>> a = aw.Fst(); _ = a.add_states(2); a.start = 0
/// >>> a.add_arc(0, 1, 2, 1.0, 1); a.set_final(1)
/// >>> b = aw.Fst(); _ = b.add_states(2); b.start = 0
/// >>> b.add_arc(0, 2, 3, 1.0, 1); b.set_final(1)
/// >>> _, _, stats = aw.compose_with_provenance_stats(a, b)
/// >>> stats
/// ComposeStats(visited_states=2, examined_arcs=1)
#[pyfunction]
#[pyo3(signature = (a, b, *, max_states = None, max_work = None, check_symbols = true, special = None, matcher = "auto"))]
pub fn compose_with_provenance_stats(
    py: Python<'_>,
    a: &PyFst,
    b: &PyFst,
    max_states: Option<usize>,
    max_work: Option<usize>,
    check_symbols: bool,
    special: Option<&PySpecialMatcher>,
    matcher: &str,
) -> PyResult<(PyFst, PyProvenanceArrays, PyComposeStats)> {
    let options = ComposeOptions {
        max_states,
        max_work,
        check_symbols,
        special: special_core(special),
        matcher: matcher_kind(matcher)?,
    };
    let mut stats = ComposeStats::default();
    let (machine, arrays) = binary_prov!(py, a, b, "compose_with_provenance_stats", x, y => {
        core_compose_stats(x, y, SequenceFilter::default(), &options).map(|(m, p, st)| {
            stats = st;
            (m, p)
        })
    });
    let out = PyFst::wrap(machine);
    Ok((out, arrays, stats.into()))
}

macro_rules! chain_arm {
    ($py:expr, $machines:expr, $variant:ident, $options:expr) => {{
        let leaves: Vec<&VectorFst<_>> = $machines
            .iter()
            .map(|m| match &m.machine {
                Machine::$variant(f) => Ok(f),
                other => Err(SemiringError::new_err(format!(
                    "compose_chain needs machines over one semiring, got {}",
                    other.kind().name()
                ))),
            })
            .collect::<PyResult<_>>()?;
        let (out, prov): WithProv<_> = $py
            .detach(|| compose_chain_materialize(&leaves, $options))
            .map_err(to_py_err)?;
        let arrays = PyProvenanceArrays::build($py, &prov, &leaves)?;
        (Machine::$variant(out), arrays)
    }};
}

/// Composes ``machines[0] ∘ machines[1] ∘ ... ∘ machines[n-1]`` without materializing the
/// intermediate compositions, and returns the result with its provenance over all ``n``
/// leaves.
///
/// Parameters
/// ----------
/// machines : sequence of Fst
///     At least one machine, all over one semiring.
/// max_states : int, optional
///     A state budget for the result.
/// max_work : int, optional
///     A work budget for each composition node (:class:`WorkBudgetExceededError`).
/// check_symbols : bool, default True
///     Whether to refuse incompatible tables on the identified tapes (see
///     :func:`compose`).
/// special : SpecialMatcher, optional
///     A special label, applied at every composition node (see :class:`SpecialMatcher`).
/// matcher : {"auto", "sorted"}, default "auto"
///     How a state's arcs are looked up by label at every node (see :func:`compose`).
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::compose::compose_chain_materialize`` (nested on-demand
/// expansion).
#[pyfunction]
#[pyo3(signature = (machines, *, max_states = None, max_work = None, check_symbols = true, special = None, matcher = "auto"))]
pub fn compose_chain(
    py: Python<'_>,
    machines: Vec<PyRef<'_, PyFst>>,
    max_states: Option<usize>,
    max_work: Option<usize>,
    check_symbols: bool,
    special: Option<&PySpecialMatcher>,
    matcher: &str,
) -> PyResult<(PyFst, PyProvenanceArrays)> {
    let Some(first) = machines.first() else {
        return Err(PyValueError::new_err(
            "compose_chain needs at least one machine",
        ));
    };
    let options = ComposeOptions {
        max_states,
        max_work,
        check_symbols,
        special: special_core(special),
        matcher: matcher_kind(matcher)?,
    };
    use crate::weights::SemiringKind as K;
    let (machine, arrays) = match first.machine.kind() {
        K::Tropical => chain_arm!(py, machines, Tropical, &options),
        K::Log => chain_arm!(py, machines, Log, &options),
        K::Probability => chain_arm!(py, machines, Probability, &options),
        K::Real => chain_arm!(py, machines, Real, &options),
        K::Boolean => chain_arm!(py, machines, Boolean, &options),
        K::Integer => chain_arm!(py, machines, Integer, &options),
        K::Min => chain_arm!(py, machines, Min, &options),
        K::Max => chain_arm!(py, machines, Max, &options),
    };
    let out = PyFst::wrap(machine);
    Ok((out, arrays))
}

/// The three-way composition of three machines of one semiring under the filters
/// `inner` and `outer`, materialized with its provenance.
fn three_typed<W, F, G>(
    leaves: [&VectorFst<W>; 3],
    inner: F,
    outer: G,
    options: &ComposeOptions,
) -> Result<WithProv<W>>
where
    W: Semiring,
    F: EpsilonFilter,
    G: EpsilonFilter,
{
    let [a, b, c] = leaves;
    ThreeWayCompose::new(Leaf(a), Leaf(b), Leaf(c), inner, outer, options)?.materialize()
}

/// The epsilon filters of three-way composition, by the ``method`` names of
/// :func:`compose`.
const THREE_WAY_METHODS: &str = "\"default\", \"alt_sequence\" or \"match\"";

macro_rules! three_arm {
    ($py:expr, $leaves:expr, $variant:ident, $inner:expr, $outer:expr, $options:expr) => {{
        let leaves: Vec<&VectorFst<_>> = $leaves
            .iter()
            .map(|m| match &m.machine {
                Machine::$variant(f) => Ok(f),
                other => Err(SemiringError::new_err(format!(
                    "compose_three needs machines over one semiring, got {}",
                    other.kind().name()
                ))),
            })
            .collect::<PyResult<_>>()?;
        let three = [leaves[0], leaves[1], leaves[2]];
        let (out, prov): WithProv<_> = $py
            .detach(|| match ($inner, $outer) {
                ("default", "default") => three_typed(
                    three,
                    SequenceFilter::default(),
                    SequenceFilter::default(),
                    $options,
                ),
                ("default", "alt_sequence") => three_typed(
                    three,
                    SequenceFilter::default(),
                    AltSequenceFilter::default(),
                    $options,
                ),
                ("default", "match") => three_typed(
                    three,
                    SequenceFilter::default(),
                    MatchFilter::default(),
                    $options,
                ),
                ("alt_sequence", "default") => three_typed(
                    three,
                    AltSequenceFilter::default(),
                    SequenceFilter::default(),
                    $options,
                ),
                ("alt_sequence", "alt_sequence") => three_typed(
                    three,
                    AltSequenceFilter::default(),
                    AltSequenceFilter::default(),
                    $options,
                ),
                ("alt_sequence", "match") => three_typed(
                    three,
                    AltSequenceFilter::default(),
                    MatchFilter::default(),
                    $options,
                ),
                ("match", "default") => three_typed(
                    three,
                    MatchFilter::default(),
                    SequenceFilter::default(),
                    $options,
                ),
                ("match", "alt_sequence") => three_typed(
                    three,
                    MatchFilter::default(),
                    AltSequenceFilter::default(),
                    $options,
                ),
                ("match", "match") => three_typed(
                    three,
                    MatchFilter::default(),
                    MatchFilter::default(),
                    $options,
                ),
                _ => unreachable!("checked by the caller"),
            })
            .map_err(to_py_err)?;
        let arrays = PyProvenanceArrays::build($py, &prov, &leaves)?;
        (Machine::$variant(out), arrays)
    }};
}

/// Composes ``a ∘ b ∘ c`` by three-way composition, and returns the result with its
/// provenance over the three leaves.
///
/// Calls ``arcweight::algorithms::compose::ThreeWayCompose`` (Allauzen and Mohri's 3-way
/// composition): the arcs of ``a ∘ b`` are formed only for the labels ``c`` reads. The
/// result is the machine :func:`compose_chain` returns for the same machines under the
/// same filters, state for state, with the same weights and provenance; only the work
/// differs.
///
/// Parameters
/// ----------
/// a, b, c : Fst
///     Three machines over one commutative semiring.
/// method : {"default", "alt_sequence", "match"}, default "default"
///     The epsilon filter of ``a ∘ b`` (see :func:`compose`).
/// outer_method : {"default", "alt_sequence", "match"}, optional
///     The epsilon filter of its composition with ``c``; ``None`` (the default) is
///     ``method``.
/// max_states : int, optional
///     A state budget for the result (:class:`BudgetExceededError`).
/// max_work : int, optional
///     A budget on the moves examined at both nodes (:class:`WorkBudgetExceededError`).
/// check_symbols : bool, default True
///     Whether to refuse incompatible tables on the identified tapes (see
///     :func:`compose`).
/// matcher : {"auto", "sorted"}, default "auto"
///     How a state's arcs are looked up by label (see :func:`compose`).
///
/// Returns
/// -------
/// tuple of (Fst, ProvenanceArrays)
///     The composition and its provenance over ``a``, ``b`` and ``c``.
///
/// Raises
/// ------
/// SemiringError
///     If the machines' semirings differ or the semiring is not commutative.
/// IncompatibleSymbolsError
///     If ``check_symbols`` is true and the identified tapes' tables are incompatible.
/// BudgetExceededError
///     If a budget is exceeded.
/// InvalidMachineError
///     If ``matcher="sorted"`` meets a state of ``b`` or ``c`` not sorted by input label.
/// ValueError
///     If a method or the matcher is unknown.
///
/// Examples
/// --------
/// >>> import arcweight as aw
/// >>> def line(i, o):
/// ...     f = aw.Fst(); _ = f.add_states(2); f.start = 0; f.set_final(1)
/// ...     f.add_arc(0, i, o, 1.0, 1)
/// ...     return f
/// >>> out, prov = aw.compose_three(line(1, 2), line(2, 3), line(3, 6))
/// >>> [(a.ilabel, a.olabel, a.weight) for a in out.arcs(out.start)]
/// [(1, 6, 3.0)]
/// >>> prov.num_leaves
/// 3
#[pyfunction]
#[pyo3(signature = (a, b, c, *, method = "default", outer_method = None, max_states = None, max_work = None, check_symbols = true, matcher = "auto"))]
#[allow(
    clippy::too_many_arguments,
    reason = "the keyword arguments of a Python function"
)]
pub fn compose_three(
    py: Python<'_>,
    a: PyRef<'_, PyFst>,
    b: PyRef<'_, PyFst>,
    c: PyRef<'_, PyFst>,
    method: &str,
    outer_method: Option<&str>,
    max_states: Option<usize>,
    max_work: Option<usize>,
    check_symbols: bool,
    matcher: &str,
) -> PyResult<(PyFst, PyProvenanceArrays)> {
    let outer = outer_method.unwrap_or(method);
    for m in [method, outer] {
        if !matches!(m, "default" | "alt_sequence" | "match") {
            return Err(PyValueError::new_err(format!(
                "unknown compose_three method {m:?}; expected {THREE_WAY_METHODS}"
            )));
        }
    }
    let options = ComposeOptions {
        max_states,
        max_work,
        check_symbols,
        special: None,
        matcher: matcher_kind(matcher)?,
    };
    let leaves = [a, b, c];
    use crate::weights::SemiringKind as K;
    let (machine, arrays) = match leaves[0].machine.kind() {
        K::Tropical => three_arm!(py, leaves, Tropical, method, outer, &options),
        K::Log => three_arm!(py, leaves, Log, method, outer, &options),
        K::Probability => three_arm!(py, leaves, Probability, method, outer, &options),
        K::Real => three_arm!(py, leaves, Real, method, outer, &options),
        K::Boolean => three_arm!(py, leaves, Boolean, method, outer, &options),
        K::Integer => three_arm!(py, leaves, Integer, method, outer, &options),
        K::Min => three_arm!(py, leaves, Min, method, outer, &options),
        K::Max => three_arm!(py, leaves, Max, method, outer, &options),
    };
    Ok((PyFst::wrap(machine), arrays))
}

/// Returns the union of two machines with its provenance (leaves ``a``, ``b``).
#[pyfunction]
pub fn union_with_provenance(
    py: Python<'_>,
    a: &PyFst,
    b: &PyFst,
) -> PyResult<(PyFst, PyProvenanceArrays)> {
    let (m, p) = binary_prov!(py, a, b, "union_with_provenance", x, y => rational::union_with_provenance(x, y));
    Ok((PyFst::wrap(m), p))
}

/// Returns the concatenation of two machines with its provenance (leaves ``a``, ``b``).
#[pyfunction]
pub fn concat_with_provenance(
    py: Python<'_>,
    a: &PyFst,
    b: &PyFst,
) -> PyResult<(PyFst, PyProvenanceArrays)> {
    let (m, p) = binary_prov!(py, a, b, "concat_with_provenance", x, y => rational::concat_with_provenance(x, y));
    Ok((PyFst::wrap(m), p))
}

/// Returns the closure (``plus=False``: star; ``plus=True``: plus) with its provenance.
#[pyfunction]
#[pyo3(signature = (fst, *, plus = false))]
pub fn closure_with_provenance(
    py: Python<'_>,
    fst: &PyFst,
    plus: bool,
) -> PyResult<(PyFst, PyProvenanceArrays)> {
    let (m, p, _) = if plus {
        unary_prov!(py, fst, f => rational::closure_plus_with_provenance(f))
    } else {
        unary_prov!(py, fst, f => rational::closure_with_provenance(f))
    };
    Ok((PyFst::wrap(m), p))
}

fn tape_of(tape: &str) -> PyResult<ProjectTape> {
    match tape {
        "input" => Ok(ProjectTape::Input),
        "output" => Ok(ProjectTape::Output),
        _ => Err(PyValueError::new_err(
            "tape must be \"input\" or \"output\"",
        )),
    }
}

/// Returns the projection onto one tape with its provenance.
#[pyfunction]
#[pyo3(signature = (fst, tape = "input"))]
pub fn project_with_provenance(
    py: Python<'_>,
    fst: &PyFst,
    tape: &str,
) -> PyResult<(PyFst, PyProvenanceArrays)> {
    let t = tape_of(tape)?;
    let (m, p, _) = unary_prov!(py, fst, f => rational::project_with_provenance(f, t));
    Ok((PyFst::wrap(m), p))
}

/// Returns the inversion: the result maps ``y`` to ``x`` whenever the input maps ``x`` to
/// ``y``, with the same weight (input and output labels swapped).
///
/// Calls ``arcweight::algorithms::invert``. The symbol tables are swapped too.
#[pyfunction]
pub fn invert(py: Python<'_>, fst: &PyFst) -> PyResult<PyFst> {
    let (out, _) = invert_with_provenance(py, fst)?;
    Ok(out)
}

/// Returns the inversion with its provenance.
#[pyfunction]
pub fn invert_with_provenance(
    py: Python<'_>,
    fst: &PyFst,
) -> PyResult<(PyFst, PyProvenanceArrays)> {
    let (m, p, _) = unary_prov!(py, fst, f => rational::invert_with_provenance(f));
    Ok((PyFst::wrap(m), p))
}

/// Returns the reversal with its provenance.
#[pyfunction]
pub fn reverse_with_provenance(
    py: Python<'_>,
    fst: &PyFst,
) -> PyResult<(PyFst, PyProvenanceArrays)> {
    let (m, p, _) = unary_prov!(py, fst, f => rational::reverse_with_provenance(f));
    Ok((PyFst::wrap(m), p))
}

/// Returns the topologically sorted machine with its provenance.
#[pyfunction]
pub fn topsort_with_provenance(
    py: Python<'_>,
    fst: &PyFst,
) -> PyResult<(PyFst, PyProvenanceArrays)> {
    let (m, p, _) = unary_prov!(py, fst, f => structure::topsort_with_provenance(f));
    Ok((PyFst::wrap(m), p))
}

/// Trims a machine to the states that are accessible and coaccessible, and returns the
/// result, its provenance, and the state renumbering.
///
/// Returns
/// -------
/// tuple of (Fst, ProvenanceArrays, StateMap)
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::structure::connect_with_provenance`` and
/// ``StateMap::from_provenance``.
///
/// Examples
/// --------
/// >>> from arcweight import Fst, connect_with_provenance
/// >>> fst = Fst()
/// >>> fst.add_states(3)
/// range(0, 3)
/// >>> fst.start = 0
/// >>> fst.add_arc(0, 1, 1, 0.0, 2)
/// >>> fst.set_final(2)
/// >>> out, prov, states = connect_with_provenance(fst)
/// >>> states.old_to_new.tolist(), states.new_to_old.tolist()
/// ([0, -1, 1], [0, 2])
#[pyfunction]
pub fn connect_with_provenance(
    py: Python<'_>,
    fst: &PyFst,
) -> PyResult<(PyFst, PyProvenanceArrays, PyStateMap)> {
    let n = fst.num_states_internal();
    let (m, p, prov) = unary_prov!(py, fst, f => structure::connect_with_provenance(f));
    let map = StateMap::from_provenance(&prov, n);
    Ok((PyFst::wrap(m), p, PyStateMap::from_core(py, map)))
}

/// Returns the strongly connected components of a machine (see :class:`Components`).
///
/// Calls ``arcweight::algorithms::structure::components``.
#[pyfunction]
pub fn components(py: Python<'_>, fst: &PyFst) -> PyResult<PyComponents> {
    crate::with_machine!(&fst.machine, f => {
        let c = py.detach(|| structure::components(f));
        PyComponents::build(py, c, f)
    })
}

/// Returns the strongly connected components of the subgraph of epsilon arcs, and for
/// each component whether it has an epsilon cycle.
///
/// Parameters
/// ----------
/// fst : Fst
/// tapes : {"input", "output", "both"}, default "both"
///     Which arcs count as epsilon arcs: epsilon on the input tape, on the output tape, or
///     on both.
///
/// Returns
/// -------
/// tuple of (Components, numpy.ndarray)
///     The components and a ``bool`` array with one entry per component.
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::structure::epsilon_components``.
#[pyfunction]
#[pyo3(signature = (fst, tapes = "both"))]
pub fn epsilon_components<'py>(
    py: Python<'py>,
    fst: &PyFst,
    tapes: &str,
) -> PyResult<(PyComponents, Bound<'py, PyAny>)> {
    let t = match tapes {
        "input" => EpsilonTapes::Input,
        "output" => EpsilonTapes::Output,
        "both" => EpsilonTapes::Both,
        _ => {
            return Err(PyValueError::new_err(
                "tapes must be \"input\", \"output\" or \"both\"",
            ));
        }
    };
    crate::with_machine!(&fst.machine, f => {
        let (c, loops) = py.detach(|| structure::epsilon_components(f, t));
        Ok((PyComponents::build(py, c, f)?, PyArray1::from_vec(py, loops).into_any()))
    })
}

/// Returns the states in a topological order (``int64`` array).
///
/// Raises
/// ------
/// InvalidMachineError
///     If the machine is cyclic.
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::structure::topological_order``.
#[pyfunction]
pub fn topological_order<'py>(py: Python<'py>, fst: &PyFst) -> PyResult<Bound<'py, PyAny>> {
    let order =
        crate::with_machine!(&fst.machine, f => py.detach(|| structure::topological_order(f)))
            .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, order.into_iter().map(i64::from).collect::<Vec<_>>()).into_any())
}

/// Expands a lazy composition with provenance (used by `LazyComposition`).
pub fn lazy_materialize<W: Semiring>(
    pair: &(VectorFst<W>, VectorFst<W>),
    options: &ComposeOptions,
) -> Result<WithProv<W>> {
    use arcweight::algorithms::compose::LazyCompose;
    let lazy = LazyCompose::new(
        Leaf(&pair.0),
        Leaf(&pair.1),
        SequenceFilter::default(),
        options,
    )?;
    lazy.materialize::<VectorFst<W>>()
}

/// Composes two machines, stopping after ``max_states`` composed states: the result is the
/// part of the composition explored so far (truncated, not refused), with a flag that says
/// whether it is complete. The 0.3.0 ``compose_bounded`` for streaming use.
///
/// Parameters
/// ----------
/// a, b : Fst
///     Machines over one semiring.
/// max_states : int
///     The largest number of composed states to create.
/// max_work : int, optional
///     A work budget (:class:`WorkBudgetExceededError` when exceeded; this one refuses).
///
/// Returns
/// -------
/// tuple of (Fst, bool, ComposeStats)
///     The (possibly truncated) composition, whether it is complete, and what was expanded.
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::compose_bounded_with``.
///
/// Examples
/// --------
/// >>> import arcweight as aw
/// >>> t = aw.Fst("log"); _ = t.add_states(2); t.start = 0
/// >>> t.add_arc(0, 1, 1, 0.0, 1); t.set_final(1, 0.0)
/// >>> c, complete, _ = aw.compose_bounded(t, t, 1)
/// >>> c.num_states, complete
/// (1, False)
#[pyfunction]
#[pyo3(signature = (a, b, max_states, *, max_work = None, check_symbols = true))]
pub fn compose_bounded(
    py: Python<'_>,
    a: &PyFst,
    b: &PyFst,
    max_states: usize,
    max_work: Option<usize>,
    check_symbols: bool,
) -> PyResult<(PyFst, bool, PyComposeStats)> {
    use arcweight::algorithms::compose_bounded_with;
    // `compose_bounded_with` takes no `ComposeOptions`: it checks the middle tables
    // whenever it expands a state and not at all when `max_states` is 0. The bindings
    // apply `check_symbols` to every call with the core crate's compatibility rule, and
    // pass views that hide the middle tables so the call does not check them again
    if check_symbols
        && !arcweight::utils::symbols_compatible(
            a.output_table().as_deref(),
            b.input_table().as_deref(),
        )
    {
        return Err(to_py_err(arcweight::Error::IncompatibleSymbols {
            algorithm: "bounded composition",
            detail: "the output symbol table of the left operand differs from the input \
                     symbol table of the right operand (pass check_symbols=False to compose \
                     anyway)"
                .into(),
        }));
    }
    macro_rules! arm {
        ($variant:ident, $x:expr, $y:expr) => {{
            let (x, y) = (HiddenTables::output($x), HiddenTables::input($y));
            let (m, complete, stats): (VectorFst<_>, bool, ComposeStats) = py
                .detach(|| compose_bounded_with(&x, &y, max_states, max_work))
                .map_err(to_py_err)?;
            (Machine::$variant(m), complete, stats)
        }};
    }
    use Machine as M;
    let (machine, complete, stats) = match (&a.machine, &b.machine) {
        (M::Tropical(x), M::Tropical(y)) => arm!(Tropical, x, y),
        (M::Log(x), M::Log(y)) => arm!(Log, x, y),
        (M::Probability(x), M::Probability(y)) => arm!(Probability, x, y),
        (M::Real(x), M::Real(y)) => arm!(Real, x, y),
        (M::Boolean(x), M::Boolean(y)) => arm!(Boolean, x, y),
        (M::Integer(x), M::Integer(y)) => arm!(Integer, x, y),
        (M::Min(x), M::Min(y)) => arm!(Min, x, y),
        (M::Max(x), M::Max(y)) => arm!(Max, x, y),
        (x, y) => {
            return Err(SemiringError::new_err(format!(
                "compose_bounded needs operands over one semiring, got {} and {}",
                x.kind().name(),
                y.kind().name()
            )));
        }
    };
    let out = PyFst::wrap(machine);
    Ok((out, complete, stats.into()))
}

/// A machine with the table of one tape hidden: [`compose_bounded`] passes its operands
/// through it so that the core crate's bounded composition, which has no
/// `ComposeOptions::check_symbols`, does not check the tables the bindings checked (or
/// were told not to check). Every other method delegates to the machine.
#[derive(Debug)]
struct HiddenTables<'a, F> {
    fst: &'a F,
    hide_input: bool,
}

impl<'a, F> HiddenTables<'a, F> {
    /// The machine with its input table hidden.
    fn input(fst: &'a F) -> Self {
        HiddenTables {
            fst,
            hide_input: true,
        }
    }

    /// The machine with its output table hidden.
    fn output(fst: &'a F) -> Self {
        HiddenTables {
            fst,
            hide_input: false,
        }
    }
}

impl<W: Semiring, F: ExpandedFst<W>> Fst<W> for HiddenTables<'_, F> {
    type ArcIter<'b>
        = F::ArcIter<'b>
    where
        Self: 'b;

    fn start(&self) -> Option<StateId> {
        self.fst.start()
    }

    fn final_weight(&self, state: StateId) -> Option<&W> {
        self.fst.final_weight(state)
    }

    fn is_final(&self, state: StateId) -> bool {
        self.fst.is_final(state)
    }

    fn num_arcs(&self, state: StateId) -> usize {
        self.fst.num_arcs(state)
    }

    fn num_states(&self) -> usize {
        self.fst.num_states()
    }

    fn properties(&self) -> FstProperties {
        self.fst.properties()
    }

    fn arcs(&self, state: StateId) -> Self::ArcIter<'_> {
        self.fst.arcs(state)
    }

    fn num_arcs_total(&self) -> usize {
        self.fst.num_arcs_total()
    }

    fn input_symbols(&self) -> Option<&std::sync::Arc<arcweight::utils::SymbolTable>> {
        if self.hide_input {
            None
        } else {
            self.fst.input_symbols()
        }
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<arcweight::utils::SymbolTable>> {
        if self.hide_input {
            self.fst.output_symbols()
        } else {
            None
        }
    }
}

impl<W: Semiring, F: ExpandedFst<W>> ExpandedFst<W> for HiddenTables<'_, F> {
    fn arcs_slice(&self, state: StateId) -> &[Arc<W>] {
        self.fst.arcs_slice(state)
    }
}
