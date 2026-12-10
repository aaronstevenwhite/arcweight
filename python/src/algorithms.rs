//! Algorithm functions of the Python module.
//!
//! Each function takes and returns `Fst` objects, dispatches on the semiring, and releases
//! the GIL for the duration of the Rust call. A function that is not defined for the
//! machine's semiring raises `SemiringError` naming the semiring requirement. The
//! definitions, preconditions and complexity of each algorithm are those of the Rust
//! function it calls (linked from each docstring).

use arcweight::algorithms::{
    ArcSortType, PruneConfig, PruneMeasure, PruneReference, PruneStateOrder, RandGenConfig,
    ShortestPathConfig,
};
use arcweight::prelude::{Fst, Result, Semiring, VectorFst};
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::fst::PyFst;
use crate::machine::Machine;
use crate::special::PySpecialMatcher;
use crate::weights::PyWeight;
use crate::{map_machine, map_machine2, with_machine};

const DOCS: &str = "https://docs.rs/arcweight/latest/arcweight/algorithms";

fn unary(
    py: Python<'_>,
    fst: &PyFst,
    f: impl FnOnce(&Machine) -> PyResult<Machine> + Send,
) -> PyResult<PyFst> {
    let machine = &fst.machine;
    let result = py.detach(|| f(machine))?;
    Ok(PyFst::wrap(result))
}

/// Composes two machines: the result maps ``x`` to ``z`` with weight
/// ``⊕_y a(x, y) ⊗ b(y, z)``.
///
/// The output tape of ``a`` is identified with the input tape of ``b``. The result takes
/// its input symbols from ``a`` and its output symbols from ``b``.
///
/// Parameters
/// ----------
/// a, b : Fst
///     Machines over one semiring.
/// method : str, default "default"
///     The composition filter; every method but ``"parallel"`` calls
///     ``arcweight::algorithms::compose_with`` with it. ``"default"``: epsilon sequencing
///     (``compose::SequenceFilter``), the left operand's epsilon moves first.
///     ``"alt_sequence"``: epsilon sequencing with the right operand's epsilon moves first
///     (``AltSequenceFilter``). ``"match"``: epsilon matching, preferring a move of both
///     operands on shared-tape epsilons (``MatchFilter``, OpenFst's
///     ``MatchComposeFilter``). ``"trivial"``: every move (``TrivialFilter``), exact only
///     when ``a`` has no output epsilons or ``b`` no input epsilons, and refused otherwise.
///     ``"null"``: matches only (``NullFilter``), with shared-tape epsilon read as an
///     ordinary letter, which differs from the composition of the relations whenever the
///     shared tape carries epsilons. ``"lookahead"``: epsilon sequencing in the
///     label-lookahead filter (``LookaheadFilter``), which prunes states that cannot reach
///     a match. ``"push_weights"``: lookahead that also pushes weights toward the start
///     state (``PushWeightsFilter``); path weights equal the unpushed ones up to rounding,
///     in the tropical, log, probability and real semirings. ``"push_labels"``: epsilon
///     sequencing with the left operand's output labels pushed toward the start state
///     (``PushLabelsFilter``); the relation is unchanged. ``"parallel"``: epsilon
///     sequencing through ``compose_parallel`` (frontier-parallel expansion with Rayon; the
///     result equals the serial one).
/// max_states : int, optional
///     A state budget: :class:`BudgetExceededError` when the result would have more
///     states (``ComposeOptions.max_states``).
/// max_work : int, optional
///     A work budget: :class:`WorkBudgetExceededError` when the composition would examine
///     more moves (matching arc pairs and single-sided epsilon moves offered to the
///     filter; ``ComposeOptions.max_work``).
/// check_symbols : bool, default True
///     Whether to refuse ``a.output_symbols`` and ``b.input_symbols`` that are both set
///     and map some label to different symbols; ``False`` composes anyway
///     (``ComposeOptions.check_symbols``). The other composition functions and
///     :class:`LazyComposition` take the same keyword.
/// special : SpecialMatcher, optional
///     A special label on one operand: sigma, rho or phi (failure) arcs
///     (``ComposeOptions.special``); see :class:`SpecialMatcher`. The other composition
///     functions and :class:`LazyComposition` take the same keyword.
/// matcher : {"auto", "sorted"}, default "auto"
///     How a state's arcs are looked up by label (``ComposeOptions.matcher``):
///     ``"auto"`` searches a state whose arcs are sorted by input label and builds a
///     sorted index for any other state on its first visit; ``"sorted"`` only searches,
///     and refuses a visited state of ``b`` whose arcs are not sorted by input label (see
///     :func:`arc_sort`). The other composition functions and :class:`LazyComposition`
///     take the same keyword.
///
/// Returns
/// -------
/// Fst
///     The composition.
///
/// Raises
/// ------
/// SemiringError
///     If the semirings differ, or ``method="push_weights"`` and the semiring is not
///     tropical, log, probability or real.
/// IncompatibleSymbolsError
///     If ``check_symbols`` and ``a.output_symbols`` and ``b.input_symbols`` are both set
///     and differ (a :class:`SymbolTableError`).
/// BudgetExceededError
///     If ``max_states`` is given and exceeded.
/// InvalidMachineError
///     If ``special`` is given and the operands or the method are ones it refuses (see
///     :class:`SpecialMatcher`), if ``method="trivial"`` and both operands have
///     epsilons on the shared tape, or if ``matcher="sorted"`` and a visited state of
///     ``b`` is not sorted by input label.
/// ValueError
///     If ``method`` or ``matcher`` is unknown.
///
/// Examples
/// --------
/// >>> from arcweight import Fst, compose
/// >>> a, b = Fst(), Fst()
/// >>> for m, (i, o, w) in ((a, (1, 2, 0.5)), (b, (2, 3, 0.25))):
/// ...     s, t = m.add_state(), m.add_state()
/// ...     m.start = s
/// ...     m.add_arc(s, i, o, w, t)
/// ...     m.set_final(t)
/// >>> compose(a, b).arcs(0)
/// [Arc(ilabel=1, olabel=3, weight=0.75, nextstate=1)]
#[pyfunction]
#[pyo3(signature = (a, b, *, method = "default", max_states = None, max_work = None, check_symbols = true, special = None, matcher = "auto"))]
#[allow(clippy::too_many_arguments)]
pub fn compose(
    py: Python<'_>,
    a: &PyFst,
    b: &PyFst,
    method: &str,
    max_states: Option<usize>,
    max_work: Option<usize>,
    check_symbols: bool,
    special: Option<&PySpecialMatcher>,
    matcher: &str,
) -> PyResult<PyFst> {
    use arcweight::algorithms::compose::{
        AltSequenceFilter, LookaheadFilter, MatchFilter, NullFilter, PushLabelsFilter,
        PushWeightsFilter, SequenceFilter, TrivialFilter,
    };
    use arcweight::algorithms::{ComposeOptions, compose_parallel, compose_with};
    let options = ComposeOptions {
        max_states,
        max_work,
        check_symbols,
        special: crate::special::core(special),
        matcher: crate::special::matcher_kind(matcher)?,
    };
    let (ma, mb) = (&a.machine, &b.machine);
    let all = "a semiring";
    let seq = SequenceFilter::default();
    macro_rules! with_filter {
        ($filter:expr) => {
            map_machine2!(ma, mb, x, y => compose_with(x, y, $filter, &options),
                [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "compose", all)
        };
    }
    let result = py.detach(|| match method {
        "default" => with_filter!(seq),
        "alt_sequence" => with_filter!(AltSequenceFilter::default()),
        "match" => with_filter!(MatchFilter::default()),
        "trivial" => with_filter!(TrivialFilter),
        "null" => with_filter!(NullFilter),
        "lookahead" => with_filter!(LookaheadFilter::new(seq)),
        "push_weights" => {
            map_machine2!(ma, mb, x, y => compose_with(x, y, PushWeightsFilter::new(seq), &options),
            [Tropical, Log, Probability, Real], "compose", PUSH_WEIGHTS_REQUIREMENT)
        }
        "push_labels" => with_filter!(PushLabelsFilter::new(seq)),
        "parallel" => map_machine2!(ma, mb, x, y => compose_parallel(x, y, seq, &options),
            [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "compose", all),
        other => Err(unknown_filter("compose", other, true)),
    })?;
    Ok(PyFst::wrap(result))
}

/// What the weight-pushing filter needs of a semiring.
pub const PUSH_WEIGHTS_REQUIREMENT: &str =
    "a weakly divisible semiring with hashable weights (tropical, log, probability or real)";

/// The error for an unknown composition method; `parallel` says whether the function
/// also takes ``"parallel"``.
pub fn unknown_filter(op: &str, name: &str, parallel: bool) -> PyErr {
    let also = if parallel { ", \"parallel\"" } else { "" };
    PyValueError::new_err(format!(
        "unknown {op} method {name:?}; expected \"default\", \"alt_sequence\", \"match\", \
         \"trivial\", \"null\", \"lookahead\", \"push_weights\" or \"push_labels\"{also}"
    ))
}

macro_rules! binary_same_tapes {
    ($name:ident, $rust:path, $op:literal, [$($v:ident),+], $req:literal, $doc:literal) => {
        #[doc = $doc]
        #[pyfunction]
        pub fn $name(py: Python<'_>, a: &PyFst, b: &PyFst) -> PyResult<PyFst> {
            let (ma, mb) = (&a.machine, &b.machine);
            let result = py.detach(|| map_machine2!(ma, mb, x, y => $rust(x, y), [$($v),+], $op, $req))?;
            Ok(PyFst::wrap(result))
        }
    };
}

binary_same_tapes!(
    union,
    arcweight::algorithms::union,
    "union",
    [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max],
    "a semiring",
    "Returns the union of two machines: the result maps ``x`` to ``y`` with weight\n``a(x, y) ⊕ b(x, y)``.\n\nCalls ``arcweight::algorithms::union``.\n\nRaises\n------\nSemiringError\n    If the semirings differ.\nSymbolTableError\n    If the symbol tables of a tape are both set and differ."
);
binary_same_tapes!(
    concat,
    arcweight::algorithms::concat,
    "concat",
    [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max],
    "a semiring",
    "Returns the concatenation of two machines: the result maps ``x1 x2`` to ``y1 y2`` with\nweight ``a(x1, y1) ⊗ b(x2, y2)``, summed over the splits.\n\nCalls ``arcweight::algorithms::concat``.\n\nRaises\n------\nSemiringError\n    If the semirings differ.\nSymbolTableError\n    If the symbol tables of a tape are both set and differ."
);
binary_same_tapes!(
    intersect,
    arcweight::algorithms::intersect,
    "intersect",
    [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max],
    "a semiring",
    "Returns the intersection of two acceptors: the result accepts ``x`` with weight\n``a(x) ⊗ b(x)``.\n\nCalls ``arcweight::algorithms::intersect``.\n\nRaises\n------\nSemiringError\n    If the semirings differ.\nInvalidMachineError\n    If an operand is not an acceptor (as reported by the library)."
);
binary_same_tapes!(
    difference,
    arcweight::algorithms::difference,
    "difference",
    [Tropical, Log, Real],
    "a weakly divisible semiring with a total order on weights",
    "Returns the difference ``a - b`` of two acceptors: the strings accepted by ``a`` and not\nby ``b``, with their weights in ``a``.\n\nCalls ``arcweight::algorithms::difference``; ``b`` must be unweighted and deterministic\n(the library's precondition).\n\nRaises\n------\nSemiringError\n    If the semirings differ or are not supported."
);

macro_rules! unary_fn {
    ($name:ident, $rust:path, $op:literal, [$($v:ident),+], $req:literal, $doc:literal) => {
        #[doc = $doc]
        #[pyfunction]
        pub fn $name(py: Python<'_>, fst: &PyFst) -> PyResult<PyFst> {
            unary(py, fst, |m| map_machine!(m, f => $rust(f), [$($v),+], $op, $req))
        }
    };
}

unary_fn!(
    remove_epsilons,
    arcweight::algorithms::remove_epsilons,
    "remove_epsilons",
    [Tropical, Probability, Boolean],
    "a star semiring",
    "Returns an equivalent machine without epsilon-input-and-output arcs.\n\nCalls ``arcweight::algorithms::remove_epsilons``.\n\nRaises\n------\nSemiringError\n    If the semiring has no star operation in the library (log, real, integer, min, max)."
);
unary_fn!(
    connect,
    arcweight::algorithms::connect,
    "connect",
    [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max],
    "a semiring",
    "Returns the machine restricted to states that are both accessible from the start state\nand coaccessible to a final state.\n\nCalls ``arcweight::algorithms::connect``."
);
unary_fn!(
    reverse,
    arcweight::algorithms::reverse,
    "reverse",
    [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max],
    "a semiring",
    "Returns the reversal: the result maps ``reversed(x)`` to ``reversed(y)`` with the same\nweight.\n\nCalls ``arcweight::algorithms::reverse``."
);
unary_fn!(
    topsort,
    arcweight::algorithms::topsort,
    "topsort",
    [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max],
    "a semiring",
    "Returns the machine with states renumbered in topological order.\n\nCalls ``arcweight::algorithms::topsort``.\n\nRaises\n------\nInvalidMachineError\n    If the machine is cyclic."
);
unary_fn!(
    synchronize,
    arcweight::algorithms::synchronize,
    "synchronize",
    [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max],
    "a semiring",
    "Returns an equivalent machine in which input and output epsilons are delayed so that\nevery path reads and writes in step as far as possible.\n\nCalls ``arcweight::algorithms::synchronize``."
);
unary_fn!(
    push_weights,
    arcweight::algorithms::push_weights,
    "push_weights",
    [Tropical, Log, Probability, Real],
    "a weakly divisible semiring",
    "Returns an equivalent machine with weights pushed toward the start state.\n\nCalls ``arcweight::algorithms::push_weights``."
);

/// Returns the Kleene closure ``a*`` (or ``a+`` when ``plus`` is true).
///
/// Calls ``arcweight::algorithms::closure`` or ``closure_plus``.
///
/// Raises
/// ------
/// SemiringError
///     If the semiring has no star operation in the library.
#[pyfunction]
#[pyo3(signature = (fst, *, plus = false))]
pub fn closure(py: Python<'_>, fst: &PyFst, plus: bool) -> PyResult<PyFst> {
    if plus {
        unary(
            py,
            fst,
            |m| map_machine!(m, f => arcweight::algorithms::closure_plus(f), [Tropical, Probability, Boolean], "closure", "a star semiring"),
        )
    } else {
        unary(
            py,
            fst,
            |m| map_machine!(m, f => arcweight::algorithms::closure(f), [Tropical, Probability, Boolean], "closure", "a star semiring"),
        )
    }
}

/// Returns the projection of a transducer onto one tape (an acceptor).
///
/// Parameters
/// ----------
/// fst : Fst
/// tape : {"input", "output"}
///     The tape to keep; its labels are copied to the other tape, and so is its symbol
///     table.
///
/// Raises
/// ------
/// ValueError
///     If ``tape`` is not ``"input"`` or ``"output"``.
#[pyfunction]
#[pyo3(signature = (fst, tape = "input"))]
pub fn project(py: Python<'_>, fst: &PyFst, tape: &str) -> PyResult<PyFst> {
    let input = match tape {
        "input" => true,
        "output" => false,
        _ => {
            return Err(PyValueError::new_err(
                "tape must be \"input\" or \"output\"",
            ));
        }
    };
    let all = |m: &Machine| {
        if input {
            map_machine!(m, f => arcweight::algorithms::project(f, arcweight::algorithms::ProjectTape::Input), [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "project", "a semiring")
        } else {
            map_machine!(m, f => arcweight::algorithms::project(f, arcweight::algorithms::ProjectTape::Output), [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "project", "a semiring")
        }
    };
    unary(py, fst, all)
}

/// Returns a copy with the arcs of every state sorted by label.
///
/// Parameters
/// ----------
/// fst : Fst
/// by : {"ilabel", "olabel"}
///     The sort key; ties keep the order of the other label (see the Rust
///     ``ArcSortType``).
#[pyfunction]
#[pyo3(signature = (fst, by = "ilabel"))]
pub fn arc_sort(py: Python<'_>, fst: &PyFst, by: &str) -> PyResult<PyFst> {
    let kind = match by {
        "ilabel" => ArcSortType::ByInput,
        "olabel" => ArcSortType::ByOutput,
        _ => return Err(PyValueError::new_err("by must be \"ilabel\" or \"olabel\"")),
    };
    let mut machine = fst.machine.clone();
    py.detach(|| with_machine!(&mut machine, f => arcweight::algorithms::arc_sort(f, kind)))
        .map_err(to_py_err)?;
    Ok(PyFst::wrap(machine))
}

/// Returns a machine whose paths are the ``n`` best paths of the input.
///
/// Parameters
/// ----------
/// fst : Fst
/// n : int, default 1
///     The number of paths.
/// unique : bool, default False
///     Keep only the best path for each distinct pair of strings (epsilons dropped).
/// method : {"default", "single"}, default "default"
///     ``"single"`` calls ``arcweight::algorithms::shortest_path_single``, the
///     single-best-path search (``n=1``).
/// paths : {"all", "simple"}, default "all"
///     The paths ranked (``PathSet``). ``"all"``: every accepting path, cycles included,
///     as OpenFst's ``ShortestPath`` counts them, so that going round a cycle once more
///     gives another path. ``"simple"``: the paths that visit no state twice (Yen's
///     algorithm). The two differ only where a cycle lies on an accepting path.
///
/// Raises
/// ------
/// SemiringError
///     If the semiring is not naturally ordered (the library supports tropical, boolean,
///     min and max; for real, probability and log weights use
///     :func:`most_probable_path`).
#[pyfunction]
#[pyo3(signature = (fst, n = 1, *, unique = false, method = "default", paths = "all"))]
pub fn shortest_path(
    py: Python<'_>,
    fst: &PyFst,
    n: usize,
    unique: bool,
    method: &str,
    paths: &str,
) -> PyResult<PyFst> {
    use arcweight::algorithms::PathSet;
    let paths = match paths {
        "all" => PathSet::All,
        "simple" => PathSet::Simple,
        other => {
            return Err(PyValueError::new_err(format!(
                "paths must be \"all\" or \"simple\", not {other:?}"
            )));
        }
    };
    match method {
        "default" => {}
        "single" if n == 1 && !unique => {
            return unary(py, fst, |m| {
                map_machine!(m, f => arcweight::algorithms::shortest_path_single(f),
                    [Tropical, Boolean, Min, Max], "shortest_path", "a naturally ordered semiring")
            });
        }
        "single" => {
            return Err(PyValueError::new_err(
                "method=\"single\" requires n=1 and unique=False",
            ));
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown shortest-path method {other:?}"
            )));
        }
    }
    let config = ShortestPathConfig {
        nshortest: n,
        unique,
        paths,
    };
    unary(py, fst, |m| {
        map_machine!(m, f => arcweight::algorithms::shortest_path(f, config.clone()),
            [Tropical, Boolean, Min, Max], "shortest_path", "a naturally ordered semiring")
    })
}

/// The strings of `n_best_strings` with their weights as Python values.
type RankedStrings<'py> = Vec<(Vec<u32>, Bound<'py, PyAny>)>;

fn ranked_strings<'py, W>(
    py: Python<'py>,
    f: &VectorFst<W>,
    options: &arcweight::algorithms::NBestOptions,
) -> PyResult<RankedStrings<'py>>
where
    W: PyWeight
        + arcweight::semiring::RankedSemiring
        + arcweight::semiring::DivisibleSemiring
        + std::hash::Hash
        + Eq
        + Ord
        + Send
        + Sync,
{
    let best = py
        .detach(|| arcweight::algorithms::n_best_strings(f, options))
        .map_err(to_py_err)?;
    best.into_iter()
        .map(|(labels, w)| Ok((labels, w.to_py(py)?)))
        .collect()
}

// a python docstring: the brackets of its doctests are python lists, not rustdoc links
#[allow(rustdoc::broken_intra_doc_links)]
/// Returns the ``n`` best distinct strings of one tape, best first, each with its weight.
///
/// The weight of a string is the ⊕-sum over every path that reads it on the chosen tape,
/// epsilons dropped: its best path in the tropical semiring, its total mass in the log and
/// probability semirings. Cyclic machines and epsilons are allowed. Unlike
/// :func:`shortest_path`, which counts paths, two paths that read one string give one entry.
///
/// Parameters
/// ----------
/// fst : Fst
///     A tropical, log or probability machine.
/// n : int, default 1
///     The number of strings; fewer are returned when the tape has fewer.
/// tape : {"input", "output"}, default "input"
///     The tape whose strings are ranked.
/// max_work : int or None, default None
///     The largest number of search entries to take, or ``None`` for no limit.
/// closure, queue, delta, max_relaxations, exact_threshold
///     How the distances that bound the search, and the epsilon closures, are computed:
///     the options of :func:`shortest_distance`. The default ``closure="exact"`` makes the
///     ranking exact; ``"iterative"`` closes large cycles to within ``delta``, and may then
///     rank strings whose weights differ by less than that in either order.
///
/// Returns
/// -------
/// list of tuple of (list of int, weight)
///     The labels of each string (epsilons dropped) and its weight.
///
/// Raises
/// ------
/// SemiringError
///     If the semiring has no ranking order (real, integer, boolean, min, max).
/// ValueError
///     If an option is unknown.
/// InvalidMachineError
///     If a cyclic component diverges.
/// WorkBudgetExceededError
///     If the search takes more than ``max_work`` entries.
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::n_best_strings`` (Mohri and Riley 2002).
///
/// Examples
/// --------
/// >>> import arcweight as aw
/// >>> fst = aw.Fst(); _ = fst.add_states(2); fst.start = 0; fst.set_final(1)
/// >>> fst.add_arc(0, 1, 1, 1.0, 1); fst.add_arc(0, 1, 1, 0.5, 1); fst.add_arc(0, 2, 2, 2.0, 1)
/// >>> aw.n_best_strings(fst, 3)
/// [([1], 0.5), ([2], 2.0)]
#[pyfunction]
#[pyo3(signature = (fst, n = 1, *, tape = "input", max_work = None, closure = "exact",
    queue = "fifo", delta = 1e-6, max_relaxations = None, exact_threshold = 64))]
#[allow(clippy::too_many_arguments)]
pub fn n_best_strings<'py>(
    py: Python<'py>,
    fst: &PyFst,
    n: usize,
    tape: &str,
    max_work: Option<usize>,
    closure: &str,
    queue: &str,
    delta: f64,
    max_relaxations: Option<usize>,
    exact_threshold: usize,
) -> PyResult<RankedStrings<'py>> {
    use arcweight::algorithms::{NBestOptions, ProjectTape};
    let options = NBestOptions {
        n,
        tape: match tape {
            "input" => ProjectTape::Input,
            "output" => ProjectTape::Output,
            other => {
                return Err(PyValueError::new_err(format!(
                    "tape must be \"input\" or \"output\", not {other:?}"
                )));
            }
        },
        distance: distance_options(
            false,
            closure,
            queue,
            delta,
            max_relaxations,
            exact_threshold,
        )?,
        max_work,
    };
    match &fst.machine {
        Machine::Tropical(f) => ranked_strings(py, f, &options),
        Machine::Log(f) => ranked_strings(py, f, &options),
        Machine::Probability(f) => ranked_strings(py, f, &options),
        other => Err(crate::errors::SemiringError::new_err(format!(
            "n_best_strings is not defined for the {} semiring: it requires a ranked \
             semiring (tropical, log or probability)",
            other.kind().name()
        ))),
    }
}

// a python docstring: the brackets of its doctests are python lists, not rustdoc links
#[allow(rustdoc::broken_intra_doc_links)]
/// Returns the ``n`` most probable paths of a machine whose weights are probabilities or
/// costs of one: each weight's sampling mass (its probability; ``exp(-w)`` for tropical and
/// log weights) is turned into the cost ``-log(mass)`` and the ``n`` cheapest paths are
/// kept, with their original weights.
///
/// This is the supported route for semirings without a natural order (real, probability,
/// log), where :func:`shortest_path` is undefined.
///
/// Parameters
/// ----------
/// fst : Fst
/// n : int, default 1
///
/// Raises
/// ------
/// InvalidMachineError
///     If a weight has no probability mass (for example a negative real weight).
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::most_probable_path``.
///
/// Examples
/// --------
/// >>> import arcweight as aw
/// >>> fst = aw.Fst("real"); _ = fst.add_states(2); fst.start = 0
/// >>> fst.add_arc(0, 1, 1, 0.25, 1); fst.add_arc(0, 2, 2, 0.75, 1); fst.set_final(1, 1.0)
/// >>> [a.ilabel for a in aw.most_probable_path(fst).arcs(0)]
/// [2]
#[pyfunction]
#[pyo3(signature = (fst, n = 1))]
pub fn most_probable_path(py: Python<'_>, fst: &PyFst, n: usize) -> PyResult<PyFst> {
    let config = ShortestPathConfig {
        nshortest: n,
        ..ShortestPathConfig::default()
    };
    unary(py, fst, |m| {
        map_machine!(m, f => arcweight::algorithms::most_probable_path(f, config.clone()),
            [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "most_probable_path", "weights with a sampling mass")
    })
}

fn distance_options(
    reverse: bool,
    closure: &str,
    queue: &str,
    delta: f64,
    max_relaxations: Option<usize>,
    exact_threshold: usize,
) -> PyResult<arcweight::algorithms::ShortestDistanceOptions> {
    use arcweight::algorithms::distance::{Direction, DistanceMethod, QueueDiscipline};
    Ok(arcweight::algorithms::ShortestDistanceOptions {
        direction: if reverse {
            Direction::Reverse
        } else {
            Direction::Forward
        },
        method: match closure {
            "auto" => DistanceMethod::Auto,
            "exact" => DistanceMethod::Exact,
            "iterative" => DistanceMethod::Iterative,
            "shortest_first" => DistanceMethod::ShortestFirst,
            other => {
                return Err(PyValueError::new_err(format!(
                    "closure must be \"auto\", \"exact\", \"iterative\" or \"shortest_first\", not {other:?}"
                )));
            }
        },
        queue: match queue {
            "fifo" => QueueDiscipline::Fifo,
            "lifo" => QueueDiscipline::Lifo,
            "state" => QueueDiscipline::StateOrder,
            other => {
                return Err(PyValueError::new_err(format!(
                    "queue must be \"fifo\", \"lifo\" or \"state\", not {other:?}"
                )));
            }
        },
        delta,
        max_relaxations,
        exact_threshold,
    })
}

fn distances_with<'py, W: PyWeight + PartialEq + Send + Sync>(
    py: Python<'py>,
    f: &VectorFst<W>,
    method: &str,
    options: &arcweight::algorithms::ShortestDistanceOptions,
) -> PyResult<Bound<'py, PyAny>> {
    use arcweight::algorithms as alg;
    use arcweight::algorithms::distance::Direction;
    let reverse = options.direction == Direction::Reverse;
    let d = py
        .detach(|| match (method, reverse) {
            ("generic", _) => alg::shortest_distance_with(f, options),
            ("acyclic", false) => alg::shortest_distance_acyclic(f),
            ("acyclic", true) => alg::shortest_distance_acyclic_reverse(f),
            ("auto", false) => alg::shortest_distance_auto(f),
            ("parallel", false) => alg::parallel::shortest_distance_parallel(f),
            _ => unreachable!("checked by the caller"),
        })
        .map_err(to_py_err)?;
    let mut out: Vec<W::Elem> = d.iter().map(PyWeight::to_elem).collect();
    // one entry per state; pad with zero if a method returns fewer
    out.resize(f.num_states(), W::zero().to_elem());
    Ok(PyArray1::from_vec(py, out).into_any())
}

// a python docstring: the brackets of its doctests are python lists, not rustdoc links
#[allow(rustdoc::broken_intra_doc_links)]
/// Returns the shortest distance (path sum) from the start state to every state, or with
/// ``reverse=True`` from every state to the final states.
///
/// Entry ``q`` is the ⊕-sum over all paths from the start state to ``q`` of the path
/// weight, in the semiring's value convention, with the semiring's zero for states that
/// are not reachable. The reverse distance of ``q`` is the ⊕-sum over paths from ``q`` to
/// a final state, final weight included.
///
/// Parameters
/// ----------
/// fst : Fst
/// method : {"generic", "acyclic", "auto", "parallel"}, default "generic"
///     ``"generic"`` calls ``arcweight::algorithms::shortest_distance_with``: strongly
///     connected components in topological order, each acyclic part in one pass, each
///     cyclic component closed exactly (small components whose closure is known) or by
///     the iterative method of Mohri (2002) with tolerance ``delta``, refusing a
///     component that diverges. ``"acyclic"`` calls ``shortest_distance_acyclic``
///     (refuses cyclic input); ``"auto"`` calls ``shortest_distance_auto``; ``"parallel"``
///     calls ``parallel::shortest_distance_parallel`` (forward only).
/// reverse : bool, default False
///     Reverse distances (methods ``"generic"`` and ``"acyclic"``).
/// closure : {"auto", "exact", "iterative", "shortest_first"}, default "auto"
///     How ``"generic"`` closes cyclic components (``DistanceMethod``). ``"auto"`` closes
///     small components exactly and, in a path semiring, larger components whose arcs
///     cannot improve a path (tropical: nonnegative costs) in Dijkstra's order;
///     ``"shortest_first"`` uses that order for every cyclic component and refuses one
///     where it does not apply.
/// queue : {"fifo", "lifo", "state"}, default "fifo"
///     The queue discipline of the iterative method.
/// delta : float, default 1e-6
///     The convergence tolerance of the iterative method.
/// max_relaxations : int or None, default None
///     The relaxations per component after which the iterative method refuses. ``None``
///     scales the budget with the component (``ShortestDistanceOptions::relaxation_budget``:
///     ``(m + 1) * E`` for a component of ``m`` states and ``E`` arcs in a path semiring,
///     otherwise 1000 passes over its arcs and at least 1,000,000).
/// exact_threshold : int, default 64
///     The largest component ``closure="auto"`` closes exactly.
///
/// Returns
/// -------
/// numpy.ndarray
///     Shape ``(num_states,)``, dtype of the semiring.
///
/// Raises
/// ------
/// ValueError
///     If an option is unknown or ``reverse`` is combined with ``"auto"`` or
///     ``"parallel"``.
/// InvalidMachineError
///     For ``method="acyclic"`` on a cyclic machine, or a divergent cyclic component.
///
/// Examples
/// --------
/// >>> from arcweight import Fst, shortest_distance
/// >>> fst = Fst("log")
/// >>> s, t = fst.add_state(), fst.add_state()
/// >>> fst.start = s
/// >>> fst.add_arc(s, 1, 1, 1.0, t)
/// >>> fst.add_arc(s, 2, 2, 1.0, t)
/// >>> d = shortest_distance(fst)
/// >>> # two paths of weight 1.0 in the log semiring: 1 - log 2
/// >>> round(float(d[1]), 6)
/// 0.306853
#[pyfunction]
#[pyo3(signature = (fst, *, method = "generic", reverse = false, closure = "auto", queue = "fifo",
    delta = 1e-6, max_relaxations = None, exact_threshold = 64))]
#[allow(clippy::too_many_arguments)]
pub fn shortest_distance<'py>(
    py: Python<'py>,
    fst: &PyFst,
    method: &str,
    reverse: bool,
    closure: &str,
    queue: &str,
    delta: f64,
    max_relaxations: Option<usize>,
    exact_threshold: usize,
) -> PyResult<Bound<'py, PyAny>> {
    match (method, reverse) {
        ("generic" | "acyclic" | "auto" | "parallel", false) | ("generic" | "acyclic", true) => {}
        (_, true) => {
            return Err(PyValueError::new_err(
                "reverse=True is supported with method=\"generic\" or \"acyclic\"",
            ));
        }
        (other, _) => {
            return Err(PyValueError::new_err(format!(
                "unknown shortest-distance method {other:?}"
            )));
        }
    }
    let options = distance_options(
        reverse,
        closure,
        queue,
        delta,
        max_relaxations,
        exact_threshold,
    )?;
    with_machine!(&fst.machine, f => distances_with(py, f, method, &options))
}

/// Returns the shortest distances as ``float64`` values in the interchange encoding of the
/// machine's semiring (``"negative_log"`` for log), for every semiring.
///
/// Takes the options of :func:`shortest_distance` with ``method="generic"``. Calls
/// ``arcweight::algorithms::distance::shortest_distance_f64``.
///
/// Examples
/// --------
/// >>> from arcweight import Fst, shortest_distance_f64
/// >>> fst = Fst("boolean")
/// >>> s, t = fst.add_states(2)
/// >>> fst.start = s
/// >>> fst.add_arc(s, 1, 1, True, t)
/// >>> shortest_distance_f64(fst).tolist()
/// [1.0, 1.0]
#[pyfunction]
#[pyo3(signature = (fst, *, reverse = false, closure = "auto", queue = "fifo",
    delta = 1e-6, max_relaxations = None, exact_threshold = 64))]
#[allow(clippy::too_many_arguments)]
pub fn shortest_distance_f64<'py>(
    py: Python<'py>,
    fst: &PyFst,
    reverse: bool,
    closure: &str,
    queue: &str,
    delta: f64,
    max_relaxations: Option<usize>,
    exact_threshold: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let options = distance_options(
        reverse,
        closure,
        queue,
        delta,
        max_relaxations,
        exact_threshold,
    )?;
    let m = &fst.machine;
    let d = py
        .detach(|| with_machine!(m, f => arcweight::algorithms::distance::shortest_distance_f64(f, &options)))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, d).into_any())
}

/// Returns the machine pruned, by default exactly as OpenFst's ``Prune``.
///
/// Calls ``arcweight::algorithms::prune``. By default, with ``d`` the best path weight,
/// an arc or final weight whose best path is worse than ``d`` times ``threshold`` is
/// removed (in the tropical semiring: whose best path costs more than ``threshold``
/// above the best); states are explored best first, and with ``nstate`` only the first
/// ``nstate`` states reached are kept. The surviving states keep their order, and their
/// arcs theirs. ``measure``, ``reference`` and ``state_order`` change the definition as
/// the library's ``PruneMeasure``, ``PruneReference`` and ``PruneStateOrder`` document.
///
/// Parameters
/// ----------
/// fst : Fst
///     The machine, over the tropical, min or max semiring.
/// threshold : float, optional
///     The weight threshold. ``None`` removes nothing by weight.
/// nstate : int, optional
///     The largest number of states kept. ``None`` is no limit; ``0`` gives the empty
///     machine.
/// delta : float, default 1/1024
///     The convergence tolerance of the shortest distances, as OpenFst's ``kDelta``.
/// measure : {"paths", "prefixes"}, default "paths"
///     What ``threshold`` is compared with: the best complete path through an arc or
///     final weight (OpenFst), or the best prefix ending with an arc, in which case final
///     weights are never removed and states that reach no final state are kept.
/// reference : {"best_path", "absolute"}, default "best_path"
///     What ``threshold`` is relative to: the best path weight (OpenFst: a beam), or
///     nothing (a ceiling).
/// state_order : {"reached", "best"}, default "reached"
///     Which states ``nstate`` keeps: the first reached in best-first order (OpenFst),
///     or the start state and the others of best measure, ties to the lower state.
///
/// Returns
/// -------
/// Fst
///     The pruned machine.
///
/// Raises
/// ------
/// SemiringError
///     If the semiring is not supported (tropical, min and max are; real has no natural
///     order in the library, so no best path to prune against).
/// InvalidMachineError
///     If a shortest distance diverges (a negative tropical cycle).
/// ValueError
///     If ``measure``, ``reference`` or ``state_order`` is unknown.
#[pyfunction]
#[pyo3(signature = (fst, threshold = None, *, nstate = None, delta = arcweight::algorithms::PRUNE_DELTA, measure = "paths", reference = "best_path", state_order = "reached"))]
#[allow(
    clippy::too_many_arguments,
    reason = "the keyword arguments of a Python function"
)]
pub fn prune(
    py: Python<'_>,
    fst: &PyFst,
    threshold: Option<f32>,
    nstate: Option<usize>,
    delta: f64,
    measure: &str,
    reference: &str,
    state_order: &str,
) -> PyResult<PyFst> {
    let modes = PruneModes {
        measure: match measure {
            "paths" => PruneMeasure::Paths,
            "prefixes" => PruneMeasure::Prefixes,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown prune measure {other:?}; expected \"paths\" or \"prefixes\""
                )));
            }
        },
        reference: match reference {
            "best_path" => PruneReference::BestPath,
            "absolute" => PruneReference::Absolute,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown prune reference {other:?}; expected \"best_path\" or \"absolute\""
                )));
            }
        },
        state_order: match state_order {
            "reached" => PruneStateOrder::Reached,
            "best" => PruneStateOrder::Best,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown prune state order {other:?}; expected \"reached\" or \"best\""
                )));
            }
        },
    };
    unary(py, fst, |m| {
        map_machine!(m, f => prune_typed(f, threshold, nstate, delta, modes),
            [Tropical, Min, Max], "prune", "a naturally ordered semiring with real-valued weights")
    })
}

/// The three choices of definition of ``prune``.
#[derive(Clone, Copy)]
struct PruneModes {
    measure: PruneMeasure,
    reference: PruneReference,
    state_order: PruneStateOrder,
}

/// ``prune`` over a semiring whose weights are ``f32`` values.
fn prune_typed<W>(
    fst: &VectorFst<W>,
    threshold: Option<f32>,
    nstate: Option<usize>,
    delta: f64,
    modes: PruneModes,
) -> Result<VectorFst<W>>
where
    W: arcweight::semiring::NaturallyOrderedSemiring<Value = f32>,
{
    let config = PruneConfig {
        weight_threshold: threshold.map(W::new),
        state_threshold: nstate,
        npath: None,
        delta,
        measure: modes.measure,
        reference: modes.reference,
        state_order: modes.state_order,
    };
    arcweight::algorithms::prune(fst, config)
}

/// Returns a machine of ``n`` paths sampled from the input.
///
/// Parameters
/// ----------
/// fst : Fst
/// n : int, default 1
/// seed : int, optional
///     Passed to the library's ``RandGenConfig.seed``.
/// max_length : int, default 100
///     The longest path sampled.
/// weighted : bool, default False
///     Sample arcs in proportion to their weights instead of uniformly.
///
/// Notes
/// -----
/// See KW-3: the library samples from an unseeded thread generator, so ``seed`` does not
/// make the result reproducible on the version this module wraps.
#[pyfunction]
#[pyo3(signature = (fst, n = 1, *, seed = None, max_length = 100, weighted = false))]
pub fn randgen(
    py: Python<'_>,
    fst: &PyFst,
    n: usize,
    seed: Option<u64>,
    max_length: usize,
    weighted: bool,
) -> PyResult<PyFst> {
    let config = RandGenConfig {
        max_length,
        npath: n,
        weighted,
        seed,
    };
    unary(py, fst, |m| {
        map_machine!(m, f => arcweight::algorithms::randgen(f, config.clone()),
            [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "randgen", "a semiring")
    })
}

fn iso_typed<W: Semiring + PartialEq>(
    a: &VectorFst<W>,
    b: &VectorFst<W>,
    options: &arcweight::algorithms::IsomorphicOptions,
) -> Result<bool> {
    arcweight::algorithms::isomorphic_with(a, b, options)
}

/// Returns whether two machines are isomorphic: the parts reached from their start states
/// are equal up to a renumbering of states, as OpenFst's ``Isomorphic`` decides.
///
/// Parameters
/// ----------
/// a, b : Fst
///     Machines over one semiring.
/// max_work : int or None, default 16777216
///     The largest number of state pairs the search examines, counting a pair again on
///     every branch of the search; ``None`` for no limit.
///
/// Raises
/// ------
/// SemiringError
///     If the semirings differ.
/// WorkBudgetExceededError
///     If the search examines more than ``max_work`` state pairs: the answer is then
///     unknown, not ``False``.
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::isomorphic_with``.
#[pyfunction(name = "isomorphic")]
#[pyo3(
    signature = (a, b, *, max_work = Some(1 << 24)),
    text_signature = "(a, b, *, max_work=16777216)"
)]
pub fn py_isomorphic(
    py: Python<'_>,
    a: &PyFst,
    b: &PyFst,
    max_work: Option<usize>,
) -> PyResult<bool> {
    use Machine::*;
    let options = arcweight::algorithms::IsomorphicOptions { max_work };
    let options = &options;
    let (ma, mb) = (&a.machine, &b.machine);
    let r = py.detach(|| match (ma, mb) {
        (Tropical(x), Tropical(y)) => Some(iso_typed(x, y, options)),
        (Log(x), Log(y)) => Some(iso_typed(x, y, options)),
        (Probability(x), Probability(y)) => Some(iso_typed(x, y, options)),
        (Real(x), Real(y)) => Some(iso_typed(x, y, options)),
        (Boolean(x), Boolean(y)) => Some(iso_typed(x, y, options)),
        (Integer(x), Integer(y)) => Some(iso_typed(x, y, options)),
        (Min(x), Min(y)) => Some(iso_typed(x, y, options)),
        (Max(x), Max(y)) => Some(iso_typed(x, y, options)),
        _ => None,
    });
    match r {
        Some(r) => r.map_err(to_py_err),
        None => Err(crate::errors::SemiringError::new_err(format!(
            "isomorphic needs operands over one semiring, got {} and {}",
            ma.kind().name(),
            mb.kind().name()
        ))),
    }
}

/// The documentation root of the Rust algorithms, for the Python docs.
pub fn docs_root() -> &'static str {
    DOCS
}

/// Returns a deterministic machine equivalent to the input.
///
/// Parameters
/// ----------
/// fst : Fst
/// parallel : bool, default False
///     Call ``arcweight::algorithms::parallel::determinize_parallel`` instead of
///     ``arcweight::algorithms::determinize``.
///
/// Notes
/// -----
/// Determinization terminates only for machines with the twins property; see the Rust
/// documentation for the conditions.
///
/// Raises
/// ------
/// SemiringError
///     If the semiring is not weakly left divisible with a total order (tropical, log and
///     real are supported).
/// AlgorithmError
///     If the library refuses the input.
#[pyfunction]
#[pyo3(signature = (fst, *, parallel = false))]
pub fn determinize(py: Python<'_>, fst: &PyFst, parallel: bool) -> PyResult<PyFst> {
    let req = "a weakly left divisible semiring with a total order on weights";
    if parallel {
        unary(
            py,
            fst,
            |m| map_machine!(m, f => arcweight::algorithms::parallel::determinize_parallel(f), [Tropical, Log, Real], "determinize", req),
        )
    } else {
        unary(
            py,
            fst,
            |m| map_machine!(m, f => arcweight::algorithms::determinize(f), [Tropical, Log, Real], "determinize", req),
        )
    }
}

/// Returns a minimal deterministic machine equivalent to a deterministic input.
///
/// Parameters
/// ----------
/// fst : Fst
/// method : {"default", "hopcroft", "merge"}, default "default"
///     ``"default"`` calls ``arcweight::algorithms::minimize``, Brzozowski's construction:
///     reverse, remove epsilons and determinize from the weighted initial subset, twice,
///     then connect. ``"hopcroft"`` calls ``minimize_hopcroft``: it trims the machine,
///     pushes its weights toward the start state, then runs Hopcroft's O(n log n)
///     partition refinement treating the weights, quantized to a grid of step 1e-6, as
///     part of the labels; it returns as many states as ``"default"``. ``"merge"`` calls
///     ``merge_equivalent_states``, the same refinement on the weights as they stand
///     (without pushing), for every semiring whose weights can be hashed, including those
///     without division (integer, min and max); it is minimal on deterministic machines
///     whose weights are already pushed.
/// parallel : bool, default False
///     With ``method="default"``, call ``arcweight::algorithms::minimize_with`` with
///     ``MinimizeOptions { parallel: true }``: both determinizations run as
///     ``determinize_parallel`` (reversal, epsilon removal and connection stay on the
///     calling thread), and the result is the machine the sequential form returns, state
///     for state. With ``method="hopcroft"``, call
///     ``arcweight::algorithms::parallel::minimize_parallel``, and with ``method="merge"``,
///     ``arcweight::algorithms::parallel::merge_equivalent_states_parallel``: the same
///     refinements with each round in parallel, reaching the same partitions.
///
/// Raises
/// ------
/// SemiringError
///     If the semiring is not supported by the chosen method.
/// ValueError
///     If ``method`` is unknown.
#[pyfunction]
#[pyo3(signature = (fst, *, method = "default", parallel = false))]
pub fn minimize(py: Python<'_>, fst: &PyFst, method: &str, parallel: bool) -> PyResult<PyFst> {
    let req = "a weakly left divisible semiring with a total order on weights";
    match (method, parallel) {
        ("default", parallel) => {
            let options = arcweight::algorithms::MinimizeOptions { parallel };
            unary(
                py,
                fst,
                |m| map_machine!(m, f => arcweight::algorithms::minimize_with(f, &options), [Tropical, Log, Real], "minimize", req),
            )
        }
        ("hopcroft", false) => unary(
            py,
            fst,
            |m| map_machine!(m, f => arcweight::algorithms::minimize_hopcroft(f), [Tropical, Log, Probability, Real, Boolean], "minimize", "a divisible semiring with hashable weights (use method=\"merge\" otherwise)"),
        ),
        ("hopcroft", true) => unary(
            py,
            fst,
            |m| map_machine!(m, f => arcweight::algorithms::parallel::minimize_parallel(f), [Tropical, Log, Probability, Real, Boolean], "minimize", "a divisible semiring with hashable weights (use method=\"merge\" otherwise)"),
        ),
        ("merge", false) => unary(
            py,
            fst,
            |m| map_machine!(m, f => arcweight::algorithms::merge_equivalent_states(f), [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "minimize", "hashable weights"),
        ),
        ("merge", true) => unary(
            py,
            fst,
            |m| map_machine!(m, f => arcweight::algorithms::parallel::merge_equivalent_states_parallel(f), [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "minimize", "hashable weights"),
        ),
        (other, _) => Err(PyValueError::new_err(format!(
            "unknown minimization method {other:?}"
        ))),
    }
}

/// Returns whether the machine has no cycle, among all its states (reachable from the
/// start state or not).
///
/// Calls ``arcweight::algorithms::is_acyclic``.
#[pyfunction]
pub fn is_acyclic(py: Python<'_>, fst: &PyFst) -> bool {
    let m = &fst.machine;
    py.detach(|| with_machine!(m, f => arcweight::algorithms::is_acyclic(f)))
}

unary_fn!(
    push_labels,
    arcweight::algorithms::push_labels,
    "push_labels",
    [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max],
    "a semiring",
    "Returns an equivalent machine with output labels pushed toward the start state.\n\nCalls ``arcweight::algorithms::push_labels``."
);

unary_fn!(
    push_labels_to_final,
    arcweight::algorithms::push_labels_to_final,
    "push_labels_to_final",
    [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max],
    "a semiring",
    "Returns an equivalent machine with output labels pushed toward the final states: each\nfinal state emits, after its paths end, the longest common suffix of the output strings of\nthe paths into it.\n\nCalls ``arcweight::algorithms::push_labels_to_final``."
);

/// Returns the machine with states renumbered in breadth-first, depth-first or
/// topological order from the start state.
///
/// Parameters
/// ----------
/// fst : Fst
/// order : {"bfs", "dfs", "topological"}, default "bfs"
///
/// Raises
/// ------
/// ValueError
///     If ``order`` is unknown.
/// AlgorithmError
///     For ``"topological"`` on a cyclic machine (as the library reports).
#[pyfunction]
#[pyo3(signature = (fst, order = "bfs"))]
pub fn state_sort(py: Python<'_>, fst: &PyFst, order: &str) -> PyResult<PyFst> {
    use arcweight::algorithms::StateSortType;
    let kind = match order {
        "bfs" | "breadth_first" => StateSortType::BreadthFirst,
        "dfs" | "depth_first" => StateSortType::DepthFirst,
        "topological" => StateSortType::Topological,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown state order {other:?}"
            )));
        }
    };
    unary(py, fst, |m| {
        map_machine!(m, f => arcweight::algorithms::state_sort(f, kind),
        [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "state_sort", "a semiring")
    })
}

/// Returns a copy in which arcs of a state with equal labels and next state are merged,
/// their weights summed.
///
/// Calls ``arcweight::algorithms::arc_sum``.
#[pyfunction]
pub fn arc_sum(py: Python<'_>, fst: &PyFst) -> PyResult<PyFst> {
    let mut machine = fst.machine.clone();
    py.detach(|| with_machine!(&mut machine, f => arcweight::algorithms::arc_sum(f)))
        .map_err(to_py_err)?;
    Ok(PyFst::wrap(machine))
}

/// Returns a copy in which duplicate arcs of a state (equal labels, weight and next state)
/// are kept once.
///
/// Calls ``arcweight::algorithms::arc_unique``.
///
/// Raises
/// ------
/// SemiringError
///     For semirings whose weights are not hashable in the library (probability, min, max).
#[pyfunction]
pub fn arc_unique(py: Python<'_>, fst: &PyFst) -> PyResult<PyFst> {
    let mut machine = fst.machine.clone();
    py.detach(|| -> PyResult<()> {
        use Machine as M;
        match &mut machine {
            M::Tropical(f) => arcweight::algorithms::arc_unique(f),
            M::Log(f) => arcweight::algorithms::arc_unique(f),
            M::Real(f) => arcweight::algorithms::arc_unique(f),
            M::Boolean(f) => arcweight::algorithms::arc_unique(f),
            M::Integer(f) => arcweight::algorithms::arc_unique(f),
            other => {
                return Err(crate::errors::SemiringError::new_err(format!(
                    "arc_unique is not defined for the {} semiring: it requires hashable weights",
                    other.kind().name()
                )));
            }
        }
        .map_err(to_py_err)
    })?;
    Ok(PyFst::wrap(machine))
}

fn potentials_typed<W: PyWeight>(values: &Bound<'_, PyAny>) -> PyResult<Vec<W>> {
    values.try_iter()?.map(|v| W::from_py(&v?)).collect()
}

/// Reweights a machine by potentials: each arc ``q -> r`` with weight ``w`` gets
/// ``V(q)^-1 ⊗ w ⊗ V(r)`` (``to="initial"``) or ``V(q) ⊗ w ⊗ V(r)^-1`` (``to="final"``),
/// and final weights are adjusted so that the relation is unchanged.
///
/// Parameters
/// ----------
/// fst : Fst
/// potentials : sequence of weights
///     One potential per state, in the machine's semiring.
/// to : {"initial", "final"}, default "initial"
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::reweight``; requires a divisible semiring.
#[pyfunction]
#[pyo3(signature = (fst, potentials, to = "initial"))]
pub fn reweight(
    py: Python<'_>,
    fst: &PyFst,
    potentials: &Bound<'_, PyAny>,
    to: &str,
) -> PyResult<PyFst> {
    use Machine as M;
    use arcweight::algorithms::ReweightType;
    let kind = match to {
        "initial" => ReweightType::ToInitial,
        "final" => ReweightType::ToFinal,
        other => {
            return Err(PyValueError::new_err(format!(
                "to must be \"initial\" or \"final\", not {other:?}"
            )));
        }
    };
    let machine = match &fst.machine {
        M::Tropical(f) => {
            let p = potentials_typed(potentials)?;
            py.detach(|| arcweight::algorithms::reweight(f, &p, kind))
                .map(M::Tropical)
        }
        M::Log(f) => {
            let p = potentials_typed(potentials)?;
            py.detach(|| arcweight::algorithms::reweight(f, &p, kind))
                .map(M::Log)
        }
        M::Probability(f) => {
            let p = potentials_typed(potentials)?;
            py.detach(|| arcweight::algorithms::reweight(f, &p, kind))
                .map(M::Probability)
        }
        M::Real(f) => {
            let p = potentials_typed(potentials)?;
            py.detach(|| arcweight::algorithms::reweight(f, &p, kind))
                .map(M::Real)
        }
        other => {
            return Err(crate::errors::SemiringError::new_err(format!(
                "reweight is not defined for the {} semiring: it requires a divisible semiring",
                other.kind().name()
            )));
        }
    }
    .map_err(to_py_err)?;
    Ok(PyFst::wrap(machine))
}

/// Returns the condensation: one state per strongly connected component (numbered in a
/// topological order of the component graph), the arcs between different components
/// with weights of equal-labelled parallel arcs summed, and the final weights of each
/// component's states summed.
///
/// Calls ``arcweight::algorithms::condense``.
#[pyfunction]
pub fn condense(py: Python<'_>, fst: &PyFst) -> PyResult<PyFst> {
    unary(py, fst, |m| {
        map_machine!(m, f => arcweight::algorithms::condense(f),
        [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "condense", "a semiring")
    })
}

/// Returns the class of every state in the coarsest partition of equivalent states.
///
/// Returns
/// -------
/// numpy.ndarray
///     ``uint32``, shape ``(num_states,)``.
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::partition``.
#[pyfunction]
pub fn partition<'py>(py: Python<'py>, fst: &PyFst) -> PyResult<Bound<'py, PyAny>> {
    use Machine as M;
    let m = &fst.machine;
    let classes = py.detach(|| match m {
        M::Tropical(f) => Some(arcweight::algorithms::partition(f)),
        M::Log(f) => Some(arcweight::algorithms::partition(f)),
        M::Real(f) => Some(arcweight::algorithms::partition(f)),
        M::Boolean(f) => Some(arcweight::algorithms::partition(f)),
        M::Integer(f) => Some(arcweight::algorithms::partition(f)),
        _ => None,
    });
    match classes {
        Some(r) => Ok(PyArray1::from_vec(py, r.map_err(to_py_err)?).into_any()),
        None => Err(crate::errors::SemiringError::new_err(format!(
            "partition is not defined for the {} semiring: it requires hashable weights",
            m.kind().name()
        ))),
    }
}

/// Expands a recursive transition network: arcs labelled with a non-terminal are replaced
/// by the machine of that non-terminal, starting from ``root``.
///
/// Parameters
/// ----------
/// root : int
///     The non-terminal to expand.
/// rules : dict of int to Fst
///     The machine of each non-terminal, all over one semiring.
/// max_depth : int, optional
///     Without it, a recursive grammar (a non-terminal reachable from itself) raises
///     :class:`InvalidMachineError` naming the cycle. With it, expansion stops at this
///     nesting depth (``replace_bounded``), which makes recursive grammars expandable.
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::replace`` (or ``replace_bounded``) on an
/// ``arcweight::algorithms::ReplaceFst``.
#[pyfunction]
#[pyo3(signature = (root, rules, max_depth = None))]
pub fn replace(
    py: Python<'_>,
    root: u32,
    rules: &Bound<'_, pyo3::types::PyDict>,
    max_depth: Option<usize>,
) -> PyResult<PyFst> {
    use arcweight::algorithms::ReplaceFst;
    use std::collections::HashMap;
    macro_rules! collect {
        ($variant:ident) => {{
            let mut map = HashMap::new();
            for (k, v) in rules.iter() {
                let label: u32 = k.extract()?;
                let fst = v.cast::<PyFst>()?.try_borrow()?;
                match &fst.machine {
                    Machine::$variant(f) => {
                        map.insert(label, f.clone());
                    }
                    other => {
                        return Err(crate::errors::SemiringError::new_err(format!(
                            "replace needs rules over one semiring, got {} and {}",
                            Machine::$variant(VectorFst::new()).kind().name(),
                            other.kind().name()
                        )));
                    }
                }
            }
            let rfst = ReplaceFst::new(root, map);
            Machine::$variant(
                py.detach(|| match max_depth {
                    None => arcweight::algorithms::replace(&rfst),
                    Some(d) => arcweight::algorithms::replace_bounded(&rfst, d),
                })
                .map_err(to_py_err)?,
            )
        }};
    }
    let Some((_, first)) = rules.iter().next() else {
        return Err(PyValueError::new_err("replace needs at least one rule"));
    };
    let kind = first.cast::<PyFst>()?.try_borrow()?.machine.kind();
    use crate::weights::SemiringKind as K;
    let machine = match kind {
        K::Tropical => collect!(Tropical),
        K::Log => collect!(Log),
        K::Probability => collect!(Probability),
        K::Real => collect!(Real),
        K::Boolean => collect!(Boolean),
        K::Integer => collect!(Integer),
        K::Min => collect!(Min),
        K::Max => collect!(Max),
    };
    Ok(PyFst::wrap(machine))
}
