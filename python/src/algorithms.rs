//! Algorithm functions of the Python module.
//!
//! Each function takes and returns `Fst` objects, dispatches on the semiring, and releases
//! the GIL for the duration of the Rust call. A function that is not defined for the
//! machine's semiring raises `SemiringError` naming the semiring requirement. The
//! definitions, preconditions and complexity of each algorithm are those of the Rust
//! function it calls (linked from each docstring).

use arcweight::algorithms::{ArcSortType, PruneConfig, RandGenConfig, ShortestPathConfig};
use arcweight::prelude::{Fst, Result, Semiring, VectorFst};
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::fst::PyFst;
use crate::machine::Machine;
use crate::symbols::check_compatible;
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
    Ok(fst.with_machine(py, result))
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
///
/// Returns
/// -------
/// Fst
///     The composition.
///
/// Raises
/// ------
/// SemiringError
///     If the semirings differ.
/// SymbolTableError
///     If ``a.output_symbols`` and ``b.input_symbols`` are both set and differ.
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::compose_default``. See KW-7 in the known failures:
/// with epsilons on both tapes the result can contain redundant paths.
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
pub fn compose(py: Python<'_>, a: &PyFst, b: &PyFst) -> PyResult<PyFst> {
    check_compatible(
        "compose",
        a.output_symbols.as_ref(),
        b.input_symbols.as_ref(),
        py,
    )?;
    let (ma, mb) = (&a.machine, &b.machine);
    let result = py.detach(|| {
        map_machine2!(ma, mb, x, y => arcweight::algorithms::compose_default(x, y),
            [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "compose", "a semiring")
    })?;
    Ok(PyFst::wrap(
        result,
        a.input_symbols.as_ref().map(|t| t.clone_ref(py)),
        b.output_symbols.as_ref().map(|t| t.clone_ref(py)),
    ))
}

macro_rules! binary_same_tapes {
    ($name:ident, $rust:path, $op:literal, [$($v:ident),+], $req:literal, $doc:literal) => {
        #[doc = $doc]
        #[pyfunction]
        pub fn $name(py: Python<'_>, a: &PyFst, b: &PyFst) -> PyResult<PyFst> {
            check_compatible($op, a.input_symbols.as_ref(), b.input_symbols.as_ref(), py)?;
            check_compatible($op, a.output_symbols.as_ref(), b.output_symbols.as_ref(), py)?;
            let (ma, mb) = (&a.machine, &b.machine);
            let result = py.detach(|| map_machine2!(ma, mb, x, y => $rust(x, y), [$($v),+], $op, $req))?;
            Ok(a.with_machine(py, result))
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
    determinize,
    arcweight::algorithms::determinize,
    "determinize",
    [Tropical, Log, Real],
    "a weakly left divisible semiring with a total order on weights",
    "Returns a deterministic machine equivalent to the input.\n\nCalls ``arcweight::algorithms::determinize``. Determinization terminates only for\nmachines with the twins property; see the Rust documentation for the conditions.\n\nRaises\n------\nSemiringError\n    If the semiring is not weakly left divisible.\nAlgorithmError\n    If the library refuses the input."
);
unary_fn!(
    minimize,
    arcweight::algorithms::minimize,
    "minimize",
    [Tropical, Log, Real],
    "a weakly left divisible semiring with a total order on weights",
    "Returns a minimal deterministic machine equivalent to a deterministic input.\n\nCalls ``arcweight::algorithms::minimize``.\n\nRaises\n------\nSemiringError\n    If the semiring is not supported.\nAlgorithmError\n    If the library refuses the input."
);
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
    "Returns the machine with states renumbered in topological order.\n\nCalls ``arcweight::algorithms::topsort``.\n\nRaises\n------\nAlgorithmError\n    If the machine is cyclic."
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
            map_machine!(m, f => arcweight::algorithms::project_input(f), [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "project", "a semiring")
        } else {
            map_machine!(m, f => arcweight::algorithms::project_output(f), [Tropical, Log, Probability, Real, Boolean, Integer, Min, Max], "project", "a semiring")
        }
    };
    let mut result = unary(py, fst, all)?;
    let kept = if input {
        &fst.input_symbols
    } else {
        &fst.output_symbols
    };
    result.input_symbols = kept.as_ref().map(|t| t.clone_ref(py));
    result.output_symbols = kept.as_ref().map(|t| t.clone_ref(py));
    Ok(result)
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
    Ok(fst.with_machine(py, machine))
}

/// Returns a machine whose paths are the ``n`` best paths of the input.
///
/// Parameters
/// ----------
/// fst : Fst
/// n : int, default 1
///     The number of paths.
/// unique : bool, default False
///     Keep only the best path for each distinct label sequence.
///
/// Raises
/// ------
/// SemiringError
///     If the semiring is not naturally ordered (the library supports tropical, real,
///     boolean, min and max).
#[pyfunction]
#[pyo3(signature = (fst, n = 1, *, unique = false))]
pub fn shortest_path(py: Python<'_>, fst: &PyFst, n: usize, unique: bool) -> PyResult<PyFst> {
    let config = ShortestPathConfig {
        nshortest: n,
        unique,
    };
    unary(py, fst, |m| {
        map_machine!(m, f => arcweight::algorithms::shortest_path(f, config.clone()),
            [Tropical, Real, Boolean, Min, Max], "shortest_path", "a naturally ordered semiring")
    })
}

fn distances_typed<'py, W: PyWeight + PartialEq>(
    py: Python<'py>,
    f: &VectorFst<W>,
) -> PyResult<Bound<'py, PyAny>> {
    let d = py
        .detach(|| arcweight::algorithms::shortest_distance(f))
        .map_err(to_py_err)?;
    let mut out: Vec<W::Elem> = d.iter().map(PyWeight::to_elem).collect();
    // the library returns one entry per state it reached; pad with zero to num_states
    out.resize(f.num_states(), W::zero().to_elem());
    Ok(PyArray1::from_vec(py, out).into_any())
}

/// Returns the shortest distance (path sum) from the start state to every state.
///
/// Entry ``q`` is the ⊕-sum over all paths from the start state to ``q`` of the path
/// weight, in the semiring's value convention, with the semiring's zero for states that
/// are not reachable.
///
/// Returns
/// -------
/// numpy.ndarray
///     Shape ``(num_states,)``, dtype of the semiring.
///
/// Notes
/// -----
/// Calls ``arcweight::algorithms::shortest_distance``.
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
pub fn shortest_distance<'py>(py: Python<'py>, fst: &PyFst) -> PyResult<Bound<'py, PyAny>> {
    with_machine!(&fst.machine, f => distances_typed(py, f))
}

/// Returns the machine with arcs and states whose best path weight exceeds the best
/// overall path weight by more than ``threshold`` removed.
///
/// Raises
/// ------
/// SemiringError
///     If the semiring is not supported (tropical, real, min, max are).
#[pyfunction]
pub fn prune(py: Python<'_>, fst: &PyFst, threshold: f64) -> PyResult<PyFst> {
    let config = PruneConfig {
        weight_threshold: threshold,
        ..PruneConfig::default()
    };
    unary(py, fst, |m| {
        map_machine!(m, f => arcweight::algorithms::prune(f, config.clone()),
            [Tropical, Real, Min, Max], "prune", "a naturally ordered semiring with real-valued weights")
    })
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

fn iso_typed<W: Semiring + PartialEq>(a: &VectorFst<W>, b: &VectorFst<W>) -> Result<bool> {
    arcweight::algorithms::isomorphic(a, b)
}

/// Returns whether two machines are isomorphic: equal up to a renumbering of states.
///
/// Raises
/// ------
/// SemiringError
///     If the semirings differ.
#[pyfunction(name = "isomorphic")]
pub fn py_isomorphic(py: Python<'_>, a: &PyFst, b: &PyFst) -> PyResult<bool> {
    use Machine::*;
    let (ma, mb) = (&a.machine, &b.machine);
    let r = py.detach(|| match (ma, mb) {
        (Tropical(x), Tropical(y)) => Some(iso_typed(x, y)),
        (Log(x), Log(y)) => Some(iso_typed(x, y)),
        (Probability(x), Probability(y)) => Some(iso_typed(x, y)),
        (Real(x), Real(y)) => Some(iso_typed(x, y)),
        (Boolean(x), Boolean(y)) => Some(iso_typed(x, y)),
        (Integer(x), Integer(y)) => Some(iso_typed(x, y)),
        (Min(x), Min(y)) => Some(iso_typed(x, y)),
        (Max(x), Max(y)) => Some(iso_typed(x, y)),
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
