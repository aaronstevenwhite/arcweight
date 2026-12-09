//! Algorithm bindings for FST operations.
//!
//! This module provides Python bindings for FST algorithms including:
//!
//! - **Composition**: Combine FSTs (`compose`, `compose_with_lookahead`, `compose_bounded`)
//! - **Optimization**: Reduce FST size (`minimize`, `determinize`, `remove_epsilons`, `connect`)
//! - **Path Algorithms**: Find paths (`shortest_path`, `shortest_distance`, `randgen`)
//! - **Transformation**: Modify structure (`reverse`, `project_input`, `project_output`, `synchronize`)
//! - **Utility**: Sort, prune, convert (`arc_sort`, `prune`, `weight_convert`)
//! - **Advanced**: Special operations (`encode`, `decode`, `replace`, `condense`)
//!
//! # Python Usage
//!
//! ```python
//! import arcweight
//!
//! # Build an FST
//! fst = arcweight.VectorFst()
//! # ... add states and arcs ...
//!
//! # Apply algorithms
//! det_fst = arcweight.determinize(fst)
//! min_fst = arcweight.minimize(det_fst)
//! path_fst = arcweight.shortest_path(fst, nshortest=5)
//!
//! # Compose two FSTs
//! result = arcweight.compose(fst1, fst2)
//!
//! # Get shortest distances to all states
//! distances = arcweight.shortest_distance(fst)
//! ```
//!
//! # Error Handling
//!
//! All algorithm functions that can fail raise `RuntimeError` with a descriptive
//! message. Common error conditions include:
//!
//! - Invalid FST structure (e.g., no start state)
//! - Algorithm preconditions not met (e.g., determinize on non-functional FST)
//! - Resource limits exceeded (e.g., state explosion during composition)

use pyo3::prelude::*;
use crate::error::to_py_err;
use crate::fst::PyVectorFst;

/// Registers all algorithm functions with the Python module.
///
/// # Arguments
///
/// * `m` - The Python module to register functions with
///
/// # Errors
///
/// Returns a `PyResult` error if registration fails.
pub fn register_algorithms(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Core operations
    m.add_function(wrap_pyfunction!(compose, m)?)?;
    m.add_function(wrap_pyfunction!(union, m)?)?;
    m.add_function(wrap_pyfunction!(concat, m)?)?;
    m.add_function(wrap_pyfunction!(closure, m)?)?;
    m.add_function(wrap_pyfunction!(closure_plus, m)?)?;
    m.add_function(wrap_pyfunction!(intersect, m)?)?;
    m.add_function(wrap_pyfunction!(difference, m)?)?;

    // Optimization algorithms
    m.add_function(wrap_pyfunction!(minimize, m)?)?;
    m.add_function(wrap_pyfunction!(minimize_hopcroft, m)?)?;
    m.add_function(wrap_pyfunction!(determinize, m)?)?;
    m.add_function(wrap_pyfunction!(remove_epsilons, m)?)?;
    m.add_function(wrap_pyfunction!(connect, m)?)?;

    // Path algorithms
    m.add_function(wrap_pyfunction!(shortest_path, m)?)?;
    m.add_function(wrap_pyfunction!(shortest_path_single, m)?)?;
    m.add_function(wrap_pyfunction!(shortest_distance, m)?)?;
    m.add_function(wrap_pyfunction!(shortest_distance_acyclic, m)?)?;
    m.add_function(wrap_pyfunction!(shortest_distance_acyclic_reverse, m)?)?;
    m.add_function(wrap_pyfunction!(shortest_distance_auto, m)?)?;
    m.add_function(wrap_pyfunction!(is_acyclic, m)?)?;
    m.add_function(wrap_pyfunction!(randgen, m)?)?;

    // Transformation algorithms
    m.add_function(wrap_pyfunction!(reverse, m)?)?;
    m.add_function(wrap_pyfunction!(project_input, m)?)?;
    m.add_function(wrap_pyfunction!(project_output, m)?)?;
    m.add_function(wrap_pyfunction!(synchronize, m)?)?;
    m.add_function(wrap_pyfunction!(push_weights, m)?)?;
    m.add_function(wrap_pyfunction!(push_labels, m)?)?;

    // Utility algorithms
    m.add_function(wrap_pyfunction!(prune, m)?)?;
    m.add_function(wrap_pyfunction!(state_sort, m)?)?;
    m.add_function(wrap_pyfunction!(topsort, m)?)?;
    m.add_function(wrap_pyfunction!(weight_convert, m)?)?;
    m.add_function(wrap_pyfunction!(arc_sort, m)?)?;
    m.add_function(wrap_pyfunction!(arc_sum, m)?)?;
    m.add_function(wrap_pyfunction!(arc_unique, m)?)?;

    // Advanced algorithms
    m.add_function(wrap_pyfunction!(reweight, m)?)?;
    m.add_function(wrap_pyfunction!(condense, m)?)?;
    m.add_function(wrap_pyfunction!(partition, m)?)?;
    m.add_function(wrap_pyfunction!(isomorphic, m)?)?;
    m.add_function(wrap_pyfunction!(replace, m)?)?;

    // Encoding/decoding
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(decode_linear_fst, m)?)?;
    m.add_function(wrap_pyfunction!(decode_linear_fst_input, m)?)?;
    m.add_function(wrap_pyfunction!(decode_linear_fst_output, m)?)?;

    // Lookahead composition
    m.add_function(wrap_pyfunction!(compose_with_lookahead, m)?)?;

    // Streaming algorithms
    m.add_function(wrap_pyfunction!(compose_bounded, m)?)?;

    // Parallel algorithms (when parallel feature is enabled)
    #[cfg(feature = "parallel")]
    {
        m.add_function(wrap_pyfunction!(compose_parallel, m)?)?;
        m.add_function(wrap_pyfunction!(determinize_parallel, m)?)?;
        m.add_function(wrap_pyfunction!(minimize_parallel, m)?)?;
        m.add_function(wrap_pyfunction!(shortest_distance_parallel, m)?)?;
    }

    // Register EncodeTable class
    m.add_class::<PyEncodeTable>()?;

    Ok(())
}

/// Composes two FSTs.
///
/// Composition matches the output labels of `fst1` with the input labels of
/// `fst2`, producing an FST that represents the composition of the two
/// transductions.
///
/// # Arguments
///
/// * `fst1` - The first (left) FST
/// * `fst2` - The second (right) FST
///
/// # Returns
///
/// A new FST representing the composition `fst1 . fst2`.
///
/// # Errors
///
/// Returns `RuntimeError` if composition fails.
///
/// # Python Example
///
/// ```python
/// # Compose lexicon with grammar
/// result = arcweight.compose(lexicon_fst, grammar_fst)
/// ```
#[pyfunction]
fn compose(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::compose_default;
    compose_default(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Minimizes an FST.
///
/// Produces an equivalent FST with the minimum number of states. The input
/// FST should be deterministic for best results.
///
/// # Arguments
///
/// * `fst` - The FST to minimize
///
/// # Returns
///
/// A new minimized FST.
///
/// # Errors
///
/// Returns `RuntimeError` if minimization fails.
///
/// # Python Example
///
/// ```python
/// det_fst = arcweight.determinize(fst)
/// min_fst = arcweight.minimize(det_fst)
/// ```
#[pyfunction]
fn minimize(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::minimize;
    minimize(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Determinizes an FST.
///
/// Produces an equivalent deterministic FST where each state has at most one
/// outgoing arc for each input label. For weighted FSTs, this uses the
/// weighted subset construction.
///
/// # Arguments
///
/// * `fst` - The FST to determinize
///
/// # Returns
///
/// A new deterministic FST.
///
/// # Errors
///
/// Returns `RuntimeError` if the FST is not determinizable (e.g., non-functional
/// transducer with different outputs for the same input).
///
/// # Python Example
///
/// ```python
/// det_fst = arcweight.determinize(fst)
/// assert det_fst.properties().has_property("input_deterministic")
/// ```
#[pyfunction]
fn determinize(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::determinize;
    determinize(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Computes the union of two FSTs.
///
/// The resulting FST accepts strings accepted by either input FST, with
/// weights combined according to the semiring.
///
/// # Arguments
///
/// * `fst1` - The first FST
/// * `fst2` - The second FST
///
/// # Returns
///
/// A new FST representing the union.
///
/// # Errors
///
/// Returns `RuntimeError` if union fails.
///
/// # Python Example
///
/// ```python
/// combined = arcweight.union(fst1, fst2)
/// ```
#[pyfunction]
fn union(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::union;
    union(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Concatenates two FSTs.
///
/// The resulting FST accepts strings that are the concatenation of a string
/// from `fst1` followed by a string from `fst2`.
///
/// # Arguments
///
/// * `fst1` - The first FST
/// * `fst2` - The second FST
///
/// # Returns
///
/// A new FST representing the concatenation.
///
/// # Errors
///
/// Returns `RuntimeError` if concatenation fails.
///
/// # Python Example
///
/// ```python
/// sequence = arcweight.concat(prefix_fst, suffix_fst)
/// ```
#[pyfunction]
fn concat(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::concat;
    concat(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Reverses an FST.
///
/// Produces an FST that accepts the reverse of strings accepted by the input
/// FST. The start and final states are swapped, and all arcs are reversed.
///
/// # Arguments
///
/// * `fst` - The FST to reverse
///
/// # Returns
///
/// A new reversed FST.
///
/// # Errors
///
/// Returns `RuntimeError` if reversal fails.
///
/// # Python Example
///
/// ```python
/// rev_fst = arcweight.reverse(fst)
/// ```
#[pyfunction]
fn reverse(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::reverse;
    reverse(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Finds the n shortest paths in an FST.
///
/// Returns an FST containing the n shortest (lowest weight) accepting paths.
/// Paths are ordered by weight.
///
/// # Arguments
///
/// * `fst` - The FST to search
/// * `nshortest` - Number of paths to find (default: 1)
/// * `unique` - If `True`, return only unique paths (default: `False`)
///
/// # Returns
///
/// An FST containing the shortest paths.
///
/// # Errors
///
/// Returns `RuntimeError` if the algorithm fails.
///
/// # Python Example
///
/// ```python
/// # Find single best path
/// best = arcweight.shortest_path(fst)
///
/// # Find top 5 paths
/// top5 = arcweight.shortest_path(fst, nshortest=5)
///
/// # Find top 10 unique paths
/// top10_unique = arcweight.shortest_path(fst, nshortest=10, unique=True)
/// ```
#[pyfunction]
#[pyo3(signature = (fst, nshortest=None, unique=None))]
fn shortest_path(fst: &PyVectorFst, nshortest: Option<usize>, unique: Option<bool>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{shortest_path, ShortestPathConfig};
    let config = ShortestPathConfig {
        nshortest: nshortest.unwrap_or(1),
        unique: unique.unwrap_or(false),
    };
    shortest_path(&fst.inner, config)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Finds the single shortest path in an FST.
///
/// Optimized version of `shortest_path` for finding just one path.
///
/// # Arguments
///
/// * `fst` - The FST to search
///
/// # Returns
///
/// An FST containing the single shortest path.
///
/// # Errors
///
/// Returns `RuntimeError` if the algorithm fails.
///
/// # Python Example
///
/// ```python
/// best_path = arcweight.shortest_path_single(fst)
/// ```
#[pyfunction]
fn shortest_path_single(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::shortest_path_single;
    shortest_path_single(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Computes the Kleene closure of an FST.
///
/// The resulting FST accepts zero or more repetitions of strings accepted
/// by the input FST (equivalent to regex `*`).
///
/// # Arguments
///
/// * `fst` - The FST to close
///
/// # Returns
///
/// A new FST representing the Kleene closure.
///
/// # Errors
///
/// Returns `RuntimeError` if closure fails.
///
/// # Python Example
///
/// ```python
/// # Accept zero or more "a"s
/// a_star = arcweight.closure(a_fst)
/// ```
#[pyfunction]
fn closure(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::closure;
    closure(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Computes the Kleene plus closure of an FST.
///
/// The resulting FST accepts one or more repetitions of strings accepted
/// by the input FST (equivalent to regex `+`).
///
/// # Arguments
///
/// * `fst` - The FST to close
///
/// # Returns
///
/// A new FST representing the Kleene plus closure.
///
/// # Errors
///
/// Returns `RuntimeError` if closure fails.
///
/// # Python Example
///
/// ```python
/// # Accept one or more "a"s
/// a_plus = arcweight.closure_plus(a_fst)
/// ```
#[pyfunction]
fn closure_plus(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::closure_plus;
    closure_plus(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Minimizes an FST using the Hopcroft algorithm.
///
/// This is an alternative minimization algorithm that may be faster for
/// certain FST structures.
///
/// # Arguments
///
/// * `fst` - The FST to minimize
///
/// # Returns
///
/// A new minimized FST.
///
/// # Errors
///
/// Returns `RuntimeError` if minimization fails.
#[pyfunction]
fn minimize_hopcroft(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::minimize_hopcroft;
    minimize_hopcroft(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Computes shortest distances using an acyclic algorithm.
///
/// This is more efficient than the general shortest distance algorithm but
/// requires the FST to be acyclic.
///
/// # Arguments
///
/// * `fst` - An acyclic FST
///
/// # Returns
///
/// A list of distances from the start state to each state (indexed by state ID).
/// Unreachable states have distance `inf`.
///
/// # Errors
///
/// Returns `RuntimeError` if the FST contains cycles.
///
/// # Python Example
///
/// ```python
/// if arcweight.is_acyclic(fst):
///     distances = arcweight.shortest_distance_acyclic(fst)
///     print(f"Distance to state 5: {distances[5]}")
/// ```
#[pyfunction]
fn shortest_distance_acyclic(fst: &PyVectorFst) -> PyResult<Vec<f32>> {
    use arcweight::algorithms::shortest_distance_acyclic as sda;
    use arcweight::semiring::Semiring;
    let distances = sda(&fst.inner)
        .map_err(to_py_err)?;
    Ok(distances.iter()
        .map(|w| *w.value())
        .collect())
}

/// Computes reverse shortest distances for an acyclic FST.
///
/// Returns the shortest distance from each state to any final state.
///
/// # Arguments
///
/// * `fst` - An acyclic FST
///
/// # Returns
///
/// A list of distances from each state to the closest final state.
///
/// # Errors
///
/// Returns `RuntimeError` if the FST contains cycles.
#[pyfunction]
fn shortest_distance_acyclic_reverse(fst: &PyVectorFst) -> PyResult<Vec<f32>> {
    use arcweight::algorithms::shortest_distance_acyclic_reverse as sdar;
    use arcweight::semiring::Semiring;
    let distances = sdar(&fst.inner)
        .map_err(to_py_err)?;
    Ok(distances.iter()
        .map(|w| *w.value())
        .collect())
}

/// Computes shortest distances automatically selecting the algorithm.
///
/// Uses the acyclic algorithm if the FST is acyclic, otherwise uses the
/// general algorithm.
///
/// # Arguments
///
/// * `fst` - The FST to compute distances for
///
/// # Returns
///
/// A list of shortest distances to each state.
///
/// # Errors
///
/// Returns `RuntimeError` if computation fails.
#[pyfunction]
fn shortest_distance_auto(fst: &PyVectorFst) -> PyResult<Vec<f32>> {
    use arcweight::algorithms::shortest_distance_auto as sda_auto;
    use arcweight::semiring::Semiring;
    let distances = sda_auto(&fst.inner)
        .map_err(to_py_err)?;
    Ok(distances.iter()
        .map(|w| *w.value())
        .collect())
}

/// Checks if an FST is acyclic.
///
/// # Arguments
///
/// * `fst` - The FST to check
///
/// # Returns
///
/// `True` if the FST contains no cycles, `False` otherwise.
///
/// # Python Example
///
/// ```python
/// if arcweight.is_acyclic(fst):
///     # Use faster acyclic algorithms
///     distances = arcweight.shortest_distance_acyclic(fst)
/// ```
#[pyfunction]
fn is_acyclic(fst: &PyVectorFst) -> bool {
    use arcweight::algorithms::is_acyclic as check_acyclic;
    check_acyclic(&fst.inner)
}

/// Computes the intersection of two FSTs (acceptors).
///
/// Both FSTs must be acceptors (input labels equal output labels).
/// The result accepts strings accepted by both inputs.
///
/// # Arguments
///
/// * `fst1` - The first acceptor FST
/// * `fst2` - The second acceptor FST
///
/// # Returns
///
/// A new FST representing the intersection.
///
/// # Errors
///
/// Returns `RuntimeError` if intersection fails.
///
/// # Python Example
///
/// ```python
/// common = arcweight.intersect(fst1, fst2)
/// ```
#[pyfunction]
fn intersect(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::intersect;
    intersect(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Computes the difference of two FSTs (acceptors).
///
/// The result accepts strings accepted by `fst1` but not `fst2`.
/// The second FST must be deterministic.
///
/// # Arguments
///
/// * `fst1` - The first acceptor FST
/// * `fst2` - The second acceptor FST (must be deterministic)
///
/// # Returns
///
/// A new FST representing the difference.
///
/// # Errors
///
/// Returns `RuntimeError` if difference computation fails.
///
/// # Python Example
///
/// ```python
/// only_in_first = arcweight.difference(fst1, fst2)
/// ```
#[pyfunction]
fn difference(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::difference;
    difference(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Removes epsilon transitions from an FST.
///
/// Produces an equivalent FST with no epsilon (label 0) transitions.
/// Uses the star semiring operation for weight computation.
///
/// # Arguments
///
/// * `fst` - The FST with epsilon transitions
///
/// # Returns
///
/// A new epsilon-free FST.
///
/// # Errors
///
/// Returns `RuntimeError` if epsilon removal fails.
///
/// # Python Example
///
/// ```python
/// no_eps = arcweight.remove_epsilons(fst)
/// assert no_eps.properties().has_property("no_epsilons")
/// ```
#[pyfunction]
fn remove_epsilons(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::remove_epsilons;

    remove_epsilons(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Removes inaccessible and non-coaccessible states.
///
/// A state is accessible if it can be reached from the start state.
/// A state is coaccessible if a final state can be reached from it.
/// Connected states are both accessible and coaccessible.
///
/// # Arguments
///
/// * `fst` - The FST to connect
///
/// # Returns
///
/// A new FST containing only connected states.
///
/// # Errors
///
/// Returns `RuntimeError` if connection fails.
///
/// # Python Example
///
/// ```python
/// connected = arcweight.connect(fst)
/// assert connected.properties().has_property("connected")
/// ```
#[pyfunction]
fn connect(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::connect;
    connect(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Computes shortest distances from the start state to all states.
///
/// Uses an iterative algorithm that handles cyclic FSTs.
///
/// # Arguments
///
/// * `fst` - The FST to compute distances for
///
/// # Returns
///
/// A list of shortest distances indexed by state ID.
///
/// # Errors
///
/// Returns `RuntimeError` if computation fails.
///
/// # Python Example
///
/// ```python
/// distances = arcweight.shortest_distance(fst)
/// for i, d in enumerate(distances):
///     print(f"State {i}: distance {d}")
/// ```
#[pyfunction]
fn shortest_distance(fst: &PyVectorFst) -> PyResult<Vec<f32>> {
    use arcweight::prelude::shortest_distance;
    use arcweight::semiring::Semiring;
    let distances = shortest_distance(&fst.inner)
        .map_err(to_py_err)?;
    Ok(distances.iter()
        .map(|w| *w.value())
        .collect())
}

/// Generates random paths through an FST.
///
/// Randomly samples paths according to the FST's weight distribution.
///
/// # Arguments
///
/// * `fst` - The FST to sample from
/// * `n` - Number of paths to generate (default: 1)
///
/// # Returns
///
/// An FST containing the randomly generated paths.
///
/// # Errors
///
/// Returns `RuntimeError` if generation fails.
///
/// # Python Example
///
/// ```python
/// # Generate 10 random samples
/// samples = arcweight.randgen(fst, n=10)
/// for path in samples.paths_iter():
///     print(path.input_labels())
/// ```
#[pyfunction]
#[pyo3(signature = (fst, n=None))]
fn randgen(fst: &PyVectorFst, n: Option<usize>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{randgen, RandGenConfig};
    let config = RandGenConfig {
        npath: n.unwrap_or(1),
        max_length: 100,
        weighted: false,
        seed: None,
    };
    randgen(&fst.inner, config)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Projects an FST to its input labels.
///
/// Creates an acceptor where both input and output labels are the
/// original input labels.
///
/// # Arguments
///
/// * `fst` - The transducer to project
///
/// # Returns
///
/// An acceptor FST with input labels only.
///
/// # Errors
///
/// Returns `RuntimeError` if projection fails.
///
/// # Python Example
///
/// ```python
/// # Get input language of a transducer
/// input_acceptor = arcweight.project_input(transducer)
/// ```
#[pyfunction]
fn project_input(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::project_input;
    project_input(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Projects an FST to its output labels.
///
/// Creates an acceptor where both input and output labels are the
/// original output labels.
///
/// # Arguments
///
/// * `fst` - The transducer to project
///
/// # Returns
///
/// An acceptor FST with output labels only.
///
/// # Errors
///
/// Returns `RuntimeError` if projection fails.
///
/// # Python Example
///
/// ```python
/// # Get output language of a transducer
/// output_acceptor = arcweight.project_output(transducer)
/// ```
#[pyfunction]
fn project_output(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::project_output;
    project_output(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Synchronizes an FST.
///
/// Produces an equivalent FST where input and output labels are synchronized
/// (appear together rather than distributed across paths).
///
/// # Arguments
///
/// * `fst` - The FST to synchronize
///
/// # Returns
///
/// A new synchronized FST.
///
/// # Errors
///
/// Returns `RuntimeError` if synchronization fails.
#[pyfunction]
fn synchronize(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::synchronize;
    synchronize(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Pushes weights toward the initial state.
///
/// Redistributes weights so that as much weight as possible is concentrated
/// at the start of paths.
///
/// # Arguments
///
/// * `fst` - The FST to push
///
/// # Returns
///
/// A new weight-pushed FST.
///
/// # Errors
///
/// Returns `RuntimeError` if pushing fails.
#[pyfunction]
fn push_weights(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::push_weights;
    push_weights(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Pushes labels toward the initial state.
///
/// Redistributes labels so that they appear as early as possible on paths.
///
/// # Arguments
///
/// * `fst` - The FST to push
///
/// # Returns
///
/// A new label-pushed FST.
///
/// # Errors
///
/// Returns `RuntimeError` if pushing fails.
#[pyfunction]
fn push_labels(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::push_labels;
    push_labels(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Removes paths with weights above a threshold.
///
/// For the tropical semiring, this removes paths with total weight greater
/// than the best path weight plus the threshold.
///
/// # Arguments
///
/// * `fst` - The FST to prune
/// * `threshold` - Weight threshold for pruning (default: 0.0)
///
/// # Returns
///
/// A new pruned FST.
///
/// # Errors
///
/// Returns `RuntimeError` if pruning fails.
///
/// # Python Example
///
/// ```python
/// # Keep only paths within 2.0 of the best
/// pruned = arcweight.prune(fst, threshold=2.0)
/// ```
#[pyfunction]
#[pyo3(signature = (fst, threshold=None))]
fn prune(fst: &PyVectorFst, threshold: Option<f32>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{prune, PruneConfig};
    let mut config = PruneConfig::default();
    if let Some(t) = threshold {
        config.weight_threshold = t as f64;
    }
    prune(&fst.inner, config)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Sorts states in a specified order.
///
/// # Arguments
///
/// * `fst` - The FST to sort
/// * `sort_type` - The sorting method:
///   - `"bfs"` or `"breadth_first"` - Breadth-first order (default)
///   - `"dfs"` or `"depth_first"` - Depth-first order
///   - `"topological"` - Topological order (requires acyclic FST)
///
/// # Returns
///
/// A new FST with sorted states.
///
/// # Errors
///
/// Returns `RuntimeError` if sorting fails.
///
/// # Python Example
///
/// ```python
/// sorted_fst = arcweight.state_sort(fst, "topological")
/// ```
#[pyfunction]
#[pyo3(signature = (fst, sort_type=None))]
fn state_sort(fst: &PyVectorFst, sort_type: Option<&str>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{state_sort, StateSortType};
    let sort = match sort_type {
        Some("bfs") | Some("breadth_first") => StateSortType::BreadthFirst,
        Some("dfs") | Some("depth_first") => StateSortType::DepthFirst,
        Some("topological") => StateSortType::Topological,
        _ => StateSortType::BreadthFirst,
    };
    state_sort(&fst.inner, sort)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Topologically sorts an acyclic FST.
///
/// Reorders states so that for every arc, the source state appears before
/// the destination state.
///
/// # Arguments
///
/// * `fst` - An acyclic FST
///
/// # Returns
///
/// A new topologically sorted FST.
///
/// # Errors
///
/// Returns `RuntimeError` if the FST contains cycles.
///
/// # Python Example
///
/// ```python
/// sorted_fst = arcweight.topsort(fst)
/// assert sorted_fst.properties().has_property("top_sorted")
/// ```
#[pyfunction]
fn topsort(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::topsort;
    topsort(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Converts weights using a predefined converter.
///
/// # Arguments
///
/// * `fst` - The FST to convert
/// * `converter_type` - The conversion to apply:
///   - `"identity"` or `None` - No change (default)
///   - `"negate"` - Negate all weights
///   - `"double"` - Double all weights
///   - `"abs"` - Take absolute value of weights
///
/// # Returns
///
/// A new FST with converted weights.
///
/// # Errors
///
/// Returns `RuntimeError` if conversion fails.
///
/// # Python Example
///
/// ```python
/// doubled = arcweight.weight_convert(fst, "double")
/// ```
#[pyfunction]
#[pyo3(signature = (fst, converter_type=None))]
fn weight_convert(fst: &PyVectorFst, converter_type: Option<&str>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::weight_convert;
    use arcweight::semiring::Semiring;

    match converter_type {
        Some("identity") | None => {
            Ok(PyVectorFst { inner: fst.inner.clone() })
        }
        Some("negate") => {
            weight_convert(&fst.inner, |w| {
                use arcweight::prelude::TropicalWeight;
                TropicalWeight::new(-*w.value())
            })
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
        }
        Some("double") => {
            weight_convert(&fst.inner, |w| {
                use arcweight::prelude::TropicalWeight;
                TropicalWeight::new(*w.value() * 2.0)
            })
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
        }
        Some("abs") => {
            weight_convert(&fst.inner, |w| {
                use arcweight::prelude::TropicalWeight;
                TropicalWeight::new(w.value().abs())
            })
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
        }
        _ => {
            Ok(PyVectorFst { inner: fst.inner.clone() })
        }
    }
}

/// Reweights an FST using a potential vector.
///
/// Adjusts arc weights by subtracting potentials at source states and adding
/// potentials at destination states.
///
/// # Arguments
///
/// * `fst` - The FST to reweight
/// * `potentials` - A list of potential values, one per state
/// * `reweight_type` - Direction of reweighting:
///   - `"to_initial"` - Push weights toward start (default)
///   - `"to_final"` - Push weights toward final states
///
/// # Returns
///
/// A new reweighted FST.
///
/// # Errors
///
/// Returns `RuntimeError` if reweighting fails.
#[pyfunction]
#[pyo3(signature = (fst, potentials, reweight_type=None))]
fn reweight(fst: &PyVectorFst, potentials: Vec<f32>, reweight_type: Option<&str>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{reweight, ReweightType};
    use arcweight::semiring::TropicalWeight;
    let rtype = match reweight_type {
        Some("to_final") => ReweightType::ToFinal,
        _ => ReweightType::ToInitial,
    };
    let pot: Vec<TropicalWeight> = potentials.iter()
        .map(|&p| TropicalWeight::new(p))
        .collect();
    reweight(&fst.inner, &pot, rtype)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Condenses an FST by merging strongly connected components.
///
/// Produces an acyclic FST where each state represents a strongly connected
/// component of the original FST.
///
/// # Arguments
///
/// * `fst` - The FST to condense
///
/// # Returns
///
/// A new condensed (acyclic) FST.
///
/// # Errors
///
/// Returns `RuntimeError` if condensation fails.
#[pyfunction]
fn condense(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::condense;
    condense(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Computes state partitions for equivalence classes.
///
/// Returns a mapping from state IDs to partition IDs.
///
/// # Arguments
///
/// * `fst` - The FST to partition
///
/// # Returns
///
/// A list where index `i` contains the partition ID for state `i`.
///
/// # Errors
///
/// Returns `RuntimeError` if partitioning fails.
#[pyfunction]
fn partition(fst: &PyVectorFst) -> PyResult<Vec<u32>> {
    use arcweight::prelude::partition;
    partition(&fst.inner)
        .map_err(to_py_err)
}

/// Encodes an FST by combining labels and weights into a single label.
///
/// Returns both the encoded FST and an encode table for later decoding.
///
/// # Arguments
///
/// * `fst` - The FST to encode
///
/// # Returns
///
/// A tuple of (encoded FST, encode table).
///
/// # Errors
///
/// Returns `RuntimeError` if encoding fails.
///
/// # Python Example
///
/// ```python
/// encoded, table = arcweight.encode(fst)
/// # ... perform operations on encoded FST ...
/// decoded = arcweight.decode(encoded, table)
/// ```
#[pyfunction]
fn encode(fst: &PyVectorFst) -> PyResult<(PyVectorFst, PyEncodeTable)> {
    use arcweight::prelude::encode;
    encode(&fst.inner)
        .map(|(encoded, table)| {
            (PyVectorFst { inner: encoded }, PyEncodeTable { inner: table })
        })
        .map_err(to_py_err)
}

/// Decodes an encoded FST using an encode table.
///
/// Reverses the encoding performed by `encode`.
///
/// # Arguments
///
/// * `fst` - The encoded FST
/// * `encode_table` - The encode table from the original encoding
///
/// # Returns
///
/// The decoded FST with original labels and weights.
///
/// # Errors
///
/// Returns `RuntimeError` if decoding fails.
#[pyfunction]
fn decode(fst: &PyVectorFst, encode_table: &PyEncodeTable) -> PyResult<PyVectorFst> {
    use arcweight::prelude::decode;
    decode(&fst.inner, &encode_table.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Encode table for FST encoding/decoding.
///
/// Maps between combined labels and the original (input label, output label, weight)
/// tuples. Created by `encode` and used by `decode`.
///
/// # Python Example
///
/// ```python
/// encoded, table = arcweight.encode(fst)
///
/// # Manual encoding
/// combined = table.encode(1, 2, 0.5)
///
/// # Manual decoding
/// ilabel, olabel, weight = table.decode(combined)
///
/// print(f"Table size: {table.size()}")
/// ```
#[pyclass]
pub struct PyEncodeTable {
    inner: arcweight::algorithms::EncodeTable<arcweight::semiring::TropicalWeight>,
}

#[pymethods]
impl PyEncodeTable {
    /// Encodes a label/weight tuple to a combined label.
    ///
    /// # Arguments
    ///
    /// * `ilabel` - The input label
    /// * `olabel` - The output label
    /// * `weight` - The weight value
    ///
    /// # Returns
    ///
    /// The combined encoded label.
    fn encode(&mut self, ilabel: u32, olabel: u32, weight: f32) -> u32 {
        use arcweight::prelude::TropicalWeight;
        self.inner.encode(ilabel, olabel, TropicalWeight::new(weight))
    }

    /// Decodes a combined label back to its components.
    ///
    /// # Arguments
    ///
    /// * `label` - The combined encoded label
    ///
    /// # Returns
    ///
    /// A tuple of (input label, output label, weight), or `None` if not found.
    fn decode(&self, label: u32) -> Option<(u32, u32, f32)> {
        use arcweight::semiring::Semiring;
        self.inner.decode(label).map(|(il, ol, w)| {
            (il, ol, *w.value())
        })
    }

    /// Returns the number of entries in the encode table.
    fn size(&self) -> usize {
        self.inner.size()
    }

    /// Returns a string representation of the encode table.
    fn __repr__(&self) -> String {
        format!("EncodeTable(size={})", self.inner.size())
    }
}

/// Decodes a linear FST to an FstPath.
///
/// A linear FST is one that represents a single path (no branching).
///
/// # Arguments
///
/// * `fst` - A linear FST
///
/// # Returns
///
/// An `FstPath` object representing the path.
///
/// # Errors
///
/// Returns `RuntimeError` if the FST is not linear.
#[pyfunction]
fn decode_linear_fst(fst: &PyVectorFst) -> PyResult<crate::utils::PyFstPath> {
    use crate::utils::PyFstPath;
    use arcweight::prelude::decode_linear_fst;
    decode_linear_fst(&fst.inner)
        .map(|path| PyFstPath { inner: path })
        .map_err(to_py_err)
}

/// Extracts input labels from a linear FST.
///
/// # Arguments
///
/// * `fst` - A linear FST
///
/// # Returns
///
/// A list of input labels along the path.
///
/// # Errors
///
/// Returns `RuntimeError` if the FST is not linear.
#[pyfunction]
fn decode_linear_fst_input(fst: &PyVectorFst) -> PyResult<Vec<u32>> {
    use arcweight::prelude::decode_linear_fst_input;
    decode_linear_fst_input(&fst.inner)
        .map_err(to_py_err)
}

/// Extracts output labels from a linear FST.
///
/// # Arguments
///
/// * `fst` - A linear FST
///
/// # Returns
///
/// A list of output labels along the path.
///
/// # Errors
///
/// Returns `RuntimeError` if the FST is not linear.
#[pyfunction]
fn decode_linear_fst_output(fst: &PyVectorFst) -> PyResult<Vec<u32>> {
    use arcweight::prelude::decode_linear_fst_output;
    decode_linear_fst_output(&fst.inner)
        .map_err(to_py_err)
}

/// Composes two FSTs using label lookahead for efficiency.
///
/// This is an optimized composition that uses label lookahead filters to
/// avoid exploring states that cannot lead to successful paths.
///
/// # Arguments
///
/// * `fst1` - The first (left) FST
/// * `fst2` - The second (right) FST
///
/// # Returns
///
/// A new FST representing the composition.
///
/// # Errors
///
/// Returns `RuntimeError` if composition fails.
///
/// # Python Example
///
/// ```python
/// # More efficient for sparse compositions
/// result = arcweight.compose_with_lookahead(fst1, fst2)
/// ```
#[pyfunction]
fn compose_with_lookahead(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{compose_with_lookahead, LabelLookaheadFilter};
    let filter = LabelLookaheadFilter;
    compose_with_lookahead(&fst1.inner, &fst2.inner, filter)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Composes two FSTs with a bound on the number of states.
///
/// This is useful for streaming or memory-constrained applications where
/// you want to limit the size of the composition result.
///
/// # Arguments
///
/// * `fst1` - The first (left) FST
/// * `fst2` - The second (right) FST
/// * `max_states` - Maximum number of states in the result
///
/// # Returns
///
/// A (possibly partial) composition FST.
///
/// # Errors
///
/// Returns `RuntimeError` if composition fails.
///
/// # Python Example
///
/// ```python
/// # Limit composition to 1000 states
/// result = arcweight.compose_bounded(fst1, fst2, 1000)
/// ```
#[pyfunction]
fn compose_bounded(fst1: &PyVectorFst, fst2: &PyVectorFst, max_states: usize) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::compose_bounded;
    compose_bounded(&fst1.inner, &fst2.inner, max_states)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Sorts arcs in an FST by label.
///
/// # Arguments
///
/// * `fst` - The FST to sort
/// * `sort_type` - The sorting criteria:
///   - `"input"`, `"by_input"`, `"ilabel"` - Sort by input label
///   - `"output"`, `"by_output"`, `"olabel"` - Sort by output label
///   - `"both"`, `"io"`, `"input_output"`, `"iolabel"` - Sort by input then output (default)
///   - `"output_input"`, `"olabel_ilabel"` - Sort by output then input
///
/// # Returns
///
/// A new FST with sorted arcs.
///
/// # Errors
///
/// Returns `RuntimeError` if sorting fails.
///
/// # Python Example
///
/// ```python
/// sorted_fst = arcweight.arc_sort(fst, "input")
/// assert sorted_fst.properties().has_property("input_sorted")
/// ```
#[pyfunction]
#[pyo3(signature = (fst, sort_type=None))]
fn arc_sort(fst: &PyVectorFst, sort_type: Option<&str>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{arc_sort, ArcSortType};
    let sort = match sort_type {
        Some("input") | Some("by_input") => ArcSortType::ByInput,
        Some("output") | Some("by_output") => ArcSortType::ByOutput,
        Some("ilabel") => ArcSortType::ByInput,
        Some("olabel") => ArcSortType::ByOutput,
        Some("both") | Some("iolabel") | Some("io") | Some("input_output") => ArcSortType::ByInputOutput,
        Some("output_input") | Some("olabel_ilabel") => ArcSortType::ByOutputInput,
        _ => ArcSortType::ByInputOutput,
    };
    let mut result = fst.inner.clone();
    arc_sort(&mut result, sort)
        .map_err(to_py_err)?;
    Ok(PyVectorFst { inner: result })
}

/// Sums weights of duplicate arcs.
///
/// For arcs with the same source state, input label, output label, and
/// destination state, combines their weights using semiring addition.
///
/// # Arguments
///
/// * `fst` - The FST to process
///
/// # Returns
///
/// A new FST with summed duplicate arcs.
///
/// # Errors
///
/// Returns `RuntimeError` if the operation fails.
#[pyfunction]
fn arc_sum(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::arc_sum;
    let mut result = fst.inner.clone();
    arc_sum(&mut result)
        .map_err(to_py_err)?;
    Ok(PyVectorFst { inner: result })
}

/// Removes duplicate arcs from an FST.
///
/// Keeps only one arc among duplicates with the same source, destination,
/// and labels.
///
/// # Arguments
///
/// * `fst` - The FST to process
///
/// # Returns
///
/// A new FST with unique arcs.
///
/// # Errors
///
/// Returns `RuntimeError` if the operation fails.
#[pyfunction]
fn arc_unique(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::arc_unique;
    let mut result = fst.inner.clone();
    arc_unique(&mut result)
        .map_err(to_py_err)?;
    Ok(PyVectorFst { inner: result })
}

/// Tests if two FSTs are isomorphic.
///
/// Two FSTs are isomorphic if there exists a bijection between their states
/// that preserves the start state, final states, and arc structure.
///
/// # Arguments
///
/// * `fst1` - The first FST
/// * `fst2` - The second FST
///
/// # Returns
///
/// `True` if the FSTs are isomorphic, `False` otherwise.
///
/// # Errors
///
/// Returns `RuntimeError` if the test fails.
///
/// # Python Example
///
/// ```python
/// if arcweight.isomorphic(fst1, fst2):
///     print("FSTs have the same structure")
/// ```
#[pyfunction]
fn isomorphic(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<bool> {
    use arcweight::prelude::isomorphic;
    isomorphic(&fst1.inner, &fst2.inner)
        .map_err(to_py_err)
}

/// Performs recursive replacement of non-terminal labels with FSTs.
///
/// Given a root label and a dictionary mapping labels to FSTs, expands
/// all non-terminals recursively.
///
/// # Arguments
///
/// * `root` - The root (starting) non-terminal label
/// * `rules_dict` - A dictionary mapping non-terminal labels to FSTs
/// * `max_depth` - Optional maximum recursion depth
///
/// # Returns
///
/// An expanded FST with all non-terminals replaced.
///
/// # Errors
///
/// Returns `RuntimeError` if replacement fails.
///
/// # Python Example
///
/// ```python
/// # Define grammar rules as FSTs
/// rules = {
///     1: noun_fst,
///     2: verb_fst,
///     3: sentence_fst,
/// }
/// expanded = arcweight.replace(3, rules)
/// ```
#[pyfunction]
#[pyo3(signature = (root, rules_dict, max_depth=None))]
fn replace(root: u32, rules_dict: &Bound<'_, pyo3::types::PyDict>, max_depth: Option<usize>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{replace, ReplaceFst};
    use crate::fst::PyVectorFst;
    use std::collections::HashMap;

    let mut rules_map: HashMap<u32, arcweight::fst::VectorFst<arcweight::semiring::TropicalWeight>> = HashMap::new();

    for (key, value) in rules_dict.iter() {
        let label: u32 = key.extract()?;
        let fst = value.cast::<PyVectorFst>()?;
        rules_map.insert(label, fst.borrow().inner.clone());
    }

    let _max_depth = max_depth;
    let replace_fst = ReplaceFst::new(root, rules_map);

    replace(&replace_fst)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

// Parallel algorithms (when parallel feature is enabled)

/// Composes two FSTs in parallel.
///
/// Uses multiple threads to speed up composition for large FSTs.
/// Requires the `parallel` feature.
///
/// # Arguments
///
/// * `fst1` - The first (left) FST
/// * `fst2` - The second (right) FST
///
/// # Returns
///
/// A new FST representing the composition.
///
/// # Errors
///
/// Returns `RuntimeError` if composition fails.
#[cfg(feature = "parallel")]
#[pyfunction]
fn compose_parallel(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::parallel::compose_parallel as compose_par;
    compose_par(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Determinizes an FST in parallel.
///
/// Uses multiple threads to speed up determinization for large FSTs.
/// Requires the `parallel` feature.
///
/// # Arguments
///
/// * `fst` - The FST to determinize
///
/// # Returns
///
/// A new deterministic FST.
///
/// # Errors
///
/// Returns `RuntimeError` if determinization fails.
#[cfg(feature = "parallel")]
#[pyfunction]
fn determinize_parallel(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::parallel::determinize_parallel as det_par;
    det_par(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Minimizes an FST in parallel.
///
/// Uses multiple threads to speed up minimization for large FSTs.
/// Requires the `parallel` feature.
///
/// # Arguments
///
/// * `fst` - The FST to minimize
///
/// # Returns
///
/// A new minimized FST.
///
/// # Errors
///
/// Returns `RuntimeError` if minimization fails.
#[cfg(feature = "parallel")]
#[pyfunction]
fn minimize_parallel(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::parallel::minimize_parallel as min_par;
    min_par(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Computes shortest distances in parallel.
///
/// Uses multiple threads to speed up shortest distance computation for large FSTs.
/// Requires the `parallel` feature.
///
/// # Arguments
///
/// * `fst` - The FST to compute distances for
///
/// # Returns
///
/// A list of shortest distances to each state.
///
/// # Errors
///
/// Returns `RuntimeError` if computation fails.
#[cfg(feature = "parallel")]
#[pyfunction]
fn shortest_distance_parallel(fst: &PyVectorFst) -> PyResult<Vec<f32>> {
    use arcweight::algorithms::parallel::shortest_distance_parallel as sdp;
    use arcweight::semiring::Semiring;
    let distances = sdp(&fst.inner)
        .map_err(to_py_err)?;
    Ok(distances.iter()
        .map(|w| *w.value())
        .collect())
}
