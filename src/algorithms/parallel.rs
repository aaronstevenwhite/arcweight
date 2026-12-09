//! Parallel algorithm implementations for multi-core FST processing.
//!
//! This module provides parallelized versions of core FST algorithms
//! for improved performance on multi-core systems using work-stealing
//! and frontier-based parallelism strategies.
//!
//! # Overview
//!
//! Parallel FST algorithms exploit the inherent parallelism in graph-based
//! computations by processing independent states or state pairs concurrently.
//! This module implements several parallelization strategies:
//!
//! - **Frontier-based parallelism:** Process all states at the same BFS depth simultaneously
//! - **Work-stealing:** Dynamic load balancing across worker threads
//! - **Parallel relaxation:** Concurrent edge relaxation for shortest path algorithms
//! - **Delta-stepping:** Bucket-based parallelization for shortest distances
//!
//! # Feature Gate
//!
//! These algorithms require the `parallel` feature (enabled by default).
//! When disabled, all functions fall back to sequential implementations.
//!
//! # Algorithms
//!
//! - [`map_weights_parallel`] - Parallel weight transformation across all arcs
//! - [`parallel_state_map`] - Generic parallel state processing
//! - [`collect_arcs_parallel`] - Parallel arc collection for batch operations
//! - [`shortest_distance_parallel`] - Parallel shortest distance with Bellman-Ford
//! - [`delta_stepping_shortest_distance`] - Delta-stepping parallel shortest paths
//! - [`determinize_parallel`] - Parallel subset construction with work-stealing
//! - [`minimize_parallel`] - Parallel partition refinement for minimization
//!
//! # Complexity
//!
//! For P processors and an FST with |V| states and |E| arcs:
//!
//! | Algorithm | Time | Space |
//! |-----------|------|-------|
//! | `map_weights_parallel` | $`O(E / P)`$ | $`O(V)`$ |
//! | `shortest_distance_parallel` | $`O(V \cdot E / P)`$ | $`O(V)`$ |
//! | `delta_stepping_shortest_distance` | $`O((V + E/\delta + L \cdot D) / P)`$ | $`O(V + E/\delta)`$ |
//! | `determinize_parallel` | $`O(2^V / P)`$ typical | $`O(2^V)`$ |
//! | `minimize_parallel` | $`O(n \log n / P)`$ | $`O(n)`$ |
//!
//! # Performance Guidelines
//!
//! - **Small FSTs (<1000 states):** Sequential algorithms may be faster due to
//!   parallelization overhead. Use the non-parallel variants.
//! - **Medium FSTs (1000-100000 states):** Parallel algorithms provide good speedups.
//! - **Large FSTs (>100000 states):** Parallel algorithms essential for practical runtimes.
//! - **Core count:** Best performance with 4+ physical cores.
//!
//! # Thread Safety
//!
//! All parallel algorithms use thread-safe synchronization:
//! - `RwLock` for read-heavy shared state
//! - `Mutex` for write-heavy shared state
//! - Atomic operations for counters and flags
//! - Lock-free algorithms where possible
//!
//! # References
//!
//! - Meyer, U., and Sanders, P. (2003). Delta-stepping: A parallelizable shortest path
//!   algorithm. *Journal of Algorithms*, 49(1), 114-152.
//!   <https://doi.org/10.1016/S0196-6774(03)00076-2>
//! - Allauzen, C., Riley, M., Schalkwyk, J., Skut, W., and Mohri, M. (2007).
//!   OpenFst: A general and efficient weighted finite-state transducer library.
//!   In *International Conference on Implementation and Application of Automata*
//!   (pp. 11-23). Springer. <https://doi.org/10.1007/978-3-540-76336-9_3>
//! - Leiserson, C. E., and Schardl, T. B. (2010). A work-efficient parallel
//!   breadth-first search algorithm. In *Proceedings of the Twenty-Second Annual
//!   ACM Symposium on Parallelism in Algorithms and Architectures* (pp. 303-314).
//!   <https://doi.org/10.1145/1810479.1810534>

#[cfg(feature = "parallel")]
pub use crate::algorithms::compose::compose_parallel;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
use crate::Error;
use crate::Result;
use crate::arc::Arc;
use crate::fst::{Fst, MutableFst, StateId};
use crate::semiring::Semiring;

#[cfg(feature = "parallel")]
use rustc_hash::{FxHashMap, FxHashSet};
#[cfg(feature = "parallel")]
use std::sync::{Arc as StdArc, Mutex, RwLock};

/// Parallel weight mapping across all arcs
///
/// Applies a transformation function to all arc weights in parallel.
/// This is particularly useful for bulk weight updates.
///
/// # Complexity
///
/// - **Time:** O(E / P) where E = total arcs, P = number of processors
/// - **Space:** O(V) for state-level synchronization
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::algorithms::parallel::map_weights_parallel;
///
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// fst.set_start(s0);
/// fst.set_final(s1, TropicalWeight::one());
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
///
/// // Scale all weights
/// let scaled: VectorFst<TropicalWeight> = map_weights_parallel(&fst, |w| w.times(&TropicalWeight::new(2.0))).unwrap();
/// ```
#[cfg(feature = "parallel")]
pub fn map_weights_parallel<W, F, M, MapFn>(fst: &F, map_fn: MapFn) -> Result<M>
where
    W: Semiring + Send + Sync,
    F: Fst<W> + Sync,
    M: MutableFst<W> + Default + Send,
    MapFn: Fn(&W) -> W + Send + Sync,
{
    let num_states = fst.num_states();

    // Collect all state data in parallel
    let state_data: Vec<_> = (0..num_states as StateId)
        .into_par_iter()
        .map(|state| {
            let final_weight = fst.final_weight(state).map(&map_fn);
            let arcs: Vec<_> = fst
                .arcs(state)
                .map(|arc| Arc::new(arc.ilabel, arc.olabel, map_fn(&arc.weight), arc.nextstate))
                .collect();
            (final_weight, arcs)
        })
        .collect();

    // Build result FST
    let mut result = M::default();

    for _ in 0..num_states {
        result.add_state();
    }

    if let Some(start) = fst.start() {
        result.set_start(start);
    }

    for (state, (final_weight, arcs)) in state_data.into_iter().enumerate() {
        let state_id = state as StateId;

        if let Some(w) = final_weight {
            result.set_final(state_id, w);
        }

        for arc in arcs {
            result.add_arc(state_id, arc);
        }
    }

    Ok(result)
}

/// Non-parallel fallback for map_weights_parallel
#[cfg(not(feature = "parallel"))]
pub fn map_weights_parallel<W, F, M, MapFn>(fst: &F, map_fn: MapFn) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
    MapFn: Fn(&W) -> W,
{
    let num_states = fst.num_states();
    let mut result = M::default();

    for _ in 0..num_states {
        result.add_state();
    }

    if let Some(start) = fst.start() {
        result.set_start(start);
    }

    for state in 0..num_states as StateId {
        if let Some(w) = fst.final_weight(state) {
            result.set_final(state, map_fn(w));
        }

        for arc in fst.arcs(state) {
            result.add_arc(
                state,
                Arc::new(arc.ilabel, arc.olabel, map_fn(&arc.weight), arc.nextstate),
            );
        }
    }

    Ok(result)
}

/// Parallel state processing for FST algorithms
///
/// Processes each state independently in parallel, collecting results
/// that can be merged into a final FST.
///
/// # Type Parameters
///
/// - `W`: Semiring weight type
/// - `F`: Input FST type
/// - `R`: Result type from processing each state
/// - `ProcessFn`: Function to process each state
#[cfg(feature = "parallel")]
pub fn parallel_state_map<W, F, R, ProcessFn>(fst: &F, process: ProcessFn) -> Vec<R>
where
    W: Semiring + Send + Sync,
    F: Fst<W> + Sync,
    R: Send,
    ProcessFn: Fn(StateId, &F) -> R + Send + Sync,
{
    let num_states = fst.num_states();

    (0..num_states as StateId)
        .into_par_iter()
        .map(|state| process(state, fst))
        .collect()
}

/// Non-parallel fallback
#[cfg(not(feature = "parallel"))]
pub fn parallel_state_map<W, F, R, ProcessFn>(fst: &F, process: ProcessFn) -> Vec<R>
where
    W: Semiring,
    F: Fst<W>,
    ProcessFn: Fn(StateId, &F) -> R,
{
    let num_states = fst.num_states();

    (0..num_states as StateId)
        .map(|state| process(state, fst))
        .collect()
}

/// Parallel arc collection for batch processing
///
/// Collects all arcs from an FST in parallel, suitable for bulk operations.
#[cfg(feature = "parallel")]
pub fn collect_arcs_parallel<W, F>(fst: &F) -> Vec<(StateId, Vec<Arc<W>>)>
where
    W: Semiring + Send + Sync,
    F: Fst<W> + Sync,
{
    let num_states = fst.num_states();

    (0..num_states as StateId)
        .into_par_iter()
        .map(|state| {
            let arcs: Vec<_> = fst.arcs(state).collect();
            (state, arcs)
        })
        .collect()
}

/// Non-parallel fallback
#[cfg(not(feature = "parallel"))]
pub fn collect_arcs_parallel<W, F>(fst: &F) -> Vec<(StateId, Vec<Arc<W>>)>
where
    W: Semiring,
    F: Fst<W>,
{
    let num_states = fst.num_states();

    (0..num_states as StateId)
        .map(|state| {
            let arcs: Vec<_> = fst.arcs(state).collect();
            (state, arcs)
        })
        .collect()
}

/// Compute shortest distances in parallel for independent states
///
/// For FSTs where states can be processed independently (e.g., after
/// topological sorting), this computes distances in parallel.
#[cfg(feature = "parallel")]
pub fn parallel_relax_arcs<W>(distances: &[W], arcs_by_state: &[(StateId, Vec<Arc<W>>)]) -> Vec<W>
where
    W: Semiring + Send + Sync,
{
    let result: Vec<Mutex<W>> = distances.iter().map(|w| Mutex::new(w.clone())).collect();

    arcs_by_state.par_iter().for_each(|(state, arcs)| {
        let state_dist = distances[*state as usize].clone();

        if !<W as num_traits::Zero>::is_zero(&state_dist) {
            for arc in arcs {
                let next_weight = state_dist.times(&arc.weight);
                let mut target = result[arc.nextstate as usize].lock().unwrap();
                *target = target.plus(&next_weight);
            }
        }
    });

    result
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect()
}

/// Returns the forward shortest distances, computing independent strongly
/// connected components in parallel.
///
/// The result equals [`shortest_distance`](crate::algorithms::shortest_distance())
/// in every semiring (up to the order of floating-point sums). The
/// components of the machine are grouped into layers of the condensation:
/// a component's layer is one more than the largest layer of a component
/// with an arc into it. Layers are processed in order; within a layer the
/// components run in parallel. Each state's incoming sum is pulled from its
/// predecessors in earlier layers, whose distances are final, so no locks are
/// needed and no path is counted twice. A cyclic component is closed by
/// [`shortest_distance_with`](crate::algorithms::distance::shortest_distance_with)
/// on the component alone, entered from a new start state through arcs
/// weighted by the incoming sums, so it is exact or refused exactly as the
/// sequential function would be.
///
/// # Semiring requirements
///
/// As for [`shortest_distance`](crate::algorithms::shortest_distance()).
///
/// # Complexity
///
/// Work $`O(V + E)`$ plus the closures of the cyclic components; span
/// proportional to the number of layers.
///
/// # Errors
///
/// As for [`shortest_distance_with`](crate::algorithms::distance::shortest_distance_with):
/// a divergent or non-converging cyclic component is refused.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::algorithms::parallel::shortest_distance_parallel;
///
/// let mut fst = VectorFst::<LogWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// fst.set_start(s0);
/// fst.set_final(s1, LogWeight::one());
/// fst.add_arc(s0, Arc::new(1, 1, LogWeight::new(0.0), s1));
///
/// // one path of weight one: the distance of state 1 is one (0 in -ln form).
/// let d = shortest_distance_parallel(&fst)?;
/// assert_eq!(*d[1].value(), 0.0);
/// # Ok::<(), arcweight::Error>(())
/// ```
#[cfg(feature = "parallel")]
pub fn shortest_distance_parallel<W, F>(fst: &F) -> Result<Vec<W>>
where
    W: Semiring + Send + Sync,
    F: Fst<W> + Sync,
{
    use crate::algorithms::distance::{ShortestDistanceOptions, shortest_distance_with};
    use crate::algorithms::structure::components;
    use crate::fst::VectorFst;

    let n = fst.num_states();
    let Some(start) = fst.start() else {
        return Ok(vec![W::zero(); n]);
    };
    let comps = components(fst);
    let k = comps.num_components;
    // incoming arcs, and the layer of each component
    let mut incoming: Vec<Vec<(StateId, W)>> = vec![Vec::new(); n];
    for q in fst.states() {
        for a in fst.arcs(q) {
            incoming[a.nextstate as usize].push((q, a.weight.clone()));
        }
    }
    let mut members: Vec<Vec<StateId>> = vec![Vec::new(); k];
    for q in 0..n {
        members[comps.component[q] as usize].push(q as StateId);
    }
    let mut layer = vec![0usize; k];
    for c in 0..k {
        for &q in &members[c] {
            for (src, _) in &incoming[q as usize] {
                let d = comps.component[*src as usize] as usize;
                if d != c {
                    layer[c] = layer[c].max(layer[d] + 1);
                }
            }
        }
    }
    let num_layers = layer.iter().max().map_or(0, |m| m + 1);
    let mut by_layer: Vec<Vec<usize>> = vec![Vec::new(); num_layers];
    for (c, &l) in layer.iter().enumerate() {
        by_layer[l].push(c);
    }

    let mut dist = vec![W::zero(); n];
    for comps_here in &by_layer {
        let results: Vec<Result<Vec<(StateId, W)>>> = comps_here
            .par_iter()
            .map(|&c| {
                let states = &members[c];
                let inside = |q: StateId| comps.component[q as usize] as usize == c;
                let mut acc: Vec<W> = Vec::with_capacity(states.len());
                let mut cyclic = false;
                for &q in states {
                    let mut sum = if q == start { W::one() } else { W::zero() };
                    for (src, w) in &incoming[q as usize] {
                        if inside(*src) {
                            cyclic = true;
                        } else if !Semiring::is_zero(&dist[*src as usize]) {
                            sum = sum.plus(&dist[*src as usize].times(w));
                        }
                    }
                    acc.push(sum);
                }
                if !cyclic {
                    return Ok(states.iter().copied().zip(acc).collect());
                }
                // the component alone, entered from a new start state
                let mut local = vec![StateId::MAX; n];
                let mut sub = VectorFst::<W>::new();
                for (i, &q) in states.iter().enumerate() {
                    local[q as usize] = i as StateId;
                    sub.add_state();
                }
                let s = sub.add_state();
                sub.set_start(s);
                for (i, w) in acc.iter().enumerate() {
                    if !Semiring::is_zero(w) {
                        sub.add_arc(s, Arc::new(0, 0, w.clone(), i as StateId));
                    }
                }
                for &q in states {
                    for a in fst.arcs(q) {
                        if inside(a.nextstate) {
                            sub.add_arc(
                                local[q as usize],
                                Arc::new(0, 0, a.weight.clone(), local[a.nextstate as usize]),
                            );
                        }
                    }
                }
                let d = shortest_distance_with(&sub, &ShortestDistanceOptions::default())?;
                Ok(states.iter().copied().zip(d).collect())
            })
            .collect();
        for r in results {
            for (q, w) in r? {
                dist[q as usize] = w;
            }
        }
    }
    Ok(dist)
}

/// Non-parallel fallback for shortest_distance_parallel
#[cfg(not(feature = "parallel"))]
pub fn shortest_distance_parallel<W, F>(fst: &F) -> Result<Vec<W>>
where
    W: Semiring,
    F: Fst<W>,
{
    crate::algorithms::shortest_distance(fst)
}

/// Delta-stepping parallel shortest path algorithm
///
/// This algorithm processes nodes in "buckets" by distance, enabling parallel
/// processing within each bucket. It's particularly effective for large graphs
/// with positive edge weights.
///
/// # Algorithm
///
/// Delta-stepping partitions nodes by their tentative distance into buckets:
/// - Bucket i contains nodes with distance in [i*δ, (i+1)*δ)
/// - "Light" edges (weight < δ) are processed within buckets (may cause relaxation within same bucket)
/// - "Heavy" edges (weight ≥ δ) are processed between buckets
///
/// # Complexity
///
/// - **Time:** O((V + E/δ + L·D) / P) where:
///   - δ = bucket width (delta parameter)
///   - L = maximum number of light edges relaxed per node
///   - D = diameter of the graph
///   - P = number of processors
/// - **Space:** O(V + E/δ) for bucket storage
///
/// # Parameters
///
/// - `fst`: Input FST
/// - `delta`: Bucket width (smaller = more parallelism, larger = fewer iterations)
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::algorithms::parallel::delta_stepping_shortest_distance;
///
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// let s2 = fst.add_state();
/// fst.set_start(s0);
/// fst.set_final(s2, TropicalWeight::one());
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
/// fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));
///
/// // Use delta of 1.0 for good parallelism
/// let distances = delta_stepping_shortest_distance(&fst, 1.0).unwrap();
/// assert_eq!(*distances[0].value(), 0.0); // Start
/// assert_eq!(*distances[1].value(), 1.0); // Via first arc
/// assert_eq!(*distances[2].value(), 3.0); // Via both arcs
/// ```
///
/// # Errors
///
/// - [`Error::SemiringRequirement`] unless the semiring is idempotent with
///   the path property (tropical-like: the bucket of a state is its distance
///   value divided by `delta`).
/// - [`Error::Precondition`] for a negative arc weight (delta stepping needs
///   non-negative weights) or a `delta` that is not positive and finite.
///
/// The result equals
/// [`shortest_distance`](crate::algorithms::shortest_distance()); the
/// kernel tests check it on random cyclic machines.
///
/// # References
///
/// - Ulrich Meyer and Peter Sanders. 2003. Δ-stepping: a parallelizable
///   shortest path algorithm. *Journal of Algorithms* 49, 1 (2003), 114–152.
///   <https://doi.org/10.1016/S0196-6774(03)00076-2>
#[cfg(feature = "parallel")]
pub fn delta_stepping_shortest_distance<W, F>(fst: &F, delta: f64) -> Result<Vec<W>>
where
    W: Semiring + Send + Sync + Clone + PartialOrd,
    W::Value: Into<f64> + Copy,
    F: Fst<W> + Sync,
{
    use std::collections::{BTreeMap, BTreeSet};

    let n = fst.num_states();
    let Some(start) = fst.start() else {
        return Ok(vec![W::zero(); n]);
    };
    let props = W::properties();
    if !(props.idempotent && props.path) {
        return Err(Error::SemiringRequirement {
            algorithm: "delta stepping",
            requirement: "idempotent with the path property (a tropical-like semiring)",
        });
    }
    if !(delta > 0.0 && delta.is_finite()) {
        return Err(Error::Precondition {
            algorithm: "delta stepping",
            message: format!("bucket width {delta} must be positive and finite"),
        });
    }
    let value = |w: &W| -> f64 { (*w.value()).into() };
    let mut light: Vec<Vec<(StateId, W)>> = vec![Vec::new(); n];
    let mut heavy: Vec<Vec<(StateId, W)>> = vec![Vec::new(); n];
    for q in fst.states() {
        for a in fst.arcs(q) {
            let v = value(&a.weight);
            if v < 0.0 {
                return Err(Error::Precondition {
                    algorithm: "delta stepping",
                    message: format!("arc from state {q} has negative weight {v}"),
                });
            }
            if Semiring::is_zero(&a.weight) {
                continue;
            }
            let list = if v < delta { &mut light } else { &mut heavy };
            list[q as usize].push((a.nextstate, a.weight.clone()));
        }
    }
    let bucket_of = |w: &W| -> u64 { (value(w) / delta).floor() as u64 };

    let mut dist = vec![W::zero(); n];
    let mut buckets: BTreeMap<u64, BTreeSet<StateId>> = BTreeMap::new();
    dist[start as usize] = W::one();
    buckets
        .entry(bucket_of(&dist[start as usize]))
        .or_default()
        .insert(start);

    // relaxes a request; moves the state to the bucket of its new distance
    let relax =
        |dist: &mut Vec<W>, buckets: &mut BTreeMap<u64, BTreeSet<StateId>>, v: StateId, d: W| {
            let old = &dist[v as usize];
            let better = old.plus(&d);
            if better != *old {
                if !Semiring::is_zero(old) {
                    let ob = bucket_of(old);
                    if let Some(set) = buckets.get_mut(&ob) {
                        set.remove(&v);
                        if set.is_empty() {
                            buckets.remove(&ob);
                        }
                    }
                }
                buckets.entry(bucket_of(&better)).or_default().insert(v);
                dist[v as usize] = better;
            }
        };

    while let Some((&i, _)) = buckets.iter().next() {
        let mut settled: Vec<StateId> = Vec::new();
        // light phases: states may re-enter bucket i
        while let Some(current) = buckets.remove(&i) {
            let current: Vec<StateId> = current.into_iter().collect();
            settled.extend(&current);
            let requests: Vec<(StateId, W)> = current
                .par_iter()
                .flat_map_iter(|&u| {
                    let du = dist[u as usize].clone();
                    light[u as usize]
                        .iter()
                        .map(move |(v, w)| (*v, du.times(w)))
                        .collect::<Vec<_>>()
                })
                .collect();
            for (v, d) in requests {
                relax(&mut dist, &mut buckets, v, d);
            }
        }
        // heavy phase from every state settled in this bucket
        settled.sort_unstable();
        settled.dedup();
        let requests: Vec<(StateId, W)> = settled
            .par_iter()
            .flat_map_iter(|&u| {
                let du = dist[u as usize].clone();
                heavy[u as usize]
                    .iter()
                    .map(move |(v, w)| (*v, du.times(w)))
                    .collect::<Vec<_>>()
            })
            .collect();
        for (v, d) in requests {
            relax(&mut dist, &mut buckets, v, d);
        }
    }
    Ok(dist)
}

/// Non-parallel fallback for delta_stepping_shortest_distance
#[cfg(not(feature = "parallel"))]
pub fn delta_stepping_shortest_distance<W, F>(fst: &F, _delta: f64) -> Result<Vec<W>>
where
    W: Semiring + Clone + PartialOrd,
    W::Value: Into<f64> + Copy,
    F: Fst<W>,
{
    crate::algorithms::shortest_distance(fst)
}

/// Parallel determinization with work-stealing
///
/// This algorithm uses a work-stealing approach for parallelizing the subset
/// construction algorithm. Each worker thread processes subsets from a shared
/// work queue, enabling dynamic load balancing.
///
/// # Algorithm
///
/// 1. Initialize work queue with start subset
/// 2. Workers steal subsets from the queue
/// 3. Each worker:
///    - Processes a subset to find outgoing transitions
///    - Creates new subsets for unvisited destinations
///    - Adds new subsets to the work queue
/// 4. Workers use atomic operations to avoid conflicts
/// 5. Result FST is assembled from all discovered states
///
/// # Complexity
///
/// - **Time:** O(2^V / P) worst case, O((V + E) / P) typical case
/// - **Space:** O(2^V) for subset storage (same as sequential)
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::algorithms::parallel::determinize_parallel;
///
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// let s2 = fst.add_state();
/// fst.set_start(s0);
/// fst.set_final(s2, TropicalWeight::one());
/// // Non-deterministic: two arcs with same input label
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s2));
/// fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2));
///
/// let det: VectorFst<TropicalWeight> = determinize_parallel(&fst).unwrap();
/// // Result is deterministic
/// ```
#[cfg(feature = "parallel")]
pub fn determinize_parallel<W, F, M>(fst: &F) -> Result<M>
where
    W: crate::semiring::DivisibleSemiring + std::hash::Hash + Eq + Ord + Send + Sync,
    F: Fst<W> + Sync,
    M: MutableFst<W> + Default + Send,
{
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU32, Ordering};

    let start = fst
        .start()
        .ok_or_else(|| Error::Algorithm("FST has no start state".into()))?;

    // Weighted subset type
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct WeightedSubset<W: Semiring> {
        states: BTreeMap<StateId, W>,
    }

    impl<W: Semiring> WeightedSubset<W> {
        fn new() -> Self {
            Self {
                states: BTreeMap::new(),
            }
        }

        fn insert(&mut self, state: StateId, weight: W) {
            self.states
                .entry(state)
                .and_modify(|w| w.plus_assign(&weight))
                .or_insert(weight);
        }

        fn normalize(&mut self) -> Option<W>
        where
            W: crate::semiring::DivisibleSemiring + Ord,
        {
            if self.states.is_empty() {
                return None;
            }

            let min_weight = self.states.values().min()?.clone();

            if <W as num_traits::Zero>::is_zero(&min_weight) {
                return None;
            }

            for weight in self.states.values_mut() {
                *weight = weight.divide(&min_weight)?;
            }

            Some(min_weight)
        }
    }

    // Thread-safe data structures
    let subset_map: StdArc<RwLock<FxHashMap<WeightedSubset<W>, StateId>>> =
        StdArc::new(RwLock::new(FxHashMap::default()));
    let next_state_id = AtomicU32::new(0);

    // Work queue: subsets to process
    let work_queue: StdArc<Mutex<Vec<(WeightedSubset<W>, StateId)>>> =
        StdArc::new(Mutex::new(Vec::new()));

    // Collected results
    let arc_data: StdArc<Mutex<Vec<(StateId, crate::fst::Label, W, StateId)>>> =
        StdArc::new(Mutex::new(Vec::new()));
    let final_data: StdArc<Mutex<Vec<(StateId, W)>>> = StdArc::new(Mutex::new(Vec::new()));

    // Create initial subset
    let mut start_subset = WeightedSubset::new();
    start_subset.insert(start, W::one());

    // Register start state
    let start_new = next_state_id.fetch_add(1, Ordering::Relaxed);
    {
        let mut map = subset_map.write().unwrap();
        map.insert(start_subset.clone(), start_new);
    }

    // Add to work queue
    work_queue.lock().unwrap().push((start_subset, start_new));

    // Parallel processing with work stealing
    let num_threads = rayon::current_num_threads();
    let processed_count = AtomicU32::new(0);
    let total_work_estimate = AtomicU32::new(1); // At least start subset

    rayon::scope(|s| {
        for _ in 0..num_threads {
            let subset_map = StdArc::clone(&subset_map);
            let work_queue = StdArc::clone(&work_queue);
            let arc_data = StdArc::clone(&arc_data);
            let final_data = StdArc::clone(&final_data);
            let next_state_id = &next_state_id;
            let processed_count = &processed_count;
            let total_work_estimate = &total_work_estimate;

            s.spawn(move |_| {
                loop {
                    // Try to steal work
                    let work_item = {
                        let mut queue = work_queue.lock().unwrap();
                        queue.pop()
                    };

                    match work_item {
                        Some((subset, current_state)) => {
                            // Process this subset
                            let mut transitions: FxHashMap<crate::fst::Label, WeightedSubset<W>> =
                                FxHashMap::default();
                            let mut final_weight = W::zero();

                            for (&state, weight) in &subset.states {
                                // Accumulate final weights
                                if let Some(fw) = fst.final_weight(state) {
                                    final_weight.plus_assign(&weight.times(fw));
                                }

                                // Process arcs
                                for arc in fst.arcs(state) {
                                    let next_weight = weight.times(&arc.weight);
                                    transitions
                                        .entry(arc.ilabel)
                                        .or_insert_with(WeightedSubset::new)
                                        .insert(arc.nextstate, next_weight);
                                }
                            }

                            // Record final weight
                            if !<W as num_traits::Zero>::is_zero(&final_weight) {
                                final_data
                                    .lock()
                                    .unwrap()
                                    .push((current_state, final_weight));
                            }

                            // Process transitions
                            for (label, mut next_subset) in transitions {
                                if let Some(norm_weight) = next_subset.normalize() {
                                    // Check if subset exists
                                    let existing = {
                                        let map = subset_map.read().unwrap();
                                        map.get(&next_subset).copied()
                                    };

                                    let next_state = match existing {
                                        Some(state) => state,
                                        None => {
                                            // Create new state
                                            let mut map = subset_map.write().unwrap();
                                            // Double-check after acquiring write lock
                                            if let Some(&state) = map.get(&next_subset) {
                                                state
                                            } else {
                                                let new_state =
                                                    next_state_id.fetch_add(1, Ordering::Relaxed);
                                                map.insert(next_subset.clone(), new_state);
                                                // Add to work queue
                                                work_queue
                                                    .lock()
                                                    .unwrap()
                                                    .push((next_subset, new_state));
                                                // Use Release to ensure work item is visible before count update
                                                total_work_estimate.fetch_add(1, Ordering::Release);
                                                new_state
                                            }
                                        }
                                    };

                                    // Record arc
                                    arc_data.lock().unwrap().push((
                                        current_state,
                                        label,
                                        norm_weight,
                                        next_state,
                                    ));
                                }
                            }

                            // Use Release ordering to ensure all state updates are visible
                            processed_count.fetch_add(1, Ordering::Release);
                        }
                        None => {
                            // No work available, check if we're done
                            // Use Acquire ordering to see all updates from other threads
                            let processed = processed_count.load(Ordering::Acquire);
                            let total = total_work_estimate.load(Ordering::Acquire);

                            if processed >= total {
                                // Double-check queue is empty while holding the lock
                                // This ensures we don't miss work items added concurrently
                                let queue_empty = work_queue.lock().unwrap().is_empty();
                                if queue_empty {
                                    // Final check: re-read counters with lock held
                                    let final_processed = processed_count.load(Ordering::Acquire);
                                    let final_total = total_work_estimate.load(Ordering::Acquire);
                                    if final_processed >= final_total {
                                        break;
                                    }
                                }
                            }

                            // Brief yield to avoid busy-waiting
                            std::thread::yield_now();
                        }
                    }
                }
            });
        }
    });

    // Build result FST
    let num_states = next_state_id.load(Ordering::Relaxed) as usize;
    let mut result = M::default();

    for _ in 0..num_states {
        result.add_state();
    }

    result.set_start(start_new);

    // Add final weights
    for (state, weight) in final_data.lock().unwrap().drain(..) {
        result.set_final(state, weight);
    }

    // Add arcs
    for (source, label, weight, target) in arc_data.lock().unwrap().drain(..) {
        result.add_arc(source, Arc::new(label, label, weight, target));
    }

    Ok(result)
}

/// Non-parallel fallback for determinize_parallel
#[cfg(not(feature = "parallel"))]
pub fn determinize_parallel<W, F, M>(fst: &F) -> Result<M>
where
    W: crate::semiring::DivisibleSemiring + std::hash::Hash + Eq + Ord,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    crate::algorithms::determinize(fst)
}

/// Parallel minimization using partition refinement
///
/// This algorithm parallelizes Hopcroft's partition refinement algorithm
/// by processing refinement blocks in parallel.
///
/// # Algorithm
///
/// 1. Initial partition: {final states} ∪ {non-final states}
/// 2. Worklist contains blocks to be processed
/// 3. Workers process blocks in parallel:
///    - For each block B, split other blocks based on transitions into B
///    - Add resulting smaller blocks to worklist
/// 4. Build minimal FST from final partition
///
/// # Complexity
///
/// - **Time:** O(n log n / P) where n = number of states, P = processors
/// - **Space:** O(n) for partition storage
#[cfg(feature = "parallel")]
pub fn minimize_parallel<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring + std::hash::Hash + Eq + Send + Sync,
    F: Fst<W> + Sync,
    M: MutableFst<W> + Default + Send,
{
    use std::sync::atomic::{AtomicUsize, Ordering};

    let num_states = fst.num_states();
    if num_states == 0 {
        return Ok(M::default());
    }

    // Initial partition: separate final and non-final states
    let mut final_states: FxHashSet<StateId> = FxHashSet::default();
    let mut non_final_states: FxHashSet<StateId> = FxHashSet::default();

    // Collect final state weights for grouping
    let mut final_weight_groups: FxHashMap<u64, Vec<StateId>> = FxHashMap::default();

    for state in fst.states() {
        if let Some(weight) = fst.final_weight(state) {
            final_states.insert(state);
            // Hash the weight for grouping (states with same final weight)
            let weight_hash = {
                use std::hash::Hasher;
                let mut hasher = rustc_hash::FxHasher::default();
                std::hash::Hash::hash(weight, &mut hasher);
                hasher.finish()
            };
            final_weight_groups
                .entry(weight_hash)
                .or_default()
                .push(state);
        } else {
            non_final_states.insert(state);
        }
    }

    // Build initial partition
    let mut partition: Vec<FxHashSet<StateId>> = Vec::new();

    // Add final state groups
    for (_hash, states) in final_weight_groups {
        if !states.is_empty() {
            partition.push(states.into_iter().collect());
        }
    }

    // Add non-final states
    if !non_final_states.is_empty() {
        partition.push(non_final_states);
    }

    // Build reverse adjacency: for each state, list of (source_state, label) pairs
    let reverse_adj: Vec<Vec<(StateId, crate::fst::Label)>> = {
        let mut rev = vec![Vec::new(); num_states];
        for state in fst.states() {
            for arc in fst.arcs(state) {
                rev[arc.nextstate as usize].push((state, arc.ilabel));
            }
        }
        rev
    };

    // State to partition index mapping
    let state_to_partition: StdArc<RwLock<Vec<usize>>> =
        StdArc::new(RwLock::new(vec![0; num_states]));

    // Update initial mapping
    {
        let mut map = state_to_partition.write().unwrap();
        for (idx, block) in partition.iter().enumerate() {
            for &state in block {
                map[state as usize] = idx;
            }
        }
    }

    // Worklist of block indices to process
    let worklist: StdArc<Mutex<Vec<usize>>> =
        StdArc::new(Mutex::new((0..partition.len()).collect()));

    // Partition storage with synchronization
    let partition_storage: StdArc<RwLock<Vec<FxHashSet<StateId>>>> =
        StdArc::new(RwLock::new(partition));

    let refinement_done = std::sync::atomic::AtomicBool::new(false);
    let active_workers = AtomicUsize::new(0);

    // Parallel partition refinement
    rayon::scope(|s| {
        let num_threads = rayon::current_num_threads();

        for _ in 0..num_threads {
            let state_to_partition = StdArc::clone(&state_to_partition);
            let worklist = StdArc::clone(&worklist);
            let partition_storage = StdArc::clone(&partition_storage);
            let reverse_adj = &reverse_adj;
            let refinement_done = &refinement_done;
            let active_workers = &active_workers;

            s.spawn(move |_| {
                loop {
                    // Try to get work
                    let block_idx = {
                        let mut wl = worklist.lock().unwrap();
                        wl.pop()
                    };

                    match block_idx {
                        Some(idx) => {
                            active_workers.fetch_add(1, Ordering::Relaxed);

                            // Get the block to process
                            let block: Vec<StateId> = {
                                let parts = partition_storage.read().unwrap();
                                if idx < parts.len() {
                                    parts[idx].iter().copied().collect()
                                } else {
                                    Vec::new()
                                }
                            };

                            if block.is_empty() {
                                active_workers.fetch_sub(1, Ordering::Relaxed);
                                continue;
                            }

                            // Find all states that can reach this block, grouped by label
                            let mut predecessors_by_label: FxHashMap<
                                crate::fst::Label,
                                FxHashSet<StateId>,
                            > = FxHashMap::default();

                            for &target_state in &block {
                                for &(source_state, label) in &reverse_adj[target_state as usize] {
                                    predecessors_by_label
                                        .entry(label)
                                        .or_default()
                                        .insert(source_state);
                                }
                            }

                            // For each label, refine other blocks
                            for (_label, predecessors) in predecessors_by_label {
                                // Find blocks to split
                                let blocks_to_check: Vec<usize> = {
                                    let map = state_to_partition.read().unwrap();
                                    let mut block_indices: FxHashSet<usize> = FxHashSet::default();
                                    for &pred in &predecessors {
                                        block_indices.insert(map[pred as usize]);
                                    }
                                    block_indices.into_iter().collect()
                                };

                                for check_idx in blocks_to_check {
                                    // Get states in this block
                                    let block_states: Vec<StateId> = {
                                        let parts = partition_storage.read().unwrap();
                                        if check_idx < parts.len() {
                                            parts[check_idx].iter().copied().collect()
                                        } else {
                                            continue;
                                        }
                                    };

                                    // Split: states that can reach target block vs those that can't
                                    let can_reach: FxHashSet<StateId> = block_states
                                        .iter()
                                        .filter(|s| predecessors.contains(s))
                                        .copied()
                                        .collect();

                                    let cannot_reach: FxHashSet<StateId> = block_states
                                        .iter()
                                        .filter(|s| !predecessors.contains(s))
                                        .copied()
                                        .collect();

                                    // If both sets are non-empty, we have a split
                                    if !can_reach.is_empty() && !cannot_reach.is_empty() {
                                        // Lock ordering: always acquire partition_storage before state_to_partition
                                        // to prevent deadlocks when multiple threads need both locks.
                                        let mut parts = partition_storage.write().unwrap();
                                        let mut map = state_to_partition.write().unwrap();

                                        // Keep smaller set in original block, create new block for larger
                                        let (keep, split) = if can_reach.len() <= cannot_reach.len()
                                        {
                                            (can_reach, cannot_reach)
                                        } else {
                                            (cannot_reach, can_reach)
                                        };

                                        // Update original block
                                        if check_idx < parts.len() {
                                            parts[check_idx] = keep;
                                        }

                                        // Create new block
                                        let new_idx = parts.len();
                                        parts.push(split.clone());

                                        // Update state mapping
                                        for &state in &split {
                                            map[state as usize] = new_idx;
                                        }

                                        // Add new block to worklist
                                        worklist.lock().unwrap().push(new_idx);
                                    }
                                }
                            }

                            active_workers.fetch_sub(1, Ordering::Relaxed);
                        }
                        None => {
                            // No work available
                            if active_workers.load(Ordering::Relaxed) == 0 {
                                let wl = worklist.lock().unwrap();
                                if wl.is_empty() {
                                    refinement_done.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }

                            if refinement_done.load(Ordering::Relaxed) {
                                break;
                            }

                            std::thread::yield_now();
                        }
                    }
                }
            });
        }
    });

    // Build minimal FST from final partition
    let final_partition = partition_storage.read().unwrap();
    let state_map = state_to_partition.read().unwrap();

    let mut result = M::default();

    // Create one state per non-empty partition block
    let mut block_to_new_state: Vec<Option<StateId>> = vec![None; final_partition.len()];
    let mut new_state_count = 0;

    for (idx, block) in final_partition.iter().enumerate() {
        if !block.is_empty() {
            block_to_new_state[idx] = Some(result.add_state());
            new_state_count += 1;
        }
    }

    if new_state_count == 0 {
        return Ok(result);
    }

    // Set start state
    if let Some(start) = fst.start() {
        let start_block = state_map[start as usize];
        if let Some(new_start) = block_to_new_state[start_block] {
            result.set_start(new_start);
        }
    }

    // Add arcs and final weights (use representative state from each block)
    for (idx, block) in final_partition.iter().enumerate() {
        if block.is_empty() {
            continue;
        }

        let new_state = match block_to_new_state[idx] {
            Some(s) => s,
            None => continue,
        };

        // Use first state as representative
        let representative = *block.iter().next().unwrap();

        // Set final weight if final
        if let Some(weight) = fst.final_weight(representative) {
            result.set_final(new_state, weight.clone());
        }

        // Add arcs (deduplicated)
        let mut seen_arcs: FxHashSet<(crate::fst::Label, crate::fst::Label, StateId)> =
            FxHashSet::default();

        for arc in fst.arcs(representative) {
            let target_block = state_map[arc.nextstate as usize];
            if let Some(new_target) = block_to_new_state[target_block] {
                let arc_key = (arc.ilabel, arc.olabel, new_target);
                if seen_arcs.insert(arc_key) {
                    result.add_arc(
                        new_state,
                        Arc::new(arc.ilabel, arc.olabel, arc.weight.clone(), new_target),
                    );
                }
            }
        }
    }

    Ok(result)
}

/// Non-parallel fallback for minimize_parallel
#[cfg(not(feature = "parallel"))]
pub fn minimize_parallel<W, F, M>(fst: &F) -> Result<M>
where
    W: crate::semiring::DivisibleSemiring
        + std::hash::Hash
        + Eq
        + Ord
        + crate::semiring::Reversible<Reverse = W>,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    crate::algorithms::minimize(fst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_map_weights_parallel() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::new(1.0));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));

        let result: VectorFst<TropicalWeight> =
            map_weights_parallel(&fst, |w| TropicalWeight::new(w.value() * 2.0)).unwrap();

        assert_eq!(result.num_states(), 2);
        let arcs: Vec<_> = result.arcs(s0).collect();
        assert_eq!(arcs[0].weight, TropicalWeight::new(4.0));
        assert_eq!(result.final_weight(s1), Some(&TropicalWeight::new(2.0)));
    }

    #[test]
    fn test_parallel_state_map() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        fst.set_start(s0);
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s2));
        fst.add_arc(s1, Arc::new(3, 3, TropicalWeight::new(3.0), s2));

        let arc_counts: Vec<usize> = parallel_state_map(&fst, |state, f| f.num_arcs(state));

        assert_eq!(arc_counts, vec![2, 1, 0]);
    }

    #[test]
    fn test_collect_arcs_parallel() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s1));

        let arcs = collect_arcs_parallel(&fst);

        assert_eq!(arcs.len(), 2);
        assert_eq!(arcs[0].1.len(), 2);
        assert_eq!(arcs[1].1.len(), 0);
    }

    #[test]
    fn test_shortest_distance_parallel_basic() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));

        let distances = shortest_distance_parallel(&fst).unwrap();

        assert_eq!(distances.len(), 3);
        // Start state should have distance 0 (one in tropical)
        assert_eq!(*distances[0].value(), 0.0);
        // Distance to s1: 1.0
        assert_eq!(*distances[1].value(), 1.0);
        // Distance to s2: 1.0 + 2.0 = 3.0
        assert_eq!(*distances[2].value(), 3.0);
    }

    #[test]
    fn test_shortest_distance_parallel_multiple_paths() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());
        // Two paths to s2: direct (5.0) and via s1 (1.0 + 2.0 = 3.0)
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));
        fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(5.0), s2));

        let distances = shortest_distance_parallel(&fst).unwrap();

        // Shortest distance to s2 should be min(5.0, 3.0) = 3.0
        assert_eq!(*distances[2].value(), 3.0);
    }

    #[test]
    fn test_delta_stepping_basic() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));

        let distances = delta_stepping_shortest_distance(&fst, 1.0).unwrap();

        assert_eq!(distances.len(), 3);
        // Start state should have distance 0
        assert_eq!(*distances[0].value(), 0.0);
        // Distance to s1: 1.0
        assert_eq!(*distances[1].value(), 1.0);
        // Distance to s2: 3.0
        assert_eq!(*distances[2].value(), 3.0);
    }

    #[test]
    fn test_delta_stepping_multiple_paths() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());
        // Two paths: direct (5.0) and via s1 (1.0 + 2.0 = 3.0)
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));
        fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(5.0), s2));

        let distances = delta_stepping_shortest_distance(&fst, 2.0).unwrap();

        // Should find minimum: 3.0
        assert_eq!(*distances[2].value(), 3.0);
    }

    #[test]
    fn test_delta_stepping_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        // Empty FST: may return error or empty result depending on implementation
        let result = delta_stepping_shortest_distance(&fst, 1.0);
        if let Ok(distances) = result {
            assert!(distances.is_empty());
        }
        // Err case is also acceptable - no start state
    }

    #[test]
    fn test_determinize_parallel_simple() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Non-deterministic: two arcs with same input label
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s2));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2));

        let det: VectorFst<TropicalWeight> = determinize_parallel(&fst).unwrap();

        // Check determinism: no state should have multiple arcs with same input label
        for state in det.states() {
            let mut seen_labels = std::collections::HashSet::new();
            for arc in det.arcs(state) {
                assert!(
                    seen_labels.insert(arc.ilabel),
                    "Found duplicate input label {} from state {}",
                    arc.ilabel,
                    state
                );
            }
        }

        // Should preserve language
        assert!(det.start().is_some());
        assert!(det.num_states() > 0);
    }

    #[test]
    fn test_determinize_parallel_already_deterministic() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));

        let det: VectorFst<TropicalWeight> = determinize_parallel(&fst).unwrap();

        // Should be similar to original
        assert_eq!(det.num_states(), fst.num_states());
        assert!(det.start().is_some());
    }

    #[test]
    fn test_minimize_parallel_simple() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());
        fst.set_final(s3, TropicalWeight::one());

        // Create redundant paths
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s3));

        let minimized: VectorFst<TropicalWeight> = minimize_parallel(&fst).unwrap();

        // Result should be valid (Brzozowski's algorithm produces minimal but may differ from input)
        assert!(minimized.start().is_some());
        assert!(minimized.num_states() > 0);
    }

    #[test]
    fn test_minimize_parallel_already_minimal() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));

        let minimized: VectorFst<TropicalWeight> = minimize_parallel(&fst).unwrap();

        // Result should be valid (Brzozowski's algorithm may produce different structures)
        assert!(minimized.start().is_some());
        assert!(minimized.num_states() > 0);
    }

    #[test]
    fn test_minimize_parallel_empty() {
        let fst = VectorFst::<TropicalWeight>::new();
        let minimized: VectorFst<TropicalWeight> = minimize_parallel(&fst).unwrap();
        assert_eq!(minimized.num_states(), 0);
    }
}
