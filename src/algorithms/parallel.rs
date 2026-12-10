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
//! - [`minimize_parallel`] - Parallel partition refinement for minimization, after weight pushing
//! - [`merge_equivalent_states_parallel`] - Parallel partition refinement with the weights as they stand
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
//! The constructions ([`determinize_parallel`], [`minimize_parallel`],
#![cfg_attr(
    feature = "parallel",
    doc = " [`compose_parallel`], [`map_weights_parallel`]) compute pure per-state or"
)]
#![cfg_attr(
    not(feature = "parallel"),
    doc = " [`compose_parallel`](crate::algorithms::compose::compose_parallel), [`map_weights_parallel`]) compute pure per-state or"
)]
//! per-level work on the rayon pool and number states on one thread, so
//! their results do not depend on the number of threads or on timing, and
//! each equals its sequential counterpart. [`parallel_relax_arcs`] guards
//! each target with a `Mutex`; its result is exact in exact semirings and
//! equal up to the order of floating-point sums otherwise.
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
use rustc_hash::FxHashMap;
#[cfg(feature = "parallel")]
use std::sync::Mutex;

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
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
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
    })();
    crate::utils::with_symbols(fst, result)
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
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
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
    })();
    crate::utils::with_symbols(fst, result)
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

/// Returns one relaxation step over the given arcs: for every state `t`,
/// `d'[t] = d[t] ⊕ ⊕_{(s, a) : a.nextstate = t} d[s] ⊗ w(a)`.
///
/// `arcs_by_state` lists the arcs of each source state (as
/// [`collect_arcs_parallel`] returns them); `distances` is indexed by state
/// and must cover every source and target. Sources are processed on the
/// rayon pool and each target's sum is guarded by a `Mutex`, so the sum is
/// exact in exact semirings and equal up to the order of floating-point
/// sums otherwise. Iterating the step to a fixed point gives the
/// Bellman–Ford distances; [`shortest_distance_parallel`] is the complete
/// algorithm.
///
/// # Panics
///
/// Panics when a source or target state is not an index of `distances`.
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

/// Non-parallel fallback for parallel_relax_arcs
#[cfg(not(feature = "parallel"))]
pub fn parallel_relax_arcs<W>(distances: &[W], arcs_by_state: &[(StateId, Vec<Arc<W>>)]) -> Vec<W>
where
    W: Semiring,
{
    let mut result = distances.to_vec();
    for (state, arcs) in arcs_by_state {
        let state_dist = &distances[*state as usize];
        if !<W as num_traits::Zero>::is_zero(state_dist) {
            for arc in arcs {
                let next_weight = state_dist.times(&arc.weight);
                result[arc.nextstate as usize].plus_assign(&next_weight);
            }
        }
    }
    result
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

/// Determinizes a weighted machine by the weighted subset construction,
/// expanding each breadth-first frontier of subsets in parallel.
///
/// The result is the machine [`determinize`](crate::algorithms::determinize())
/// returns, state for state and weight for weight: both run the one subset
/// step that groups arcs by their `(ilabel, olabel)` pair (so transducers
/// keep their output labels and epsilon is an ordinary label pair) and
/// normalizes each destination subset by its least weight. Here the subsets
/// of one breadth-first level are expanded on the rayon pool; the states are
/// then renumbered in the order the sequential construction discovers them
/// (a linear pass on the calling thread), so the machine is the same for
/// every number of threads and every run.
///
/// # Semiring requirements
///
/// As for [`determinize`](crate::algorithms::determinize()): a
/// [`DivisibleSemiring`](crate::semiring::DivisibleSemiring) whose `Ord`
/// selects the residual of each subset.
///
/// # Complexity
///
/// The work of the sequential subset construction (exponential in the
/// number of states in the worst case); the span is the number of
/// breadth-first levels times the largest expansion of one subset.
///
/// # Errors
///
/// Returns [`Error::Algorithm`] when the machine has no start state, as
/// [`determinize`](crate::algorithms::determinize()) does.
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
/// // two arcs with the same labels: nondeterministic
/// fst.add_arc(s0, Arc::new(1, 7, TropicalWeight::new(1.0), s1));
/// fst.add_arc(s0, Arc::new(1, 7, TropicalWeight::new(2.0), s2));
/// fst.add_arc(s1, Arc::new(2, 8, TropicalWeight::new(1.0), s2));
///
/// let det: VectorFst<TropicalWeight> = determinize_parallel(&fst)?;
/// // one arc 1:7 of weight 1 leaves the start; output labels are kept
/// let arcs: Vec<_> = det.arcs(det.start().unwrap()).collect();
/// assert_eq!(arcs.len(), 1);
/// assert_eq!((arcs[0].ilabel, arcs[0].olabel), (1, 7));
/// assert_eq!(arcs[0].weight, TropicalWeight::new(1.0));
/// # Ok::<(), arcweight::Error>(())
/// ```
#[cfg(feature = "parallel")]
pub fn determinize_parallel<W, F, M>(fst: &F) -> Result<M>
where
    W: crate::semiring::DivisibleSemiring + std::hash::Hash + Eq + Ord + Send + Sync,
    F: Fst<W> + Sync,
    M: MutableFst<W> + Default + Send,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        use crate::algorithms::determinize::{WeightedSubset, expand_subset};

        let start = fst
            .start()
            .ok_or_else(|| Error::Algorithm("FST has no start state".into()))?;

        let mut result = M::default();
        let mut ids: FxHashMap<WeightedSubset<W>, StateId> = FxHashMap::default();
        let start_subset = WeightedSubset::start(start);
        let start_new = result.add_state();
        result.set_start(start_new);
        ids.insert(start_subset.clone(), start_new);
        let mut frontier = vec![(start_subset, start_new)];

        while !frontier.is_empty() {
            // the expansions are pure: compute the level in parallel, then
            // number the new subsets in level order on this thread.
            let expansions: Vec<_> = frontier
                .par_iter()
                .map(|(subset, _)| expand_subset(fst, subset))
                .collect();
            let mut next = Vec::new();
            for ((_, state), (final_weight, transitions)) in frontier.iter().zip(expansions) {
                if let Some(w) = final_weight {
                    result.set_final(*state, w);
                }
                for ((ilabel, olabel), subset, weight) in transitions {
                    let target = match ids.get(&subset) {
                        Some(&t) => t,
                        None => {
                            let t = result.add_state();
                            ids.insert(subset.clone(), t);
                            next.push((subset, t));
                            t
                        }
                    };
                    result.add_arc(*state, Arc::new(ilabel, olabel, weight, target));
                }
            }
            frontier = next;
        }
        Ok(numbered_as_determinize(&result))
    })();
    crate::utils::with_symbols(fst, result)
}

/// Returns `m`, a machine built by the subset construction in breadth-first
/// level order, with its states numbered as the sequential
/// [`determinize`](crate::algorithms::determinize()) numbers them: in the
/// order a depth-first expansion discovers them, popping the most recently
/// discovered state and discovering a state's targets in arc order. Both
/// constructions give every state its arcs in the same order (the order of
/// the subset step's label pairs), so this is the sequential machine, state
/// for state.
#[cfg(feature = "parallel")]
fn numbered_as_determinize<W: Semiring, M: MutableFst<W> + Default>(m: &M) -> M {
    let mut out = M::default();
    let Some(start) = m.start() else {
        return out;
    };
    let mut id = vec![StateId::MAX; m.num_states()];
    let mut order = vec![start];
    id[start as usize] = 0;
    let mut stack = vec![start];
    while let Some(p) = stack.pop() {
        for a in m.arcs(p) {
            let t = a.nextstate as usize;
            if id[t] == StateId::MAX {
                id[t] = order.len() as StateId;
                order.push(a.nextstate);
                stack.push(a.nextstate);
            }
        }
    }
    for _ in 0..order.len() {
        out.add_state();
    }
    out.set_start(0);
    for (i, &p) in order.iter().enumerate() {
        let q = i as StateId;
        if let Some(w) = m.final_weight(p) {
            out.set_final(q, w.clone());
        }
        for a in m.arcs(p) {
            out.add_arc(
                q,
                Arc::new(a.ilabel, a.olabel, a.weight, id[a.nextstate as usize]),
            );
        }
    }
    out
}

/// Non-parallel fallback for determinize_parallel
#[cfg(not(feature = "parallel"))]
pub fn determinize_parallel<W, F, M>(fst: &F) -> Result<M>
where
    W: crate::semiring::DivisibleSemiring + std::hash::Hash + Eq + Ord + Send + Sync,
    F: Fst<W> + Sync,
    M: MutableFst<W> + Default + Send,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> { crate::algorithms::determinize(fst) })();
    crate::utils::with_symbols(fst, result)
}

/// Minimizes a deterministic weighted machine as
/// [`minimize_hopcroft`](crate::algorithms::minimize_hopcroft) does, computing
/// each round of the partition refinement in parallel.
///
/// The machine is trimmed and its weights pushed toward the start state, and
/// weights are compared after rounding to a grid of step $`10^{-6}`$, as in
/// `minimize_hopcroft`; the refinement is that of
/// [`merge_equivalent_states_parallel`]. The partition reached is the one
/// `minimize_hopcroft` reaches, so the two results have the same number of
/// states, and for a deterministic acceptor that number is minimal.
///
/// # Complexity
///
/// The pushing as for `minimize_hopcroft`, then $`O(r (n + m))`$ work for
/// `r` rounds (at most `n`), `n` states and `m` arcs, spread over the rayon
/// pool within each round.
///
/// # Errors
///
/// As for [`minimize_hopcroft`](crate::algorithms::minimize_hopcroft).
#[cfg(feature = "parallel")]
pub fn minimize_parallel<W, F, M>(fst: &F) -> Result<M>
where
    W: crate::semiring::DivisibleSemiring + std::hash::Hash + Eq + Send + Sync,
    F: Fst<W> + Sync,
    M: MutableFst<W> + Default + Send,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        let Some((pushed, total)) =
            crate::algorithms::minimize_hopcroft::push_for_minimization(fst, "minimize_parallel")?
        else {
            return Ok(M::default());
        };
        let delta = crate::algorithms::minimize_hopcroft::MINIMIZE_DELTA;
        let mut result: M = refine_parallel(&pushed, |w: &W| w.quantize(delta));
        if let Some(start) = result.start() {
            crate::algorithms::push::place_start_weight(&mut result, start, total);
        }
        Ok(result)
    })();
    crate::utils::with_symbols(fst, result)
}

/// Merges the equivalent states of a machine with its weights as they
/// stand, as
/// [`merge_equivalent_states`](crate::algorithms::merge_equivalent_states)
/// does, computing each round of the partition refinement in parallel.
///
/// Two states are equivalent when they have the same final weight and, for
/// each arc, an arc with the same labels and weight into an equivalent
/// state; weights are compared exactly. The rounds of Moore's refinement
/// compute every state's signature (its block, final weight, and arcs with
/// target blocks) in parallel and number the signatures in state order, so
/// the result is the same for any number of threads. The partition reached
/// is the coarsest, the one `merge_equivalent_states` computes. The result
/// is minimal only for a deterministic machine with pushed weights; for
/// minimization use [`minimize_parallel`].
///
/// # Complexity
///
/// $`O(r (n + m))`$ work for `r` rounds (at most `n`), `n` states and `m`
/// arcs, spread over the rayon pool within each round.
///
/// # Errors
///
/// None at present; the `Result` is kept for the shared signature with the
/// minimizations.
#[cfg(feature = "parallel")]
pub fn merge_equivalent_states_parallel<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring + std::hash::Hash + Eq + Send + Sync,
    F: Fst<W> + Sync,
    M: MutableFst<W> + Default + Send,
{
    crate::utils::with_symbols(fst, Ok(refine_parallel(fst, W::clone)))
}

/// Moore's partition refinement in parallel rounds: two states stay in one
/// block while they agree on `key` of their final weight and on the
/// multiset of (input label, output label, `key` of the weight, target
/// block) of their arcs. Each round computes every state's signature in
/// parallel and numbers the signatures in state order, so the result does
/// not depend on the thread count. The partition reached is the coarsest
/// one, as Hopcroft's algorithm finds. The result has one state per block,
/// with a representative's final weight and arcs.
#[cfg(feature = "parallel")]
fn refine_parallel<W, F, M>(fst: &F, key: impl Fn(&W) -> W + Sync) -> M
where
    W: Semiring + std::hash::Hash + Eq + Send + Sync,
    F: Fst<W> + Sync,
    M: MutableFst<W> + Default + Send,
{
    use std::hash::Hasher;

    let n = fst.num_states();
    let mut result = M::default();
    if n == 0 {
        return result;
    }
    let hash_of = |w: &W| {
        let mut h = rustc_hash::FxHasher::default();
        w.hash(&mut h);
        h.finish()
    };
    let arcs: Vec<Vec<Arc<W>>> = (0..n as StateId)
        .into_par_iter()
        .map(|q| fst.arcs(q).collect())
        .collect();

    // the weights as compared: `key` of each arc's and final weight
    let keys: Vec<Vec<W>> = arcs
        .par_iter()
        .map(|a| a.iter().map(|a| key(&a.weight)).collect())
        .collect();
    let finals: Vec<Option<W>> = (0..n as StateId)
        .map(|q| fst.final_weight(q).map(&key))
        .collect();
    let mut block: Vec<usize> = {
        let mut ids: FxHashMap<Option<&W>, usize> = FxHashMap::default();
        finals
            .iter()
            .map(|f| {
                let l = ids.len();
                *ids.entry(f.as_ref()).or_insert(l)
            })
            .collect()
    };
    let mut num_blocks = block.iter().max().map_or(0, |m| m + 1);
    loop {
        type Sig<'a, W> = (usize, Vec<(u32, u32, u64, usize, &'a W)>);
        let sigs: Vec<Sig<'_, W>> = (0..n)
            .into_par_iter()
            .map(|q| {
                let mut v: Vec<_> = arcs[q]
                    .iter()
                    .zip(&keys[q])
                    .map(|(a, k)| {
                        (
                            a.ilabel,
                            a.olabel,
                            hash_of(k),
                            block[a.nextstate as usize],
                            k,
                        )
                    })
                    .collect();
                v.sort_by_key(|x| (x.0, x.1, x.2, x.3));
                (block[q], v)
            })
            .collect();
        let mut ids: FxHashMap<&Sig<'_, W>, usize> = FxHashMap::default();
        let next: Vec<usize> = sigs
            .iter()
            .map(|sg| {
                let l = ids.len();
                *ids.entry(sg).or_insert(l)
            })
            .collect();
        let count = ids.len();
        drop(ids);
        block = next;
        if count == num_blocks {
            break;
        }
        num_blocks = count;
    }

    // one state per block, with a representative's final weight and arcs.
    let mut rep = vec![None; num_blocks];
    for (q, &b) in block.iter().enumerate() {
        if rep[b].is_none() {
            rep[b] = Some(q as StateId);
        }
    }
    for _ in 0..num_blocks {
        result.add_state();
    }
    if let Some(start) = fst.start() {
        result.set_start(block[start as usize] as StateId);
    }
    for (b, r) in rep.iter().enumerate() {
        let r = r.expect("every block has a state");
        if let Some(w) = fst.final_weight(r) {
            result.set_final(b as StateId, w.clone());
        }
        for a in &arcs[r as usize] {
            result.add_arc(
                b as StateId,
                Arc::new(
                    a.ilabel,
                    a.olabel,
                    a.weight.clone(),
                    block[a.nextstate as usize] as StateId,
                ),
            );
        }
    }
    result
}

/// Minimizes a deterministic weighted machine, without the `parallel`
/// feature: [`minimize_hopcroft`](crate::algorithms::minimize_hopcroft), with
/// the same bounds as the parallel form so that code compiles with and
/// without the feature.
#[cfg(not(feature = "parallel"))]
pub fn minimize_parallel<W, F, M>(fst: &F) -> Result<M>
where
    W: crate::semiring::DivisibleSemiring + std::hash::Hash + Eq + Send + Sync,
    F: Fst<W> + Sync,
    M: MutableFst<W> + Default + Send,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> { crate::algorithms::minimize_hopcroft(fst) })();
    crate::utils::with_symbols(fst, result)
}

/// Merges the equivalent states of a machine with its weights as they
/// stand, without the `parallel` feature:
/// [`merge_equivalent_states`](crate::algorithms::merge_equivalent_states),
/// with the same bounds as the parallel form so that code compiles with and
/// without the feature.
#[cfg(not(feature = "parallel"))]
pub fn merge_equivalent_states_parallel<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring + std::hash::Hash + Eq + Send + Sync,
    F: Fst<W> + Sync,
    M: MutableFst<W> + Default + Send,
{
    crate::algorithms::merge_equivalent_states(fst)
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
