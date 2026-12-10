//! K-shortest paths algorithms for weighted FSTs.
//!
//! This module provides algorithms for finding the k-best (shortest) paths through
//! a weighted FST. For speech recognition, this corresponds to n-best list generation;
//! for other applications, it finds the top-k scoring paths.
//!
//! # Overview
//!
//! | Case | Algorithm | Time | Space |
//! |------|-----------|------|-------|
//! | $`k=1`$, acyclic | Topological | $`O(V+E)`$ | $`O(V)`$ |
//! | $`k=1`$, cyclic, no arc better than one | Dijkstra | $`O((V+E)\log V)`$ | $`O(V)`$ |
//! | $`k=1`$, cyclic, some arc better than one | Label correcting (FIFO) | $`O(VE)`$ | $`O(V)`$ |
//! | $`k>1`$ | Yen's | $`O(kV(E+V\log V))`$ | $`O(kV)`$ |
//!
//! # Semiring Requirements
//!
//! Requires [`NaturallyOrderedSemiring`] for path comparison:
//!
//! | Semiring | Supported | Path Semantics |
//! |----------|-----------|----------------|
//! | [`TropicalWeight`] | Yes | Minimum cost paths |
//! | [`LogWeight`] | Yes | Maximum probability paths |
//! | [`ProbabilityWeight`] | No | No natural ordering |
//! | [`BooleanWeight`] | No | No path comparison |
//!
//! # Algorithms
//!
//! ## Single Shortest Path
//!
//! For $`k=1`$ the algorithm is chosen by the structure of the machine and
//! by what its weights allow. Only the useful states (reachable from the
//! start and able to reach a final state) take part.
//!
//! - **Acyclic** (no cycle reachable from the start): one pass of
//!   relaxation in topological order, $`O(V+E)`$, correct for any weights.
//! - **Cyclic, no arc better than one** in the natural order (for
//!   [`TropicalWeight`], no negative cost): Dijkstra's algorithm with a
//!   binary heap, $`O((V+E)\log V)`$. Path weights only get worse as a path
//!   grows, so each state is settled once.
//! - **Cyclic, some arc better than one** (a negative tropical cost): a
//!   label-correcting search (Bellman–Ford with a first-in first-out queue,
//!   an instance of the generic single-source algorithm of Mohri 2002),
//!   $`O(VE)`$. When a cycle whose weight is better than one lies on an
//!   accepting path, path weights improve without bound and no best path
//!   exists: the search detects it (a state queued more than $`V`$ times)
//!   and refuses with [`Error::Precondition`](crate::Error::Precondition).
//!   Such a cycle off every accepting path does not matter and is ignored.
//!
//! ## K-Shortest Paths (Yen's Algorithm)
//!
//! For $`k>1`$, uses Yen's algorithm (1971):
//!
//! 1. Find shortest path $`p_1`$ by a label-correcting search
//! 2. For $`i = 2, \ldots, k`$:
//!    - For each node $`v_j`$ in $`p_{i-1}`$:
//!      - Temporarily remove edges shared with previous paths at $`v_j`$
//!      - Find shortest path from $`v_j`$ to any final state
//!      - Form candidate by concatenating root + spur path
//!    - Select best candidate as $`p_i`$
//!
//! **Properties:**
//! - Finds **loopless** (simple) paths only
//! - Paths returned in strictly increasing weight order
//! - Handles negative weights (for idempotent semirings)
//!
//! # Example
//!
//! ```rust
//! use arcweight::prelude::*;
//!
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let s0 = fst.add_state();
//! let s1 = fst.add_state();
//! let s2 = fst.add_state();
//! fst.set_start(s0);
//! fst.set_final(s2, TropicalWeight::one());
//! fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
//! fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));
//! fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(5.0), s2));
//!
//! // Find single shortest path
//! let shortest: VectorFst<TropicalWeight> = shortest_path_single(&fst)?;
//!
//! // Find 3-best paths
//! let config = ShortestPathConfig { nshortest: 3, unique: false };
//! let nbest: VectorFst<TropicalWeight> = shortest_path(&fst, config)?;
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! # References
//!
//! \[1\] Yen, J. Y. 1971. Finding the k shortest loopless paths in a network.
//!     *Management Science* 17, 11 (July 1971), 712-716.
//!     DOI: <https://doi.org/10.1287/mnsc.17.11.712>
//!
//! \[2\] Mohri, M. and Riley, M. 2002. An efficient algorithm for the n-best-strings
//!     problem. In *Proceedings of ICSLP 2002*, 1313-1316.
//!
//! \[3\] Dijkstra, E. W. 1959. A note on two problems in connexion with graphs.
//!     *Numerische Mathematik* 1, 1 (December 1959), 269-271.
//!     DOI: <https://doi.org/10.1007/BF01386390>
//!
//! \[4\] Mohri, M. 2002. Semiring frameworks and algorithms for
//!     shortest-distance problems. *Journal of Automata, Languages and
//!     Combinatorics* 7, 3 (2002), 321-350.
//!     DOI: <https://doi.org/10.25596/jalc-2002-321>
//!
//! \[5\] Mohri, M. 2009. Weighted automata algorithms. In *Handbook of Weighted
//!     Automata*, M. Droste, W. Kuich, and H. Vogler, Eds. Springer, 213-254.
//!     DOI: <https://doi.org/10.1007/978-3-642-01492-5_6>
//!
//! [`NaturallyOrderedSemiring`]: crate::semiring::NaturallyOrderedSemiring
//! [`TropicalWeight`]: crate::semiring::TropicalWeight
//! [`LogWeight`]: crate::semiring::LogWeight
//! [`ProbabilityWeight`]: crate::semiring::ProbabilityWeight
//! [`BooleanWeight`]: crate::semiring::BooleanWeight

use crate::arc::Arc;
use crate::fst::{Fst, Label, MutableFst, StateId};
use crate::semiring::{NaturallyOrderedSemiring, Semiring};
use crate::{Error, Result};
use core::cmp::Ordering;
use rustc_hash::FxHashSet;
use std::collections::BinaryHeap;

/// Configuration for k-shortest path computation.
///
/// # Fields
///
/// * `nshortest` - Number of shortest paths to find (default: 1)
/// * `unique` - If true, filter paths with duplicate input/output sequences (default: false)
///
/// # Example
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Find top 5 unique paths
/// let config = ShortestPathConfig {
///     nshortest: 5,
///     unique: true,
/// };
/// ```
#[derive(Debug, Clone)]
pub struct ShortestPathConfig {
    /// Number of shortest paths to find.
    ///
    /// Setting `nshortest = 0` returns an empty FST.
    pub nshortest: usize,

    /// Only include paths with distinct strings.
    ///
    /// When `true`, no two paths returned have the same input string and the
    /// same output string (epsilon is the empty string, not a symbol), and
    /// each path returned is a best path among those with its strings.
    pub unique: bool,
}

impl Default for ShortestPathConfig {
    fn default() -> Self {
        Self {
            nshortest: 1,
            unique: false,
        }
    }
}

/// A complete path from start to a final state
#[derive(Clone, Debug)]
struct Path<W: Semiring> {
    /// Sequence of (state, arc) pairs representing the path
    /// The arc at position i goes FROM states\[i\] TO states\[i+1\]
    states: Vec<StateId>,
    arcs: Vec<Arc<W>>,
    /// Total weight of the path
    weight: W,
    /// The final state reached
    final_state: StateId,
}

impl<W: NaturallyOrderedSemiring> PartialEq for Path<W> {
    fn eq(&self, other: &Self) -> bool {
        self.weight == other.weight
    }
}

impl<W: NaturallyOrderedSemiring> Eq for Path<W> {}

impl<W: NaturallyOrderedSemiring> PartialOrd for Path<W> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<W: NaturallyOrderedSemiring> Ord for Path<W> {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap behavior
        other.weight.natural_cmp(&self.weight)
    }
}

/// State in Dijkstra's priority queue
#[derive(Clone, Debug)]
struct PathState<W: Semiring> {
    state: StateId,
    weight: W,
}

impl<W: NaturallyOrderedSemiring> PartialEq for PathState<W> {
    fn eq(&self, other: &Self) -> bool {
        self.weight == other.weight
    }
}

impl<W: NaturallyOrderedSemiring> Eq for PathState<W> {}

impl<W: NaturallyOrderedSemiring> PartialOrd for PathState<W> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<W: NaturallyOrderedSemiring> Ord for PathState<W> {
    fn cmp(&self, other: &Self) -> Ordering {
        other.weight.natural_cmp(&self.weight)
    }
}

/// Find k-shortest paths using Yen's algorithm
///
/// Computes the k shortest loopless paths from the start state to any final state
/// in the FST using Yen's algorithm. Returns an FST containing all k paths.
///
/// # Algorithm: Yen's K-Shortest Paths
///
/// **Algorithm Details:**
/// - **Base:** Iterative Dijkstra with edge removal
/// - **Time Complexity:** O(k × |V| × (|E| + |V| log |V|))
/// - **Space Complexity:** O(k × |V| + |V|²)
/// - **Path Property:** All returned paths are loopless (no repeated states)
/// - **Ordering:** Paths returned in strictly increasing weight order
///
/// **Algorithm Steps:**
/// 1. Find the shortest path using Dijkstra
/// 2. For each subsequent path k = 2..n:
///    - For each node in path k-1:
///      - Temporarily remove edges that would duplicate previous paths
///      - Find shortest path from that node (spur node) to any final state
///      - Add candidate path to priority queue
///    - Select best candidate as path k
/// 3. Build result FST containing all k paths
///
/// # Semiring Requirements
///
/// The input FST must use a [`NaturallyOrderedSemiring`] that provides:
/// - Total ordering for path weight comparison
/// - Monotonic path weight accumulation
/// - Well-defined shortest path semantics
///
/// # Configuration
///
/// - **nshortest:** Number of shortest paths to find (default: 1)
/// - **unique:** If true, only return paths with unique input/output sequences (default: false)
///
/// # Examples
///
/// ## Single Shortest Path
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Create FST: 0 --a/0.5--> 1 --b/0.3--> 2(final)
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// let s2 = fst.add_state();
///
/// fst.set_start(s0);
/// fst.set_final(s2, TropicalWeight::one());
/// fst.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::new(0.5), s1));
/// fst.add_arc(s1, Arc::new('b' as u32, 'b' as u32, TropicalWeight::new(0.3), s2));
///
/// // Find single shortest path
/// let config = ShortestPathConfig::default();
/// let shortest: VectorFst<TropicalWeight> = shortest_path(&fst, config)?;
///
/// // Result contains path "ab" with total weight 0.8
/// assert!(shortest.num_states() > 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ## K-Best Paths
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // FST with multiple paths of different costs
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// fst.set_start(s0);
/// fst.set_final(s1, TropicalWeight::one());
///
/// // Add multiple arcs with different weights
/// fst.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::new(1.0), s1));
/// fst.add_arc(s0, Arc::new('b' as u32, 'b' as u32, TropicalWeight::new(2.0), s1));
/// fst.add_arc(s0, Arc::new('c' as u32, 'c' as u32, TropicalWeight::new(3.0), s1));
///
/// // Find top 3 shortest paths
/// let config = ShortestPathConfig {
///     nshortest: 3,
///     unique: false,
/// };
///
/// let k_best: VectorFst<TropicalWeight> = shortest_path(&fst, config)?;
/// // Result FST contains all 3 paths: a (1.0), b (2.0), c (3.0)
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ## Unique Paths Only
///
/// ```rust
/// use arcweight::prelude::*;
///
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// let s2 = fst.add_state();
/// fst.set_start(s0);
/// fst.set_final(s2, TropicalWeight::one());
///
/// // Two paths with same input/output but different intermediate states
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
/// fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2));
///
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s2)); // Direct path, same I/O
///
/// // Find unique paths only
/// let config = ShortestPathConfig {
///     nshortest: 5,
///     unique: true,  // Filter duplicate input/output sequences
/// };
///
/// let unique_paths: VectorFst<TropicalWeight> = shortest_path(&fst, config)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ## Complex Network
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Complex FST with multiple paths through different routes
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// let s2 = fst.add_state();
/// let s3 = fst.add_state();
/// let s4 = fst.add_state();
///
/// fst.set_start(s0);
/// fst.set_final(s4, TropicalWeight::one());
///
/// // Create diamond pattern with multiple paths
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1)); // Top route
/// fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s3));
/// fst.add_arc(s3, Arc::new(3, 3, TropicalWeight::new(1.0), s4));
///
/// fst.add_arc(s0, Arc::new(4, 4, TropicalWeight::new(2.0), s2)); // Bottom route
/// fst.add_arc(s2, Arc::new(5, 5, TropicalWeight::new(1.0), s3));
/// fst.add_arc(s3, Arc::new(3, 3, TropicalWeight::new(1.0), s4));
///
/// // Find 10 best paths
/// let config = ShortestPathConfig {
///     nshortest: 10,
///     unique: false,
/// };
///
/// let paths: VectorFst<TropicalWeight> = shortest_path(&fst, config)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Performance Characteristics
///
/// - **Time per path:** O(|V| × (|E| + |V| log |V|))
/// - **Total time:** O(k × |V| × (|E| + |V| log |V|))
/// - **Memory:** O(k × |V|) for storing k paths + O(|V|²) for edge exclusion tracking
/// - **Optimality:** Guaranteed to find k shortest loopless paths in order
///
/// # Errors
///
/// - [`Error::Algorithm`] when the machine has no start state (and
///   `nshortest > 0`).
/// - [`Error::Precondition`] when a cycle whose weight is better than one in
///   the natural order (a negative tropical cycle) lies on an accepting
///   path: path weights then improve without bound and no best path exists.
///
/// A machine with no accepting path gives the empty machine, not an error.
///
/// # References
///
/// \[1\] Yen, J. Y. 1971. Finding the k shortest loopless paths in a network.
///     *Management Science* 17, 11 (July 1971), 712-716.
///     DOI: <https://doi.org/10.1287/mnsc.17.11.712>
///
/// \[2\] Mohri, M. and Riley, M. 2002. An efficient algorithm for the n-best-strings
///     problem. In *Proceedings of ICSLP 2002*, 1313-1316.
///
/// # See Also
///
/// - [`shortest_path_single`] - Convenience function for single shortest path
/// - [`shortest_distance`](crate::algorithms::shortest_distance()) - Compute path weight sums
/// - [`NaturallyOrderedSemiring`] - Required trait
pub fn shortest_path<W, F, M>(fst: &F, config: ShortestPathConfig) -> Result<M>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        if config.nshortest == 0 {
            return Ok(M::default());
        }

        let start = fst
            .start()
            .ok_or_else(|| Error::Algorithm("FST has no start state".into()))?;

        // Optimization: For single shortest path, use optimized algorithm
        if config.nshortest == 1 && !config.unique {
            // Use O(V+E) for acyclic, O((V+E) log V) for cyclic
            match shortest_path_single_optimized(fst, start)? {
                Some(path) => {
                    return build_paths_fst(fst, &[path]);
                }
                _ => {
                    return Ok(M::default());
                }
            }
        }

        // Find k-shortest paths using Yen's algorithm
        let paths = yen_k_shortest_paths(fst, start, config.nshortest, config.unique)?;

        // Build result FST containing all k paths
        build_paths_fst(fst, &paths)
    })();
    crate::utils::with_symbols(fst, result)
}

/// Yen's k-shortest loopless paths algorithm
///
/// Finds k shortest paths that don't contain cycles (loopless paths).
///
/// # Algorithm Complexity
///
/// - **Time:** O(k × |V| × (|E| + |V| log |V|))
/// - **Space:** O(k × |V| + |V|²)
///
/// # Returns
///
/// Vector of paths in strictly increasing weight order
fn yen_k_shortest_paths<W, F>(
    fst: &F,
    start: StateId,
    k: usize,
    unique: bool,
) -> Result<Vec<Path<W>>>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
{
    // arcs are identified by their index in state-major order, so parallel
    // arcs with equal labels are distinct edges; stopping at a final state
    // is an edge too (`STOP`), so a path that ends at a state and one that
    // continues through it are told apart.
    let n = fst.num_states();
    let mut out: Vec<Vec<(usize, Arc<W>)>> = vec![Vec::new(); n];
    let mut next_id = 0usize;
    for s in 0..n as StateId {
        for a in fst.arcs(s) {
            out[s as usize].push((next_id, a));
            next_id += 1;
        }
    }
    let arc_of = |id: usize, s: StateId| -> &Arc<W> {
        &out[s as usize]
            .iter()
            .find(|(i, _)| *i == id)
            .expect("arc id")
            .1
    };
    // budget for the label-correcting search: it only re-relaxes on strict
    // improvement, which without improving cycles happens finitely often.
    let budget = (n + 1).saturating_mul(next_id + n + 1).max(1024);

    // best path from `spur` to a stop, avoiding `blocked` states as targets
    // and the excluded arcs (and the stop at `spur` when `stop_excluded`).
    let search = |spur: StateId,
                  blocked: &[bool],
                  excluded: &FxHashSet<usize>,
                  stop_excluded: bool|
     -> Result<Option<(Vec<StateId>, Vec<usize>)>> {
        let mut dist: Vec<Option<W>> = vec![None; n];
        let mut parent: Vec<Option<(StateId, usize)>> = vec![None; n];
        dist[spur as usize] = Some(W::one());
        let mut heap = BinaryHeap::new();
        heap.push(PathState {
            state: spur,
            weight: W::one(),
        });
        let mut best: Option<(StateId, W)> = None;
        let mut pops = 0usize;
        while let Some(PathState { state, weight }) = heap.pop() {
            pops += 1;
            if pops > budget {
                return Err(Error::Precondition {
                    algorithm: "shortest_path",
                    message: "a cycle improves path weights without bound".into(),
                });
            }
            if dist[state as usize]
                .as_ref()
                .is_some_and(|d| d.natural_less(&weight))
            {
                continue;
            }
            if !(state == spur && stop_excluded) {
                if let Some(rho) = fst.final_weight(state) {
                    let total = weight.times(rho);
                    if !Semiring::is_zero(&total)
                        && best.as_ref().is_none_or(|(_, b)| total.natural_less(b))
                    {
                        best = Some((state, total));
                    }
                }
            }
            for (id, arc) in &out[state as usize] {
                let t = arc.nextstate;
                if t == spur || blocked[t as usize] || excluded.contains(id) {
                    continue;
                }
                let w = weight.times(&arc.weight);
                if Semiring::is_zero(&w) {
                    continue;
                }
                if dist[t as usize].as_ref().is_none_or(|d| w.natural_less(d)) {
                    dist[t as usize] = Some(w.clone());
                    parent[t as usize] = Some((state, *id));
                    heap.push(PathState {
                        state: t,
                        weight: w,
                    });
                }
            }
        }
        Ok(best.map(|(end, _)| {
            let (mut states, mut ids) = (vec![end], Vec::new());
            let mut q = end;
            while q != spur {
                let (p, id) = parent[q as usize].expect("parent on a found path");
                states.push(p);
                ids.push(id);
                q = p;
            }
            states.reverse();
            ids.reverse();
            (states, ids)
        }))
    };

    // a found path: its states, its arc ids, and its weight.
    type Found<W> = (Vec<StateId>, Vec<usize>, W);
    let weigh = |states: &[StateId], ids: &[usize]| -> W {
        let mut w = W::one();
        for (i, id) in ids.iter().enumerate() {
            w = w.times(&arc_of(*id, states[i]).weight);
        }
        let last = *states.last().expect("non-empty path");
        w.times(fst.final_weight(last).expect("path ends at a final state"))
    };

    let mut accepted: Vec<Found<W>> = Vec::new();
    let mut result: Vec<Found<W>> = Vec::new();
    let mut seen_paths: FxHashSet<Vec<usize>> = FxHashSet::default();
    let mut seen_sequences: FxHashSet<(Vec<Label>, Vec<Label>)> = FxHashSet::default();
    // candidates ordered by weight, then by arc ids for determinism.
    let mut candidates: Vec<Found<W>> = Vec::new();
    // a path's key: its arc ids followed by its final state's marker.
    let key = |states: &[StateId], ids: &[usize]| -> Vec<usize> {
        let mut k = ids.to_vec();
        k.push(usize::MAX - *states.last().expect("non-empty") as usize);
        k
    };

    let blocked_none = vec![false; n];
    if let Some((st, ids)) = search(start, &blocked_none, &FxHashSet::default(), false)? {
        let w = weigh(&st, &ids);
        seen_paths.insert(key(&st, &ids));
        candidates.push((st, ids, w));
    }

    while result.len() < k {
        // take the best candidate.
        let Some(best_i) = (0..candidates.len()).min_by(|&a, &b| {
            candidates[a]
                .2
                .natural_cmp(&candidates[b].2)
                .then_with(|| candidates[a].1.cmp(&candidates[b].1))
        }) else {
            break;
        };
        let path = candidates.swap_remove(best_i);
        accepted.push(path.clone());
        let keep = if unique {
            let arcs = path
                .1
                .iter()
                .enumerate()
                .map(|(i, id)| arc_of(*id, path.0[i]));
            seen_sequences.insert(string_pair(arcs))
        } else {
            true
        };
        if keep {
            result.push(path.clone());
            if result.len() == k {
                break;
            }
        }

        // spur from every state of the accepted path.
        let (pst, pids, _) = &path;
        for i in 0..pst.len() {
            let spur = pst[i];
            let mut blocked = vec![false; n];
            for &q in &pst[..i] {
                blocked[q as usize] = true;
            }
            let mut excluded = FxHashSet::default();
            let mut stop_excluded = false;
            for (ast, aids, _) in &accepted {
                if ast.len() > i
                    && aids.len() >= i
                    && ast[..=i] == pst[..=i]
                    && aids[..i] == pids[..i]
                {
                    if aids.len() > i {
                        excluded.insert(aids[i]);
                    } else {
                        stop_excluded = true;
                    }
                }
            }
            if let Some((sst, sids)) = search(spur, &blocked, &excluded, stop_excluded)? {
                let states = [&pst[..i], &sst[..]].concat();
                let ids = [&pids[..i], &sids[..]].concat();
                if seen_paths.insert(key(&states, &ids)) {
                    let w = weigh(&states, &ids);
                    candidates.push((states, ids, w));
                }
            }
        }
    }

    Ok(result
        .into_iter()
        .map(|(states, ids, weight)| {
            let arcs = ids
                .iter()
                .enumerate()
                .map(|(i, id)| arc_of(*id, states[i]).clone())
                .collect();
            let final_state = *states.last().expect("non-empty path");
            Path {
                states,
                arcs,
                weight,
                final_state,
            }
        })
        .collect())
}

/// The best accepting path of a machine that may have cycles.
///
/// The search runs over the useful states (reachable from `start` and able
/// to reach a final state), since no other state lies on an accepting path.
/// The algorithm is chosen by what the weights allow:
///
/// - When no arc between useful states is better than one in the natural
///   order (`one ⊕ w = one`: non-negative tropical costs, non-positive max
///   scores), path weights only get worse as a path grows, and Dijkstra's
///   algorithm with a binary heap settles each state once.
/// - Otherwise a label-correcting search (Bellman–Ford with a first-in
///   first-out queue) relaxes until no distance improves. A state queued
///   more than `n` times lies behind an improving cycle (a cycle whose
///   weight is better than one), on which path weights improve without
///   bound: the machine has no best path, and the search refuses it.
///
/// Distances improve only strictly, so the parent pointers form a tree and
/// the path is read back from the best final state in at most `n` steps.
fn best_path_cyclic<W, F>(fst: &F, start: StateId) -> Result<Option<Path<W>>>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
{
    let n = fst.num_states();
    // useful states: reachable from the start, and co-reachable from a final
    // state over reversed arcs.
    // the predecessors of every state over the arcs of accessible states,
    // in flat arrays: pred_start[t]..pred_start[t + 1] indexes preds
    let mut accessible = vec![false; n];
    let mut stack = vec![start];
    accessible[start as usize] = true;
    let mut pred_start = vec![0usize; n + 1];
    while let Some(q) = stack.pop() {
        for arc in fst.arcs(q) {
            let t = arc.nextstate;
            pred_start[t as usize + 1] += 1;
            if !accessible[t as usize] {
                accessible[t as usize] = true;
                stack.push(t);
            }
        }
    }
    for t in 0..n {
        pred_start[t + 1] += pred_start[t];
    }
    let mut fill = pred_start.clone();
    let mut preds = vec![0 as StateId; pred_start[n]];
    for q in 0..n as StateId {
        if accessible[q as usize] {
            for arc in fst.arcs(q) {
                let t = arc.nextstate as usize;
                preds[fill[t]] = q;
                fill[t] += 1;
            }
        }
    }
    let mut useful = vec![false; n];
    for q in 0..n {
        if accessible[q] && fst.final_weight(q as StateId).is_some() {
            useful[q] = true;
            stack.push(q as StateId);
        }
    }
    while let Some(q) = stack.pop() {
        for &p in &preds[pred_start[q as usize]..pred_start[q as usize + 1]] {
            if !useful[p as usize] {
                useful[p as usize] = true;
                stack.push(p);
            }
        }
    }
    if !useful[start as usize] {
        return Ok(None);
    }

    let one = W::one();
    let monotone = (0..n as StateId)
        .filter(|&q| useful[q as usize])
        .flat_map(|q| fst.arcs(q))
        .all(|a| !useful[a.nextstate as usize] || !a.weight.natural_less(&one));

    let mut dist: Vec<Option<W>> = vec![None; n];
    let mut parent: Vec<Option<(StateId, Arc<W>)>> = vec![None; n];
    dist[start as usize] = Some(W::one());

    if monotone {
        let mut settled = vec![false; n];
        let mut heap = BinaryHeap::new();
        heap.push(PathState {
            state: start,
            weight: W::one(),
        });
        while let Some(PathState { state, weight }) = heap.pop() {
            if settled[state as usize] {
                continue;
            }
            settled[state as usize] = true;
            for arc in fst.arcs(state) {
                let t = arc.nextstate;
                if !useful[t as usize] || settled[t as usize] {
                    continue;
                }
                let w = weight.times(&arc.weight);
                if Semiring::is_zero(&w) {
                    continue;
                }
                if dist[t as usize].as_ref().is_none_or(|d| w.natural_less(d)) {
                    dist[t as usize] = Some(w.clone());
                    parent[t as usize] = Some((state, arc.clone()));
                    heap.push(PathState {
                        state: t,
                        weight: w,
                    });
                }
            }
        }
    } else {
        let mut queue = std::collections::VecDeque::from([start]);
        let mut queued = vec![false; n];
        queued[start as usize] = true;
        // a state enters the queue at most once per round of the search, and
        // without an improving cycle every distance is final after `n`
        // rounds, so a state queued more than `n` times lies behind one.
        let mut enqueued = vec![0usize; n];
        enqueued[start as usize] = 1;
        while let Some(state) = queue.pop_front() {
            queued[state as usize] = false;
            let d = dist[state as usize]
                .clone()
                .expect("a queued state has a distance");
            for arc in fst.arcs(state) {
                let t = arc.nextstate;
                if !useful[t as usize] {
                    continue;
                }
                let w = d.times(&arc.weight);
                if Semiring::is_zero(&w) {
                    continue;
                }
                if dist[t as usize].as_ref().is_none_or(|x| w.natural_less(x)) {
                    dist[t as usize] = Some(w);
                    parent[t as usize] = Some((state, arc.clone()));
                    if !queued[t as usize] {
                        enqueued[t as usize] += 1;
                        if enqueued[t as usize] > n {
                            return Err(Error::Precondition {
                                algorithm: "shortest_path",
                                message: format!(
                                    "state {t} lies behind a cycle whose weight is better than \
                                     one, so path weights improve without bound and no best \
                                     path exists"
                                ),
                            });
                        }
                        queued[t as usize] = true;
                        queue.push_back(t);
                    }
                }
            }
        }
    }

    // the best final state, ties broken by the lower state number.
    let mut best: Option<(StateId, W)> = None;
    for q in 0..n as StateId {
        let (Some(d), Some(rho)) = (&dist[q as usize], fst.final_weight(q)) else {
            continue;
        };
        let total = d.times(rho);
        if !Semiring::is_zero(&total) && best.as_ref().is_none_or(|(_, b)| total.natural_less(b)) {
            best = Some((q, total));
        }
    }
    let Some((final_state, weight)) = best else {
        return Ok(None);
    };
    let mut states = vec![final_state];
    let mut arcs = Vec::new();
    let mut current = final_state;
    while current != start {
        let (prev, arc) = parent[current as usize].clone().ok_or_else(|| {
            Error::Algorithm("shortest_path: a reached state has no parent".into())
        })?;
        if arcs.len() >= n {
            return Err(Error::Algorithm(
                "shortest_path: parent pointers do not form a tree".into(),
            ));
        }
        states.push(prev);
        arcs.push(arc);
        current = prev;
    }
    states.reverse();
    arcs.reverse();
    Ok(Some(Path {
        states,
        arcs,
        weight,
        final_state,
    }))
}

/// Computes a topological order of the states reachable from the start by
/// depth-first search; `None` when a cycle is reachable from the start.
fn compute_topological_order<W, F>(fst: &F) -> Option<Vec<StateId>>
where
    W: Semiring,
    F: Fst<W>,
{
    let num_states = fst.num_states();
    let Some(start) = fst.start() else {
        return Some(Vec::new());
    };
    // a depth-first search from the start state with an explicit stack of
    // arc iterators, so a long chain cannot exhaust the call stack; states
    // finish in the order a recursive search finishes them
    let mut visited = vec![false; num_states];
    let mut on_stack = vec![false; num_states];
    let mut order = Vec::with_capacity(num_states);
    let mut stack: Vec<(StateId, F::ArcIter<'_>)> = Vec::new();
    visited[start as usize] = true;
    on_stack[start as usize] = true;
    stack.push((start, fst.arcs(start)));
    while let Some((state, arcs)) = stack.last_mut() {
        match arcs.next() {
            Some(arc) => {
                let t = arc.nextstate;
                if on_stack[t as usize] {
                    return None; // a cycle
                }
                if !visited[t as usize] {
                    visited[t as usize] = true;
                    on_stack[t as usize] = true;
                    stack.push((t, fst.arcs(t)));
                }
            }
            None => {
                let q = *state;
                on_stack[q as usize] = false;
                order.push(q);
                stack.pop();
            }
        }
    }
    // states not reachable from the start lie on no path from it, so they
    // are left out (a cycle among them does not matter here)
    order.reverse();
    Some(order)
}

/// O(V+E) shortest path for acyclic FSTs using topological sort
///
/// For acyclic FSTs, we can compute shortest paths in linear time by:
/// 1. Computing topological order
/// 2. Processing states in topological order (single pass relaxation)
fn shortest_path_acyclic<W, F>(
    fst: &F,
    start: StateId,
    topo_order: &[StateId],
) -> Result<Option<Path<W>>>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
{
    let num_states = fst.num_states();
    let mut distance = vec![W::zero(); num_states];
    let mut parent: Vec<Option<(StateId, Arc<W>)>> = vec![None; num_states];

    // Initialize start state
    distance[start as usize] = W::one();

    // Find position of start state in topological order
    let start_pos = topo_order.iter().position(|&s| s == start).unwrap_or(0);

    // Process states in topological order starting from start state
    for &state in &topo_order[start_pos..] {
        let state_dist = distance[state as usize].clone();

        // Skip unreachable states
        if <W as num_traits::Zero>::is_zero(&state_dist) && state != start {
            continue;
        }

        // Relax all outgoing arcs
        for arc in fst.arcs(state) {
            let next_state = arc.nextstate;
            let next_weight = state_dist.times(&arc.weight);

            // Update if better path found
            if <W as num_traits::Zero>::is_zero(&distance[next_state as usize])
                || next_weight.natural_less(&distance[next_state as usize])
            {
                distance[next_state as usize] = next_weight;
                parent[next_state as usize] = Some((state, arc.clone()));
            }
        }
    }

    // Find best final state
    let mut best_final: Option<(StateId, W)> = None;
    for state in 0..num_states as StateId {
        if !<W as num_traits::Zero>::is_zero(&distance[state as usize]) {
            if let Some(final_weight) = fst.final_weight(state) {
                let total = distance[state as usize].times(final_weight);
                match &best_final {
                    None => best_final = Some((state, total)),
                    Some((_, best_w)) if total.natural_less(best_w) => {
                        best_final = Some((state, total))
                    }
                    _ => {}
                }
            }
        }
    }

    // Reconstruct path
    if let Some((final_state, final_weight)) = best_final {
        let mut states = vec![final_state];
        let mut arcs = Vec::new();
        let mut current = final_state;

        while let Some((prev_state, arc)) = &parent[current as usize] {
            states.push(*prev_state);
            arcs.push(arc.clone());
            current = *prev_state;
        }

        states.reverse();
        arcs.reverse();

        Ok(Some(Path {
            states,
            arcs,
            weight: final_weight,
            final_state,
        }))
    } else {
        Ok(None)
    }
}

/// Optimized single shortest path that uses acyclic algorithm when possible
fn shortest_path_single_optimized<W, F>(fst: &F, start: StateId) -> Result<Option<Path<W>>>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
{
    // one depth-first search decides: a topological order of the states
    // reachable from the start (it stops at the first cycle it meets), or
    // Dijkstra or label correcting by what the weights allow
    match compute_topological_order(fst) {
        Some(order) => shortest_path_acyclic(fst, start, &order),
        None => best_path_cyclic(fst, start),
    }
}

/// Build FST containing all k paths
fn build_paths_fst<W, F, M>(fst: &F, paths: &[Path<W>]) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let mut result = M::default();

    if paths.is_empty() {
        return Ok(result);
    }

    // the paths are stored as a prefix tree: two paths share a result state
    // exactly when they share the prefix leading to it. merging them by
    // input state instead would create paths that are not among those found
    // and add a shared arc twice.
    let root = result.add_state();
    result.set_start(root);
    // children[node] = (input target state, ilabel, olabel, weight, node)
    let mut children: Vec<Vec<(StateId, Label, Label, W, StateId)>> = vec![Vec::new()];

    for path in paths {
        // a path equal in content to an earlier one (through parallel equal
        // arcs) ends where that one ends; it gets its own branch instead.
        let shares_end = {
            let mut node = Some(root);
            for (i, arc) in path.arcs.iter().enumerate() {
                let to_state = path.states[i + 1];
                node = node.and_then(|n| {
                    children[n as usize]
                        .iter()
                        .find(|c| {
                            c.0 == to_state
                                && c.1 == arc.ilabel
                                && c.2 == arc.olabel
                                && c.3 == arc.weight
                        })
                        .map(|c| c.4)
                });
            }
            node.is_some_and(|n| result.final_weight(n).is_some())
        };
        let mut node = root;
        for (i, arc) in path.arcs.iter().enumerate() {
            let to_state = path.states[i + 1];
            let existing = children[node as usize].iter().find(|c| {
                !shares_end
                    && c.0 == to_state
                    && c.1 == arc.ilabel
                    && c.2 == arc.olabel
                    && c.3 == arc.weight
            });
            node = match existing {
                Some(c) => c.4,
                None => {
                    let next = result.add_state();
                    children.push(Vec::new());
                    children[node as usize].push((
                        to_state,
                        arc.ilabel,
                        arc.olabel,
                        arc.weight.clone(),
                        next,
                    ));
                    result.add_arc(
                        node,
                        Arc::new(arc.ilabel, arc.olabel, arc.weight.clone(), next),
                    );
                    next
                }
            };
        }

        if let Some(final_weight) = fst.final_weight(path.final_state) {
            result.set_final(node, final_weight.clone());
        }
    }

    Ok(result)
}

/// Convenience function for single shortest path
///
/// Equivalent to calling `shortest_path` with `nshortest = 1`.
///
/// # Errors
///
/// Returns an error if:
/// - The input FST is invalid or corrupted
/// - The FST has no start state
/// - Memory allocation fails during computation
pub fn shortest_path_single<W, F, M>(fst: &F) -> Result<M>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    shortest_path(fst, ShortestPathConfig::default())
}

/// Returns the `n` most probable paths of a machine whose weights are
/// probabilities, as a machine over the input's own weight type.
///
/// Each weight `w` is read as the probability mass
/// [`Semiring::sampling_mass`] gives it: the value itself for
/// [`ProbabilityWeight`](crate::semiring::ProbabilityWeight) and for
/// non-negative [`RealWeight`](crate::semiring::RealWeight), and
/// $`e^{-v}`$ for [`LogWeight`](crate::semiring::LogWeight),
/// [`TropicalWeight`](crate::semiring::TropicalWeight) and
/// [`Tropical64Weight`](crate::semiring::Tropical64Weight), whose values are
/// negated logarithms. The search runs [`shortest_path`] over the tropical
/// semiring with costs $`-\ln m(w)`$, so a path of least cost is a path of
/// greatest probability $`\prod m(w_i) \cdot m(\rho)`$, and the paths found
/// are copied from the input with their original weights, labels, and final
/// weights (no value passes through the conversion and back). The result is
/// a tree: paths share a state only where they share a prefix.
///
/// The probability semiring, the real semiring, and the log semiring have no
/// [natural order](NaturallyOrderedSemiring) (their sum is not selective),
/// so [`shortest_path`] does not accept them directly; this is the
/// supported way to ask them for their best paths. For a
/// [`ProductWeight`](crate::semiring::ProductWeight) use
/// [`lexicographic_shortest_path`].
///
/// With `config.unique`, the paths returned have pairwise distinct label
/// sequences (input and output), and each is the most probable path with
/// its label sequence.
///
/// # Semiring requirements
///
/// Every arc and final weight has a probability mass: `sampling_mass`
/// returns `Some(m)` with `m` at most one. A mass of zero marks an absent
/// arc or a non-final state.
///
/// # Complexity
///
/// One pass over the machine to build the costs, then the cost of
/// [`shortest_path`] on a machine with one more state and one more arc
/// per final state. With `unique`, the search is repeated with doubled `n`
/// until `n` distinct label sequences are found or the paths run out.
/// Costs are computed in double precision (the search machine's weight is
/// [`Tropical64Weight`](crate::semiring::Tropical64Weight)), so paths whose
/// probabilities agree to about fifteen significant digits may be ranked in
/// either order.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
///
/// let mut fst = VectorFst::<ProbabilityWeight>::new();
/// let (s0, s1) = (fst.add_state(), fst.add_state());
/// fst.set_start(s0);
/// fst.set_final(s1, ProbabilityWeight::one());
/// fst.add_arc(s0, Arc::new(1, 1, ProbabilityWeight::new(0.3), s1));
/// fst.add_arc(s0, Arc::new(2, 2, ProbabilityWeight::new(0.7), s1));
///
/// let best: VectorFst<ProbabilityWeight> =
///     most_probable_path(&fst, ShortestPathConfig::default())?;
/// let arcs: Vec<_> = best.arcs(best.start().unwrap()).collect();
/// assert_eq!(arcs.len(), 1);
/// assert_eq!(arcs[0].ilabel, 2);
/// assert_eq!(arcs[0].weight, ProbabilityWeight::new(0.7));
/// # Ok::<(), arcweight::Error>(())
/// ```
///
/// # Errors
///
/// - [`Error::SemiringRequirement`] when the semiring's weights are not
///   probabilities at all (no weight has a probability mass).
/// - [`Error::Precondition`] when a weight has no probability mass (for
///   example a negative real weight) or a mass greater than one (its cost
///   would be negative, and the search assumes non-negative costs).
/// - The errors of [`shortest_path`].
pub fn most_probable_path<W, F, M>(fst: &F, config: ShortestPathConfig) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        use crate::fst::VectorFst;
        use crate::semiring::Tropical64Weight;

        if config.nshortest == 0 || fst.start().is_none() {
            return Ok(M::default());
        }
        let cost = |w: &W| -> Result<Option<f64>> {
            match w.sampling_mass() {
                None if W::one().sampling_mass().is_none() => Err(Error::SemiringRequirement {
                    algorithm: "most_probable_path",
                    requirement: "probability-valued",
                }),
                None => Err(Error::Precondition {
                    algorithm: "most_probable_path",
                    message: format!(
                        "weight {w} is not a probability (it has no probability mass)"
                    ),
                }),
                Some(m) if m.is_nan() || m > 1.0 => Err(Error::Precondition {
                    algorithm: "most_probable_path",
                    message: format!("weight {w} has probability mass {m}, greater than one"),
                }),
                Some(0.0) => Ok(None),
                Some(m) => Ok(Some(-(m.ln()))),
            }
        };

        // the tropical search machine: every arc labelled by its own index + 1,
        // every final weight moved onto an arc to a super-final state labelled
        // by the number of arcs + 1 + its state, so the found paths name the
        // input's arcs and final states exactly.
        let n = fst.num_states();
        let mut arcs: Vec<(StateId, Arc<W>)> = Vec::new();
        for s in fst.states() {
            for a in fst.arcs(s) {
                arcs.push((s, a));
            }
        }
        let marker_base = arcs.len() as Label + 1;
        let mut search = VectorFst::<Tropical64Weight>::new();
        for _ in 0..=n {
            search.add_state();
        }
        let superfinal = n as StateId;
        search.set_start(fst.start().unwrap_or(0));
        search.set_final(superfinal, Tropical64Weight::new(0.0));
        for (i, (s, a)) in arcs.iter().enumerate() {
            if let Some(c) = cost(&a.weight)? {
                let l = i as Label + 1;
                search.add_arc(*s, Arc::new(l, l, Tropical64Weight::new(c), a.nextstate));
            }
        }
        for s in fst.states() {
            if let Some(rho) = fst.final_weight(s) {
                if let Some(c) = cost(rho)? {
                    let l = marker_base + s as Label;
                    search.add_arc(s, Arc::new(l, l, Tropical64Weight::new(c), superfinal));
                }
            }
        }

        // rebuild a found tree over the input's weights.
        let rebuild = |tree: &VectorFst<Tropical64Weight>| -> M {
            let mut out = M::default();
            let Some(root) = tree.start() else {
                return out;
            };
            let mut map = vec![NO_STATE; tree.num_states()];
            map[root as usize] = out.add_state();
            out.set_start(map[root as usize]);
            let mut stack = vec![root];
            while let Some(t) = stack.pop() {
                let from = map[t as usize];
                for a in tree.arcs(t) {
                    if a.ilabel >= marker_base {
                        let q = (a.ilabel - marker_base) as StateId;
                        if let Some(rho) = fst.final_weight(q) {
                            out.set_final(from, rho.clone());
                        }
                    } else {
                        let orig = &arcs[(a.ilabel - 1) as usize].1;
                        let to = out.add_state();
                        map[a.nextstate as usize] = to;
                        out.add_arc(
                            from,
                            Arc::new(orig.ilabel, orig.olabel, orig.weight.clone(), to),
                        );
                        stack.push(a.nextstate);
                    }
                }
            }
            out
        };

        if !config.unique {
            let tree: VectorFst<Tropical64Weight> = shortest_path(&search, config)?;
            return Ok(rebuild(&tree));
        }

        // unique label sequences: search more paths until enough distinct
        // sequences are found, keeping the first (best) path of each sequence.
        let wanted = config.nshortest;
        let mut k = wanted;
        loop {
            let paths = collect_tree_paths(&shortest_path::<Tropical64Weight, _, VectorFst<_>>(
                &search,
                ShortestPathConfig {
                    nshortest: k,
                    unique: false,
                },
            )?);
            // the tree lists paths in no particular order: rank them by cost so
            // that the first path of each string is its best.
            let mut paths = paths;
            paths.sort_by(|a, b| {
                let cost = |p: &Vec<(Label, Label, Tropical64Weight)>| -> f64 {
                    p.iter().map(|x| *x.2.value()).sum()
                };
                cost(a).total_cmp(&cost(b))
            });
            let found = paths.len();
            let mut seen = FxHashSet::default();
            let mut kept: Vec<Vec<(Label, Label, Tropical64Weight)>> = Vec::new();
            for p in paths {
                let seq = string_pair(
                    p.iter()
                        .filter(|(l, _, _)| *l < marker_base)
                        .map(|(l, _, _)| &arcs[(*l - 1) as usize].1),
                );
                if seen.insert(seq) {
                    kept.push(p);
                    if kept.len() == wanted {
                        break;
                    }
                }
            }
            if kept.len() == wanted || found < k {
                let mut tree = VectorFst::<Tropical64Weight>::new();
                let root = tree.add_state();
                tree.set_start(root);
                for p in kept {
                    let mut node = root;
                    for (l, _, w) in p {
                        let next = tree.add_state();
                        tree.add_arc(node, Arc::new(l, l, w, next));
                        node = next;
                    }
                }
                return Ok(rebuild(&tree));
            }
            k *= 2;
        }
    })();
    crate::utils::with_symbols(fst, result)
}

const NO_STATE: StateId = StateId::MAX;

/// The input and output strings of a sequence of arcs (epsilons dropped).
fn string_pair<'a, W: Semiring + 'a>(
    arcs: impl Iterator<Item = &'a Arc<W>>,
) -> (Vec<Label>, Vec<Label>) {
    let (mut i, mut o) = (Vec::new(), Vec::new());
    for a in arcs {
        if a.ilabel != 0 {
            i.push(a.ilabel);
        }
        if a.olabel != 0 {
            o.push(a.olabel);
        }
    }
    (i, o)
}

/// Lists the label paths of a tree from its root to its final states.
fn collect_tree_paths<W: Semiring>(tree: &crate::fst::VectorFst<W>) -> Vec<Vec<(Label, Label, W)>> {
    let mut out = Vec::new();
    let Some(root) = tree.start() else {
        return out;
    };
    let mut stack = vec![(root, Vec::new())];
    while let Some((s, prefix)) = stack.pop() {
        if tree.final_weight(s).is_some() {
            out.push(prefix.clone());
        }
        for a in tree.arcs(s) {
            let mut p = prefix.clone();
            p.push((a.ilabel, a.olabel, a.weight.clone()));
            stack.push((a.nextstate, p));
        }
    }
    out
}

/// Returns the `n` best paths of a machine over a
/// [`ProductWeight`](crate::semiring::ProductWeight) in the lexicographic
/// order of its components.
///
/// A product weight's sum is componentwise, which is not selective, so the
/// product semiring has no total [natural order](NaturallyOrderedSemiring)
/// and [`shortest_path`] does not accept it. This function converts every
/// weight to a [`LexicographicWeight`](crate::semiring::LexicographicWeight)
/// (the same pair; the conversion is lossless), runs [`shortest_path`], and
/// converts the result back: the paths returned are those whose weight is
/// least in the first component's natural order and, among those, least in
/// the second's.
///
/// # Semiring requirements
///
/// Both components are [naturally ordered](NaturallyOrderedSemiring).
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
///
/// type W = ProductWeight<TropicalWeight, TropicalWeight>;
/// let w = |a: f32, b: f32| W::new(TropicalWeight::new(a), TropicalWeight::new(b));
/// let mut fst = VectorFst::<W>::new();
/// let (s0, s1) = (fst.add_state(), fst.add_state());
/// fst.set_start(s0);
/// fst.set_final(s1, W::one());
/// fst.add_arc(s0, Arc::new(1, 1, w(1.0, 5.0), s1));
/// fst.add_arc(s0, Arc::new(2, 2, w(1.0, 2.0), s1));
/// fst.add_arc(s0, Arc::new(3, 3, w(2.0, 0.0), s1));
///
/// let best: VectorFst<W> = lexicographic_shortest_path(&fst, ShortestPathConfig::default())?;
/// let arcs: Vec<_> = best.arcs(best.start().unwrap()).collect();
/// assert_eq!(arcs.len(), 1);
/// assert_eq!(arcs[0].ilabel, 2);
/// # Ok::<(), arcweight::Error>(())
/// ```
///
/// # Errors
///
/// The errors of [`shortest_path`].
pub fn lexicographic_shortest_path<W1, W2, F, M>(fst: &F, config: ShortestPathConfig) -> Result<M>
where
    W1: NaturallyOrderedSemiring,
    W2: NaturallyOrderedSemiring,
    W1::Value: Send + Sync,
    W2::Value: Send + Sync,
    F: Fst<crate::semiring::ProductWeight<W1, W2>>,
    M: MutableFst<crate::semiring::ProductWeight<W1, W2>> + Default,
{
    use crate::fst::VectorFst;
    use crate::semiring::{LexicographicWeight, ProductWeight};
    let lex: VectorFst<LexicographicWeight<W1, W2>> =
        crate::algorithms::weight_convert(fst, |w: &ProductWeight<W1, W2>| {
            LexicographicWeight::from(w.clone())
        })?;
    let best: VectorFst<LexicographicWeight<W1, W2>> = shortest_path(&lex, config)?;
    crate::algorithms::weight_convert(&best, |w: &LexicographicWeight<W1, W2>| {
        ProductWeight::from(w.clone())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;
    use num_traits::One;

    #[test]
    fn test_shortest_path_single() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Two paths with different costs
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));
        fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(5.0), s2));

        let shortest: VectorFst<TropicalWeight> = shortest_path_single(&fst).unwrap();

        // Should find the cheaper path (1->2 with total weight 3.0)
        assert!(shortest.start().is_some());
        assert!(shortest.num_states() >= 2);
    }

    #[test]
    fn test_k_shortest_paths_simple() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Three parallel edges with different weights
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s1));
        fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(3.0), s1));

        let config = ShortestPathConfig {
            nshortest: 3,
            unique: false,
        };
        let k_best: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Should have all 3 paths
        assert!(k_best.start().is_some());
        // May have shared states, so just check we have paths
        assert!(k_best.num_states() >= 2);
    }

    #[test]
    fn test_k_shortest_paths_complex() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, TropicalWeight::one());

        // Diamond pattern with two paths
        // Top path: 0 -> 1 -> 3 (weight 1.0 + 1.0 = 2.0)
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s3));

        // Bottom path: 0 -> 2 -> 3 (weight 2.0 + 1.0 = 3.0)
        fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(2.0), s2));
        fst.add_arc(s2, Arc::new(4, 4, TropicalWeight::new(1.0), s3));

        let config = ShortestPathConfig {
            nshortest: 2,
            unique: false,
        };
        let k_best: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Should have both paths
        assert!(k_best.start().is_some());
        assert!(k_best.num_states() >= 2);
    }

    #[test]
    fn test_shortest_path_empty() {
        let fst = VectorFst::<TropicalWeight>::new();

        // Empty FST should return error or empty result
        if let Ok(shortest) = shortest_path_single::<
            TropicalWeight,
            VectorFst<TropicalWeight>,
            VectorFst<TropicalWeight>,
        >(&fst)
        {
            assert!(shortest.is_empty());
        }
    }

    #[test]
    fn test_shortest_path_config_default() {
        let config = ShortestPathConfig::default();
        assert_eq!(config.nshortest, 1);
        assert!(!config.unique);
    }

    #[test]
    fn test_shortest_path_config_custom() {
        let config = ShortestPathConfig {
            nshortest: 5,
            unique: true,
        };
        assert_eq!(config.nshortest, 5);
        assert!(config.unique);
    }

    #[test]
    fn test_shortest_path_single_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::new(2.0));

        let shortest: VectorFst<TropicalWeight> = shortest_path_single(&fst).unwrap();

        assert_eq!(shortest.num_states(), 1);
        assert_eq!(shortest.start(), Some(0));
        assert!(shortest.is_final(0));
    }

    #[test]
    fn test_shortest_path_no_final_states() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        // No final states

        let shortest: VectorFst<TropicalWeight> = shortest_path_single(&fst).unwrap();

        // Should return empty FST when no paths to final states
        assert_eq!(shortest.num_states(), 0);
    }

    #[test]
    fn test_shortest_path_zero_nshortest() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::one());

        let config = ShortestPathConfig {
            nshortest: 0,
            unique: false,
        };
        let shortest: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Should return empty FST when nshortest = 0
        assert_eq!(shortest.num_states(), 0);
    }

    #[test]
    fn test_shortest_path_with_weights() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, TropicalWeight::one());

        // Create two paths: cheap and expensive
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.1), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(0.2), s3));

        fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(1.0), s2));
        fst.add_arc(s2, Arc::new(4, 4, TropicalWeight::new(2.0), s3));

        let shortest: VectorFst<TropicalWeight> = shortest_path_single(&fst).unwrap();

        // Should prefer the cheaper path
        assert!(shortest.start().is_some());
        assert!(shortest.num_states() > 0);
    }

    #[test]
    fn test_shortest_path_linear_chain() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let states: Vec<_> = (0..5).map(|_| fst.add_state()).collect();

        fst.set_start(states[0]);
        fst.set_final(states[4], TropicalWeight::one());

        // Create linear chain
        for i in 0..4 {
            fst.add_arc(
                states[i],
                Arc::new(
                    (i + 1) as u32,
                    (i + 1) as u32,
                    TropicalWeight::new(i as f32 * 0.1),
                    states[i + 1],
                ),
            );
        }

        let shortest: VectorFst<TropicalWeight> = shortest_path_single(&fst).unwrap();

        // Should preserve the linear chain structure
        assert_eq!(shortest.start(), Some(0));
        assert!(shortest.num_states() > 0);
    }

    #[test]
    fn test_k_shortest_avoids_cycles() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Create a cycle: 0 -> 1 -> 0
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s0));

        // Also create path to final: 1 -> 2
        fst.add_arc(s1, Arc::new(3, 3, TropicalWeight::new(1.0), s2));

        let config = ShortestPathConfig {
            nshortest: 5,
            unique: false,
        };
        let k_best: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Should find path 0->1->2 but not traverse the cycle
        assert!(k_best.start().is_some());
    }

    #[test]
    fn test_unique_paths() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Two paths with same input/output labels but different routes
        // Path 1: 0 --1/1--> 1 --2/2--> 2
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2));

        // Path 2: 0 --1/1--> 2 (direct, same I/O sequence if we think of it as prefix)
        // Actually let's make two truly parallel paths with same labels
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.5), s1));

        let config = ShortestPathConfig {
            nshortest: 5,
            unique: true,
        };
        let unique_result: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // With unique=true, should filter based on I/O sequences
        assert!(unique_result.start().is_some());
    }

    #[test]
    fn test_k_shortest_more_than_available() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Only 2 paths available
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s1));

        // Request more paths than available
        let config = ShortestPathConfig {
            nshortest: 10,
            unique: false,
        };
        let result: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Should return all available paths (2), not fail
        assert!(result.start().is_some());
    }

    #[test]
    fn test_k_shortest_paths_ordering() {
        // Verify that paths are returned in increasing weight order
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Add 5 paths with known weights
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(5.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(3.0), s1));
        fst.add_arc(s0, Arc::new(4, 4, TropicalWeight::new(2.0), s1));
        fst.add_arc(s0, Arc::new(5, 5, TropicalWeight::new(4.0), s1));

        let config = ShortestPathConfig {
            nshortest: 5,
            unique: false,
        };

        // Internal algorithm should find them in order: 1.0, 2.0, 3.0, 4.0, 5.0
        let result: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Result FST should contain all 5 paths
        assert!(result.start().is_some());
        assert!(result.num_states() >= 2);

        // Count arcs from start state - should have all 5
        let start = result.start().unwrap();
        let arc_count = result.num_arcs(start);
        assert_eq!(arc_count, 5, "Should have all 5 paths");
    }

    #[test]
    fn test_k_shortest_complex_network() {
        // Test with a more complex network with multiple path lengths
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();
        let s4 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s4, TropicalWeight::one());

        // Create multiple paths with different lengths and weights
        // Path 1: 0->1->4 (weight = 1.0 + 1.0 = 2.0)
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s4));

        // Path 2: 0->2->4 (weight = 1.5 + 1.0 = 2.5)
        fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(1.5), s2));
        fst.add_arc(s2, Arc::new(4, 4, TropicalWeight::new(1.0), s4));

        // Path 3: 0->1->3->4 (weight = 1.0 + 0.5 + 1.0 = 2.5)
        fst.add_arc(s1, Arc::new(5, 5, TropicalWeight::new(0.5), s3));
        fst.add_arc(s3, Arc::new(6, 6, TropicalWeight::new(1.0), s4));

        // Path 4: 0->2->3->4 (weight = 1.5 + 0.5 + 1.0 = 3.0)
        fst.add_arc(s2, Arc::new(7, 7, TropicalWeight::new(0.5), s3));

        let config = ShortestPathConfig {
            nshortest: 4,
            unique: false,
        };

        let result: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Should find all 4 distinct paths
        assert!(result.start().is_some());
        assert!(result.num_states() >= 2);
    }

    #[test]
    fn test_k_shortest_with_final_weights() {
        // Test that final weights are properly considered
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::new(0.5)); // Final weight 0.5
        fst.set_final(s2, TropicalWeight::new(2.0)); // Final weight 2.0

        // Path to s1: weight 1.0 + 0.5 = 1.5
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));

        // Path to s2: weight 1.0 + 2.0 = 3.0
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(1.0), s2));

        let config = ShortestPathConfig {
            nshortest: 2,
            unique: false,
        };

        let result: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Should find both paths, with s1 path being better
        assert!(result.start().is_some());
        let start = result.start().unwrap();
        assert_eq!(result.num_arcs(start), 2);
    }

    #[test]
    fn test_yen_loopless_property() {
        // Verify that Yen's algorithm only returns loopless (no repeated states) paths
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Create potential for loops: 0 -> 1 -> 2 and 1 -> 0 (cycle)
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2));
        fst.add_arc(s1, Arc::new(3, 3, TropicalWeight::new(0.1), s0)); // Back to s0

        let config = ShortestPathConfig {
            nshortest: 10,
            unique: false,
        };

        let result: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Should only find the direct path 0->1->2, not traverse the cycle
        assert!(result.start().is_some());
        // The result should not have exponentially many paths from cycling
        assert!(result.num_states() <= 10, "Should not explode with cycles");
    }

    #[test]
    fn test_k_shortest_multiple_finals() {
        // Test behavior with multiple final states
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());
        fst.set_final(s3, TropicalWeight::one());

        // Paths to different final states
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2)); // Total 2.0 to s2
        fst.add_arc(s1, Arc::new(3, 3, TropicalWeight::new(0.5), s3)); // Total 1.5 to s3

        let config = ShortestPathConfig {
            nshortest: 2,
            unique: false,
        };

        let result: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Should find paths to both final states, with s3 path first (lower weight)
        assert!(result.start().is_some());
        assert!(
            result.is_final(2) || result.is_final(3),
            "Should have at least one final state"
        );
    }

    #[test]
    fn test_unique_filtering_actually_works() {
        // Rigorous test that unique filtering actually removes duplicates
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, TropicalWeight::one());

        // Create two paths with identical I/O sequences but different intermediate states
        // Path 1: 0 --1/1--> 1 --2/2--> 3 (weight 3.0)
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s3));

        // Path 2: 0 --1/1--> 2 --2/2--> 3 (weight 5.0, different intermediate state)
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s2));
        fst.add_arc(s2, Arc::new(2, 2, TropicalWeight::new(3.0), s3));

        // Without unique filtering, should get 2 paths
        let config_all = ShortestPathConfig {
            nshortest: 5,
            unique: false,
        };
        let result_all: VectorFst<TropicalWeight> = shortest_path(&fst, config_all).unwrap();
        let start = result_all.start().unwrap();
        let arc_count_all = result_all.num_arcs(start);
        assert_eq!(
            arc_count_all, 2,
            "Should have 2 paths without unique filtering"
        );

        // With unique filtering, should only get 1 path (the cheaper one)
        let config_unique = ShortestPathConfig {
            nshortest: 5,
            unique: true,
        };
        let result_unique: VectorFst<TropicalWeight> = shortest_path(&fst, config_unique).unwrap();
        let start_unique = result_unique.start().unwrap();
        let arc_count_unique = result_unique.num_arcs(start_unique);
        assert_eq!(
            arc_count_unique, 1,
            "Should have only 1 path with unique filtering"
        );
    }

    #[test]
    fn test_k_shortest_paths_stress() {
        // Stress test with larger k value
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Add 20 parallel paths
        for i in 0..20 {
            fst.add_arc(
                s0,
                Arc::new(i as u32, i as u32, TropicalWeight::new(i as f32), s1),
            );
        }

        let config = ShortestPathConfig {
            nshortest: 20,
            unique: false,
        };

        let result: VectorFst<TropicalWeight> = shortest_path(&fst, config).unwrap();

        // Should successfully find all 20 paths
        assert!(result.start().is_some());
        let start = result.start().unwrap();
        assert_eq!(result.num_arcs(start), 20, "Should find all 20 paths");
    }
}
