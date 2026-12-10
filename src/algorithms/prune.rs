//! Pruning: removes the states and arcs whose best path is worse than a
//! threshold, as OpenFst's `Prune`.
//!
//! See [`prune`] for the definition.
//!
//! # Complexity
//!
//! The reverse shortest distance (see [`shortest_distance_with`]) plus
//! $`O(|E| \log |V|)`$ for the best-first exploration.
//!
//! # References
//!
//! - Mehryar Mohri, Fernando Pereira, and Michael Riley. 2002. Weighted finite-state
//!   transducers in speech recognition. *Computer Speech & Language* 16, 1 (2002),
//!   69-88. <https://doi.org/10.1006/csla.2001.0184>
//! - Cyril Allauzen, Michael Riley, Johan Schalkwyk, Wojciech Skut, and Mehryar Mohri.
//!   2007. OpenFst: A general and efficient weighted finite-state transducer library.
//!   In *Implementation and Application of Automata (CIAA 2007)*, LNCS 4783, 11-23.
//!   <https://doi.org/10.1007/978-3-540-76336-9_3>
//!
//! [`shortest_distance_with`]: crate::algorithms::shortest_distance_with

use crate::Result;
use crate::algorithms::distance::{Direction, ShortestDistanceOptions, shortest_distance_with};
use crate::arc::Arc;
use crate::fst::{Fst, MutableFst, StateId};
use crate::semiring::{NaturallyOrderedSemiring, Semiring};
use rustc_hash::FxHashMap;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// OpenFst's `kDelta`, the default convergence tolerance of pruning's
/// reverse shortest distance.
pub const PRUNE_DELTA: f64 = 1.0 / 1024.0;

/// Options of [`prune`], as OpenFst's `PruneOptions`.
///
/// # Examples
///
/// ```rust
/// use arcweight::algorithms::PruneConfig;
/// use arcweight::semiring::TropicalWeight;
///
/// // keep what lies within a cost of 5 of the best path
/// let beam = PruneConfig {
///     weight_threshold: Some(TropicalWeight::new(5.0)),
///     ..Default::default()
/// };
/// // keep the 100 states reached first in best-first order
/// let states = PruneConfig::<TropicalWeight> {
///     state_threshold: Some(100),
///     ..Default::default()
/// };
/// # let _ = (beam, states);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PruneConfig<W> {
    /// The weight threshold $`t`$: an arc or final weight whose best path is
    /// worse than $`d(s) \otimes t`$ is removed, $`d(s)`$ being the best path
    /// weight of the machine. `None` (the default) removes nothing by weight,
    /// as OpenFst's default threshold `Weight::Zero()`.
    pub weight_threshold: Option<W>,
    /// The largest number of states explored, in best-first order; the others
    /// are removed. `None` (the default) is no limit. `Some(0)` gives the
    /// empty machine.
    pub state_threshold: Option<usize>,
    /// Keeps the states reached by the `n` best prefixes of each state, and
    /// ignores the two thresholds.
    pub npath: Option<usize>,
    /// The convergence tolerance of the reverse shortest distance
    /// ([`ShortestDistanceOptions::delta`]). Default [`PRUNE_DELTA`], as
    /// OpenFst's.
    pub delta: f64,
}

impl<W> Default for PruneConfig<W> {
    fn default() -> Self {
        Self {
            weight_threshold: None,
            state_threshold: None,
            npath: None,
            delta: PRUNE_DELTA,
        }
    }
}

/// State with priority for heap operations
#[derive(Debug, Clone)]
struct PriorityState<W> {
    state: StateId,
    weight: W,
}

impl<W: PartialOrd> PartialEq for PriorityState<W> {
    fn eq(&self, other: &Self) -> bool {
        self.weight == other.weight
    }
}

impl<W: PartialOrd> Eq for PriorityState<W> {}

impl<W: PartialOrd> Ord for PriorityState<W> {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap behavior
        other
            .weight
            .partial_cmp(&self.weight)
            .unwrap_or(Ordering::Equal)
    }
}

impl<W: PartialOrd> PartialOrd for PriorityState<W> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Prunes a machine as OpenFst's `Prune`.
///
/// It follows OpenFst's `Prune` (`fst/prune.h`) step for step. With
/// $`d(q)`$ the reverse shortest distance of state $`q`$ (the best weight of
/// a path from $`q`$ to a final state, final weight included) and $`s`$ the
/// start state, the limit is $`d(s) \otimes t`$ for the weight threshold
/// $`t`$. States are explored best first from the start state by the weight
/// $`\alpha(q) \otimes d(q)`$ of the best path through them found so far,
/// where $`\alpha(q)`$ is the best weight from the start state along the arcs
/// kept so far. An arc $`q \to r`$ of weight $`w`$ is removed when
/// $`\alpha(q) \otimes w \otimes d(r)`$ is worse than the limit, and a final
/// weight $`\rho(q)`$ when $`\alpha(q) \otimes \rho(q)`$ is. With a state
/// threshold $`n`$, only the first $`n`$ states reached are explored. States
/// never explored are removed with their arcs, and the others keep their
/// order and their arcs' order.
///
/// "Worse" is the natural order of the semiring
/// ([`NaturallyOrderedSemiring::natural_cmp`]), so a tropical threshold $`t`$
/// keeps exactly the arcs and final weights on a path of cost at most the
/// best cost plus $`t`$. Pruning needs the path property: the semirings with
/// a natural order (tropical, min, max, Boolean) have it.
///
/// The result keeps the input's surviving states in their order, each with
/// its surviving arcs in their order, and the input's symbol tables. Every
/// path of the result is a path of the input, with the same weight.
///
/// # Errors
///
/// Returns the error of the reverse shortest distance: [`Error::Precondition`]
/// when a cyclic component diverges (a negative tropical cycle) or exceeds
/// its relaxation budget.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::algorithms::{prune, PruneConfig};
///
/// // two paths: cost 1 and cost 5
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// fst.set_start(s0);
/// fst.set_final(s1, TropicalWeight::one());
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
/// fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(5.0), s1));
///
/// // a beam of 2 above the best cost (1) keeps the cost-1 arc only
/// let config = PruneConfig {
///     weight_threshold: Some(TropicalWeight::new(2.0)),
///     ..Default::default()
/// };
/// let pruned: VectorFst<TropicalWeight> = prune(&fst, config)?;
/// assert_eq!(pruned.num_arcs(0), 1);
/// # Ok::<(), arcweight::Error>(())
/// ```
///
/// [`Error::Precondition`]: crate::Error::Precondition
/// [`NaturallyOrderedSemiring::natural_cmp`]: crate::semiring::NaturallyOrderedSemiring::natural_cmp
pub fn prune<W, F, M>(fst: &F, config: PruneConfig<W>) -> Result<M>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let result = match config.npath {
        Some(npath) if fst.start().is_some() => prune_nbest_paths(fst, npath),
        Some(_) => Ok(M::default()),
        None => prune_as_openfst(fst, &config),
    };
    crate::utils::with_symbols(fst, result)
}

/// `less(a, b)`: `a` is strictly better than `b` in the natural order
/// (OpenFst's `NaturalLess`).
fn less<W: NaturallyOrderedSemiring>(a: &W, b: &W) -> bool {
    a.natural_cmp(b) == Ordering::Less
}

/// OpenFst's binary heap (`fst/heap.h`) over state numbers, with its key
/// bookkeeping, so that states whose priorities tie leave it in OpenFst's
/// order. The comparison is passed to each call, since the priorities
/// change while states are in the heap.
#[derive(Debug, Default)]
struct StateHeap {
    pos: Vec<usize>,
    key: Vec<usize>,
    values: Vec<StateId>,
    size: usize,
}

impl StateHeap {
    fn insert(&mut self, value: StateId, better: &impl Fn(StateId, StateId) -> bool) -> usize {
        if self.size < self.values.len() {
            self.values[self.size] = value;
            self.pos[self.key[self.size]] = self.size;
        } else {
            self.values.push(value);
            self.pos.push(self.size);
            self.key.push(self.size);
        }
        self.size += 1;
        self.sift_up(value, self.size - 1, better)
    }

    fn update(&mut self, key: usize, value: StateId, better: &impl Fn(StateId, StateId) -> bool) {
        let i = self.pos[key];
        let is_better = better(value, self.values[Self::parent(i)]);
        self.values[i] = value;
        if is_better {
            self.sift_up(value, i, better);
        } else {
            self.heapify(i, better);
        }
    }

    fn pop(&mut self, better: &impl Fn(StateId, StateId) -> bool) -> StateId {
        let top = self.values[0];
        self.swap(0, self.size - 1);
        self.size -= 1;
        self.heapify(0, better);
        top
    }

    fn is_empty(&self) -> bool {
        self.size == 0
    }

    fn parent(i: usize) -> usize {
        i.saturating_sub(1) / 2
    }

    fn swap(&mut self, j: usize, k: usize) {
        let tkey = self.key[j];
        self.key[j] = self.key[k];
        self.pos[self.key[j]] = j;
        self.key[k] = tkey;
        self.pos[tkey] = k;
        self.values.swap(j, k);
    }

    fn heapify(&mut self, i: usize, better: &impl Fn(StateId, StateId) -> bool) {
        let mut i = i;
        loop {
            let (l, r) = (2 * i + 1, 2 * i + 2);
            let mut best = if l < self.size && better(self.values[l], self.values[i]) {
                l
            } else {
                i
            };
            if r < self.size && better(self.values[r], self.values[best]) {
                best = r;
            }
            if best == i {
                return;
            }
            self.swap(i, best);
            i = best;
        }
    }

    fn sift_up(
        &mut self,
        value: StateId,
        i: usize,
        better: &impl Fn(StateId, StateId) -> bool,
    ) -> usize {
        let mut i = i;
        while i > 0 {
            let p = Self::parent(i);
            if better(self.values[p], value) {
                break;
            }
            self.swap(i, p);
            i = p;
        }
        self.key[i]
    }
}

/// OpenFst's `Prune` on a copy: the weight and state thresholds.
fn prune_as_openfst<W, F, M>(fst: &F, config: &PruneConfig<W>) -> Result<M>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let n = fst.num_states();
    let Some(start) = fst.start() else {
        return Ok(M::default());
    };
    let fdistance = shortest_distance_with(
        fst,
        &ShortestDistanceOptions {
            direction: Direction::Reverse,
            delta: config.delta,
            ..ShortestDistanceOptions::default()
        },
    )?;
    let start_distance = &fdistance[start as usize];
    if config.state_threshold == Some(0) || Semiring::is_zero(start_distance) {
        return Ok(M::default());
    }
    let limit = match &config.weight_threshold {
        Some(t) => start_distance.times(t),
        None => W::zero(),
    };
    let mut idistance = vec![W::zero(); n];
    let mut visited = vec![false; n];
    let mut enqueued: Vec<Option<usize>> = vec![None; n];
    // the kept arcs of each explored state, by index into its arcs
    let mut kept: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut final_pruned = vec![false; n];
    let mut heap = StateHeap::default();
    let mut num_visited = 0usize;
    if !less(&limit, start_distance) {
        idistance[start as usize] = W::one();
        let better = |x: StateId, y: StateId| {
            less(
                &idistance[x as usize].times(&fdistance[x as usize]),
                &idistance[y as usize].times(&fdistance[y as usize]),
            )
        };
        enqueued[start as usize] = Some(heap.insert(start, &better));
        num_visited += 1;
    }
    while !heap.is_empty() {
        let s = {
            let better = |x: StateId, y: StateId| {
                less(
                    &idistance[x as usize].times(&fdistance[x as usize]),
                    &idistance[y as usize].times(&fdistance[y as usize]),
                )
            };
            heap.pop(&better)
        } as usize;
        enqueued[s] = None;
        visited[s] = true;
        let rho = fst
            .final_weight(s as StateId)
            .cloned()
            .unwrap_or_else(W::zero);
        if less(&limit, &idistance[s].times(&rho)) {
            final_pruned[s] = true;
        }
        for (i, arc) in fst.arcs(s as StateId).enumerate() {
            let next = arc.nextstate as usize;
            let through = idistance[s].times(&arc.weight);
            if less(&limit, &through.times(&fdistance[next])) {
                continue;
            }
            kept[s].push(i);
            if less(&through, &idistance[next]) {
                idistance[next] = through;
            }
            if visited[next] {
                continue;
            }
            if config.state_threshold.is_some_and(|t| num_visited >= t) {
                continue;
            }
            let better = |x: StateId, y: StateId| {
                less(
                    &idistance[x as usize].times(&fdistance[x as usize]),
                    &idistance[y as usize].times(&fdistance[y as usize]),
                )
            };
            match enqueued[next] {
                None => {
                    enqueued[next] = Some(heap.insert(arc.nextstate, &better));
                    num_visited += 1;
                }
                Some(key) => heap.update(key, arc.nextstate, &better),
            }
        }
    }
    // the explored states keep their order; the others are removed
    let mut result = M::default();
    let mut renumber = vec![None; n];
    for q in 0..n {
        if visited[q] {
            renumber[q] = Some(result.add_state());
        }
    }
    if let Some(s) = renumber[start as usize] {
        result.set_start(s);
    }
    for q in 0..n {
        let Some(nq) = renumber[q] else { continue };
        if !final_pruned[q] {
            if let Some(w) = fst.final_weight(q as StateId) {
                result.set_final(nq, w.clone());
            }
        }
        let arcs: Vec<_> = fst.arcs(q as StateId).collect();
        for &i in &kept[q] {
            let arc = &arcs[i];
            if let Some(next) = renumber[arc.nextstate as usize] {
                result.add_arc(
                    nq,
                    Arc::new(arc.ilabel, arc.olabel, arc.weight.clone(), next),
                );
            }
        }
    }
    Ok(result)
}

/// Prune keeping only n-best paths
fn prune_nbest_paths<W, F, M>(fst: &F, npath: usize) -> Result<M>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    if npath == 0 {
        return Ok(M::default());
    }

    let start = fst
        .start()
        .ok_or_else(|| crate::Error::Algorithm("FST has no start state".into()))?;

    // Find n-best paths using priority queue
    let mut heap = BinaryHeap::new();
    let mut best_weights: FxHashMap<StateId, Vec<W>> = FxHashMap::default();

    // Initialize with start state
    heap.push(PriorityState {
        state: start,
        weight: W::one(),
    });
    best_weights.insert(start, vec![W::one()]);

    // Process states in best-first order
    while let Some(PriorityState { state, weight }) = heap.pop() {
        // Check if this is a final state
        if let Some(final_weight) = fst.final_weight(state) {
            let _total = weight.times(final_weight);
            // Track as a complete path
        }

        // Explore outgoing arcs
        for arc in fst.arcs(state) {
            let new_weight = weight.times(&arc.weight);

            // Update best weights for next state
            let weights = best_weights.entry(arc.nextstate).or_default();

            // Keep only n-best weights
            if weights.len() < npath {
                weights.push(new_weight.clone());
                weights.sort();
                if weights.len() > npath {
                    weights.truncate(npath);
                }

                heap.push(PriorityState {
                    state: arc.nextstate,
                    weight: new_weight,
                });
            } else if weights.last().is_some_and(|w| new_weight < *w) {
                // Replace worst weight if this is better
                weights[npath - 1] = new_weight.clone();
                weights.sort();

                heap.push(PriorityState {
                    state: arc.nextstate,
                    weight: new_weight,
                });
            }
        }
    }

    // Build result FST with selected paths
    build_nbest_fst(fst, &best_weights)
}

/// Build FST from n-best paths
fn build_nbest_fst<W, F, M>(fst: &F, best_weights: &FxHashMap<StateId, Vec<W>>) -> Result<M>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let mut result = M::default();
    let mut state_map = FxHashMap::default();

    // Create states that appear in best paths
    for &state in best_weights.keys() {
        let new_state = result.add_state();
        state_map.insert(state, new_state);

        if let Some(weight) = fst.final_weight(state) {
            result.set_final(new_state, weight.clone());
        }
    }

    // Set start state
    if let Some(start) = fst.start() {
        if let Some(&new_start) = state_map.get(&start) {
            result.set_start(new_start);
        }
    }

    // Copy arcs that participate in best paths
    for (&state, &new_state) in &state_map {
        for arc in fst.arcs(state) {
            if let Some(&new_nextstate) = state_map.get(&arc.nextstate) {
                result.add_arc(
                    new_state,
                    Arc::new(arc.ilabel, arc.olabel, arc.weight.clone(), new_nextstate),
                );
            }
        }
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    //! The machines of these tests were run through OpenFst's `Prune`
    //! (pynini's `Fst.prune`), and each expectation is its result: states,
    //! start, final weights and arcs in order. `tests/kernel/openfst_algorithms.rs`
    //! compares random machines with OpenFst's result the same way.

    use super::*;
    use crate::prelude::*;

    type T = TropicalWeight;
    type Shape = (
        Option<StateId>,
        Vec<(Option<f32>, Vec<(u32, f32, StateId)>)>,
    );

    /// The start, and per state its final weight and arcs (label, weight,
    /// next state).
    fn shape(fst: &VectorFst<T>) -> Shape {
        let states = fst
            .states()
            .map(|q| {
                let arcs = fst
                    .arcs(q)
                    .map(|a| (a.ilabel, *a.weight.value(), a.nextstate))
                    .collect();
                (fst.final_weight(q).map(|w| *w.value()), arcs)
            })
            .collect();
        (fst.start(), states)
    }

    /// A machine with start 0, `n` states, the given final weights and
    /// acceptor arcs `(source, label, weight, next)`.
    fn machine(
        n: usize,
        finals: &[(StateId, f32)],
        arcs: &[(StateId, u32, f32, StateId)],
    ) -> VectorFst<T> {
        let mut fst = VectorFst::new();
        for _ in 0..n {
            fst.add_state();
        }
        fst.set_start(0);
        for &(q, w) in finals {
            fst.set_final(q, T::new(w));
        }
        for &(q, l, w, r) in arcs {
            fst.add_arc(q, Arc::new(l, l, T::new(w), r));
        }
        fst
    }

    /// A chain of `n` states with arcs of weight `w`, final at the end.
    fn chain(n: usize, w: f32) -> VectorFst<T> {
        let arcs: Vec<_> = (0..n as u32 - 1).map(|i| (i, i + 1, w, i + 1)).collect();
        machine(n, &[(n as StateId - 1, 0.0)], &arcs)
    }

    fn by_weight(t: f32) -> PruneConfig<T> {
        PruneConfig {
            weight_threshold: Some(T::new(t)),
            ..Default::default()
        }
    }

    fn by_states(n: usize) -> PruneConfig<T> {
        PruneConfig {
            state_threshold: Some(n),
            ..Default::default()
        }
    }

    fn pruned(fst: &VectorFst<T>, config: PruneConfig<T>) -> Shape {
        shape(&prune::<_, _, VectorFst<T>>(fst, config).unwrap())
    }

    #[test]
    fn test_prune_config_default() {
        let config = PruneConfig::<T>::default();
        assert_eq!(config.weight_threshold, None);
        assert_eq!(config.state_threshold, None);
        assert_eq!(config.npath, None);
        assert_eq!(config.delta, 1.0 / 1024.0);
    }

    #[test]
    fn test_prune_config_custom() {
        let config = PruneConfig {
            weight_threshold: Some(T::new(5.0)),
            state_threshold: Some(100),
            npath: Some(10),
            delta: 1e-8,
        };
        assert_eq!(config.weight_threshold, Some(T::new(5.0)));
        assert_eq!(config.state_threshold, Some(100));
        assert_eq!(config.npath, Some(10));
        assert_eq!(config.delta, 1e-8);
    }

    #[test]
    fn test_prune_simple_fst() {
        // the one path (cost 3) is within 10 of the best: nothing is removed
        let fst = machine(3, &[(2, 0.0)], &[(0, 1, 1.0, 1), (1, 2, 2.0, 2)]);
        assert_eq!(pruned(&fst, by_weight(10.0)), shape(&fst));
    }

    #[test]
    fn test_prune_weighted_paths() {
        // costs 0.5 and 5; the limit is 0.5 + 3: the cost-5 arc and its state go
        let fst = machine(3, &[(1, 0.0), (2, 0.0)], &[(0, 1, 0.5, 1), (0, 2, 5.0, 2)]);
        let expected = (
            Some(0),
            vec![(None, vec![(1, 0.5, 1)]), (Some(0.0), vec![])],
        );
        assert_eq!(pruned(&fst, by_weight(3.0)), expected);
    }

    #[test]
    fn test_prune_empty_fst() {
        let fst = VectorFst::<T>::new();
        let pruned: VectorFst<T> = prune(&fst, PruneConfig::default()).unwrap();
        assert_eq!(pruned.num_states(), 0);
        assert!(pruned.is_empty());
    }

    #[test]
    fn test_prune_single_state() {
        let fst = machine(1, &[(0, 2.0)], &[]);
        assert_eq!(
            pruned(&fst, by_weight(5.0)),
            (Some(0), vec![(Some(2.0), vec![])])
        );
    }

    #[test]
    fn test_prune_forward_backward() {
        // the best path is s0 -> s1 -> s2 (cost 2); the direct arc (cost 10)
        // lies above 2 + 5 through both its ends, so it goes
        let fst = machine(
            3,
            &[(2, 0.0)],
            &[(0, 1, 1.0, 1), (1, 2, 1.0, 2), (0, 3, 10.0, 2)],
        );
        let expected = (
            Some(0),
            vec![
                (None, vec![(1, 1.0, 1)]),
                (None, vec![(2, 1.0, 2)]),
                (Some(0.0), vec![]),
            ],
        );
        assert_eq!(pruned(&fst, by_weight(5.0)), expected);
    }

    #[test]
    fn test_prune_removes_a_final_weight_and_keeps_its_state() {
        // the best path ends at s2 (cost 1); s1's final weight gives cost 6,
        // above 1 + 2, so it goes, while s1 stays on the best path
        let fst = machine(3, &[(1, 5.0), (2, 0.0)], &[(0, 1, 1.0, 1), (1, 2, 0.0, 2)]);
        let expected = (
            Some(0),
            vec![
                (None, vec![(1, 1.0, 1)]),
                (None, vec![(2, 0.0, 2)]),
                (Some(0.0), vec![]),
            ],
        );
        assert_eq!(pruned(&fst, by_weight(2.0)), expected);
    }

    #[test]
    fn test_prune_compares_in_the_natural_order() {
        // in the max semiring the larger weight is better: with the best path
        // of weight 5, a threshold of 2 (times is min: min(5, 2) = 2) keeps the
        // paths of weight at least 2 and removes the weight-1 arc
        let mut fst = VectorFst::<MaxWeight>::new();
        let (s0, s1) = (fst.add_state(), fst.add_state());
        fst.set_start(s0);
        fst.set_final(s1, MaxWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, MaxWeight::new(5.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, MaxWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(3, 3, MaxWeight::new(3.0), s1));
        let config = PruneConfig {
            weight_threshold: Some(MaxWeight::new(2.0)),
            ..Default::default()
        };
        let out: VectorFst<MaxWeight> = prune(&fst, config).unwrap();
        let labels: Vec<_> = out.arcs(0).map(|a| a.ilabel).collect();
        assert_eq!(labels, vec![1, 3]);
    }

    #[test]
    fn test_less_is_the_natural_order() {
        assert!(less(&T::new(1.0), &T::new(2.0)));
        assert!(!less(&T::new(2.0), &T::new(2.0)));
        assert!(less(&T::new(3.0), &T::zero()));
        assert!(less(&MaxWeight::new(2.0), &MaxWeight::new(1.0)));
    }

    #[test]
    fn test_prune_nbest() {
        let mut fst = VectorFst::<T>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, T::one());

        // Multiple paths with different costs
        fst.add_arc(s0, Arc::new(1, 1, T::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, T::new(0.5), s3));

        fst.add_arc(s0, Arc::new(3, 3, T::new(2.0), s2));
        fst.add_arc(s2, Arc::new(4, 4, T::new(0.5), s3));

        let config = PruneConfig {
            npath: Some(1),
            ..Default::default()
        };
        let pruned: VectorFst<T> = prune(&fst, config).unwrap();

        assert!(pruned.start().is_some());
        assert!(pruned.num_states() > 0);
    }

    #[test]
    fn test_priority_state() {
        let ps1 = PriorityState {
            state: 0,
            weight: T::new(1.0),
        };
        let ps2 = PriorityState {
            state: 1,
            weight: T::new(2.0),
        };

        // ps1 should have higher priority (lower weight)
        assert!(ps1 > ps2);
    }

    /// The chain's first `k` states with their arcs between them and no final
    /// weight: what a state threshold of `k` leaves of a longer chain.
    fn chain_prefix(k: usize, w: f32) -> Shape {
        let states = (0..k as u32)
            .map(|i| {
                (
                    None,
                    if (i as usize) + 1 < k {
                        vec![(i + 1, w, i + 1)]
                    } else {
                        vec![]
                    },
                )
            })
            .collect();
        (Some(0), states)
    }

    #[test]
    fn test_prune_with_state_threshold() {
        // the first five states reached are s0..s4; the arc s4 -> s5 goes
        // with s5, so no final state is left (as in OpenFst)
        assert_eq!(pruned(&chain(10, 0.1), by_states(5)), chain_prefix(5, 0.1));
    }

    #[test]
    fn test_prune_complex_graph() {
        // the diamond's best path costs 2 (through s1), the other 3: both are
        // within 2 + 2.5, so nothing is removed
        let fst = machine(
            4,
            &[(3, 0.0)],
            &[
                (0, 1, 1.0, 1),
                (0, 2, 2.0, 2),
                (1, 3, 1.0, 3),
                (2, 4, 1.0, 3),
            ],
        );
        assert_eq!(pruned(&fst, by_weight(2.5)), shape(&fst));
    }

    #[test]
    fn test_state_threshold_limits_states() {
        assert_eq!(pruned(&chain(10, 1.0), by_states(5)), chain_prefix(5, 1.0));
    }

    #[test]
    fn test_state_threshold_counts_states_when_reached() {
        // OpenFst counts a state when it is first reached, not when it is
        // explored: from s0 both s1 (best path 2) and s2 (best path 10) are
        // reached, which makes three, so s3 is never reached and no final
        // state is left. A weight threshold keeps s2 out (next test).
        let fst = machine(
            4,
            &[(3, 0.0)],
            &[
                (0, 1, 1.0, 1),
                (1, 2, 1.0, 3),
                (0, 3, 5.0, 2),
                (2, 4, 5.0, 3),
            ],
        );
        let expected = (
            Some(0),
            vec![
                (None, vec![(1, 1.0, 1), (3, 5.0, 2)]),
                (None, vec![]),
                (None, vec![]),
            ],
        );
        assert_eq!(pruned(&fst, by_states(3)), expected);
    }

    #[test]
    fn test_state_threshold_preserves_final_weights() {
        let fst = machine(2, &[(1, 0.5)], &[(0, 1, 1.0, 1)]);
        assert_eq!(pruned(&fst, by_states(5)), shape(&fst));
    }

    #[test]
    fn test_weight_threshold_excludes_dead_ends() {
        // s2 reaches no final state, so every path through its arc is worse
        // than any limit: with a weight threshold the arc goes and s2 is
        // never reached, and the three states are those of the best path
        let fst = machine(
            4,
            &[(3, 0.0)],
            &[(0, 1, 1.0, 1), (1, 2, 1.0, 3), (0, 3, 0.1, 2)],
        );
        let config = PruneConfig {
            weight_threshold: Some(T::new(10.0)),
            state_threshold: Some(3),
            ..Default::default()
        };
        let expected = (
            Some(0),
            vec![
                (None, vec![(1, 1.0, 1)]),
                (None, vec![(2, 1.0, 2)]),
                (Some(0.0), vec![]),
            ],
        );
        assert_eq!(pruned(&fst, config), expected);
        // without one nothing is worse than the limit (zero), so the dead end
        // is reached and counted, as in OpenFst
        let expected = (
            Some(0),
            vec![
                (None, vec![(1, 1.0, 1), (3, 0.1, 2)]),
                (None, vec![]),
                (None, vec![]),
            ],
        );
        assert_eq!(pruned(&fst, by_states(3)), expected);
    }

    #[test]
    fn test_state_threshold_with_multiple_finals() {
        // s0, s1, then s2 (reached first from s1) fill the three; s3 goes
        let fst = machine(
            4,
            &[(2, 0.5), (3, 2.0)],
            &[(0, 1, 1.0, 1), (1, 2, 0.5, 2), (1, 3, 2.5, 3)],
        );
        let expected = (
            Some(0),
            vec![
                (None, vec![(1, 1.0, 1)]),
                (None, vec![(2, 0.5, 2)]),
                (Some(0.5), vec![]),
            ],
        );
        assert_eq!(pruned(&fst, by_states(3)), expected);
    }

    #[test]
    fn test_state_threshold_no_start() {
        let mut fst = VectorFst::<T>::new();
        let s0 = fst.add_state();
        fst.set_final(s0, T::one());
        let pruned: VectorFst<T> = prune(&fst, by_states(1)).unwrap();
        assert_eq!(pruned.num_states(), 0);
    }

    #[test]
    fn test_state_threshold_zero_gives_the_empty_machine() {
        let pruned: VectorFst<T> = prune(&chain(3, 1.0), by_states(0)).unwrap();
        assert_eq!(pruned.num_states(), 0);
    }

    #[test]
    fn test_state_threshold_all_states_on_best_path() {
        assert_eq!(pruned(&chain(3, 1.0), by_states(2)), chain_prefix(2, 1.0));
    }

    #[test]
    fn test_state_threshold_below_current_count() {
        assert_eq!(pruned(&chain(20, 0.5), by_states(5)), chain_prefix(5, 0.5));
    }

    #[test]
    fn test_state_threshold_equal_to_current() {
        let fst = machine(2, &[(1, 0.0)], &[(0, 1, 0.0, 1)]);
        assert_eq!(pruned(&fst, by_states(2)), shape(&fst));
    }

    #[test]
    fn test_state_threshold_larger_than_current() {
        let fst = machine(2, &[(1, 0.0)], &[(0, 1, 0.0, 1)]);
        assert_eq!(pruned(&fst, by_states(100)), shape(&fst));
    }
}
