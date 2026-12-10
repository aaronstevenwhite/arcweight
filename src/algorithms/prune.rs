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
use crate::algorithms::shortest_path::n_best_paths_all;
use crate::arc::Arc;
use crate::fst::{Fst, MutableFst, StateId, VectorFst};
use crate::semiring::{NaturallyOrderedSemiring, Semiring};
use std::cmp::Ordering;

/// OpenFst's `kDelta`, the default convergence tolerance of pruning's
/// reverse shortest distance.
pub const PRUNE_DELTA: f64 = 1.0 / 1024.0;

/// What a weight threshold is compared with: the best complete path
/// through an arc or final weight, or the best prefix ending with an arc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PruneMeasure {
    /// The best complete path through an arc $`q \to r`$ of weight $`w`$,
    /// $`\alpha(q) \otimes w \otimes d(r)`$, and through a final weight
    /// $`\rho(q)`$, $`\alpha(q) \otimes \rho(q)`$. A state that reaches no
    /// final state lies on no complete path, so a weight threshold removes
    /// it. OpenFst's `Prune`.
    #[default]
    Paths,
    /// The best prefix ending with an arc, $`\alpha(q) \otimes w`$. Final
    /// weights are never removed, states that reach no final state are kept,
    /// and with [`PruneReference::Absolute`] the final weights are not read
    /// at all, so a machine that is still being built (or that has no final
    /// state yet) can be pruned by the cost of its prefixes.
    Prefixes,
}

/// What a weight threshold $`t`$ is relative to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PruneReference {
    /// The limit is $`d(s) \otimes t`$, the weight of the best complete path
    /// times $`t`$: a tropical $`t`$ is a beam above the best cost. A machine
    /// with no complete path gives the empty machine. OpenFst's `Prune`.
    #[default]
    BestPath,
    /// The limit is $`t`$ itself: a tropical $`t`$ is a cost ceiling.
    Absolute,
}

/// Which states a state threshold $`n`$ keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PruneStateOrder {
    /// The first $`n`$ states reached in the best-first exploration, a
    /// state being counted when it is first reached. OpenFst's `Prune`.
    #[default]
    Reached,
    /// The start state and the $`n - 1`$ other states with the best
    /// [measure](PruneMeasure) in the machine left by the weight threshold:
    /// $`\alpha(q) \otimes d(q)`$, the best complete path through $`q`$, for
    /// [`PruneMeasure::Paths`], and $`\alpha(q)`$ for
    /// [`PruneMeasure::Prefixes`]. Ties go to the lower state number, and a
    /// state of measure zero is never kept. The arcs between kept states are
    /// kept.
    Best,
}

/// Options of [`prune`]. The defaults are OpenFst's `PruneOptions`.
///
/// # Examples
///
/// ```rust
/// use arcweight::algorithms::{PruneConfig, PruneMeasure, PruneReference};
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
/// // keep the prefixes of cost at most 12
/// let ceiling = PruneConfig {
///     weight_threshold: Some(TropicalWeight::new(12.0)),
///     measure: PruneMeasure::Prefixes,
///     reference: PruneReference::Absolute,
///     ..Default::default()
/// };
/// # let _ = (beam, states, ceiling);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PruneConfig<W> {
    /// The weight threshold $`t`$: an arc or final weight whose
    /// [measure](PruneMeasure) is worse than the [limit](PruneReference) is
    /// removed. `None` (the default) removes nothing by weight, as OpenFst's
    /// default threshold `Weight::Zero()`.
    pub weight_threshold: Option<W>,
    /// The largest number of states kept, chosen by
    /// [`state_order`](Self::state_order). `None` (the default) is no
    /// limit. `Some(0)` gives the empty machine.
    pub state_threshold: Option<usize>,
    /// Keeps only the arcs of the `n` best accepting paths, cycles included,
    /// the states they visit, and the final weights at which they end, before
    /// the thresholds prune what remains. The paths are those of
    /// [`shortest_path`](crate::algorithms::shortest_path()) with
    /// [`PathSet::All`](crate::algorithms::PathSet::All), as OpenFst's
    /// `ShortestPath` counts them: a path that goes round a cycle once more
    /// is another path. The result may hold more than `n` paths, since kept
    /// arcs combine (and a kept cycle may be taken any number of times), but
    /// its `n` best paths are the input's. `None` (the default) keeps every
    /// path; `Some(0)` gives the empty machine.
    pub npath: Option<usize>,
    /// The convergence tolerance of the shortest distances
    /// ([`ShortestDistanceOptions::delta`]). Default [`PRUNE_DELTA`], as
    /// OpenFst's.
    pub delta: f64,
    /// What the weight threshold is compared with. Default
    /// [`PruneMeasure::Paths`].
    pub measure: PruneMeasure,
    /// What the weight threshold is relative to. Default
    /// [`PruneReference::BestPath`].
    pub reference: PruneReference,
    /// Which states the state threshold keeps. Default
    /// [`PruneStateOrder::Reached`].
    pub state_order: PruneStateOrder,
}

impl<W> Default for PruneConfig<W> {
    fn default() -> Self {
        Self {
            weight_threshold: None,
            state_threshold: None,
            npath: None,
            delta: PRUNE_DELTA,
            measure: PruneMeasure::Paths,
            reference: PruneReference::BestPath,
            state_order: PruneStateOrder::Reached,
        }
    }
}

/// Prunes a machine: by default exactly as OpenFst's `Prune`.
///
/// With the default options it follows OpenFst's `Prune` (`fst/prune.h`)
/// step for step. With $`d(q)`$ the reverse shortest distance of state
/// $`q`$ (the best weight of a path from $`q`$ to a final state, final
/// weight included) and $`s`$ the start state, the limit is
/// $`d(s) \otimes t`$ for the weight threshold $`t`$. States are explored
/// best first from the start state by the weight
/// $`\alpha(q) \otimes d(q)`$ of the best path through them found so far,
/// where $`\alpha(q)`$ is the best weight from the start state along the arcs
/// kept so far. An arc $`q \to r`$ of weight $`w`$ is removed when
/// $`\alpha(q) \otimes w \otimes d(r)`$ is worse than the limit, and a final
/// weight $`\rho(q)`$ when $`\alpha(q) \otimes \rho(q)`$ is. With a state
/// threshold $`n`$, only the first $`n`$ states reached are explored. States
/// never explored are removed with their arcs, and the others keep their
/// order and their arcs' order.
///
/// Three options change the definition, each documented on its type:
/// [`PruneMeasure::Prefixes`] compares $`\alpha(q) \otimes w`$ (exploring by
/// $`\alpha(q)`$) and never removes a final weight;
/// [`PruneReference::Absolute`] takes $`t`$ itself as the limit; and
/// [`PruneStateOrder::Best`] keeps the states of best measure instead of the
/// first reached. Pruning twice, once with an absolute limit and once
/// relative to the best path, keeps what lies within both.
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
/// Returns the error of a shortest distance: [`Error::Precondition`] when a
/// cyclic component diverges (a negative tropical cycle) or exceeds its
/// relaxation budget; with [`PruneConfig::npath`], the errors of
/// [`shortest_path`](crate::algorithms::shortest_path()), among them
/// [`Error::Precondition`] for a cycle on an accepting path whose weight is
/// better than one (no best path exists).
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
    if let Some(n) = config.npath {
        let result = if config.weight_threshold.is_none() && config.state_threshold.is_none() {
            keep_best_paths::<W, F, M>(fst, n)
        } else {
            keep_best_paths::<W, F, VectorFst<W>>(fst, n).and_then(|kept| {
                prune::<W, VectorFst<W>, M>(
                    &kept,
                    PruneConfig {
                        npath: None,
                        ..config
                    },
                )
            })
        };
        return crate::utils::with_symbols(fst, result);
    }
    let result = match (config.state_threshold, config.state_order) {
        (Some(n), PruneStateOrder::Best) if n > 0 => prune_best_first::<W, F, VectorFst<W>>(
            fst,
            &PruneConfig {
                state_threshold: None,
                ..config.clone()
            },
        )
        .and_then(|by_weight| keep_best_states(&by_weight, n, &config)),
        _ => prune_best_first(fst, &config),
    };
    crate::utils::with_symbols(fst, result)
}

/// The arcs of the `n` best accepting paths of `fst`, cycles included, as
/// the search of [`shortest_path`] with [`PathSet::All`] finds them: the
/// states those paths visit, in their order, the arcs they take, in their
/// order, and the final weights of the states at which they end.
fn keep_best_paths<W, F, M>(fst: &F, n: usize) -> Result<M>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let mut out = M::default();
    let Some(start) = fst.start() else {
        return Ok(out);
    };
    let paths = n_best_paths_all(fst, start, n, false)?;
    if paths.is_empty() {
        return Ok(out);
    }
    let size = fst.num_states();
    let mut kept: Vec<Vec<bool>> = vec![Vec::new(); size];
    let mut visited = vec![false; size];
    let mut ends = vec![false; size];
    for p in &paths {
        for (i, &position) in p.positions.iter().enumerate() {
            let s = p.states[i] as usize;
            if kept[s].is_empty() {
                kept[s] = vec![false; fst.num_arcs(p.states[i])];
            }
            kept[s][position] = true;
        }
        for &s in &p.states {
            visited[s as usize] = true;
        }
        ends[*p.states.last().expect("a path visits its start") as usize] = true;
    }
    let mut number = vec![StateId::MAX; size];
    for s in (0..size).filter(|&s| visited[s]) {
        number[s] = out.add_state();
    }
    out.set_start(number[start as usize]);
    for s in (0..size).filter(|&s| visited[s]) {
        let q = s as StateId;
        if ends[s] {
            if let Some(rho) = fst.final_weight(q) {
                out.set_final(number[s], rho.clone());
            }
        }
        for (position, a) in fst.arcs(q).enumerate() {
            if kept[s].get(position).copied().unwrap_or(false) {
                out.add_arc(
                    number[s],
                    Arc::new(a.ilabel, a.olabel, a.weight, number[a.nextstate as usize]),
                );
            }
        }
    }
    Ok(out)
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

/// The reverse shortest distances, with the tolerance of `config`.
fn reverse_distances<W: Semiring, F: Fst<W>>(fst: &F, config: &PruneConfig<W>) -> Result<Vec<W>> {
    shortest_distance_with(
        fst,
        &ShortestDistanceOptions {
            direction: Direction::Reverse,
            delta: config.delta,
            ..ShortestDistanceOptions::default()
        },
    )
}

/// OpenFst's `Prune` on a copy, under the measure and reference of
/// `config`: the weight threshold, and the state threshold counted when
/// states are reached.
fn prune_best_first<W, F, M>(fst: &F, config: &PruneConfig<W>) -> Result<M>
where
    W: NaturallyOrderedSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let n = fst.num_states();
    let Some(start) = fst.start() else {
        return Ok(M::default());
    };
    if config.state_threshold == Some(0) {
        return Ok(M::default());
    }
    let paths = config.measure == PruneMeasure::Paths;
    let needs_reverse = paths || config.reference == PruneReference::BestPath;
    let reverse = if needs_reverse {
        reverse_distances(fst, config)?
    } else {
        Vec::new()
    };
    // the factor d(r) of the measure: one for prefixes
    let fdistance = if paths {
        reverse.clone()
    } else {
        vec![W::one(); n]
    };
    if config.reference == PruneReference::BestPath && Semiring::is_zero(&reverse[start as usize]) {
        return Ok(M::default());
    }
    let limit = match (&config.weight_threshold, config.reference) {
        (Some(t), PruneReference::BestPath) => reverse[start as usize].times(t),
        (Some(t), PruneReference::Absolute) => t.clone(),
        (None, _) => W::zero(),
    };
    let start_distance = &fdistance[start as usize];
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
        if paths && less(&limit, &idistance[s].times(&rho)) {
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

/// Keeps the start state and the `n - 1` other states of best measure of
/// `fst` ([`PruneStateOrder::Best`]), in their order, with the arcs between
/// them and their final weights.
fn keep_best_states<W, M>(fst: &VectorFst<W>, n: usize, config: &PruneConfig<W>) -> Result<M>
where
    W: NaturallyOrderedSemiring,
    M: MutableFst<W> + Default,
{
    let Some(start) = fst.start() else {
        return Ok(M::default());
    };
    let forward = shortest_distance_with(
        fst,
        &ShortestDistanceOptions {
            direction: Direction::Forward,
            delta: config.delta,
            ..ShortestDistanceOptions::default()
        },
    )?;
    let measure: Vec<W> = match config.measure {
        PruneMeasure::Paths => {
            let reverse = reverse_distances(fst, config)?;
            forward
                .iter()
                .zip(&reverse)
                .map(|(a, d)| a.times(d))
                .collect()
        }
        PruneMeasure::Prefixes => forward,
    };
    let mut ranked: Vec<StateId> = (0..fst.num_states() as StateId)
        .filter(|&q| q != start && !Semiring::is_zero(&measure[q as usize]))
        .collect();
    ranked.sort_by(|&x, &y| {
        measure[x as usize]
            .natural_cmp(&measure[y as usize])
            .then(x.cmp(&y))
    });
    let mut keep = vec![false; fst.num_states()];
    keep[start as usize] = true;
    for &q in ranked.iter().take(n - 1) {
        keep[q as usize] = true;
    }
    let mut result = M::default();
    let mut renumber = vec![None; fst.num_states()];
    for (q, &k) in keep.iter().enumerate() {
        if k {
            renumber[q] = Some(result.add_state());
        }
    }
    if let Some(s) = renumber[start as usize] {
        result.set_start(s);
    }
    for (q, nq) in renumber.iter().enumerate() {
        let Some(nq) = *nq else { continue };
        if let Some(w) = fst.final_weight(q as StateId) {
            result.set_final(nq, w.clone());
        }
        for arc in fst.arcs(q as StateId) {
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
        assert_eq!(config.measure, PruneMeasure::Paths);
        assert_eq!(config.reference, PruneReference::BestPath);
        assert_eq!(config.state_order, PruneStateOrder::Reached);
    }

    #[test]
    fn test_prune_config_custom() {
        let config = PruneConfig {
            weight_threshold: Some(T::new(5.0)),
            state_threshold: Some(100),
            npath: Some(10),
            delta: 1e-8,
            measure: PruneMeasure::Prefixes,
            reference: PruneReference::Absolute,
            state_order: PruneStateOrder::Best,
        };
        assert_eq!(config.weight_threshold, Some(T::new(5.0)));
        assert_eq!(config.state_threshold, Some(100));
        assert_eq!(config.npath, Some(10));
        assert_eq!(config.delta, 1e-8);
        assert_eq!(config.measure, PruneMeasure::Prefixes);
        assert_eq!(config.reference, PruneReference::Absolute);
        assert_eq!(config.state_order, PruneStateOrder::Best);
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
    fn test_npath_keeps_the_arcs_of_the_best_paths() {
        // two paths, of costs 1.5 (through state 1) and 2.5 (through 2)
        let fst = machine(
            4,
            &[(3, 0.0)],
            &[
                (0, 1, 1.0, 1),
                (1, 2, 0.5, 3),
                (0, 3, 2.0, 2),
                (2, 4, 0.5, 3),
            ],
        );
        let npath = |n| {
            let config = PruneConfig {
                npath: Some(n),
                ..Default::default()
            };
            prune::<_, _, VectorFst<T>>(&fst, config).unwrap()
        };
        // states 0, 1 and 3 renumbered 0, 1 and 2
        assert_eq!(
            shape(&npath(1)),
            (
                Some(0),
                vec![
                    (None, vec![(1, 1.0, 1)]),
                    (None, vec![(2, 0.5, 2)]),
                    (Some(0.0), vec![])
                ]
            )
        );
        assert_eq!(shape(&npath(2)), shape(&fst));
        assert_eq!(shape(&npath(5)), shape(&fst));
        assert_eq!(npath(0).num_states(), 0);
    }

    #[test]
    fn test_npath_counts_the_paths_round_a_cycle() {
        // a/1 to a final state, b/1 back: the paths a, aba, ababa, ... cost
        // 1, 3, 5, ...; the second best goes round the cycle
        let fst = machine(2, &[(1, 0.0)], &[(0, 1, 1.0, 1), (1, 2, 1.0, 0)]);
        let npath = |n| {
            let config = PruneConfig {
                npath: Some(n),
                ..Default::default()
            };
            shape(&prune::<_, _, VectorFst<T>>(&fst, config).unwrap())
        };
        assert_eq!(
            npath(1),
            (
                Some(0),
                vec![(None, vec![(1, 1.0, 1)]), (Some(0.0), vec![])]
            )
        );
        assert_eq!(npath(2), shape(&fst));
    }

    #[test]
    fn test_npath_keeps_final_weights_only_where_kept_paths_end() {
        // the best path a b (cost 2) passes the final state 1, whose own
        // path a (cost 6) is not kept
        let fst = machine(3, &[(1, 5.0), (2, 0.0)], &[(0, 1, 1.0, 1), (1, 2, 1.0, 2)]);
        let config = PruneConfig {
            npath: Some(1),
            ..Default::default()
        };
        let kept = prune::<_, _, VectorFst<T>>(&fst, config).unwrap();
        assert_eq!(
            shape(&kept),
            (
                Some(0),
                vec![
                    (None, vec![(1, 1.0, 1)]),
                    (None, vec![(2, 1.0, 2)]),
                    (Some(0.0), vec![])
                ]
            )
        );
    }

    #[test]
    fn test_npath_comes_before_the_thresholds() {
        // three parallel paths of costs 1, 2 and 4: npath 2 keeps the first
        // two, and a threshold of 0.5 above the best then keeps only the
        // first
        let fst = machine(
            2,
            &[(1, 0.0)],
            &[(0, 1, 1.0, 1), (0, 2, 2.0, 1), (0, 3, 4.0, 1)],
        );
        let config = PruneConfig {
            npath: Some(2),
            weight_threshold: Some(T::new(0.5)),
            ..Default::default()
        };
        let kept = prune::<_, _, VectorFst<T>>(&fst, config).unwrap();
        assert_eq!(
            shape(&kept),
            (
                Some(0),
                vec![(None, vec![(1, 1.0, 1)]), (Some(0.0), vec![])]
            )
        );
        let config = PruneConfig {
            npath: Some(2),
            weight_threshold: Some(T::new(1.5)),
            ..Default::default()
        };
        let kept = prune::<_, _, VectorFst<T>>(&fst, config).unwrap();
        assert_eq!(
            shape(&kept),
            (
                Some(0),
                vec![(None, vec![(1, 1.0, 1), (2, 2.0, 1)]), (Some(0.0), vec![])]
            )
        );
    }

    #[test]
    fn test_npath_refuses_an_improving_cycle_on_an_accepting_path() {
        let fst = machine(2, &[(1, 0.0)], &[(0, 1, 1.0, 1), (1, 2, -1.0, 1)]);
        let config = PruneConfig {
            npath: Some(1),
            ..Default::default()
        };
        assert!(matches!(
            prune::<_, _, VectorFst<T>>(&fst, config),
            Err(Error::Precondition { .. })
        ));
    }

    /// A best path s0 -> s1 -> s2 of cost 2 (s1 also final with weight 100)
    /// and a dead end s0 -> s3 of cost 5.
    fn dead_end() -> VectorFst<T> {
        machine(
            4,
            &[(1, 100.0), (2, 0.0)],
            &[(0, 1, 1.0, 1), (1, 2, 1.0, 2), (0, 3, 5.0, 3)],
        )
    }

    fn prefixes(t: f32) -> PruneConfig<T> {
        PruneConfig {
            weight_threshold: Some(T::new(t)),
            measure: PruneMeasure::Prefixes,
            reference: PruneReference::Absolute,
            ..Default::default()
        }
    }

    #[test]
    fn test_prefixes_keep_dead_ends_and_final_weights_within_the_limit() {
        // prefix costs 1, 2 and 5: a ceiling of 6 keeps them all, the dead
        // end included, and s1's final weight (100) is not a prefix
        assert_eq!(pruned(&dead_end(), prefixes(6.0)), shape(&dead_end()));
        // under the default measure the dead end lies on no path
        let expected = (
            Some(0),
            vec![
                (None, vec![(1, 1.0, 1)]),
                (Some(100.0), vec![(2, 1.0, 2)]),
                (Some(0.0), vec![]),
            ],
        );
        assert_eq!(pruned(&dead_end(), by_weight(1000.0)), expected);
    }

    #[test]
    fn test_prefixes_remove_the_arcs_above_the_ceiling() {
        // a ceiling of 4 removes the cost-5 prefix and s3 with it
        let expected = (
            Some(0),
            vec![
                (None, vec![(1, 1.0, 1)]),
                (Some(100.0), vec![(2, 1.0, 2)]),
                (Some(0.0), vec![]),
            ],
        );
        assert_eq!(pruned(&dead_end(), prefixes(4.0)), expected);
        // a ceiling below the empty prefix (cost 0) keeps nothing
        let out: VectorFst<T> = prune(&dead_end(), prefixes(-1.0)).unwrap();
        assert_eq!(out.num_states(), 0);
    }

    #[test]
    fn test_prefixes_need_no_final_state() {
        // a machine with no final state yet: an absolute prefix ceiling still
        // prunes it, where the best path is undefined
        let fst = machine(3, &[], &[(0, 1, 1.0, 1), (0, 2, 3.0, 2)]);
        let expected = (Some(0), vec![(None, vec![(1, 1.0, 1)]), (None, vec![])]);
        assert_eq!(pruned(&fst, prefixes(2.0)), expected);
        let relative = PruneConfig {
            reference: PruneReference::BestPath,
            ..prefixes(2.0)
        };
        assert_eq!(pruned(&fst, relative).1.len(), 0);
    }

    #[test]
    fn test_absolute_paths_are_a_cost_ceiling() {
        // paths of costs 1 and 3: a ceiling of 2 keeps the first, while a
        // beam of 2 above the best (limit 3) keeps both
        let fst = machine(2, &[(1, 0.0)], &[(0, 1, 1.0, 1), (0, 2, 3.0, 1)]);
        let ceiling = PruneConfig {
            reference: PruneReference::Absolute,
            ..by_weight(2.0)
        };
        let expected = (
            Some(0),
            vec![(None, vec![(1, 1.0, 1)]), (Some(0.0), vec![])],
        );
        assert_eq!(pruned(&fst, ceiling.clone()), expected);
        assert_eq!(pruned(&fst, by_weight(2.0)), shape(&fst));
        // a ceiling below the best path keeps nothing
        let below = PruneConfig {
            weight_threshold: Some(T::new(0.5)),
            ..ceiling
        };
        assert_eq!(pruned(&fst, below).1.len(), 0);
    }

    #[test]
    fn test_best_state_order_keeps_the_states_of_best_paths() {
        // best paths through s0, s1 and s3 cost 2, through s2 10: the best
        // three are s0, s1 and s3, where the first three reached are s0, s1
        // and s2 (test_state_threshold_counts_states_when_reached)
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
        let best = |n, measure| PruneConfig {
            state_threshold: Some(n),
            state_order: PruneStateOrder::Best,
            measure,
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
        assert_eq!(pruned(&fst, best(3, PruneMeasure::Paths)), expected);
        // by prefixes s1 (1) and s3 (2) come before s2 (5)
        assert_eq!(pruned(&fst, best(3, PruneMeasure::Prefixes)), expected);
        let expected = (Some(0), vec![(None, vec![(1, 1.0, 1)]), (None, vec![])]);
        assert_eq!(pruned(&fst, best(2, PruneMeasure::Prefixes)), expected);
        assert_eq!(pruned(&fst, best(0, PruneMeasure::Paths)).1.len(), 0);
    }

    #[test]
    fn test_pruning_twice_keeps_what_lies_within_both_limits() {
        // costs 1, 3 and 6: a ceiling of 5 and a beam of 1 above the best
        // keep only the cost-1 path; each alone keeps more
        let fst = machine(
            2,
            &[(1, 0.0)],
            &[(0, 1, 1.0, 1), (0, 2, 3.0, 1), (0, 3, 6.0, 1)],
        );
        let ceiling = PruneConfig {
            reference: PruneReference::Absolute,
            ..by_weight(5.0)
        };
        let once: VectorFst<T> = prune(&fst, ceiling).unwrap();
        assert_eq!(once.num_arcs(0), 2);
        let twice: VectorFst<T> = prune(&once, by_weight(1.0)).unwrap();
        let labels: Vec<_> = twice.arcs(0).map(|a| a.ilabel).collect();
        assert_eq!(labels, vec![1]);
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
