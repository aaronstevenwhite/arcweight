//! Hopcroft's $`O(n \log n)`$ minimization algorithm.
//!
//! This module implements Hopcroft's partition refinement algorithm for DFA/FST
//! minimization. Unlike Brzozowski's algorithm which has exponential worst-case
//! complexity, Hopcroft's algorithm guarantees $`O(n \log n)`$ time, making it
//! preferable for large automata.
//!
//! # Algorithm
//!
//! Hopcroft's algorithm (1971) uses partition refinement with a clever worklist
//! strategy that ensures each transition is processed at most $`O(\log n)`$ times:
//!
//! 1. **Initialize:** Partition $`P = \{F, Q \setminus F\}`$ (final vs non-final)
//! 2. **Worklist:** $`W = \{(B, a) : B \in P, a \in \Sigma\}`$
//! 3. **Refine:** While $`W \neq \emptyset`$:
//!    - Pop splitter $`(S, a)`$ from $`W`$
//!    - Find predecessors: $`\text{pre}_a(S) = \{q : \delta(q, a) \in S\}`$
//!    - For each block $`B`$ split by $`\text{pre}_a(S)`$:
//!      - Split $`B`$ into $`B \cap \text{pre}_a(S)`$ and $`B \setminus \text{pre}_a(S)`$
//!      - Add smaller part to worklist (key optimization)
//! 4. **Result:** States in same block are equivalent
//!
//! # Complexity
//!
//! | Resource | Bound | Notes |
//! |----------|-------|-------|
//! | Time | $`O(n \log n)`$ | Each transition processed $`O(\log n)`$ times |
//! | Space | $`O(n + m)`$ | Partition blocks + reverse transitions |
//!
//! where $`n`$ = states, $`m`$ = transitions.
//!
//! # Requirements
//!
//! - Input FST should be **deterministic** for a minimal result
//! - [`minimize_hopcroft`] pushes the weights toward the start state first,
//!   so its weights must be a commutative [`DivisibleSemiring`] with
//!   `Eq + Hash`; [`merge_equivalent_states`] refines with the weights as
//!   they stand and needs only `Eq + Hash`
//!
//! # Comparison with Brzozowski
//!
//! | Algorithm | Worst Case | Best Case | Space |
//! |-----------|------------|-----------|-------|
//! | Brzozowski | $`O(2^n)`$ | $`O(n)`$ | $`O(2^n)`$ |
//! | Hopcroft | $`O(n \log n)`$ | $`O(n \log n)`$ | $`O(n + m)`$ |
//!
//! Use Hopcroft when:
//! - Worst-case guarantees are needed
//! - FST is large with many equivalent states
//! - Input is known to be deterministic
//!
//! # Example
//!
//! ```rust
//! use arcweight::prelude::*;
//! use arcweight::algorithms::minimize_hopcroft;
//!
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let s0 = fst.add_state();
//! let s1 = fst.add_state();
//! let s2 = fst.add_state();
//! fst.set_start(s0);
//! fst.set_final(s2, TropicalWeight::one());
//! fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
//! fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));
//!
//! let minimized: VectorFst<TropicalWeight> = minimize_hopcroft(&fst)?;
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! # References
//!
//! \[1\] Hopcroft, J. E. 1971. An $`n \log n`$ algorithm for minimizing states in a
//!     finite automaton. In *Theory of Machines and Computations*, Z. Kohavi and
//!     A. Paz, Eds. Academic Press, 189-196. <https://doi.org/10.1016/B978-0-12-417750-5.50022-1>
//!
//! \[2\] Gries, D. 1973. Describing an algorithm by Hopcroft. *Acta Informatica*
//!     2, 2 (June 1973), 97-109. <https://doi.org/10.1007/BF00264025>
//!
//! \[3\] Knuutila, T. 2001. Re-describing an algorithm by Hopcroft. *Theoretical
//!     Computer Science* 250, 1-2 (January 2001), 333-363.
//!     <https://doi.org/10.1016/S0304-3975(99)00150-4>

use crate::algorithms::connect;
use crate::algorithms::distance::{Direction, ShortestDistanceOptions, shortest_distance_with};
use crate::algorithms::push::place_start_weight;
use crate::arc::Arc;
use crate::fst::{Fst, Label, MutableFst, StateId, VectorFst};
use crate::semiring::{DivideType, DivisibleSemiring, Semiring};
use crate::{Error, Result};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

/// The tolerance of the weight pushing and of the weight comparison in
/// [`minimize_hopcroft`] and
/// [`minimize_parallel`](crate::algorithms::parallel::minimize_parallel):
/// $`10^{-6}`$, OpenFst's `kShortestDelta`, which its `Minimize` uses for
/// both.
pub(crate) const MINIMIZE_DELTA: f64 = 1e-6;

/// Minimizes a deterministic weighted machine with Hopcroft's
/// $`O(m \log n)`$ partition refinement.
///
/// The machine is first trimmed to the states on an accepting path, and its
/// weights are pushed toward the start state: with $`d(q)`$ the sum of the
/// weights of the paths from $`q`$ to a final state, an arc
/// $`p \xrightarrow{w} q`$ becomes $`d(p)^{-1} \otimes w \otimes d(q)`$ and a
/// final weight $`f`$ at $`p`$ becomes $`d(p)^{-1} \otimes f`$, so that the
/// paths from every state sum to one. Two states are then equivalent when
/// they have the same final weight and, for each arc, an arc with the same
/// labels and weight into an equivalent state; weights are compared after
/// rounding to a grid of step $`10^{-6}`$ ([`Semiring::quantize`]), so that
/// rounding in the pushing does not keep equivalent states apart. The
/// distance tolerance of the pushing is the same $`10^{-6}`$; both are
/// OpenFst's `kShortestDelta`, as its `Minimize` uses them. The total
/// weight $`d(s)`$ of the start state $`s`$ is put back into every path of
/// the result: on the arcs and final weight of its start state, or, when an
/// arc enters the start state, on every final weight, which keeps the
/// machine minimal (OpenFst adds a new start state there instead).
///
/// Arcs are compared by both labels and weight, so a transducer is
/// minimized as the acceptor of its (input, output, weight) triples, as
/// OpenFst minimizes an encoded transducer; labels are not pushed.
///
/// For a deterministic acceptor the result is the minimal deterministic
/// machine for the same weighted relation, with as many states as
/// [`minimize`](crate::algorithms::minimize()) returns. For a
/// nondeterministic one it is a machine for the same relation with
/// equivalent states merged, not necessarily minimal; determinize it first.
/// To merge the equivalent states of a machine with its weights as they
/// stand, without pushing (and so for semirings without division), use
/// [`merge_equivalent_states`].
///
/// # Complexity
///
/// $`O(m \log n)`$ for the refinement over $`n`$ states and $`m`$ arcs,
/// after a shortest-distance computation for the pushing (linear on
/// acyclic machines and in the tropical semiring with nonnegative weights).
///
/// # Errors
///
/// - [`Error::SemiringRequirement`](crate::Error::SemiringRequirement) for
///   a semiring that is not commutative (weight pushing needs it).
/// - [`Error::Precondition`](crate::Error::Precondition) when the paths
///   from a state on an accepting path sum to zero, or a potential does not
///   divide a weight.
/// - The errors of
///   [`shortest_distance_with`](crate::algorithms::shortest_distance_with)
///   for a machine whose path sums do not converge.
///
/// # Example
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::algorithms::minimize_hopcroft;
///
/// // two branches equivalent only after pushing: 1:1/2 then final 3, and
/// // 2:2/3 then final 1, both 5 from the branching state
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let (s0, s1, s2, s3) = (fst.add_state(), fst.add_state(), fst.add_state(), fst.add_state());
/// fst.set_start(s0);
/// fst.set_final(s0, TropicalWeight::one());
/// fst.set_final(s2, TropicalWeight::new(3.0));
/// fst.set_final(s3, TropicalWeight::new(1.0));
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
/// fst.add_arc(s1, Arc::new(1, 1, TropicalWeight::new(2.0), s2));
/// fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(3.0), s3));
///
/// let minimized: VectorFst<TropicalWeight> = minimize_hopcroft(&fst)?;
/// assert_eq!(minimized.num_states(), 3);
/// // merging without pushing keeps the two branches apart
/// let merged: VectorFst<TropicalWeight> = merge_equivalent_states(&fst)?;
/// assert_eq!(merged.num_states(), 4);
/// # Ok::<(), arcweight::Error>(())
/// ```
///
/// # References
///
/// \[1\] Hopcroft, J. E. 1971. An $`n \log n`$ algorithm for minimizing states in a
///     finite automaton. In *Theory of Machines and Computations*, 189-196.
///     <https://doi.org/10.1016/B978-0-12-417750-5.50022-1>
///
/// \[2\] Mohri, M. 2009. Weighted automata algorithms. In *Handbook of Weighted
///     Automata*, Springer, 213-254. <https://doi.org/10.1007/978-3-642-01492-5_6>
///
/// # See Also
///
/// - [`minimize`](crate::algorithms::minimize()) - Brzozowski's algorithm, which also determinizes
/// - [`merge_equivalent_states`] - the refinement without pushing, for any semiring with `Eq + Hash`
/// - [`determinize`](crate::algorithms::determinize()) - Required preprocessing for non-deterministic FSTs
pub fn minimize_hopcroft<W, F, M>(fst: &F) -> Result<M>
where
    W: DivisibleSemiring + Eq + std::hash::Hash,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        let Some((pushed, total)) = push_for_minimization(fst, "minimize_hopcroft")? else {
            return Ok(M::default());
        };
        let (partition, block_of) = coarsest_partition(&pushed, |w: &W| w.quantize(MINIMIZE_DELTA));
        let mut result: M = build_minimized_fst(&pushed, &partition, &block_of)?;
        put_initial_weight(&mut result, total);
        Ok(result)
    })();
    crate::utils::with_symbols(fst, result)
}

/// Merges the equivalent states of a machine with its weights as they
/// stand, by Hopcroft's partition refinement.
///
/// Two states are equivalent when they have the same final weight (or are
/// both non-final) and, for each arc, an arc with the same input label,
/// output label, and weight into an equivalent state; weights are compared
/// exactly, with `Eq`. The result has one state per class of the coarsest
/// such partition, with the final weight and arcs of one of its states, and
/// arcs with the same labels into the same class combined by `⊕`. Every
/// state is kept, including those on no accepting path, which fall into
/// classes of their own kind.
///
/// The result is minimal only for a deterministic machine whose weights are
/// already pushed toward the start state: weights placed differently along
/// equivalent paths keep their states apart. For minimization, use
/// [`minimize_hopcroft`], which pushes first; this function serves every
/// semiring with `Eq + Hash`, divisible or not.
///
/// # Complexity
///
/// $`O(m \log n)`$ for $`n`$ states and $`m`$ arcs.
///
/// # Errors
///
/// None at present; the `Result` is kept for the shared signature with the
/// minimizations.
///
/// # Example
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // two states with the same future: merged
/// let mut fst = VectorFst::<IntegerWeight>::new();
/// let (s0, s1, s2) = (fst.add_state(), fst.add_state(), fst.add_state());
/// fst.set_start(s0);
/// fst.set_final(s1, IntegerWeight::new(2));
/// fst.set_final(s2, IntegerWeight::new(2));
/// fst.add_arc(s0, Arc::new(1, 1, IntegerWeight::new(3), s1));
/// fst.add_arc(s0, Arc::new(2, 2, IntegerWeight::new(3), s2));
///
/// let merged: VectorFst<IntegerWeight> = merge_equivalent_states(&fst)?;
/// assert_eq!(merged.num_states(), 2);
/// # Ok::<(), arcweight::Error>(())
/// ```
pub fn merge_equivalent_states<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring + Eq + std::hash::Hash,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        if fst.num_states() == 0 {
            return Ok(M::default());
        }
        let (partition, block_of) = coarsest_partition(fst, W::clone);
        build_minimized_fst(fst, &partition, &block_of)
    })();
    crate::utils::with_symbols(fst, result)
}

/// Multiplies `weight`, an initial weight, into every path of the
/// minimal machine `m` without adding a state where that can be done: on
/// the arcs and final weight of the start state when no arc enters it;
/// otherwise, in a commutative semiring, on every final weight (each
/// accepted path ends in exactly one); otherwise on an epsilon arc from a
/// new start state. Scaling every final weight by the same weight keeps
/// the machine minimal, where a new start state would not.
pub(crate) fn put_initial_weight<W: Semiring, M: MutableFst<W>>(m: &mut M, weight: W) {
    let Some(start) = m.start() else {
        return;
    };
    if weight == W::one() {
        return;
    }
    let entered = m.states().any(|q| m.arcs(q).any(|a| a.nextstate == start));
    if entered && W::properties().commutative {
        for q in 0..m.num_states() as StateId {
            if let Some(f) = m.final_weight(q).cloned() {
                m.set_final(q, weight.times(&f));
            }
        }
    } else {
        place_start_weight(m, start, weight);
    }
}

/// Trims `fst` and pushes its weights toward the start state for
/// minimization: returns the trimmed machine with the paths from every
/// state summing to one, and the total weight of the start state, or
/// `None` when no path is accepted. `algorithm` names the caller in errors.
pub(crate) fn push_for_minimization<W, F>(
    fst: &F,
    algorithm: &'static str,
) -> Result<Option<(VectorFst<W>, W)>>
where
    W: DivisibleSemiring,
    F: Fst<W>,
{
    if !W::properties().commutative {
        return Err(Error::SemiringRequirement {
            algorithm,
            requirement: "commutative",
        });
    }
    let trimmed: VectorFst<W> = connect(fst)?;
    let Some(start) = trimmed.start() else {
        return Ok(None);
    };
    let options = ShortestDistanceOptions {
        direction: Direction::Reverse,
        delta: MINIMIZE_DELTA,
        ..ShortestDistanceOptions::default()
    };
    let d = shortest_distance_with(&trimmed, &options)?;
    if let Some(q) = d.iter().position(Semiring::is_zero) {
        return Err(Error::Precondition {
            algorithm,
            message: format!(
                "the paths from state {q}, on an accepting path, sum to zero; weight pushing \
                 needs nonzero sums (a zero-sum-free semiring)"
            ),
        });
    }
    // pushing toward the start: the path sum of the source divides on the
    // left
    let divide = |a: &W, p: usize| {
        a.divide(&d[p], DivideType::Left)?
            .ok_or_else(|| Error::Precondition {
                algorithm,
                message: format!("the path sum of state {p} does not divide its weights"),
            })
    };
    let mut pushed = VectorFst::<W>::new();
    for _ in 0..trimmed.num_states() {
        pushed.add_state();
    }
    pushed.set_start(start);
    for p in 0..trimmed.num_states() {
        let ps = p as StateId;
        if let Some(f) = trimmed.final_weight(ps) {
            pushed.set_final(ps, divide(f, p)?);
        }
        for a in trimmed.arcs(ps) {
            let w = divide(&a.weight.times(&d[a.nextstate as usize]), p)?;
            pushed.add_arc(ps, Arc::new(a.ilabel, a.olabel, w, a.nextstate));
        }
    }
    Ok(Some((pushed, d[start as usize].clone())))
}

/// The coarsest partition of the states of `fst` in which two states of a
/// block agree on `key` of their final weights and on the labels, `key` of
/// the weight, and target block of their arcs: the blocks and the block of
/// each state.
fn coarsest_partition<W, F>(fst: &F, key: impl Fn(&W) -> W) -> (Vec<FxHashSet<StateId>>, Vec<usize>)
where
    W: Semiring + Eq + std::hash::Hash,
    F: Fst<W>,
{
    let num_states = fst.num_states();

    // the letters of the partition refinement are the (input label, output
    // label, weight) triples of the arcs: two states are equivalent only if
    // they agree on all three for every arc, not on the input label alone.
    let (reverse_delta, all_labels) = build_reverse_delta(fst, &key);

    // Initial partition: separate final from non-final states
    // Also separate states by final weight value for weighted FSTs
    let partition = initial_partition(fst, &key);

    // the arcs of each letter as (target, source), and the letters on arcs
    // into each state
    let mut by_letter: Vec<Vec<(StateId, StateId)>> = vec![Vec::new(); all_labels.len()];
    let mut in_letters: Vec<Vec<Label>> = vec![Vec::new(); num_states];
    for (&(target, letter), sources) in &reverse_delta {
        in_letters[target as usize].push(letter);
        for &source in sources {
            by_letter[letter as usize].push((target, source));
        }
    }

    // a refinable partition: the states of block b are
    // elems[start[b]..end[b]], loc[q] is q's index in elems, and a block's
    // marked states are moved to the front of its range, so a split costs
    // the size of the part that moves (Hopcroft's O(m log n) bound).
    let mut elems: Vec<StateId> = Vec::with_capacity(num_states);
    let mut start: Vec<usize> = Vec::new();
    let mut end: Vec<usize> = Vec::new();
    let mut block_of: Vec<usize> = vec![0; num_states];
    for (b, block) in partition.iter().enumerate() {
        start.push(elems.len());
        let mut states: Vec<StateId> = block.iter().copied().collect();
        states.sort_unstable();
        for q in states {
            block_of[q as usize] = b;
            elems.push(q);
        }
        end.push(elems.len());
    }
    let mut loc: Vec<usize> = vec![0; num_states];
    for (i, &q) in elems.iter().enumerate() {
        loc[q as usize] = i;
    }
    let mut marked: Vec<usize> = vec![0; start.len()];

    // a block is queued only with the letters that enter it (queuing every
    // letter for every block made the worklist quadratic when letters are as
    // many as arcs, KW-36).
    let mut letter_mark: Vec<usize> = vec![usize::MAX; all_labels.len()];
    let mut worklist: VecDeque<(usize, Label)> = VecDeque::new();
    let queue_block = |worklist: &mut VecDeque<(usize, Label)>,
                       letter_mark: &mut Vec<usize>,
                       elems: &[StateId],
                       b: usize,
                       range: std::ops::Range<usize>| {
        for &q in &elems[range] {
            for &l in &in_letters[q as usize] {
                if letter_mark[l as usize] != b {
                    letter_mark[l as usize] = b;
                    worklist.push_back((b, l));
                }
            }
        }
    };
    for b in 0..start.len() {
        queue_block(&mut worklist, &mut letter_mark, &elems, b, start[b]..end[b]);
    }

    let mut touched: Vec<usize> = Vec::new();
    let mut seen_source: Vec<bool> = vec![false; num_states];
    let mut sources: Vec<StateId> = Vec::new();
    while let Some((splitter, label)) = worklist.pop_front() {
        // the states that move on `label` into the splitter block
        sources.clear();
        for &(target, source) in &by_letter[label as usize] {
            if block_of[target as usize] == splitter && !seen_source[source as usize] {
                seen_source[source as usize] = true;
                sources.push(source);
            }
        }
        for &q in &sources {
            seen_source[q as usize] = false;
            let b = block_of[q as usize];
            if marked[b] == 0 {
                touched.push(b);
            }
            // move q to the end of the marked prefix of its block
            let i = loc[q as usize];
            let j = start[b] + marked[b];
            let other = elems[j];
            elems.swap(i, j);
            loc[other as usize] = i;
            loc[q as usize] = j;
            marked[b] += 1;
        }
        for b in touched.drain(..) {
            let m = marked[b];
            marked[b] = 0;
            let size = end[b] - start[b];
            if m == size {
                continue;
            }
            // the smaller part becomes the new block (Hopcroft): a pending
            // (b, letter) entry then stands for the larger part, and the new
            // block is queued with its letters, which covers both parts
            // whether or not the old entry was already processed.
            let nb = start.len();
            let range = if m <= size - m {
                let r = start[b]..start[b] + m;
                start[b] += m;
                r
            } else {
                let r = start[b] + m..end[b];
                end[b] = start[b] + m;
                r
            };
            debug_assert!(
                range.len() <= size / 2,
                "the new block takes the smaller partition"
            );
            start.push(range.start);
            end.push(range.end);
            marked.push(0);
            for &q in &elems[range.clone()] {
                block_of[q as usize] = nb;
            }
            queue_block(&mut worklist, &mut letter_mark, &elems, nb, range);
        }
    }

    let partition: Vec<FxHashSet<StateId>> = (0..start.len())
        .map(|b| elems[start[b]..end[b]].iter().copied().collect())
        .collect();

    (partition, block_of)
}

/// Builds the reverse transition map `(target, letter) -> sources` and the
/// set of letters, a letter being an interned `(ilabel, olabel, weight)`.
#[allow(clippy::type_complexity)]
fn build_reverse_delta<W, F>(
    fst: &F,
    key: impl Fn(&W) -> W,
) -> (FxHashMap<(StateId, Label), Vec<StateId>>, Vec<Label>)
where
    W: Semiring + Eq + std::hash::Hash,
    F: Fst<W>,
{
    let mut reverse = FxHashMap::default();
    let mut letters: FxHashMap<(Label, Label, W), Label> = FxHashMap::default();

    for state in 0..fst.num_states() as StateId {
        for arc in fst.arcs(state) {
            let n = letters.len() as Label;
            let letter = *letters
                .entry((arc.ilabel, arc.olabel, key(&arc.weight)))
                .or_insert(n);
            let key = (arc.nextstate, letter);
            reverse.entry(key).or_insert_with(Vec::new).push(state);
        }
    }

    let all = (0..letters.len() as Label).collect();
    (reverse, all)
}

/// The initial partition: the states grouped by `key` of their final
/// weights, the non-final states apart.
fn initial_partition<W, F>(fst: &F, key: impl Fn(&W) -> W) -> Vec<FxHashSet<StateId>>
where
    W: Semiring + Eq + std::hash::Hash,
    F: Fst<W>,
{
    // Group states by final weight (including None for non-final)
    let mut weight_groups: FxHashMap<Option<W>, FxHashSet<StateId>> = FxHashMap::default();

    for state in 0..fst.num_states() as StateId {
        let final_weight = fst.final_weight(state).map(&key);
        weight_groups.entry(final_weight).or_default().insert(state);
    }

    weight_groups.into_values().collect()
}

/// Build the minimized FST from partition
fn build_minimized_fst<W, F, M>(
    fst: &F,
    partition: &[FxHashSet<StateId>],
    state_to_block: &[usize],
) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let mut result = M::default();

    // Create mapping from block index to new state id
    let mut block_to_new_state: FxHashMap<usize, StateId> = FxHashMap::default();

    // Filter out empty blocks and create new states
    for (block_idx, block) in partition.iter().enumerate() {
        if !block.is_empty() {
            let new_state = result.add_state();
            block_to_new_state.insert(block_idx, new_state);
        }
    }

    // Set start state
    if let Some(start) = fst.start() {
        let start_block = state_to_block[start as usize];
        if let Some(&new_start) = block_to_new_state.get(&start_block) {
            result.set_start(new_start);
        }
    }

    // For each block, pick a representative state and copy its structure
    let mut processed_blocks: FxHashSet<usize> = FxHashSet::default();

    for (block_idx, block) in partition.iter().enumerate() {
        if block.is_empty() || processed_blocks.contains(&block_idx) {
            continue;
        }
        processed_blocks.insert(block_idx);

        // Pick any state from this block as representative
        let representative = *block.iter().next().unwrap();

        let Some(&new_state) = block_to_new_state.get(&block_idx) else {
            continue;
        };

        // Set final weight if applicable
        if let Some(w) = fst.final_weight(representative) {
            result.set_final(new_state, w.clone());
        }

        // Add arcs, combining weights for arcs with same (ilabel, olabel, target_block)
        // using the semiring's plus operation.
        //
        // NOTE: This requires the semiring's plus operation to be commutative (a + b = b + a)
        // because the order in which arcs are processed may vary. All standard semirings
        // (tropical, log, probability, boolean) are commutative. For non-commutative
        // semirings, results may depend on iteration order.
        let mut arc_weights: FxHashMap<(Label, Label, usize), W> = FxHashMap::default();

        for arc in fst.arcs(representative) {
            let target_block = state_to_block[arc.nextstate as usize];
            let arc_key = (arc.ilabel, arc.olabel, target_block);

            arc_weights
                .entry(arc_key)
                .and_modify(|w| w.plus_assign(&arc.weight))
                .or_insert_with(|| arc.weight.clone());
        }

        // Create the deduplicated arcs with combined weights
        for ((ilabel, olabel, target_block), weight) in arc_weights {
            if let Some(&new_target) = block_to_new_state.get(&target_block) {
                result.add_arc(new_state, Arc::new(ilabel, olabel, weight, new_target));
            }
        }
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_hopcroft_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        let result: VectorFst<TropicalWeight> = minimize_hopcroft(&fst).unwrap();
        assert_eq!(result.num_states(), 0);
    }

    #[test]
    fn test_hopcroft_single_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::one());

        let result: VectorFst<TropicalWeight> = minimize_hopcroft(&fst).unwrap();
        assert_eq!(result.num_states(), 1);
        assert_eq!(result.start(), Some(0));
    }

    #[test]
    fn test_hopcroft_equivalent_states() {
        // Create FST with equivalent states that should be merged
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        // s1 and s2 are equivalent: both go to s3 on label 1
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::one(), s2));
        fst.add_arc(s1, Arc::new(1, 1, TropicalWeight::one(), s3));
        fst.add_arc(s2, Arc::new(1, 1, TropicalWeight::one(), s3));
        fst.set_final(s3, TropicalWeight::one());

        let result: VectorFst<TropicalWeight> = minimize_hopcroft(&fst).unwrap();

        // s1 and s2 should be merged, so we should have 3 states
        assert!(result.num_states() <= 3);
    }

    #[test]
    fn test_hopcroft_already_minimal() {
        // Linear chain - already minimal
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));
        fst.set_final(s2, TropicalWeight::one());

        let result: VectorFst<TropicalWeight> = minimize_hopcroft(&fst).unwrap();
        assert_eq!(result.num_states(), 3);
    }

    #[test]
    fn test_hopcroft_preserves_language() {
        // Create a simple acceptor
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.add_arc(
            s0,
            Arc::new(b'a' as u32, b'a' as u32, TropicalWeight::one(), s1),
        );
        fst.add_arc(
            s0,
            Arc::new(b'a' as u32, b'a' as u32, TropicalWeight::one(), s2),
        );
        fst.add_arc(
            s1,
            Arc::new(b'b' as u32, b'b' as u32, TropicalWeight::one(), s3),
        );
        fst.add_arc(
            s2,
            Arc::new(b'b' as u32, b'b' as u32, TropicalWeight::one(), s3),
        );
        fst.set_final(s3, TropicalWeight::one());

        let result: VectorFst<TropicalWeight> = minimize_hopcroft(&fst).unwrap();

        // The minimized FST should accept the same language
        assert!(result.start().is_some());
        // After minimization, s1 and s2 should be merged (they're equivalent)
        assert!(result.num_states() <= 3);
    }

    #[test]
    fn test_hopcroft_combines_arc_weights() {
        // Test that arc weights are properly combined when merging states
        // with multiple arcs to the same target
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Two arcs with same label going to same state but different weights
        // In tropical semiring, min(1.0, 2.0) = 1.0
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));

        let result: VectorFst<TropicalWeight> = minimize_hopcroft(&fst).unwrap();

        // Should have same structure
        assert_eq!(result.num_states(), 2);

        // The combined arc should have weight 1.0 (min of 1.0 and 2.0)
        if let Some(start) = result.start() {
            let arcs: Vec<_> = result.arcs(start).collect();
            assert_eq!(arcs.len(), 1, "Should have one combined arc");
            assert_eq!(
                arcs[0].weight,
                TropicalWeight::new(1.0),
                "Weight should be min(1.0, 2.0) = 1.0"
            );
        }
    }

    /// The two branches of the doc example, equivalent only after pushing:
    /// one state fewer than the refinement without pushing, as many as
    /// Brzozowski's minimization.
    #[test]
    fn pushing_merges_states_equivalent_up_to_weight_placement() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        for _ in 0..4 {
            fst.add_state();
        }
        fst.set_start(0);
        fst.set_final(0, TropicalWeight::one());
        fst.set_final(2, TropicalWeight::new(3.0));
        fst.set_final(3, TropicalWeight::new(1.0));
        fst.add_arc(0, Arc::new(1, 1, TropicalWeight::new(1.0), 1));
        fst.add_arc(1, Arc::new(1, 1, TropicalWeight::new(2.0), 2));
        fst.add_arc(1, Arc::new(2, 2, TropicalWeight::new(3.0), 3));
        let h: VectorFst<TropicalWeight> = minimize_hopcroft(&fst).unwrap();
        let b: VectorFst<TropicalWeight> = crate::algorithms::minimize(&fst).unwrap();
        let m: VectorFst<TropicalWeight> = merge_equivalent_states(&fst).unwrap();
        assert_eq!((h.num_states(), b.num_states(), m.num_states()), (3, 3, 4));
        // pushed: the distances to a final state are 0, 4, 3, 1, so the arc
        // into the branching state carries 1 + 4, and the branches 2 + 3 - 4
        // and 3 + 1 - 4; the start's total, 0, is one
        let s = h.start().unwrap();
        assert_eq!(h.final_weight(s), Some(&TropicalWeight::one()));
        let a = h.arcs(s).next().unwrap();
        assert_eq!(a.weight, TropicalWeight::new(1.0 + 4.0));
        let mut w: Vec<f32> = h.arcs(a.nextstate).map(|a| *a.weight.value()).collect();
        w.sort_by(f32::total_cmp);
        assert_eq!(w, vec![0.0, 1.0]);
    }

    #[test]
    fn refinement_queues_the_smaller_of_uneven_blocks() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        for _ in 0..8 {
            fst.add_state();
        }
        fst.set_start(0);
        fst.set_final(7, TropicalWeight::one());

        // The arc entering the final-state block marks three of the seven
        // non-final states, leaving four states in the other half.
        for source in 0..3 {
            fst.add_arc(source, Arc::new(1, 1, TropicalWeight::one(), 7));
        }

        let result: VectorFst<TropicalWeight> = merge_equivalent_states(&fst).unwrap();
        assert_eq!(result.num_states(), 3);
    }

    /// Two states equivalent in exact arithmetic whose pushed weights differ
    /// in the last bit (`0.1 + (0.2 + 0.3)` against `0.3 + (0.2 + 0.1)`):
    /// merged, since weights are compared after rounding to a grid of step
    /// `MINIMIZE_DELTA`.
    #[test]
    fn pushed_weights_are_compared_after_quantization() {
        let w = Tropical64Weight::new;
        let mut fst = VectorFst::<Tropical64Weight>::new();
        // start 0; branches 1 and 2; through 3 and 4 to finals 5 and 6; a
        // final 7 reached directly
        for _ in 0..8 {
            fst.add_state();
        }
        fst.set_start(0);
        fst.add_arc(0, Arc::new(5, 5, w(0.0), 1));
        fst.add_arc(0, Arc::new(6, 6, w(0.0), 2));
        fst.add_arc(1, Arc::new(1, 1, w(0.1), 3));
        fst.add_arc(3, Arc::new(3, 3, w(0.2), 5));
        fst.set_final(5, w(0.3));
        fst.add_arc(2, Arc::new(1, 1, w(0.3), 4));
        fst.add_arc(4, Arc::new(3, 3, w(0.2), 6));
        fst.set_final(6, w(0.1));
        fst.add_arc(1, Arc::new(2, 2, w(0.6), 7));
        fst.add_arc(2, Arc::new(2, 2, w(0.6), 7));
        fst.set_final(7, w(0.0));
        assert_ne!(0.1 + (0.2 + 0.3), 0.3 + (0.2 + 0.1));
        let h: VectorFst<Tropical64Weight> = minimize_hopcroft(&fst).unwrap();
        // the start, the merged branches, the merged middle states, and the
        // merged finals
        assert_eq!(h.num_states(), 4);
        let p: VectorFst<Tropical64Weight> =
            crate::algorithms::parallel::minimize_parallel(&fst).unwrap();
        assert_eq!(p.num_states(), 4);
    }

    /// Rounding to a grid keeps infinities and rounds halves up.
    #[test]
    fn quantization_rounds_to_the_grid() {
        let q = |v: f64| *Tropical64Weight::new(v).quantize(0.25).value();
        assert_eq!(q(0.3), 0.25);
        assert_eq!(q(0.375), 0.5);
        assert_eq!(q(-0.3), -0.25);
        assert_eq!(q(f64::INFINITY), f64::INFINITY);
        assert_eq!(LogWeight::new(0.1).quantize(1.0), LogWeight::new(0.0));
        assert_eq!(
            BooleanWeight::new(true).quantize(1.0),
            BooleanWeight::new(true)
        );
    }

    /// Division in the Boolean semiring: by true, the weight itself; by
    /// false, the zero, undefined.
    #[test]
    fn boolean_division() {
        let (t, f) = (BooleanWeight::new(true), BooleanWeight::new(false));
        for side in [DivideType::Left, DivideType::Right, DivideType::Any] {
            assert_eq!(t.divide(&t, side).unwrap(), Some(t));
            assert_eq!(f.divide(&t, side).unwrap(), Some(f));
            assert_eq!(t.divide(&f, side).unwrap(), None);
            assert_eq!(f.divide(&f, side).unwrap(), None);
        }
    }

    /// A semiring that is not commutative is refused: weight pushing needs
    /// it.
    /// The placement follows the declared commutativity: in a
    /// non-commutative semiring the initial weight of a re-entered start
    /// state stays in front of every path, on an epsilon arc from a new
    /// start state; the final weights are left alone, since `x ⊗ f` is not
    /// `f ⊗ x` there.
    #[test]
    fn a_noncommutative_initial_weight_stays_on_a_start_state() {
        use crate::semiring::StringWeight;
        let w = StringWeight::from_string;
        assert!(!StringWeight::properties().commutative);
        let mut m = VectorFst::<StringWeight>::new();
        let s = m.add_state();
        m.set_start(s);
        m.set_final(s, StringWeight::one());
        m.add_arc(s, Arc::new(1, 1, w("xz"), s));
        put_initial_weight(&mut m, w("z"));
        assert_eq!(m.num_states(), 2);
        let start = m.start().unwrap();
        assert_ne!(start, s);
        assert_eq!(m.final_weight(start), None);
        let a: Vec<_> = m.arcs(start).collect();
        assert_eq!((a.len(), a[0].ilabel, a[0].olabel), (1, 0, 0));
        assert_eq!((&a[0].weight, a[0].nextstate), (&w("z"), s));
        assert_eq!(m.final_weight(s), Some(&StringWeight::one()));
        assert_eq!(m.arcs(s).next().unwrap().weight, w("xz"));
    }

    #[test]
    fn a_noncommutative_semiring_is_refused() {
        use crate::semiring::gallic::{GallicWeight, LeftGallic};
        let mut fst = VectorFst::<GallicWeight<TropicalWeight, LeftGallic>>::new();
        let s = fst.add_state();
        fst.set_start(s);
        fst.set_final(s, GallicWeight::one());
        let r: Result<VectorFst<_>> = minimize_hopcroft(&fst);
        assert!(matches!(
            r,
            Err(Error::SemiringRequirement {
                algorithm: "minimize_hopcroft",
                requirement: "commutative"
            })
        ));
    }
}
