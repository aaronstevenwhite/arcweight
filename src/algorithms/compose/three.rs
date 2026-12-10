//! Three-way composition.
//!
//! # References
//!
//! \[1\] Allauzen, C., and Mohri, M. 2008. 3-way composition of weighted
//!     finite-state transducers. In *Implementation and Applications of
//!     Automata (CIAA 2008)*. Lecture Notes in Computer Science, Springer,
//!     262–273. <https://doi.org/10.1007/978-3-540-70844-5_27>

use super::ComposeOptions;
use super::engine::{
    Chain, MatcherKind, StateTable, require_commutative, times_part, times_right_arc,
};
use super::filter::{EpsilonFilter, EpsilonSummary, MoveKind, SequenceFilter};
use super::lazy::{SlotTable, materialize_source};
use super::provenance::Provenance;
use super::source::{ArcRef, ArcSource, Leaf};
use super::special::{
    Hit, Lookup, MatchSide, Special, SpecialKind, SpecialMatcher, failure_final, special_hits,
};
use crate::arc::Arc;
use crate::fst::{Fst, Label, MutableFst, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};
use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::{Arc as Shared, Mutex};

const ALGORITHM: &str = "three-way composition";

/// The composition $`T_1 \circ T_2 \circ T_3`$ of three arc sources,
/// built by matching the arcs of the outer machines together against the
/// middle one, and expanded state by state when read.
///
/// A state is expanded the first time its arcs, final weight, or provenance
/// is read, and the expansion is kept for the life of the composition and
/// never evicted, as in [`LazyCompose`](super::LazyCompose).
/// [`ComposeOptions::max_states`] bounds the composed states and
/// [`ComposeOptions::max_work`] the moves examined (see Errors).
///
/// This is the 3-way composition of Allauzen and Mohri \[1\]. A state is a
/// triple of operand states with one filter state for each of the two
/// compositions, $`T_1 \circ T_2`$ (the *inner* filter) and
/// $`(T_1 \circ T_2) \circ T_3`$ (the *outer* filter). From it, the arcs of
/// $`T_1 \circ T_2`$ are formed only for the shared-tape labels the state
/// of $`T_3`$ reads, and for epsilon: for each label $`x`$ that $`T_3`$
/// reads, the middle machine's arcs writing $`x`$ and the left machine's
/// arcs writing what they read. No state or arc of $`T_1 \circ T_2`$ that
/// $`T_3`$ cannot follow is formed. The epsilon moves are those of
/// Section 4.1 of \[1\]: the inner filter interleaves the epsilons of
/// $`T_1`$ and $`T_2`$, and the outer filter interleaves the epsilons of
/// their composition with those of $`T_3`$. With [`MatchFilter`] at both
/// nodes these are the filters $`M_1`$ and $`M_2`$ of \[1\]. Every
/// [`EpsilonFilter`] can serve at either node, because such a filter reads
/// only whether a state's arcs include shared epsilons, which is known
/// without forming the arcs.
///
/// The result is the machine of the nested composition
/// [`LazyCompose`](super::LazyCompose)`(LazyCompose(T1, T2, inner),
/// T3, outer)` (and for [`SequenceFilter`] at both nodes, of
/// [`compose_chain`](super::compose_chain) of the three machines), state
/// for state, arc for arc, with the same weights to the last bit and the
/// same provenance: arcs leave each state in the nested composition's
/// order, and every weight is multiplied in the canonical order of
/// [`Provenance`]. Only the work differs. The nested composition forms
/// every arc of each expanded state of $`T_1 \circ T_2`$, and creates its
/// targets, whether $`T_3`$ reads them or not; three-way composition forms
/// none of these, but forms the arcs of a pair of $`T_1`$ and $`T_2`$
/// states again for each state of $`T_3`$ it is paired with, where the
/// nested composition keeps them.
///
/// Leaves are numbered left to right through the three operands, so an
/// operand may itself be a composition.
///
/// # Special labels
///
/// Each node may match a sigma, rho, or phi label (see
/// [`special`](super::special)) on either side:
/// [`ComposeOptions::special`] sets the same matcher at both nodes, as
/// [`compose_chain`](super::compose_chain) does, and
/// [`ThreeWayCompose::with_specials`] sets each. The result and the
/// refusals are those of the nested composition with the same matchers.
///
/// - On the left machine's output, the left arcs a middle arc matches are
///   looked up by the label it reads, as in pairwise composition.
/// - On the middle machine's input, a special arc stands for labels of the
///   left machine, so the arcs it contributes are formed for every label
///   the left state writes and then selected by their output label.
/// - On the right machine's input, the labels a right state reads through
///   its explicit arcs and the states its failure arcs reach are finite
///   unless a sigma, rho, or phi self-loop arc reads every label. When
///   finite, the composed arcs of the left and middle machines are formed
///   for those labels alone; otherwise for every label the middle state
///   writes.
/// - On the middle machine's output, the composition of the left and
///   middle machines carries the special arcs, and its arcs are looked up
///   by label without forming the others (a lateral matcher): the arcs
///   writing a label the right machine reads, its special arcs, and,
///   through a failure arc, those of the composed state it reaches. Under
///   [`MatcherKind::Sorted`] every arc of the composed state is formed, to
///   refuse a state that is not sorted by output label as nested
///   composition does.
///
/// In the first two cases the special arcs' matches are computed for every
/// label the other operand offers, as nested composition computes them, so
/// that the same operands are refused; the explicit arcs are still formed
/// only for what the right machine reads.
///
/// # Semiring requirements
///
/// Commutative.
///
/// # Complexity
///
/// Expanding a state with operand states $`q_1, q_2, q_3`$ costs
/// $`O(|E[q_1]| + |E[q_2]| + |E[q_3]|)`$ to read and index their arcs
/// (each index is built once per operand state), plus a binary search and
/// constant work for each pair of matched operand arcs it forms, plus
/// $`O(k \log k)`$ to order its $`k`$ arcs. \[1\] gives
/// $`O(|T|_Q\, d(T_1)\, d(T_3) + |T|_E)`$ for its lateral strategy with
/// hashing.
///
/// # Errors
///
/// [`ThreeWayCompose::new`] refuses a semiring that is not commutative
/// ([`Error::SemiringRequirement`]), incompatible symbol tables between
/// the left and middle or the middle and right operands
/// ([`Error::IncompatibleSymbols`], unless
/// [`ComposeOptions::check_symbols`] is `false`), a sigma or rho label of
/// epsilon ([`Error::Precondition`]), and a zero state budget. Expansion
/// fails with [`Error::BudgetExceeded`] or [`Error::WorkBudgetExceeded`]
/// when a budget of [`ComposeOptions`] is exceeded; with
/// [`Error::Precondition`] under [`MatcherKind::Sorted`] when a state of
/// the middle or right machine is not sorted by input label (at a node
/// without a special label) or a state of the operand with the special
/// arcs is not sorted by its shared-tape label; and with
/// [`Error::Precondition`] where nested composition refuses a special
/// label: the other operand carrying it, a state with two failure arcs, a
/// cycle of failure arcs, and an undetermined automatic rewrite.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::compose::{compose_three, ArcSource, ComposeOptions};
///
/// # fn main() -> arcweight::Result<()> {
/// // 1 -> 2, then 2 -> 3 or 4 -> 5, then 3 -> 6: only the 2 -> 3 arc of the
/// // middle machine is read.
/// let line = |arcs: &[(u32, u32)]| {
///     let mut t = VectorFst::<TropicalWeight>::new();
///     let s = t.add_state();
///     let f = t.add_state();
///     t.set_start(s);
///     t.set_final(f, TropicalWeight::one());
///     for &(i, o) in arcs {
///         t.add_arc(s, Arc::new(i, o, TropicalWeight::new(1.0), f));
///     }
///     t
/// };
/// let (t1, t2, t3) = (line(&[(1, 2)]), line(&[(2, 3), (4, 5)]), line(&[(3, 6)]));
/// let c = compose_three(&t1, &t2, &t3, &ComposeOptions::default())?;
/// let (m, _): (VectorFst<TropicalWeight>, _) = c.materialize()?;
/// assert_eq!(m.num_states(), 2);
/// let arc = m.arcs(0).next().expect("one arc");
/// assert_eq!((arc.ilabel, arc.olabel, arc.weight), (1, 6, TropicalWeight::new(3.0)));
/// # Ok(())
/// # }
/// ```
///
/// [`MatchFilter`]: super::MatchFilter
pub struct ThreeWayCompose<W: Semiring, A, B, C, F: EpsilonFilter, G: EpsilonFilter> {
    engine: Mutex<Engine<W, A, B, C, F, G>>,
    cache: SlotTable<Expansion<W>>,
    /// the number of leaves of each operand
    leaves: [usize; 3],
    /// the left operand's input table and the right operand's output table
    symbols: [Option<std::sync::Arc<crate::utils::SymbolTable>>; 2],
}

impl<W, A, B, C, F, G> std::fmt::Debug for ThreeWayCompose<W, A, B, C, F, G>
where
    W: Semiring,
    F: EpsilonFilter,
    G: EpsilonFilter,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreeWayCompose")
            .field("leaves", &self.leaves)
            .finish_non_exhaustive()
    }
}

/// The three-way composition of three machines under [`SequenceFilter`] at
/// both nodes, as [`compose_three`] returns it.
pub type ComposeThree<'a, W, F1, F2, F3> =
    ThreeWayCompose<W, Leaf<'a, F1>, Leaf<'a, F2>, Leaf<'a, F3>, SequenceFilter, SequenceFilter>;

/// Returns the three-way composition $`T_1 \circ T_2 \circ T_3`$ of three
/// machines under [`SequenceFilter`] at both nodes, the filter of
/// [`compose_chain`](super::compose_chain), whose machine it equals.
///
/// # Errors
///
/// As for [`ThreeWayCompose::new`].
pub fn compose_three<'a, W, F1, F2, F3>(
    t1: &'a F1,
    t2: &'a F2,
    t3: &'a F3,
    options: &ComposeOptions,
) -> Result<ComposeThree<'a, W, F1, F2, F3>>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    F3: Fst<W>,
{
    ThreeWayCompose::new(
        Leaf(t1),
        Leaf(t2),
        Leaf(t3),
        SequenceFilter::default(),
        SequenceFilter::default(),
        options,
    )
}

/// The arcs and final weight of one expanded state, with the position of
/// the arc each operand followed (`None` when it stayed).
#[derive(Debug)]
struct Expansion<W: Semiring> {
    final_weight: Option<W>,
    arcs: Vec<Arc<W>>,
    sources: Vec<[Option<u32>; 3]>,
    /// For arcs that followed failure arcs, or arcs of $`T_1 \circ T_2`$ at
    /// other pairs, by arc index (ascending): every operand arc they
    /// followed, in the order of the nested composition's provenance, in
    /// place of `sources`.
    chains: Vec<(u32, Box<[(u8, ArcRef)]>)>,
    /// When the final weight followed failure arcs: the operand arcs and
    /// final arcs it multiplies, in provenance order, and the operand
    /// states whose final weights it multiplies.
    final_refs: FinalRefs,
}

/// A factor of a final weight's provenance: an operand arc, or the final
/// arcs of an operand state.
#[derive(Debug, Clone, Copy)]
enum FinalItem {
    Arc(u8, ArcRef),
    FinalArcs(u8, StateId),
}

/// An index cache: label-ordered permutations of unsorted operand states.
type Perms = FxHashMap<StateId, Shared<[u32]>>;

/// The provenance of a final weight of three-way composition: the factors
/// and the state of each machine whose final weight it multiplies.
type FinalRefs = Option<Box<(Vec<FinalItem>, [StateId; 3])>>;

/// The failure arcs of $`T_1 \circ T_2`$ to a final pair, and that pair's
/// index.
type FailureChain<W, S> = (Vec<InnerArc<W, S>>, usize);

/// The construction: the operands, the two filters, the special matchers,
/// and the state tables.
struct Engine<W, A, B, C, F: EpsilonFilter, G: EpsilonFilter> {
    left: A,
    middle: B,
    right: C,
    inner: F,
    outer: G,
    matcher: MatcherKind,
    /// The special matchers of the inner and outer nodes.
    specials: [Option<Special>; 2],
    /// The pairs of left and middle states, with an inner filter state,
    /// that occur in states.
    pairs: StateTable<F::State>,
    /// The states: a pair, a right state, and an outer filter state.
    table: StateTable<G::State>,
    /// Label-ordered permutations of unsorted operand states: left states
    /// by output label, middle states by output label, right states by
    /// input label.
    index: [Perms; 3],
    _weight: std::marker::PhantomData<W>,
}

/// The order of the arcs of one operand state by one of their labels, ties
/// in position order.
struct ByLabel<W: Semiring> {
    perm: Option<Shared<[u32]>>,
    key: fn(&Arc<W>) -> Label,
}

impl<W: Semiring> ByLabel<W> {
    /// Orders `arcs` of state `q` by `key`, through a permutation kept in
    /// `cache` when they are not already in that order.
    fn new(arcs: &[Arc<W>], cache: &mut Perms, q: StateId, key: fn(&Arc<W>) -> Label) -> Self {
        let sorted = arcs.windows(2).all(|p| key(&p[0]) <= key(&p[1]));
        let perm = if sorted {
            None
        } else {
            Some(
                cache
                    .entry(q)
                    .or_insert_with(|| {
                        let mut p: Vec<u32> = (0..arcs.len() as u32).collect();
                        // stable: ties keep position order
                        p.sort_by_key(|&i| key(&arcs[i as usize]));
                        p.into()
                    })
                    .clone(),
            )
        };
        ByLabel { perm, key }
    }

    fn position(&self, k: usize) -> usize {
        match &self.perm {
            None => k,
            Some(p) => p[k] as usize,
        }
    }

    fn label(&self, arcs: &[Arc<W>], k: usize) -> Label {
        (self.key)(&arcs[self.position(k)])
    }

    /// Returns the ranks of the arcs with label `l`.
    fn ranks(&self, arcs: &[Arc<W>], l: Label) -> Range<usize> {
        let lo = partition_point(arcs.len(), |k| self.label(arcs, k) < l);
        let hi = partition_point(arcs.len(), |k| self.label(arcs, k) <= l);
        lo..hi
    }

    /// Returns the positions of the arcs with label `l`, ascending.
    fn with<'s>(&'s self, arcs: &'s [Arc<W>], l: Label) -> impl Iterator<Item = usize> + 's {
        self.ranks(arcs, l).map(move |k| self.position(k))
    }

    /// Returns the distinct labels above epsilon, ascending.
    fn labels(&self, arcs: &[Arc<W>]) -> Vec<Label> {
        let mut out: Vec<Label> = Vec::new();
        for k in self.ranks(arcs, 0).end..arcs.len() {
            let l = self.label(arcs, k);
            if out.last() != Some(&l) {
                out.push(l);
            }
        }
        out
    }
}

fn partition_point(n: usize, pred: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The summary of an operand state's shared-tape labels, as
/// [`EpsilonSummary`] forms it.
fn summary(labels: impl Iterator<Item = Label>, is_final: bool) -> EpsilonSummary {
    let (mut epsilons, mut all) = (false, true);
    for l in labels {
        epsilons |= l == 0;
        all &= l == 0;
    }
    EpsilonSummary {
        epsilons,
        only_epsilons: all && !is_final,
    }
}

/// The shared-tape labels of a matched operand state as the filter sees
/// them: under a phi label of 0, its epsilon arcs are failure arcs, not
/// epsilon moves.
fn filter_label(l: Label, sp: &Special) -> Label {
    if l == 0 && sp.epsilon_fails() {
        Label::MAX
    } else {
        l
    }
}

/// The order key of an arc of $`T_1 \circ T_2`$ at a pair, the order in
/// which nested composition forms them. Without a special label:
/// `(0, p1, 0)` for the left move along left arc `p1`, `(0, p1, 1 + p2)`
/// for its match with middle arc `p2`, and `(1, p2, 0)` for the right
/// move along middle arc `p2`. With one, the matched operand's epsilon
/// moves come first, `(0, p, 0)` along its arc `p`, then for each arc `p`
/// of the other operand its epsilon move `(1, p, 0)` and its `k`-th match
/// `(1, p, 1 + k)`.
type InnerKey = (u8, u32, u32);

/// An admitted move of $`T_1 \circ T_2`$ at a pair.
#[derive(Clone)]
struct InnerArc<W, FS> {
    key: InnerKey,
    ilabel: Label,
    olabel: Label,
    weight: W,
    target: (StateId, StateId, FS),
    /// The pair it leaves.
    at: [StateId; 2],
    sources: [Option<u32>; 2],
    /// The arcs of the operand it followed through failure arcs.
    chain: Option<Chain>,
}

impl<W, FS> InnerArc<W, FS> {
    /// Appends the operand arcs it followed, left operand first.
    fn push_refs(&self, out: &mut Vec<(u8, ArcRef)>) {
        for op in 0..2u8 {
            match &self.chain {
                Some((o, refs)) if *o == op => out.extend(refs.iter().map(|&r| (op, r))),
                _ => {
                    if let Some(position) = self.sources[op as usize] {
                        out.push((
                            op,
                            ArcRef {
                                state: self.at[op as usize],
                                position,
                            },
                        ));
                    }
                }
            }
        }
    }
}

/// The order key of a move of the composition, the order in which nested
/// composition forms them: `(phase, other, group, inner, k)`. Without a
/// special label, the moves of an inner arc by its key, the left move
/// (`k = 0`) before the matches with right arcs `p3` (`k = 1 + p3`), then
/// the right moves along right arcs last (phase 1, `other = p3`). With a
/// special label on the right machine, its epsilon moves first (phase 0,
/// `other = p3`), then for each inner arc its left move and its `k`-th
/// match `1 + k`. With one on $`T_1 \circ T_2`$, its epsilon moves first
/// (phase 0), then for each right arc `p3` its right move (group 0), its
/// explicit matches (group 1) and its special matches (group 2) in the
/// order of their inner arcs.
type OuterKey = (u8, u32, u8, InnerKey, u32);

const NO_INNER: InnerKey = (0, 0, 0);

/// The operand arcs a move of the composition followed: the arc position
/// of each operand at the state, or every arc in provenance order.
enum Refs {
    Plain([Option<u32>; 3]),
    Full(Box<[(u8, ArcRef)]>),
}

/// An admitted move of the composition.
struct Pending<W, FS, GS> {
    key: OuterKey,
    ilabel: Label,
    olabel: Label,
    weight: W,
    target: (StateId, StateId, FS, StateId, GS),
    refs: Refs,
}

/// What a filter admits at one state, by move kind.
struct Admits<FS> {
    left: Option<FS>,
    right: Option<FS>,
    epsilon_match: Option<FS>,
    label_match: Option<FS>,
}

impl<FS: Clone> Admits<FS> {
    fn of<E: EpsilonFilter<State = FS>>(filter: &E) -> Self {
        Admits {
            left: filter.admit(MoveKind::Left),
            right: filter.admit(MoveKind::Right),
            epsilon_match: filter.admit(MoveKind::Match { epsilon: true }),
            label_match: filter.admit(MoveKind::Match { epsilon: false }),
        }
    }

    fn matching(&self, label: Label) -> &Option<FS> {
        if label == 0 {
            &self.epsilon_match
        } else {
            &self.label_match
        }
    }
}

/// The final weight of $`T_1 \circ T_2`$ at a pair, with its provenance:
/// the operand arcs and final arcs it multiplies, and the operand states
/// whose final weights it multiplies.
#[derive(Clone)]
struct PairFinal<W> {
    weight: W,
    items: Vec<FinalItem>,
    ends: [StateId; 2],
}

/// The inner node: the left and middle machines, their special matcher,
/// and the matcher kind.
struct InnerNode<'a, W, A, B> {
    left: &'a A,
    middle: &'a B,
    special: Option<Special>,
    kind: MatcherKind,
    _weight: std::marker::PhantomData<W>,
}

/// A state of $`T_1 \circ T_2`$, a pair with an inner filter state, whose
/// arcs are formed by output label when asked for.
struct Pair<'a, W: Semiring, FS> {
    q: [StateId; 2],
    fs: FS,
    arcs1: Cow<'a, [Arc<W>]>,
    arcs2: Cow<'a, [Arc<W>]>,
    /// left arcs by output label, middle arcs by output label
    by1: ByLabel<W>,
    by2: ByLabel<W>,
    /// The matched operand's arcs, under a special label.
    lookup: Option<Lookup<'a, W>>,
    admits: Admits<FS>,
    fin: Option<PairFinal<W>>,
    /// Under a special label, the matches through special arcs of each
    /// shared-tape label of the other operand.
    hits: FxHashMap<Label, Vec<Hit<W>>>,
    /// With the special label on the middle machine: those matches by
    /// their output label, as (label, index in `hits`).
    hits_by_output: FxHashMap<Label, Vec<(Label, usize)>>,
    /// The admitted arcs by output label, in key order, once formed.
    formed: FxHashMap<Label, Shared<[InnerArc<W, FS>]>>,
}

impl<'a, W, A, B> InnerNode<'a, W, A, B>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
{
    /// Returns pair `(q1, q2)` in filter state `fs`: its arcs indexed, the
    /// filter's admissions, its final weight, and, under a special label,
    /// every match through special arcs (as nested composition forms them,
    /// so that the same operands are refused).
    fn pair<F: EpsilonFilter>(
        &self,
        filter: &mut F,
        [x1, x2]: [&mut Perms; 2],
        (q1, q2, fs): (StateId, StateId, F::State),
    ) -> Result<Pair<'a, W, F::State>> {
        let (left, middle) = (self.left, self.middle);
        let arcs1 = left.arcs(q1)?;
        let arcs2 = middle.arcs(q2)?;
        let fin1 = left.final_weight(q1)?;
        let fin2 = middle.final_weight(q2)?;
        let by1 = ByLabel::new(&arcs1, x1, q1, |a| a.olabel);
        let by2 = ByLabel::new(&arcs2, x2, q2, |a| a.olabel);
        let mut hits: FxHashMap<Label, Vec<Hit<W>>> = FxHashMap::default();
        let mut hits_by_output: FxHashMap<Label, Vec<(Label, usize)>> = FxHashMap::default();
        let (lookup, fin) = match self.special {
            None => {
                if self.kind == MatcherKind::Sorted
                    && !arcs2.windows(2).all(|p| p[0].ilabel <= p[1].ilabel)
                {
                    return Err(unsorted("middle", q2));
                }
                filter.set_summaries(
                    if F::READS_LEFT {
                        EpsilonSummary::of_left(&arcs1, fin1.is_some())
                    } else {
                        EpsilonSummary::default()
                    },
                    if F::READS_RIGHT {
                        EpsilonSummary::of_right(&arcs2, fin2.is_some())
                    } else {
                        EpsilonSummary::default()
                    },
                    &fs,
                );
                let fin = match (&fin1, &fin2) {
                    (Some(w1), Some(w2)) => {
                        let w = if middle.num_leaves() == 1 {
                            w1.times(w2)
                        } else {
                            times_part(middle, Some(w1.clone()), &[], Some(q2))?
                                .expect("the left factor is present")
                        };
                        (!Semiring::is_zero(&w)).then(|| PairFinal {
                            weight: w,
                            items: vec![FinalItem::FinalArcs(0, q1), FinalItem::FinalArcs(1, q2)],
                            ends: [q1, q2],
                        })
                    }
                    _ => None,
                };
                (None, fin)
            }
            Some(sp) if sp.side == MatchSide::Left => {
                let lookup = Lookup::new(left, q1, &sp, self.kind, SPECIAL)?;
                for (po, a) in arcs2.iter().enumerate() {
                    if a.ilabel != 0 && a.ilabel == sp.label {
                        return Err(carries("right", "reads", po, q2, a.ilabel));
                    }
                }
                let matched_final = failure_final(left, q1, fin1, &sp, self.kind, SPECIAL)?;
                filter.set_summaries(
                    summary(
                        arcs1.iter().map(|a| filter_label(a.olabel, &sp)),
                        matched_final.is_some(),
                    ),
                    EpsilonSummary::of_right(&arcs2, fin2.is_some()),
                    &fs,
                );
                for l in
                    ByLabel::new(&arcs2, &mut Perms::default(), q2, |a| a.ilabel).labels(&arcs2)
                {
                    let explicit = lookup.find(&sp, l).next().is_some();
                    let h = special_hits(left, &lookup, q1, &sp, l, explicit, self.kind, SPECIAL)?;
                    hits.insert(l, h);
                }
                let fin = match (matched_final, &fin2) {
                    (Some((w1, chain, end)), Some(w2)) => {
                        let part = if chain.is_empty() || left.num_leaves() == 1 {
                            w1
                        } else {
                            times_part(left, None, &chain, Some(end))?
                                .expect("the left part has a factor")
                        };
                        let w = if middle.num_leaves() == 1 {
                            part.times(w2)
                        } else {
                            times_part(middle, Some(part), &[], Some(q2))?
                                .expect("the left factor is present")
                        };
                        (!Semiring::is_zero(&w)).then(|| {
                            let mut items: Vec<FinalItem> =
                                chain.iter().map(|&r| FinalItem::Arc(0, r)).collect();
                            items.push(FinalItem::FinalArcs(0, end));
                            items.push(FinalItem::FinalArcs(1, q2));
                            PairFinal {
                                weight: w,
                                items,
                                ends: [end, q2],
                            }
                        })
                    }
                    _ => None,
                };
                (Some(lookup), fin)
            }
            Some(sp) => {
                let lookup = Lookup::new(middle, q2, &sp, self.kind, SPECIAL)?;
                for (po, a) in arcs1.iter().enumerate() {
                    if a.olabel != 0 && a.olabel == sp.label {
                        return Err(carries("left", "writes", po, q1, a.olabel));
                    }
                }
                let matched_final = failure_final(middle, q2, fin2, &sp, self.kind, SPECIAL)?;
                filter.set_summaries(
                    EpsilonSummary::of_left(&arcs1, fin1.is_some()),
                    summary(
                        arcs2.iter().map(|a| filter_label(a.ilabel, &sp)),
                        matched_final.is_some(),
                    ),
                    &fs,
                );
                for l in by1.labels(&arcs1) {
                    let explicit = lookup.find(&sp, l).next().is_some();
                    let h =
                        special_hits(middle, &lookup, q2, &sp, l, explicit, self.kind, SPECIAL)?;
                    for (j, hit) in h.iter().enumerate() {
                        hits_by_output
                            .entry(hit.arc.olabel)
                            .or_default()
                            .push((l, j));
                    }
                    hits.insert(l, h);
                }
                let fin = match (&fin1, matched_final) {
                    (Some(w1), Some((_, chain, end))) => {
                        let w = times_part(middle, Some(w1.clone()), &chain, Some(end))?
                            .expect("the left factor is present");
                        (!Semiring::is_zero(&w)).then(|| {
                            let mut items = vec![FinalItem::FinalArcs(0, q1)];
                            items.extend(chain.iter().map(|&r| FinalItem::Arc(1, r)));
                            items.push(FinalItem::FinalArcs(1, end));
                            PairFinal {
                                weight: w,
                                items,
                                ends: [q1, end],
                            }
                        })
                    }
                    _ => None,
                };
                (Some(lookup), fin)
            }
        };
        Ok(Pair {
            q: [q1, q2],
            admits: Admits::of(&*filter),
            fs,
            arcs1,
            arcs2,
            by1,
            by2,
            lookup,
            fin,
            hits,
            hits_by_output,
            formed: FxHashMap::default(),
        })
    }

    /// Returns the admitted arcs of `pair` with output label `x`, in key
    /// order.
    fn with_output<FS: Clone>(
        &self,
        pair: &mut Pair<'a, W, FS>,
        x: Label,
        examined: &mut usize,
    ) -> Result<Shared<[InnerArc<W, FS>]>> {
        if let Some(f) = pair.formed.get(&x) {
            return Ok(f.clone());
        }
        let mut out = Vec::new();
        self.form(pair, x, &mut out, examined)?;
        out.sort_unstable_by_key(|a| a.key);
        let out: Shared<[InnerArc<W, FS>]> = out.into();
        pair.formed.insert(x, out.clone());
        Ok(out)
    }

    /// Returns the distinct output labels above epsilon that arcs of
    /// `pair` may write, ascending.
    fn output_labels<FS>(&self, pair: &Pair<'a, W, FS>) -> Vec<Label> {
        let mut labels = pair.by2.labels(&pair.arcs2);
        if !pair.hits_by_output.is_empty() {
            labels.extend(pair.hits_by_output.keys().copied().filter(|&l| l != 0));
            labels.sort_unstable();
            labels.dedup();
        }
        labels
    }

    fn form<FS: Clone>(
        &self,
        pair: &Pair<'a, W, FS>,
        x: Label,
        out: &mut Vec<InnerArc<W, FS>>,
        examined: &mut usize,
    ) -> Result<()> {
        let (left, middle) = (self.left, self.middle);
        let [q1, q2] = pair.q;
        let (arcs1, arcs2) = (&*pair.arcs1, &*pair.arcs2);
        let fa = &pair.admits;
        let arc = |key, ilabel, olabel, weight, target, sources, chain| InnerArc {
            key,
            ilabel,
            olabel,
            weight,
            target,
            at: [q1, q2],
            sources,
            chain,
        };
        match self.special {
            None => {
                if x == 0 {
                    *examined += pair.by1.ranks(arcs1, 0).len();
                    if let Some(n) = &fa.left {
                        for p1 in pair.by1.with(arcs1, 0) {
                            let a1 = &arcs1[p1];
                            out.push(arc(
                                (0, p1 as u32, 0),
                                a1.ilabel,
                                0,
                                a1.weight.clone(),
                                (a1.nextstate, q2, n.clone()),
                                [Some(p1 as u32), None],
                                None,
                            ));
                        }
                    }
                }
                for p2 in pair.by2.with(arcs2, x) {
                    let a2 = &arcs2[p2];
                    *examined += pair.by1.ranks(arcs1, a2.ilabel).len();
                    if let Some(n) = fa.matching(a2.ilabel) {
                        for p1 in pair.by1.with(arcs1, a2.ilabel) {
                            let a1 = &arcs1[p1];
                            out.push(arc(
                                (0, p1 as u32, 1 + p2 as u32),
                                a1.ilabel,
                                a2.olabel,
                                times_right_arc(middle, &a1.weight, (q2, p2 as u32), &a2.weight)?,
                                (a1.nextstate, a2.nextstate, n.clone()),
                                [Some(p1 as u32), Some(p2 as u32)],
                                None,
                            ));
                        }
                    }
                    if a2.ilabel == 0 {
                        *examined += 1;
                        if let Some(n) = &fa.right {
                            out.push(arc(
                                (1, p2 as u32, 0),
                                0,
                                a2.olabel,
                                a2.weight.clone(),
                                (q1, a2.nextstate, n.clone()),
                                [None, Some(p2 as u32)],
                                None,
                            ));
                        }
                    }
                }
            }
            Some(sp) if sp.side == MatchSide::Left => {
                let lookup = pair.lookup.as_ref().expect("a special pair has a lookup");
                if x == 0 && !sp.epsilon_fails() {
                    for p1 in lookup.find(&sp, 0) {
                        *examined += 1;
                        let a1 = &lookup.arcs[p1];
                        if let Some(n) = &fa.left {
                            out.push(arc(
                                (0, p1 as u32, 0),
                                a1.ilabel,
                                0,
                                a1.weight.clone(),
                                (a1.nextstate, q2, n.clone()),
                                [Some(p1 as u32), None],
                                None,
                            ));
                        }
                    }
                }
                for p2 in pair.by2.with(arcs2, x) {
                    let a2 = &arcs2[p2];
                    let l = a2.ilabel;
                    if l == 0 {
                        *examined += 1;
                        if let Some(n) = &fa.right {
                            out.push(arc(
                                (1, p2 as u32, 0),
                                0,
                                a2.olabel,
                                a2.weight.clone(),
                                (q1, a2.nextstate, n.clone()),
                                [None, Some(p2 as u32)],
                                None,
                            ));
                        }
                        if sp.epsilon_fails() {
                            continue;
                        }
                    }
                    let mut k = 0u32;
                    for p1 in lookup.find(&sp, l) {
                        *examined += 1;
                        k += 1;
                        let a1 = &lookup.arcs[p1];
                        if let Some(n) = fa.matching(l) {
                            out.push(arc(
                                (1, p2 as u32, k),
                                a1.ilabel,
                                a2.olabel,
                                times_right_arc(middle, &a1.weight, (q2, p2 as u32), &a2.weight)?,
                                (a1.nextstate, a2.nextstate, n.clone()),
                                [Some(p1 as u32), Some(p2 as u32)],
                                None,
                            ));
                        }
                    }
                    if l == 0 {
                        continue;
                    }
                    for h in pair.hits.get(&l).map(Vec::as_slice).unwrap_or(&[]) {
                        *examined += 1;
                        k += 1;
                        if let Some(n) = fa.matching(l) {
                            let part = if !h.chain.is_empty() && left.num_leaves() > 1 {
                                times_part(left, None, &h.chain, None)?
                                    .expect("the left part has a factor")
                            } else {
                                h.arc.weight.clone()
                            };
                            out.push(arc(
                                (1, p2 as u32, k),
                                h.arc.ilabel,
                                a2.olabel,
                                times_right_arc(middle, &part, (q2, p2 as u32), &a2.weight)?,
                                (h.arc.nextstate, a2.nextstate, n.clone()),
                                [h.at, Some(p2 as u32)],
                                (!h.chain.is_empty()).then(|| (0, h.chain.clone().into())),
                            ));
                        }
                    }
                }
            }
            Some(sp) => {
                let lookup = pair.lookup.as_ref().expect("a special pair has a lookup");
                // the middle machine's epsilon moves that write x
                if !sp.epsilon_fails() {
                    for p2 in pair.by2.with(arcs2, x) {
                        let a2 = &arcs2[p2];
                        if a2.ilabel != 0 {
                            continue;
                        }
                        *examined += 1;
                        if let Some(n) = &fa.right {
                            out.push(arc(
                                (0, p2 as u32, 0),
                                0,
                                a2.olabel,
                                a2.weight.clone(),
                                (q1, a2.nextstate, n.clone()),
                                [None, Some(p2 as u32)],
                                None,
                            ));
                        }
                    }
                }
                // the left machine's epsilon moves, and their matches with
                // the middle machine's epsilon arcs that write x
                for p1 in pair.by1.with(arcs1, 0) {
                    let a1 = &arcs1[p1];
                    if x == 0 {
                        *examined += 1;
                        if let Some(n) = &fa.left {
                            out.push(arc(
                                (1, p1 as u32, 0),
                                a1.ilabel,
                                0,
                                a1.weight.clone(),
                                (a1.nextstate, q2, n.clone()),
                                [Some(p1 as u32), None],
                                None,
                            ));
                        }
                    }
                    if sp.epsilon_fails() {
                        continue;
                    }
                    for (k, p2) in lookup.find(&sp, 0).enumerate() {
                        let a2 = &lookup.arcs[p2];
                        if a2.olabel != x {
                            continue;
                        }
                        *examined += 1;
                        if let Some(n) = fa.matching(0) {
                            out.push(arc(
                                (1, p1 as u32, 1 + k as u32),
                                a1.ilabel,
                                a2.olabel,
                                times_right_arc(middle, &a1.weight, (q2, p2 as u32), &a2.weight)?,
                                (a1.nextstate, a2.nextstate, n.clone()),
                                [Some(p1 as u32), Some(p2 as u32)],
                                None,
                            ));
                        }
                    }
                }
                // explicit matches of labels above epsilon that write x
                for p2 in pair.by2.with(arcs2, x) {
                    let a2 = &arcs2[p2];
                    let l = a2.ilabel;
                    if l == 0 || l == sp.label {
                        continue;
                    }
                    let k = lookup
                        .find(&sp, l)
                        .position(|p| p == p2)
                        .expect("an arc is found by its own label");
                    *examined += pair.by1.ranks(arcs1, l).len();
                    if let Some(n) = fa.matching(l) {
                        for p1 in pair.by1.with(arcs1, l) {
                            let a1 = &arcs1[p1];
                            out.push(arc(
                                (1, p1 as u32, 1 + k as u32),
                                a1.ilabel,
                                a2.olabel,
                                times_right_arc(middle, &a1.weight, (q2, p2 as u32), &a2.weight)?,
                                (a1.nextstate, a2.nextstate, n.clone()),
                                [Some(p1 as u32), Some(p2 as u32)],
                                None,
                            ));
                        }
                    }
                }
                // matches through special arcs that write x
                for &(l, j) in pair
                    .hits_by_output
                    .get(&x)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
                {
                    let h = &pair.hits[&l][j];
                    let explicit = lookup.find(&sp, l).count();
                    *examined += pair.by1.ranks(arcs1, l).len();
                    let Some(n) = fa.matching(l) else {
                        continue;
                    };
                    for p1 in pair.by1.with(arcs1, l) {
                        let a1 = &arcs1[p1];
                        let w = if h.chain.is_empty() {
                            let at = h.at.expect("a hit without failure arcs has a position");
                            times_right_arc(middle, &a1.weight, (q2, at), &h.arc.weight)?
                        } else {
                            times_part(middle, Some(a1.weight.clone()), &h.chain, None)?
                                .expect("the left factor is present")
                        };
                        out.push(arc(
                            (1, p1 as u32, 1 + (explicit + j) as u32),
                            a1.ilabel,
                            h.arc.olabel,
                            w,
                            (a1.nextstate, h.arc.nextstate, n.clone()),
                            [Some(p1 as u32), h.at],
                            (!h.chain.is_empty()).then(|| (1, h.chain.clone().into())),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns the canonical product (in the order of [`Provenance`]) of
    /// the leaf factors of the arcs `arcs` of $`T_1 \circ T_2`$, followed
    /// in path order, and of the final weight `end`, if given: the product
    /// nested composition forms with `times_part` on the inner node.
    fn product<FS>(&self, arcs: &[&InnerArc<W, FS>], end: Option<&PairFinal<W>>) -> Result<W> {
        enum Factor {
            Arc(ArcRef),
            Final(StateId),
        }
        let o2 = self.left.num_leaves();
        let mut factors: Vec<(usize, u8, Factor)> = Vec::new();
        let visit_arc = |op: u8, r: ArcRef, factors: &mut Vec<(usize, u8, Factor)>| -> Result<()> {
            if op == 0 {
                self.left.arc_leaves(r.state, r.position, &mut |l, a| {
                    factors.push((l, 0, Factor::Arc(a)))
                })
            } else {
                self.middle.arc_leaves(r.state, r.position, &mut |l, a| {
                    factors.push((l + o2, 0, Factor::Arc(a)))
                })
            }
        };
        let mut refs = Vec::new();
        for a in arcs {
            refs.clear();
            a.push_refs(&mut refs);
            for &(op, r) in &refs {
                visit_arc(op, r, &mut factors)?;
            }
        }
        if let Some(end) = end {
            for item in &end.items {
                match *item {
                    FinalItem::Arc(op, r) => visit_arc(op, r, &mut factors)?,
                    FinalItem::FinalArcs(0, q) => self
                        .left
                        .final_arc_leaves(q, &mut |l, a| factors.push((l, 0, Factor::Arc(a))))?,
                    FinalItem::FinalArcs(_, q) => {
                        self.middle.final_arc_leaves(q, &mut |l, a| {
                            factors.push((l + o2, 0, Factor::Arc(a)))
                        })?
                    }
                }
            }
            self.left.final_leaves(end.ends[0], &mut |l, q| {
                factors.push((l, 1, Factor::Final(q)))
            })?;
            self.middle.final_leaves(end.ends[1], &mut |l, q| {
                factors.push((l + o2, 1, Factor::Final(q)))
            })?;
        }
        // stable: each leaf keeps the path order of its factors
        factors.sort_by_key(|f| (f.0, f.1));
        let mut acc: Option<W> = None;
        for (l, _, f) in factors {
            let w = match (f, l < o2) {
                (Factor::Arc(a), true) => self.left.leaf_arc_weight(l, a)?,
                (Factor::Arc(a), false) => self.middle.leaf_arc_weight(l - o2, a)?,
                (Factor::Final(q), true) => self.left.leaf_final_weight(l, q)?,
                (Factor::Final(q), false) => self.middle.leaf_final_weight(l - o2, q)?,
            };
            acc = Some(match acc {
                Some(a) => a.times(&w),
                None => w,
            });
        }
        Ok(acc.expect("a product of composed arcs has a factor"))
    }
}

const SPECIAL: &str = "composition with a special label";

fn unsorted(which: &str, q: StateId) -> Error {
    Error::Precondition {
        algorithm: "three-way composition with the sorted matcher",
        message: format!("the arcs of {which} machine state {q} are not sorted by input label"),
    }
}

fn carries(which: &str, tape: &str, po: usize, s: StateId, l: Label) -> Error {
    Error::Precondition {
        algorithm: SPECIAL,
        message: format!(
            "arc {po} of {which} machine state {s} {tape} the special label {l}, which only the \
             matched operand may carry"
        ),
    }
}

fn failure_cycle_at(q: [StateId; 2]) -> Error {
    Error::Precondition {
        algorithm: SPECIAL,
        message: format!(
            "the failure (phi) arcs of the composition of the left and middle machines return to \
             its state at left state {} and middle state {}: failure arcs must not form a cycle \
             (a failure self-loop is allowed with `self_loops`)",
            q[0], q[1]
        ),
    }
}

fn two_failure_arcs_at(q: [StateId; 2]) -> Error {
    Error::Precondition {
        algorithm: SPECIAL,
        message: format!(
            "the state of the composition of the left and middle machines at left state {} and \
             middle state {} has more than one failure (phi) arc; a failure transition must be \
             deterministic",
            q[0], q[1]
        ),
    }
}

/// The labels a right machine state reads through its special arcs and
/// those of the states its failure arcs reach, or `None` for every label.
/// A chain the special matcher would refuse also gives `None`, so that
/// every label is matched and refused as nested composition refuses it.
fn reads<W: Semiring, C: ArcSource<W>>(
    right: &C,
    q3: StateId,
    sp: &Special,
) -> Result<Option<Vec<Label>>> {
    let mut labels = Vec::new();
    let mut visited = vec![q3];
    let mut t = q3;
    loop {
        let arcs = right.arcs(t)?;
        labels.extend(
            arcs.iter()
                .map(|a| a.ilabel)
                .filter(|&l| l != 0 && l != sp.label),
        );
        let mut special = arcs.iter().filter(|a| a.ilabel == sp.label);
        match sp.kind {
            SpecialKind::Sigma | SpecialKind::Rho => {
                if special.next().is_some() {
                    return Ok(None);
                }
                break;
            }
            SpecialKind::Phi { .. } => {
                let Some(f) = special.next() else {
                    break;
                };
                if special.next().is_some() || f.nextstate == t || visited.contains(&f.nextstate) {
                    return Ok(None);
                }
                t = f.nextstate;
                visited.push(t);
            }
        }
    }
    labels.sort_unstable();
    labels.dedup();
    Ok(Some(labels))
}

impl<W, A, B, C, F, G> Engine<W, A, B, C, F, G>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    C: ArcSource<W>,
    F: EpsilonFilter,
    G: EpsilonFilter,
{
    /// Returns the pair and right state of state `s`, with the filter
    /// state indices of the inner and outer nodes.
    fn tuple(&self, s: StateId) -> Result<([StateId; 3], [u32; 2])> {
        let &(u, q3, gi) =
            self.table.tuples.get(s as usize).ok_or_else(|| {
                Error::InvalidOperation(format!("composed state {s} does not exist"))
            })?;
        let (q1, q2, fi) = self.pairs.tuples[u as usize];
        Ok(([q1, q2, q3], [fi, gi]))
    }

    fn expand(&mut self, s: StateId) -> Result<Expansion<W>> {
        let ([q1, q2, q3], [fi, gi]) = self.tuple(s)?;
        let f_state = self.pairs.filter_states[fi as usize].clone();
        let g_state = self.table.filter_states[gi as usize].clone();
        let Engine {
            left,
            middle,
            right,
            inner,
            outer,
            matcher,
            specials: [inner_sp, outer_sp],
            index: [x1, x2, x3],
            ..
        } = self;
        let node = InnerNode {
            left: &*left,
            middle: &*middle,
            special: *inner_sp,
            kind: *matcher,
            _weight: std::marker::PhantomData,
        };
        let right = &*right;
        let mut examined = 0usize;
        // The pairs this expansion reads: the state's own (index 0), and
        // those reached by failure arcs of T1 ∘ T2.
        let mut pairs: Vec<Pair<'_, W, F::State>> =
            vec![node.pair(inner, [&mut *x1, &mut *x2], (q1, q2, f_state.clone()))?];
        let arcs3 = right.arcs(q3)?;
        let fin3 = right.final_weight(q3)?;
        let mut pending: Vec<Pending<W, F::State, G::State>> = Vec::new();
        let mut refs: Vec<(u8, ArcRef)> = Vec::new();
        let refs_of = |au: &InnerArc<W, F::State>, r3: Refs3<'_>, refs: &mut Vec<(u8, ArcRef)>| {
            refs_of(au, r3, [q1, q2, q3], refs)
        };
        let final_weight: Option<(W, FinalRefs)> = match *outer_sp {
            None => {
                if *matcher == MatcherKind::Sorted
                    && !arcs3.windows(2).all(|p| p[0].ilabel <= p[1].ilabel)
                {
                    return Err(unsorted("right", q3));
                }
                let by3 = ByLabel::new(&arcs3, x3, q3, |a| a.ilabel);
                let labels = by3.labels(&arcs3);
                for &x in std::iter::once(&0).chain(&labels) {
                    node.with_output(&mut pairs[0], x, &mut examined)?;
                }
                let pair_summary = if G::READS_LEFT {
                    pair_summary(&node, &mut pairs[0], None, &mut examined)?
                } else {
                    EpsilonSummary::default()
                };
                outer.set_summaries(
                    pair_summary,
                    if G::READS_RIGHT {
                        EpsilonSummary::of_right(&arcs3, fin3.is_some())
                    } else {
                        EpsilonSummary::default()
                    },
                    &g_state,
                );
                let ga = Admits::of(&*outer);
                for x in std::iter::once(0).chain(labels) {
                    let formed = node.with_output(&mut pairs[0], x, &mut examined)?;
                    for au in formed.iter() {
                        let (t1, t2, ref fs) = au.target;
                        if x == 0 {
                            examined += 1;
                            if let Some(n) = &ga.left {
                                pending.push(Pending {
                                    key: (0, 0, 0, au.key, 0),
                                    ilabel: au.ilabel,
                                    olabel: 0,
                                    weight: au.weight.clone(),
                                    target: (t1, t2, fs.clone(), q3, n.clone()),
                                    refs: refs_of(au, Refs3::None, &mut refs),
                                });
                            }
                        }
                        examined += by3.ranks(&arcs3, x).len();
                        if let Some(n) = ga.matching(x) {
                            for p3 in by3.with(&arcs3, x) {
                                let a3 = &arcs3[p3];
                                pending.push(Pending {
                                    key: (0, 0, 0, au.key, 1 + p3 as u32),
                                    ilabel: au.ilabel,
                                    olabel: a3.olabel,
                                    weight: times_right_arc(
                                        right,
                                        &au.weight,
                                        (q3, p3 as u32),
                                        &a3.weight,
                                    )?,
                                    target: (t1, t2, fs.clone(), a3.nextstate, n.clone()),
                                    refs: refs_of(au, Refs3::At(p3 as u32), &mut refs),
                                });
                            }
                        }
                    }
                }
                examined += by3.ranks(&arcs3, 0).len();
                if let Some(n) = &ga.right {
                    for p3 in by3.with(&arcs3, 0) {
                        let a3 = &arcs3[p3];
                        pending.push(Pending {
                            key: (1, p3 as u32, 0, NO_INNER, 0),
                            ilabel: 0,
                            olabel: a3.olabel,
                            weight: a3.weight.clone(),
                            target: (q1, q2, f_state.clone(), a3.nextstate, n.clone()),
                            refs: Refs::Plain([None, None, Some(p3 as u32)]),
                        });
                    }
                }
                match (&pairs[0].fin, &fin3) {
                    (Some(pf), Some(w3)) => {
                        let w = if right.num_leaves() == 1 {
                            pf.weight.times(w3)
                        } else {
                            times_part(right, Some(pf.weight.clone()), &[], Some(q3))?
                                .expect("the left factor is present")
                        };
                        (!Semiring::is_zero(&w)).then(|| (w, final_refs(pf, &[], q3)))
                    }
                    _ => None,
                }
            }
            Some(sp) if sp.side == MatchSide::Right => {
                let lookup3 = Lookup::new(right, q3, &sp, *matcher, SPECIAL)?;
                if sp.label != 0
                    && !node
                        .with_output(&mut pairs[0], sp.label, &mut examined)?
                        .is_empty()
                {
                    return Err(Error::Precondition {
                        algorithm: SPECIAL,
                        message: format!(
                            "an arc of the composition of the left and middle machines at left \
                             state {q1} and middle state {q2} writes the special label {}, which \
                             only the matched operand may carry",
                            sp.label
                        ),
                    });
                }
                let matched_final = failure_final(right, q3, fin3.clone(), &sp, *matcher, SPECIAL)?;
                let pair_summary = if G::READS_LEFT {
                    pair_summary(&node, &mut pairs[0], None, &mut examined)?
                } else {
                    EpsilonSummary::default()
                };
                outer.set_summaries(
                    pair_summary,
                    summary(
                        arcs3.iter().map(|a| filter_label(a.ilabel, &sp)),
                        matched_final.is_some(),
                    ),
                    &g_state,
                );
                let ga = Admits::of(&*outer);
                if !sp.epsilon_fails() {
                    for p3 in lookup3.find(&sp, 0) {
                        examined += 1;
                        let a3 = &lookup3.arcs[p3];
                        if let Some(n) = &ga.right {
                            pending.push(Pending {
                                key: (0, p3 as u32, 0, NO_INNER, 0),
                                ilabel: 0,
                                olabel: a3.olabel,
                                weight: a3.weight.clone(),
                                target: (q1, q2, f_state.clone(), a3.nextstate, n.clone()),
                                refs: Refs::Plain([None, None, Some(p3 as u32)]),
                            });
                        }
                    }
                }
                let labels = match reads(right, q3, &sp)? {
                    Some(r) => r,
                    None => node
                        .output_labels(&pairs[0])
                        .into_iter()
                        .filter(|&l| l != sp.label)
                        .collect(),
                };
                for x in std::iter::once(0).chain(labels) {
                    let formed = node.with_output(&mut pairs[0], x, &mut examined)?;
                    if formed.is_empty() {
                        continue;
                    }
                    let explicit: Vec<usize> = lookup3.find(&sp, x).collect();
                    let hits = if x != 0 {
                        special_hits(
                            right,
                            &lookup3,
                            q3,
                            &sp,
                            x,
                            !explicit.is_empty(),
                            *matcher,
                            SPECIAL,
                        )?
                    } else {
                        Vec::new()
                    };
                    for au in formed.iter() {
                        let (t1, t2, ref fs) = au.target;
                        if x == 0 {
                            examined += 1;
                            if let Some(n) = &ga.left {
                                pending.push(Pending {
                                    key: (1, 0, 0, au.key, 0),
                                    ilabel: au.ilabel,
                                    olabel: 0,
                                    weight: au.weight.clone(),
                                    target: (t1, t2, fs.clone(), q3, n.clone()),
                                    refs: refs_of(au, Refs3::None, &mut refs),
                                });
                            }
                            if sp.epsilon_fails() {
                                continue;
                            }
                        }
                        examined += explicit.len() + hits.len();
                        let Some(n) = ga.matching(x) else {
                            continue;
                        };
                        for (k, &p3) in explicit.iter().enumerate() {
                            let a3 = &lookup3.arcs[p3];
                            pending.push(Pending {
                                key: (1, 0, 0, au.key, 1 + k as u32),
                                ilabel: au.ilabel,
                                olabel: a3.olabel,
                                weight: times_right_arc(
                                    right,
                                    &au.weight,
                                    (q3, p3 as u32),
                                    &a3.weight,
                                )?,
                                target: (t1, t2, fs.clone(), a3.nextstate, n.clone()),
                                refs: refs_of(au, Refs3::At(p3 as u32), &mut refs),
                            });
                        }
                        for (j, h) in hits.iter().enumerate() {
                            let (w, r3) = if h.chain.is_empty() {
                                let at = h.at.expect("a hit without failure arcs has a position");
                                (
                                    times_right_arc(right, &au.weight, (q3, at), &h.arc.weight)?,
                                    Refs3::At(at),
                                )
                            } else {
                                (
                                    times_part(right, Some(au.weight.clone()), &h.chain, None)?
                                        .expect("the left factor is present"),
                                    Refs3::Chain(&h.chain),
                                )
                            };
                            pending.push(Pending {
                                key: (1, 0, 0, au.key, 1 + (explicit.len() + j) as u32),
                                ilabel: au.ilabel,
                                olabel: h.arc.olabel,
                                weight: w,
                                target: (t1, t2, fs.clone(), h.arc.nextstate, n.clone()),
                                refs: refs_of(au, r3, &mut refs),
                            });
                        }
                    }
                }
                match (&pairs[0].fin, matched_final) {
                    (Some(pf), Some((_, chain, end))) => {
                        let w = times_part(right, Some(pf.weight.clone()), &chain, Some(end))?
                            .expect("the left factor is present");
                        (!Semiring::is_zero(&w)).then(|| (w, final_refs(pf, &chain, end)))
                    }
                    _ => None,
                }
            }
            Some(sp) => {
                // T1 ∘ T2 carries the special arcs: matched by label, laterally.
                for (po, a) in arcs3.iter().enumerate() {
                    if a.ilabel != 0 && a.ilabel == sp.label {
                        return Err(carries("right", "reads", po, q3, a.ilabel));
                    }
                }
                let mut cx = Contexts {
                    node: &node,
                    filter: &mut *inner,
                    perms: [&mut *x1, &mut *x2],
                    examined: &mut examined,
                    kind: *matcher,
                };
                cx.check_sorted(&mut pairs, 0)?;
                let matched_final = cx.failure_final(&mut pairs, &sp)?;
                let pair_summary = if G::READS_LEFT {
                    pair_summary(
                        &node,
                        &mut pairs[0],
                        Some((&sp, matched_final.is_some())),
                        cx.examined,
                    )?
                } else {
                    EpsilonSummary::default()
                };
                outer.set_summaries(
                    pair_summary,
                    if G::READS_RIGHT {
                        EpsilonSummary::of_right(&arcs3, fin3.is_some())
                    } else {
                        EpsilonSummary::default()
                    },
                    &g_state,
                );
                let ga = Admits::of(&*outer);
                if !sp.epsilon_fails() {
                    let formed = node.with_output(&mut pairs[0], 0, cx.examined)?;
                    for au in formed.iter() {
                        *cx.examined += 1;
                        if let Some(n) = &ga.left {
                            let (t1, t2, ref fs) = au.target;
                            pending.push(Pending {
                                key: (0, 0, 0, au.key, 0),
                                ilabel: au.ilabel,
                                olabel: 0,
                                weight: au.weight.clone(),
                                target: (t1, t2, fs.clone(), q3, n.clone()),
                                refs: refs_of(au, Refs3::None, &mut refs),
                            });
                        }
                    }
                }
                let mut hits_memo: FxHashMap<Label, Vec<LateralHit<W, F::State>>> =
                    FxHashMap::default();
                for (p3, a3) in arcs3.iter().enumerate() {
                    let l = a3.ilabel;
                    if l == 0 {
                        *cx.examined += 1;
                        if let Some(n) = &ga.right {
                            pending.push(Pending {
                                key: (1, p3 as u32, 0, NO_INNER, 0),
                                ilabel: 0,
                                olabel: a3.olabel,
                                weight: a3.weight.clone(),
                                target: (q1, q2, f_state.clone(), a3.nextstate, n.clone()),
                                refs: Refs::Plain([None, None, Some(p3 as u32)]),
                            });
                        }
                        if sp.epsilon_fails() {
                            continue;
                        }
                    }
                    let explicit = node.with_output(&mut pairs[0], l, cx.examined)?;
                    for au in explicit.iter() {
                        *cx.examined += 1;
                        if let Some(n) = ga.matching(l) {
                            let (t1, t2, ref fs) = au.target;
                            pending.push(Pending {
                                key: (1, p3 as u32, 1, au.key, 0),
                                ilabel: au.ilabel,
                                olabel: a3.olabel,
                                weight: times_right_arc(
                                    right,
                                    &au.weight,
                                    (q3, p3 as u32),
                                    &a3.weight,
                                )?,
                                target: (t1, t2, fs.clone(), a3.nextstate, n.clone()),
                                refs: refs_of(au, Refs3::At(p3 as u32), &mut refs),
                            });
                        }
                    }
                    if l == 0 {
                        continue;
                    }
                    if let std::collections::hash_map::Entry::Vacant(e) = hits_memo.entry(l) {
                        e.insert(cx.lateral_hits(&mut pairs, &sp, l, !explicit.is_empty())?);
                    }
                    for h in &hits_memo[&l] {
                        *cx.examined += 1;
                        let Some(n) = ga.matching(l) else {
                            continue;
                        };
                        let part = if h.chain.is_empty() {
                            h.arc.weight.clone()
                        } else {
                            let arcs: Vec<&InnerArc<W, F::State>> = h.chain.iter().collect();
                            node.product(&arcs, None)?
                        };
                        let r = if h.chain.is_empty() {
                            refs_of(&h.arc, Refs3::At(p3 as u32), &mut refs)
                        } else {
                            refs.clear();
                            for a in &h.chain {
                                a.push_refs(&mut refs);
                            }
                            Refs3::At(p3 as u32).push(q3, &mut refs);
                            Refs::Full(refs.as_slice().into())
                        };
                        let (t1, t2, ref fs) = h.arc.target;
                        pending.push(Pending {
                            key: (1, p3 as u32, 2, h.arc.key, 0),
                            ilabel: h.arc.ilabel,
                            olabel: a3.olabel,
                            weight: times_right_arc(right, &part, (q3, p3 as u32), &a3.weight)?,
                            target: (t1, t2, fs.clone(), a3.nextstate, n.clone()),
                            refs: r,
                        });
                    }
                }
                match (matched_final, &fin3) {
                    (Some((chain, end)), Some(w3)) => {
                        let pf = pairs[end]
                            .fin
                            .clone()
                            .expect("the failure final pair is final");
                        let part = if chain.is_empty() {
                            pf.weight.clone()
                        } else {
                            let arcs: Vec<&InnerArc<W, F::State>> = chain.iter().collect();
                            node.product(&arcs, Some(&pf))?
                        };
                        let w = if right.num_leaves() == 1 {
                            part.times(w3)
                        } else {
                            times_part(right, Some(part), &[], Some(q3))?
                                .expect("the left factor is present")
                        };
                        (!Semiring::is_zero(&w)).then(|| {
                            let mut items = Vec::new();
                            for a in &chain {
                                refs.clear();
                                a.push_refs(&mut refs);
                                items.extend(refs.iter().map(|&(op, r)| FinalItem::Arc(op, r)));
                            }
                            items.extend(pf.items.iter().copied());
                            items.push(FinalItem::FinalArcs(2, q3));
                            (w, Some(Box::new((items, [pf.ends[0], pf.ends[1], q3]))))
                        })
                    }
                    _ => None,
                }
            }
        };
        drop(pairs);
        pending.sort_unstable_by_key(|p| p.key);
        self.table.charge(examined)?;
        let (final_weight, final_refs) = match final_weight {
            Some((w, r)) => (Some(w), r),
            None => (None, None),
        };
        let mut out = Expansion {
            final_weight,
            arcs: Vec::with_capacity(pending.len()),
            sources: Vec::with_capacity(pending.len()),
            chains: Vec::new(),
            final_refs,
        };
        for (i, p) in pending.into_iter().enumerate() {
            let (t1, t2, fs, t3, gs) = p.target;
            let u = self.pairs.find_or_add(t1, t2, fs)?;
            let t = self.table.find_or_add(u, t3, gs)?;
            out.arcs.push(Arc::new(p.ilabel, p.olabel, p.weight, t));
            match p.refs {
                Refs::Plain(sources) => out.sources.push(sources),
                Refs::Full(refs) => {
                    out.sources.push([None; 3]);
                    out.chains.push((i as u32, refs));
                }
            }
        }
        Ok(out)
    }
}

/// Returns the operand arcs a move followed: arc `au` of $`T_1 \circ T_2`$,
/// then the right machine's arcs `r3`, for the state at operand states
/// `q`.
fn refs_of<W, FS>(
    au: &InnerArc<W, FS>,
    r3: Refs3<'_>,
    q: [StateId; 3],
    refs: &mut Vec<(u8, ArcRef)>,
) -> Refs {
    if au.at == [q[0], q[1]] && au.chain.is_none() && !matches!(r3, Refs3::Chain(_)) {
        let p3 = match r3 {
            Refs3::At(p) => Some(p),
            _ => None,
        };
        return Refs::Plain([au.sources[0], au.sources[1], p3]);
    }
    refs.clear();
    au.push_refs(refs);
    r3.push(q[2], refs);
    Refs::Full(refs.as_slice().into())
}

/// The right machine's part of a move's provenance.
#[derive(Clone, Copy)]
enum Refs3<'r> {
    None,
    At(u32),
    Chain(&'r [ArcRef]),
}

impl Refs3<'_> {
    fn push(self, q3: StateId, out: &mut Vec<(u8, ArcRef)>) {
        match self {
            Refs3::None => {}
            Refs3::At(position) => out.push((
                2,
                ArcRef {
                    state: q3,
                    position,
                },
            )),
            Refs3::Chain(c) => out.extend(c.iter().map(|&r| (2, r))),
        }
    }
}

/// The final weight's provenance of a state whose pair has final weight
/// `pf`, through right failure arcs `chain` to right state `end`.
fn final_refs<W>(pf: &PairFinal<W>, chain: &[ArcRef], end: StateId) -> FinalRefs {
    let plain = chain.is_empty()
        && matches!(
            pf.items.as_slice(),
            [FinalItem::FinalArcs(0, a), FinalItem::FinalArcs(1, b)] if [*a, *b] == pf.ends
        );
    if plain {
        return None;
    }
    let mut items = pf.items.clone();
    items.extend(chain.iter().map(|&r| FinalItem::Arc(2, r)));
    items.push(FinalItem::FinalArcs(2, end));
    Some(Box::new((items, [pf.ends[0], pf.ends[1], end])))
}

/// The summary of a pair as the outer filter reads it: whether an
/// admitted arc writes epsilon, and whether every one does and the pair is
/// not final. With the special label on $`T_1 \circ T_2`$ (`special`, with
/// whether its failure final weight exists), a phi label of 0 makes its
/// epsilon arcs failure arcs.
fn pair_summary<'a, W, A, B, FS>(
    node: &InnerNode<'a, W, A, B>,
    pair: &mut Pair<'a, W, FS>,
    special: Option<(&Special, bool)>,
    examined: &mut usize,
) -> Result<EpsilonSummary>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    FS: Clone,
{
    let epsilons = !node.with_output(pair, 0, examined)?.is_empty();
    // Some admitted arc writes a label: one already formed, or, when none
    // is, any other.
    let mut writes = pair.formed.iter().any(|(&x, f)| x != 0 && !f.is_empty());
    if !writes && node.special.is_none() {
        let (arcs1, fa) = (&pair.arcs1, &pair.admits);
        writes = pair.arcs2.iter().any(|a2| {
            a2.olabel != 0
                && ((a2.ilabel == 0 && fa.right.is_some())
                    || (fa.matching(a2.ilabel).is_some()
                        && !pair.by1.ranks(arcs1, a2.ilabel).is_empty()))
        });
    } else if !writes {
        for x in node.output_labels(pair) {
            if !node.with_output(pair, x, examined)?.is_empty() {
                writes = true;
                break;
            }
        }
    }
    Ok(match special {
        Some((sp, is_final)) if sp.epsilon_fails() => EpsilonSummary {
            epsilons: false,
            only_epsilons: !writes && !epsilons && !is_final,
        },
        Some((_, is_final)) => EpsilonSummary {
            epsilons,
            only_epsilons: !writes && !is_final,
        },
        None => EpsilonSummary {
            epsilons,
            only_epsilons: !writes && pair.fin.is_none(),
        },
    })
}

/// A match for a label through special arcs of $`T_1 \circ T_2`$: the arc
/// (rewritten) and, when failure arcs were followed, those arcs and then
/// the arc matched.
struct LateralHit<W, FS> {
    arc: InnerArc<W, FS>,
    chain: Vec<InnerArc<W, FS>>,
}

/// What the lateral matcher needs to reach pairs by failure arcs.
struct Contexts<'c, 'a, W, A, B, F: EpsilonFilter> {
    node: &'c InnerNode<'a, W, A, B>,
    filter: &'c mut F,
    perms: [&'c mut Perms; 2],
    examined: &'c mut usize,
    kind: MatcherKind,
}

impl<'c, 'a, W, A, B, F> Contexts<'c, 'a, W, A, B, F>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    F: EpsilonFilter,
{
    /// Returns the index in `pairs` of the pair `target`, adding it.
    fn reach(
        &mut self,
        pairs: &mut Vec<Pair<'a, W, F::State>>,
        (t1, t2, fs): (StateId, StateId, F::State),
    ) -> Result<usize> {
        if let Some(i) = pairs.iter().position(|p| p.q == [t1, t2] && p.fs == fs) {
            return Ok(i);
        }
        let [a, b] = &mut self.perms;
        let p = self
            .node
            .pair(&mut *self.filter, [&mut **a, &mut **b], (t1, t2, fs))?;
        pairs.push(p);
        let i = pairs.len() - 1;
        self.check_sorted(pairs, i)?;
        Ok(i)
    }

    /// Refuses, under [`MatcherKind::Sorted`], a pair whose arcs are not
    /// sorted by output label, as nested composition's lookup does.
    fn check_sorted(&mut self, pairs: &mut [Pair<'a, W, F::State>], i: usize) -> Result<()> {
        if self.kind != MatcherKind::Sorted {
            return Ok(());
        }
        let mut all: Vec<(InnerKey, Label)> = Vec::new();
        let labels = std::iter::once(0).chain(self.node.output_labels(&pairs[i]));
        for x in labels.collect::<Vec<_>>() {
            for a in self
                .node
                .with_output(&mut pairs[i], x, self.examined)?
                .iter()
            {
                all.push((a.key, a.olabel));
            }
        }
        all.sort_unstable();
        if all.windows(2).all(|p| p[0].1 <= p[1].1) {
            Ok(())
        } else {
            let [q1, q2] = pairs[i].q;
            Err(Error::Precondition {
                algorithm: SPECIAL,
                message: format!(
                    "the arcs of the composition of the left and middle machines at left state \
                     {q1} and middle state {q2} are not sorted by output label"
                ),
            })
        }
    }

    /// Returns the failure arc of pair `i`, refusing two.
    fn failure_arc(
        &mut self,
        pairs: &mut [Pair<'a, W, F::State>],
        i: usize,
        sp: &Special,
    ) -> Result<Option<InnerArc<W, F::State>>> {
        let f = self
            .node
            .with_output(&mut pairs[i], sp.label, self.examined)?;
        match f.len() {
            0 => Ok(None),
            1 => Ok(Some(f[0].clone())),
            _ => Err(two_failure_arcs_at(pairs[i].q)),
        }
    }

    /// The final weight of the state's pair under the special matcher on
    /// $`T_1 \circ T_2`$: its own when final, otherwise, under phi, the
    /// failure arcs to the first final pair and that pair's index.
    fn failure_final(
        &mut self,
        pairs: &mut Vec<Pair<'a, W, F::State>>,
        sp: &Special,
    ) -> Result<Option<FailureChain<W, F::State>>> {
        if pairs[0].fin.is_some() {
            return Ok(Some((Vec::new(), 0)));
        }
        if !matches!(sp.kind, SpecialKind::Phi { .. }) {
            return Ok(None);
        }
        let mut chain = Vec::new();
        let mut visited = vec![0usize];
        let mut t = 0usize;
        loop {
            let Some(f) = self.failure_arc(pairs, t, sp)? else {
                return Ok(None);
            };
            let here = (pairs[t].q, pairs[t].fs.clone());
            if (f.target.0, f.target.1) == (here.0[0], here.0[1]) && f.target.2 == here.1 {
                return Ok(None);
            }
            let next = self.reach(pairs, f.target.clone())?;
            chain.push(f);
            if visited.contains(&next) {
                return Err(failure_cycle_at(pairs[next].q));
            }
            visited.push(next);
            t = next;
            if pairs[t].fin.is_some() {
                return Ok(Some((chain, t)));
            }
        }
    }

    /// Returns the matches for label `l > 0` through special arcs of the
    /// state's pair, given whether it has explicit arcs for `l`.
    fn lateral_hits(
        &mut self,
        pairs: &mut Vec<Pair<'a, W, F::State>>,
        sp: &Special,
        l: Label,
        explicit: bool,
    ) -> Result<Vec<LateralHit<W, F::State>>> {
        let rewrite = |a: &InnerArc<W, F::State>, weight: W| -> Result<InnerArc<W, F::State>> {
            let r = sp.rewrite(&Arc::new(a.ilabel, a.olabel, weight.clone(), 0), l, SPECIAL)?;
            let mut out = a.clone();
            out.ilabel = r.ilabel;
            out.olabel = r.olabel;
            out.weight = weight;
            Ok(out)
        };
        let mut hits = Vec::new();
        match sp.kind {
            SpecialKind::Sigma | SpecialKind::Rho => {
                if sp.kind == SpecialKind::Rho && explicit {
                    return Ok(hits);
                }
                let specials = self
                    .node
                    .with_output(&mut pairs[0], sp.label, self.examined)?;
                for a in specials.iter() {
                    hits.push(LateralHit {
                        arc: rewrite(a, a.weight.clone())?,
                        chain: Vec::new(),
                    });
                }
            }
            SpecialKind::Phi { self_loops } => {
                if explicit {
                    return Ok(hits);
                }
                let mut chain: Vec<InnerArc<W, F::State>> = Vec::new();
                let mut visited = vec![0usize];
                let mut weight = W::one();
                let mut t = 0usize;
                loop {
                    let Some(f) = self.failure_arc(pairs, t, sp)? else {
                        return Ok(hits);
                    };
                    let here = (pairs[t].q, pairs[t].fs.clone());
                    let loops =
                        (f.target.0, f.target.1) == (here.0[0], here.0[1]) && f.target.2 == here.1;
                    if self_loops && loops {
                        let arc = rewrite(&f, weight.times(&f.weight))?;
                        if !chain.is_empty() {
                            chain.push(arc.clone());
                        }
                        hits.push(LateralHit { arc, chain });
                        return Ok(hits);
                    }
                    weight = weight.times(&f.weight);
                    let next = self.reach(pairs, f.target.clone())?;
                    chain.push(f);
                    if visited.contains(&next) {
                        return Err(failure_cycle_at(pairs[next].q));
                    }
                    visited.push(next);
                    t = next;
                    let found = self.node.with_output(&mut pairs[t], l, self.examined)?;
                    if !found.is_empty() {
                        for a in found.iter() {
                            let mut c = chain.clone();
                            c.push(a.clone());
                            let mut arc = a.clone();
                            arc.weight = weight.times(&a.weight);
                            hits.push(LateralHit { arc, chain: c });
                        }
                        return Ok(hits);
                    }
                }
            }
        }
        Ok(hits)
    }
}

/// Checks the inner node's special matcher against the machine that
/// carries its special arcs.
fn resolve_inner<W: Semiring, A: ArcSource<W>, B: ArcSource<W>>(
    m: &SpecialMatcher,
    left: &A,
    middle: &B,
) -> Result<Special> {
    match m.side {
        MatchSide::Left => Special::resolve(m, left, SPECIAL),
        MatchSide::Right => Special::resolve(m, middle, SPECIAL),
    }
}

/// Checks the outer node's special matcher: on the right machine, or on
/// the composition of the left and middle machines, an acceptor when both
/// are known acceptors.
fn resolve_outer<W: Semiring, A: ArcSource<W>, B: ArcSource<W>, C: ArcSource<W>>(
    m: &SpecialMatcher,
    left: &A,
    middle: &B,
    right: &C,
) -> Result<Special> {
    match m.side {
        MatchSide::Right => Special::resolve(m, right, SPECIAL),
        MatchSide::Left => Special::resolve_known(
            m,
            || {
                let both =
                    left.known_acceptor()? == Some(true) && middle.known_acceptor()? == Some(true);
                Ok(both.then_some(true))
            },
            SPECIAL,
        ),
    }
}

impl<W, A, B, C, F, G> ThreeWayCompose<W, A, B, C, F, G>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    C: ArcSource<W>,
    F: EpsilonFilter,
    G: EpsilonFilter,
{
    /// Creates the three-way composition of `left`, `middle`, and `right`,
    /// with filter `inner` for `left ∘ middle` and `outer` for its
    /// composition with `right`. Only the start state is created.
    ///
    /// [`ComposeOptions::max_states`] bounds the states of the result and
    /// [`ComposeOptions::max_work`] the moves examined, which are the
    /// candidate moves of both nodes.
    ///
    /// # Errors
    ///
    /// As listed on [`ThreeWayCompose`].
    pub fn new(
        left: A,
        middle: B,
        right: C,
        inner: F,
        outer: G,
        options: &ComposeOptions,
    ) -> Result<Self> {
        require_commutative::<W>(ALGORITHM)?;
        if options.check_symbols {
            let what = "the output symbol table of one operand differs from the input symbol \
                        table of the next (set ComposeOptions::check_symbols to false to compose \
                        anyway)";
            crate::utils::check_symbols(
                ALGORITHM,
                what,
                left.output_symbols(),
                middle.input_symbols(),
            )?;
            crate::utils::check_symbols(
                ALGORITHM,
                what,
                middle.output_symbols(),
                right.input_symbols(),
            )?;
        }
        let leaves = [left.num_leaves(), middle.num_leaves(), right.num_leaves()];
        let symbols = [
            left.input_symbols().cloned(),
            right.output_symbols().cloned(),
        ];
        let specials = [
            options
                .special
                .map(|m| resolve_inner(&m, &left, &middle))
                .transpose()?,
            options
                .special
                .map(|m| resolve_outer(&m, &left, &middle, &right))
                .transpose()?,
        ];
        let mut pairs = StateTable::new(None, ALGORITHM);
        let mut table = StateTable::new(options.max_states, ALGORITHM);
        table.max_work = options.max_work;
        if let (Some(s1), Some(s2), Some(s3)) = (left.start()?, middle.start()?, right.start()?) {
            let u = pairs.find_or_add(s1, s2, inner.initial())?;
            table.find_or_add(u, s3, outer.initial())?;
        }
        Ok(ThreeWayCompose {
            engine: Mutex::new(Engine {
                left,
                middle,
                right,
                inner,
                outer,
                matcher: options.matcher,
                specials,
                pairs,
                table,
                index: Default::default(),
                _weight: std::marker::PhantomData,
            }),
            cache: SlotTable::new(),
            leaves,
            symbols,
        })
    }

    /// Sets the special label of each node: `inner` for the composition of
    /// the left and middle machines (on the left machine's output or the
    /// middle machine's input), `outer` for its composition with the right
    /// machine (on the middle machine's output or the right machine's
    /// input), replacing [`ComposeOptions::special`], which sets both.
    ///
    /// # Errors
    ///
    /// [`Error::Precondition`] for a sigma or rho label of epsilon, and
    /// [`Error::InvalidOperation`] once a state has been expanded.
    pub fn with_specials(
        self,
        inner: Option<SpecialMatcher>,
        outer: Option<SpecialMatcher>,
    ) -> Result<Self> {
        let mut engine = self.engine.into_inner().unwrap_or_else(|e| e.into_inner());
        if engine.table.tuples.len() > 1 || self.cache.slot(0).get().is_some() {
            return Err(Error::InvalidOperation(
                "the special labels of a three-way composition are set before it is read".into(),
            ));
        }
        engine.specials = [
            inner
                .map(|m| resolve_inner(&m, &engine.left, &engine.middle))
                .transpose()?,
            outer
                .map(|m| resolve_outer(&m, &engine.left, &engine.middle, &engine.right))
                .transpose()?,
        ];
        Ok(ThreeWayCompose {
            engine: Mutex::new(engine),
            ..self
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Engine<W, A, B, C, F, G>> {
        // A failed expansion adds states atomically, so a poisoned lock is
        // still usable.
        self.engine.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn expansion(&self, s: StateId) -> Result<&Expansion<W>> {
        if s == StateId::MAX {
            return Err(Error::InvalidOperation(format!(
                "composed state {s} does not exist"
            )));
        }
        let slot = self.cache.slot(s);
        if let Some(e) = slot.get() {
            return Ok(e);
        }
        let mut engine = self.lock();
        if let Some(e) = slot.get() {
            return Ok(e);
        }
        let e = engine.expand(s)?;
        drop(engine);
        Ok(slot.get_or_init(|| e))
    }

    fn tuple(&self, s: StateId) -> Result<([StateId; 3], [u32; 2])> {
        self.lock().tuple(s)
    }

    /// Returns the states created and moves examined so far by this
    /// composition and every composition in its operands.
    pub fn compose_stats(&self) -> super::ComposeStats {
        ArcSource::stats(self)
    }

    /// Returns the number of states discovered so far (expanded or reached
    /// by an expanded state's arcs).
    pub fn num_discovered(&self) -> usize {
        self.lock().table.tuples.len()
    }

    /// Expands every state reachable from the start state and returns the
    /// composed machine with its provenance over the leaves of the three
    /// operands and their two composition nodes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] or [`Error::WorkBudgetExceeded`]
    /// when a budget is exceeded, and any error of the operands.
    pub fn materialize<M: MutableFst<W> + Default>(&self) -> Result<(M, Provenance)> {
        materialize_source(self)
    }

    /// Returns the number of leaves of the operands before `operand`.
    fn offset(&self, operand: usize) -> usize {
        self.leaves[..operand].iter().sum()
    }

    /// Visits the leaf arcs of arc `r` of operand `op`.
    fn visit_arc(
        &self,
        engine: &Engine<W, A, B, C, F, G>,
        op: u8,
        r: ArcRef,
        visit: &mut dyn FnMut(usize, ArcRef),
    ) -> Result<()> {
        let o = self.offset(op as usize);
        match op {
            0 => engine.left.arc_leaves(r.state, r.position, visit),
            1 => engine
                .middle
                .arc_leaves(r.state, r.position, &mut |l, a| visit(l + o, a)),
            _ => engine
                .right
                .arc_leaves(r.state, r.position, &mut |l, a| visit(l + o, a)),
        }
    }

    /// Visits the leaf final arcs of state `q` of operand `op`.
    fn visit_final_arcs(
        &self,
        engine: &Engine<W, A, B, C, F, G>,
        op: u8,
        q: StateId,
        visit: &mut dyn FnMut(usize, ArcRef),
    ) -> Result<()> {
        let o = self.offset(op as usize);
        match op {
            0 => engine.left.final_arc_leaves(q, visit),
            1 => engine
                .middle
                .final_arc_leaves(q, &mut |l, a| visit(l + o, a)),
            _ => engine
                .right
                .final_arc_leaves(q, &mut |l, a| visit(l + o, a)),
        }
    }
}

impl<W, A, B, C, F, G> ArcSource<W> for ThreeWayCompose<W, A, B, C, F, G>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    C: ArcSource<W>,
    F: EpsilonFilter,
    G: EpsilonFilter,
{
    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[0].as_ref()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[1].as_ref()
    }

    fn stats(&self) -> super::ComposeStats {
        let engine = self.lock();
        super::ComposeStats {
            visited_states: engine.table.tuples.len(),
            examined_arcs: engine.table.work,
        } + engine.left.stats()
            + engine.middle.stats()
            + engine.right.stats()
    }

    fn start(&self) -> Result<Option<StateId>> {
        Ok((!self.lock().table.tuples.is_empty()).then_some(0))
    }

    fn final_weight(&self, state: StateId) -> Result<Option<W>> {
        Ok(self.expansion(state)?.final_weight.clone())
    }

    fn arcs(&self, state: StateId) -> Result<Cow<'_, [Arc<W>]>> {
        Ok(Cow::Borrowed(&self.expansion(state)?.arcs))
    }

    fn num_leaves(&self) -> usize {
        self.leaves.iter().sum()
    }

    fn leaf_states(&self, state: StateId, out: &mut Vec<StateId>) -> Result<()> {
        let ([q1, q2, q3], _) = self.tuple(state)?;
        let engine = self.lock();
        engine.left.leaf_states(q1, out)?;
        engine.middle.leaf_states(q2, out)?;
        engine.right.leaf_states(q3, out)
    }

    /// The operands' filter states, then the inner node's, the right
    /// operand's, and the outer node's: the post-order of the nested
    /// composition.
    fn filter_states(&self, state: StateId, out: &mut Vec<u32>) -> Result<()> {
        let ([q1, q2, q3], [fi, gi]) = self.tuple(state)?;
        let engine = self.lock();
        engine.left.filter_states(q1, out)?;
        engine.middle.filter_states(q2, out)?;
        out.push(fi);
        engine.right.filter_states(q3, out)?;
        out.push(gi);
        Ok(())
    }

    fn final_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, StateId)) -> Result<()> {
        if self.expansion(state)?.final_weight.is_none() {
            return Ok(());
        }
        let [q1, q2, q3] = match &self.expansion(state)?.final_refs {
            Some(r) => r.1,
            None => self.tuple(state)?.0,
        };
        let (o2, o3) = (self.offset(1), self.offset(2));
        let engine = self.lock();
        engine.left.final_leaves(q1, visit)?;
        engine
            .middle
            .final_leaves(q2, &mut |l, q| visit(l + o2, q))?;
        engine.right.final_leaves(q3, &mut |l, q| visit(l + o3, q))
    }

    fn final_arc_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, ArcRef)) -> Result<()> {
        let e = self.expansion(state)?;
        if e.final_weight.is_none() {
            return Ok(());
        }
        let engine = self.lock();
        let Some(refs) = &e.final_refs else {
            let ([q1, q2, q3], _) = engine.tuple(state)?;
            for (op, q) in [(0, q1), (1, q2), (2, q3)] {
                self.visit_final_arcs(&engine, op, q, visit)?;
            }
            return Ok(());
        };
        for item in &refs.0 {
            match *item {
                FinalItem::Arc(op, r) => self.visit_arc(&engine, op, r, visit)?,
                FinalItem::FinalArcs(op, q) => self.visit_final_arcs(&engine, op, q, visit)?,
            }
        }
        Ok(())
    }

    fn arc_leaves(
        &self,
        state: StateId,
        position: u32,
        visit: &mut dyn FnMut(usize, ArcRef),
    ) -> Result<()> {
        let ([q1, q2, q3], _) = self.tuple(state)?;
        let e = self.expansion(state)?;
        let sources = *e.sources.get(position as usize).ok_or_else(|| {
            Error::InvalidOperation(format!("composed state {state} has no arc {position}"))
        })?;
        let (o2, o3) = (self.offset(1), self.offset(2));
        let engine = self.lock();
        if let Ok(k) = e.chains.binary_search_by_key(&position, |c| c.0) {
            for &(op, r) in e.chains[k].1.iter() {
                self.visit_arc(&engine, op, r, visit)?;
            }
            return Ok(());
        }
        if let Some(p) = sources[0] {
            engine.left.arc_leaves(q1, p, visit)?;
        }
        if let Some(p) = sources[1] {
            engine
                .middle
                .arc_leaves(q2, p, &mut |l, a| visit(l + o2, a))?;
        }
        if let Some(p) = sources[2] {
            engine
                .right
                .arc_leaves(q3, p, &mut |l, a| visit(l + o3, a))?;
        }
        Ok(())
    }

    /// An acceptor when all three operands are known acceptors; otherwise
    /// unknown without expansion.
    fn known_acceptor(&self) -> Result<Option<bool>> {
        let engine = self.lock();
        let all = engine.left.known_acceptor()? == Some(true)
            && engine.middle.known_acceptor()? == Some(true)
            && engine.right.known_acceptor()? == Some(true);
        Ok(all.then_some(true))
    }

    fn leaf_arc_weight(&self, leaf: usize, r: ArcRef) -> Result<W> {
        let (o2, o3) = (self.offset(1), self.offset(2));
        let engine = self.lock();
        if leaf < o2 {
            engine.left.leaf_arc_weight(leaf, r)
        } else if leaf < o3 {
            engine.middle.leaf_arc_weight(leaf - o2, r)
        } else {
            engine.right.leaf_arc_weight(leaf - o3, r)
        }
    }

    fn leaf_final_weight(&self, leaf: usize, state: StateId) -> Result<W> {
        let (o2, o3) = (self.offset(1), self.offset(2));
        let engine = self.lock();
        if leaf < o2 {
            engine.left.leaf_final_weight(leaf, state)
        } else if leaf < o3 {
            engine.middle.leaf_final_weight(leaf - o2, state)
        } else {
            engine.right.leaf_final_weight(leaf - o3, state)
        }
    }
}
