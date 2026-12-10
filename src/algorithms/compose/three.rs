//! Three-way composition.
//!
//! # References
//!
//! \[1\] Allauzen, C., and Mohri, M. 2008. 3-way composition of weighted
//!     finite-state transducers. In *Implementation and Applications of
//!     Automata (CIAA 2008)*. Lecture Notes in Computer Science, Springer,
//!     262–273. <https://doi.org/10.1007/978-3-540-70844-5_27>

use super::ComposeOptions;
use super::engine::{MatcherKind, StateTable, require_commutative, times_part, times_right_arc};
use super::filter::{EpsilonFilter, EpsilonSummary, MoveKind, SequenceFilter};
use super::lazy::{SlotTable, materialize_source};
use super::provenance::Provenance;
use super::source::{ArcRef, ArcSource, Leaf};
use crate::arc::Arc;
use crate::fst::{Fst, Label, MutableFst, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};
use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Mutex;

const ALGORITHM: &str = "three-way composition";

/// The composition $`T_1 \circ T_2 \circ T_3`$ of three arc sources,
/// built by matching the arcs of the outer machines together against the
/// middle one, and expanded state by state when read.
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
/// [`ComposeOptions::check_symbols`] is `false`), a special label
/// ([`Error::Precondition`]: sigma, rho, and phi matching is done by
/// nested composition), and a zero state budget. Expansion fails with
/// [`Error::BudgetExceeded`] or [`Error::WorkBudgetExceeded`] when a
/// budget of [`ComposeOptions`] is exceeded, and with
/// [`Error::Precondition`] under [`MatcherKind::Sorted`] when a state of
/// the middle or right machine is not sorted by input label.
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
}

/// The construction: the operands, the two filters, and the state tables.
struct Engine<W, A, B, C, F: EpsilonFilter, G: EpsilonFilter> {
    left: A,
    middle: B,
    right: C,
    inner: F,
    outer: G,
    matcher: MatcherKind,
    /// The pairs of left and middle states, with an inner filter state,
    /// that occur in states.
    pairs: StateTable<F::State>,
    /// The states: a pair, a right state, and an outer filter state.
    table: StateTable<G::State>,
    /// Label-ordered permutations of unsorted operand states: left states
    /// by output label, middle states by output label, right states by
    /// input label.
    index: [FxHashMap<StateId, Box<[u32]>>; 3],
    _weight: std::marker::PhantomData<W>,
}

/// The arcs of one operand state in the order of one of their labels, ties
/// in position order.
struct ByLabel<'a, W: Semiring> {
    arcs: &'a [Arc<W>],
    perm: Option<&'a [u32]>,
    key: fn(&Arc<W>) -> Label,
}

impl<'a, W: Semiring> ByLabel<'a, W> {
    /// Orders `arcs` of state `q` by `key`, through a permutation kept in
    /// `cache` when they are not already in that order.
    fn new(
        arcs: &'a [Arc<W>],
        cache: &'a mut FxHashMap<StateId, Box<[u32]>>,
        q: StateId,
        key: fn(&Arc<W>) -> Label,
    ) -> Self {
        let sorted = arcs.windows(2).all(|p| key(&p[0]) <= key(&p[1]));
        let perm = if sorted {
            None
        } else {
            Some(&**cache.entry(q).or_insert_with(|| {
                let mut p: Vec<u32> = (0..arcs.len() as u32).collect();
                // stable: ties keep position order
                p.sort_by_key(|&i| key(&arcs[i as usize]));
                p.into_boxed_slice()
            }))
        };
        ByLabel { arcs, perm, key }
    }

    fn label(&self, k: usize) -> Label {
        (self.key)(&self.arcs[self.position(k)])
    }

    fn position(&self, k: usize) -> usize {
        match self.perm {
            None => k,
            Some(p) => p[k] as usize,
        }
    }

    /// Returns the ranks of the arcs with label `l`.
    fn ranks(&self, l: Label) -> Range<usize> {
        let below = |k: usize| self.label(k) < l;
        let lo = partition_point(self.arcs.len(), below);
        let hi = partition_point(self.arcs.len(), |k| self.label(k) <= l);
        lo..hi
    }

    /// Returns the positions of the arcs with label `l`, ascending.
    fn with(&self, l: Label) -> impl Iterator<Item = usize> + '_ {
        self.ranks(l).map(move |k| self.position(k))
    }

    /// Returns the distinct labels above epsilon, ascending.
    fn labels(&self) -> Vec<Label> {
        let mut out: Vec<Label> = Vec::new();
        for k in self.ranks(0).end..self.arcs.len() {
            let l = self.label(k);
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

/// The order key of an arc of $`T_1 \circ T_2`$ at a pair: `(0, p1, 0)`
/// for the left move along left arc `p1`, `(0, p1, 1 + p2)` for its match
/// with middle arc `p2`, and `(1, p2, 0)` for the right move along middle
/// arc `p2`, the order in which nested composition forms them.
type InnerKey = (u8, u32, u32);

/// An admitted move of $`T_1 \circ T_2`$.
struct InnerArc<W, FS> {
    key: InnerKey,
    ilabel: Label,
    weight: W,
    target: (StateId, StateId, FS),
    sources: [Option<u32>; 2],
}

/// An admitted move of the composition, ordered by `key`: moves of an
/// inner arc by its key, then the left move before the matches with right
/// arcs in position order; the right moves along right arcs last.
struct Pending<W, FS, GS> {
    key: (u8, InnerKey, u32),
    ilabel: Label,
    olabel: Label,
    weight: W,
    target: (StateId, StateId, FS, StateId, GS),
    sources: [Option<u32>; 3],
}

/// What the inner filter admits at one pair, by move kind.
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
            index: [x1, x2, x3],
            ..
        } = self;
        let arcs1 = left.arcs(q1)?;
        let arcs2 = middle.arcs(q2)?;
        let arcs3 = right.arcs(q3)?;
        let fin1 = left.final_weight(q1)?;
        let fin2 = middle.final_weight(q2)?;
        let fin3 = right.final_weight(q3)?;
        if *matcher == MatcherKind::Sorted {
            for (arcs, q, which) in [(&arcs2, q2, "middle"), (&arcs3, q3, "right")] {
                if !arcs.windows(2).all(|p| p[0].ilabel <= p[1].ilabel) {
                    return Err(Error::Precondition {
                        algorithm: "three-way composition with the sorted matcher",
                        message: format!(
                            "the arcs of {which} machine state {q} are not sorted by input label"
                        ),
                    });
                }
            }
        }
        let by1 = ByLabel::new(&arcs1, x1, q1, |a| a.olabel);
        let by2 = ByLabel::new(&arcs2, x2, q2, |a| a.olabel);
        let by3 = ByLabel::new(&arcs3, x3, q3, |a| a.ilabel);
        let mut examined = 0usize;

        // The inner node at (q1, q2).
        inner.set_summaries(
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
            &f_state,
        );
        let fa = Admits::of(&*inner);
        // The admitted moves of T1 ∘ T2 whose output label is `x`, appended
        // to `out`.
        let inner_with_output =
            |x: Label, out: &mut Vec<InnerArc<W, F::State>>, examined: &mut usize| -> Result<()> {
                if x == 0 {
                    let r = by1.ranks(0);
                    *examined += r.len();
                    if let Some(n) = &fa.left {
                        for p1 in by1.with(0) {
                            let a1 = &arcs1[p1];
                            out.push(InnerArc {
                                key: (0, p1 as u32, 0),
                                ilabel: a1.ilabel,
                                weight: a1.weight.clone(),
                                target: (a1.nextstate, q2, n.clone()),
                                sources: [Some(p1 as u32), None],
                            });
                        }
                    }
                }
                for p2 in by2.with(x) {
                    let a2 = &arcs2[p2];
                    *examined += by1.ranks(a2.ilabel).len();
                    if let Some(n) = fa.matching(a2.ilabel) {
                        for p1 in by1.with(a2.ilabel) {
                            let a1 = &arcs1[p1];
                            out.push(InnerArc {
                                key: (0, p1 as u32, 1 + p2 as u32),
                                ilabel: a1.ilabel,
                                weight: times_right_arc(
                                    &*middle,
                                    &a1.weight,
                                    (q2, p2 as u32),
                                    &a2.weight,
                                )?,
                                target: (a1.nextstate, a2.nextstate, n.clone()),
                                sources: [Some(p1 as u32), Some(p2 as u32)],
                            });
                        }
                    }
                    if a2.ilabel == 0 {
                        *examined += 1;
                        if let Some(n) = &fa.right {
                            out.push(InnerArc {
                                key: (1, p2 as u32, 0),
                                ilabel: 0,
                                weight: a2.weight.clone(),
                                target: (q1, a2.nextstate, n.clone()),
                                sources: [None, Some(p2 as u32)],
                            });
                        }
                    }
                }
                Ok(())
            };
        let mut epsilon_out = Vec::new();
        inner_with_output(0, &mut epsilon_out, &mut examined)?;
        let mut label_out = Vec::new();
        let mut groups: Vec<(Label, Range<usize>)> = Vec::new();
        for x in by3.labels() {
            let start = label_out.len();
            inner_with_output(x, &mut label_out, &mut examined)?;
            if label_out.len() > start {
                groups.push((x, start..label_out.len()));
            }
        }
        let pair_final = match (&fin1, &fin2) {
            (Some(w1), Some(w2)) => {
                let w = if middle.num_leaves() == 1 {
                    w1.times(w2)
                } else {
                    times_part(&*middle, Some(w1.clone()), &[], Some(q2))?
                        .expect("the left factor is present")
                };
                (!Semiring::is_zero(&w)).then_some(w)
            }
            _ => None,
        };

        // The outer node at ((q1, q2), q3).
        let pair_summary = if G::READS_LEFT {
            // Some admitted arc of T1 ∘ T2 at the pair writes a label: one
            // T3 reads, or, when none does, any other.
            let writes = !label_out.is_empty()
                || arcs2.iter().any(|a2| {
                    a2.olabel != 0
                        && ((a2.ilabel == 0 && fa.right.is_some())
                            || (fa.matching(a2.ilabel).is_some()
                                && !by1.ranks(a2.ilabel).is_empty()))
                });
            EpsilonSummary {
                epsilons: !epsilon_out.is_empty(),
                only_epsilons: !writes && pair_final.is_none(),
            }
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
        let mut pending: Vec<Pending<W, F::State, G::State>> = Vec::new();
        let follow = |au: &InnerArc<W, F::State>,
                      x: Label,
                      pending: &mut Vec<Pending<W, F::State, G::State>>,
                      examined: &mut usize|
         -> Result<()> {
            let (t1, t2, ref fs) = au.target;
            if x == 0 {
                *examined += 1;
                if let Some(n) = &ga.left {
                    pending.push(Pending {
                        key: (0, au.key, 0),
                        ilabel: au.ilabel,
                        olabel: 0,
                        weight: au.weight.clone(),
                        target: (t1, t2, fs.clone(), q3, n.clone()),
                        sources: [au.sources[0], au.sources[1], None],
                    });
                }
            }
            *examined += by3.ranks(x).len();
            if let Some(n) = ga.matching(x) {
                for p3 in by3.with(x) {
                    let a3 = &arcs3[p3];
                    pending.push(Pending {
                        key: (0, au.key, 1 + p3 as u32),
                        ilabel: au.ilabel,
                        olabel: a3.olabel,
                        weight: times_right_arc(&*right, &au.weight, (q3, p3 as u32), &a3.weight)?,
                        target: (t1, t2, fs.clone(), a3.nextstate, n.clone()),
                        sources: [au.sources[0], au.sources[1], Some(p3 as u32)],
                    });
                }
            }
            Ok(())
        };
        for au in &epsilon_out {
            follow(au, 0, &mut pending, &mut examined)?;
        }
        for (x, r) in &groups {
            for au in &label_out[r.clone()] {
                follow(au, *x, &mut pending, &mut examined)?;
            }
        }
        examined += by3.ranks(0).len();
        if let Some(n) = &ga.right {
            for p3 in by3.with(0) {
                let a3 = &arcs3[p3];
                pending.push(Pending {
                    key: (1, (0, 0, 0), p3 as u32),
                    ilabel: 0,
                    olabel: a3.olabel,
                    weight: a3.weight.clone(),
                    target: (q1, q2, f_state.clone(), a3.nextstate, n.clone()),
                    sources: [None, None, Some(p3 as u32)],
                });
            }
        }
        let final_weight = match (&pair_final, &fin3) {
            (Some(wu), Some(w3)) => {
                let w = if right.num_leaves() == 1 {
                    wu.times(w3)
                } else {
                    times_part(&*right, Some(wu.clone()), &[], Some(q3))?
                        .expect("the left factor is present")
                };
                (!Semiring::is_zero(&w)).then_some(w)
            }
            _ => None,
        };
        pending.sort_unstable_by_key(|p| p.key);
        self.table.charge(examined)?;
        let mut out = Expansion {
            final_weight,
            arcs: Vec::with_capacity(pending.len()),
            sources: Vec::with_capacity(pending.len()),
        };
        for p in pending {
            let (t1, t2, fs, t3, gs) = p.target;
            let u = self.pairs.find_or_add(t1, t2, fs)?;
            let t = self.table.find_or_add(u, t3, gs)?;
            out.arcs.push(Arc::new(p.ilabel, p.olabel, p.weight, t));
            out.sources.push(p.sources);
        }
        Ok(out)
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
        if options.special.is_some() {
            return Err(Error::Precondition {
                algorithm: ALGORITHM,
                message: "a special label is matched by nested composition (LazyCompose or \
                          compose_chain), not by three-way composition"
                    .into(),
            });
        }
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
        let ([q1, q2, q3], _) = self.tuple(state)?;
        let (o2, o3) = (self.offset(1), self.offset(2));
        let engine = self.lock();
        engine.left.final_leaves(q1, visit)?;
        engine
            .middle
            .final_leaves(q2, &mut |l, q| visit(l + o2, q))?;
        engine.right.final_leaves(q3, &mut |l, q| visit(l + o3, q))
    }

    fn final_arc_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, ArcRef)) -> Result<()> {
        if self.expansion(state)?.final_weight.is_none() {
            return Ok(());
        }
        let ([q1, q2, q3], _) = self.tuple(state)?;
        let (o2, o3) = (self.offset(1), self.offset(2));
        let engine = self.lock();
        engine.left.final_arc_leaves(q1, visit)?;
        engine
            .middle
            .final_arc_leaves(q2, &mut |l, a| visit(l + o2, a))?;
        engine
            .right
            .final_arc_leaves(q3, &mut |l, a| visit(l + o3, a))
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
