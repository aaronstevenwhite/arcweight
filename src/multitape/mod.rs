//! Multi-tape machines: weighted machines whose arcs carry one label per
//! tape, with projection, tape permutation, join, and auto-intersection.
//!
//! A machine with $`n`$ tapes defines a weighted $`n`$-ary relation: the
//! weight of a tuple of strings $`(x_0, \ldots, x_{n-1})`$ is the path sum
//! over the accepting paths whose labels on tape $`t`$, epsilons removed,
//! spell $`x_t`$. A transducer is a machine with two tapes (tape 0 the
//! input, tape 1 the output) and an acceptor one with one tape.
//!
//! | Task | Item |
//! | --- | --- |
//! | Build a machine | [`MultiTapeFst::new`], [`MultiTapeFst::add_state`], [`MultiTapeFst::add_arc`] |
//! | Convert from and to two-tape machines | [`MultiTapeFst::from_fst`], [`MultiTapeFst::to_fst`] |
//! | Keep some tapes, in a given order | [`MultiTapeFst::select_tapes`] |
//! | Join two machines on one tape each | [`join`], [`join_with_provenance`] |
//! | Keep the tuples whose strings agree on two tapes | [`auto_intersect`] |
//! | Join on several tape pairs | [`join_on`] |
//!
//! Join on one tape pair is rational and is computed exactly, with the
//! epsilon-sequencing filter of composition on the shared tape. Join on
//! more than one tape pair, and auto-intersection, are not rational in
//! general (Kempe, Champarnaud, and Eisner 2004): their results can be
//! non-rational relations with undecidable properties. This module computes
//! them with the delay-bounded construction of Kempe et al. (2006): the
//! state records the part of one tape not yet matched on the other, and
//! the construction refuses with [`Error::Precondition`] when that delay
//! exceeds a caller-given bound instead of truncating.
//!
//! # Examples
//!
//! ```
//! use arcweight::prelude::*;
//! use arcweight::multitape::{join, MultiTapeFst};
//!
//! # fn main() -> arcweight::Result<()> {
//! // A: tapes (a, b) with one arc 1:2; B: tapes (b, c) with one arc 2:3.
//! let mut a = MultiTapeFst::<LogWeight>::new(2);
//! let (p, q) = (a.add_state(), a.add_state());
//! a.set_start(p);
//! a.set_final(q, LogWeight::one());
//! a.add_arc(p, &[1, 2], LogWeight::new(0.5), q)?;
//! let mut b = MultiTapeFst::<LogWeight>::new(2);
//! let (p, q) = (b.add_state(), b.add_state());
//! b.set_start(p);
//! b.set_final(q, LogWeight::one());
//! b.add_arc(p, &[2, 3], LogWeight::new(0.25), q)?;
//!
//! // Join A's tape 1 with B's tape 0: tapes (a, b, c).
//! let j = join(&a, 1, &b, 0)?;
//! assert_eq!(j.num_tapes(), 3);
//! let arc = &j.arcs(j.start().unwrap())[0];
//! assert_eq!(arc.labels.as_slice(), &[1, 2, 3]);
//! assert_eq!(arc.weight, LogWeight::new(0.75));
//! # Ok(())
//! # }
//! ```
//!
//! # References
//!
//! \[1\] Kempe, A., Champarnaud, J.-M., and Eisner, J. 2004. A note on join and
//!     auto-intersection of n-ary rational relations. In *Proceedings of the
//!     Eindhoven FASTAR Days* (Eindhoven, Netherlands, 2004). TU/e CS Technical
//!     Report 04-40, 64–78.
//!
//! \[2\] Kempe, A., Champarnaud, J.-M., Eisner, J., Guingne, F., and Nicart, F.
//!     2006. A class of rational n-WFSM auto-intersections. In *Implementation
//!     and Application of Automata (CIAA 2005)*. Lecture Notes in Computer
//!     Science, Springer, Berlin, 188–198. <https://doi.org/10.1007/11605157_16>

use crate::algorithms::compose::{ComposeOptions, Provenance, SequenceFilter};
use crate::arc::Arc;
use crate::fst::{ExpandedFst, Fst, Label, MutableFst, StateId, VectorFst};
use crate::semiring::Semiring;
use crate::{Error, Result};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// The labels of one arc, one per tape.
pub type Labels = SmallVec<[Label; 4]>;

/// An arc of a multi-tape machine.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MultiTapeArc<W: Semiring> {
    /// One label per tape; 0 is epsilon.
    pub labels: Labels,
    /// The arc's weight.
    pub weight: W,
    /// The target state.
    pub nextstate: StateId,
}

/// A weighted machine with a fixed number of tapes.
///
/// States are numbered `0..num_states()` in order of creation; arcs of a
/// state keep the order in which they were added.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiTapeFst<W: Semiring> {
    num_tapes: usize,
    start: Option<StateId>,
    finals: Vec<Option<W>>,
    arcs: Vec<Vec<MultiTapeArc<W>>>,
    symbols: Vec<Option<std::sync::Arc<crate::utils::SymbolTable>>>,
}

impl<W: Semiring> MultiTapeFst<W> {
    /// Creates an empty machine with `num_tapes` tapes.
    pub fn new(num_tapes: usize) -> Self {
        MultiTapeFst {
            num_tapes,
            start: None,
            finals: Vec::new(),
            arcs: Vec::new(),
            symbols: vec![None; num_tapes],
        }
    }

    /// Returns the number of tapes.
    pub fn num_tapes(&self) -> usize {
        self.num_tapes
    }

    /// Returns the number of states.
    pub fn num_states(&self) -> usize {
        self.finals.len()
    }

    /// Returns the number of arcs.
    pub fn num_arcs_total(&self) -> usize {
        self.arcs.iter().map(Vec::len).sum()
    }

    /// Returns the start state.
    pub fn start(&self) -> Option<StateId> {
        self.start
    }

    /// Adds a state and returns its id.
    pub fn add_state(&mut self) -> StateId {
        self.finals.push(None);
        self.arcs.push(Vec::new());
        (self.finals.len() - 1) as StateId
    }

    /// Sets the start state.
    ///
    /// # Panics
    ///
    /// Panics when `state` does not exist.
    pub fn set_start(&mut self, state: StateId) {
        assert!(
            (state as usize) < self.num_states(),
            "state {state} does not exist"
        );
        self.start = Some(state);
    }

    /// Sets the final weight of `state`; zero makes it non-final.
    ///
    /// # Panics
    ///
    /// Panics when `state` does not exist.
    pub fn set_final(&mut self, state: StateId, weight: W) {
        let w = (!Semiring::is_zero(&weight)).then_some(weight);
        self.finals[state as usize] = w;
    }

    /// Returns the final weight of `state`, or `None` when it is not final.
    pub fn final_weight(&self, state: StateId) -> Option<&W> {
        self.finals[state as usize].as_ref()
    }

    /// Returns the arcs leaving `state`.
    pub fn arcs(&self, state: StateId) -> &[MultiTapeArc<W>] {
        &self.arcs[state as usize]
    }

    /// Adds an arc from `state`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when `labels` does not have one
    /// label per tape or a state does not exist.
    pub fn add_arc(
        &mut self,
        state: StateId,
        labels: &[Label],
        weight: W,
        nextstate: StateId,
    ) -> Result<()> {
        if labels.len() != self.num_tapes {
            return Err(Error::InvalidOperation(format!(
                "an arc of a {}-tape machine needs {} labels, got {}",
                self.num_tapes,
                self.num_tapes,
                labels.len()
            )));
        }
        let n = self.num_states();
        if state as usize >= n || nextstate as usize >= n {
            return Err(Error::InvalidOperation(format!(
                "arc {state} -> {nextstate} refers to a state that does not exist ({n} states)"
            )));
        }
        self.arcs[state as usize].push(MultiTapeArc {
            labels: labels.iter().copied().collect(),
            weight,
            nextstate,
        });
        Ok(())
    }

    /// Replaces the arcs of `state`, which the caller has built with one
    /// label per tape and existing targets.
    pub(crate) fn set_arcs_unchecked(&mut self, state: StateId, arcs: Vec<MultiTapeArc<W>>) {
        debug_assert!(
            arcs.iter()
                .all(|a| a.labels.len() == self.num_tapes
                    && (a.nextstate as usize) < self.arcs.len())
        );
        self.arcs[state as usize] = arcs;
    }

    /// Returns the two-tape machine `fst` as a multi-tape machine with tape 0
    /// its input tape and tape 1 its output tape.
    pub fn from_fst<F: Fst<W>>(fst: &F) -> Self {
        let mut m = MultiTapeFst::new(2);
        for _ in 0..fst.num_states() {
            m.add_state();
        }
        m.start = fst.start();
        m.symbols = vec![fst.input_symbols().cloned(), fst.output_symbols().cloned()];
        for q in fst.states() {
            m.finals[q as usize] = fst.final_weight(q).cloned();
            m.arcs[q as usize] = fst
                .arcs(q)
                .map(|a| MultiTapeArc {
                    labels: [a.ilabel, a.olabel].into_iter().collect(),
                    weight: a.weight,
                    nextstate: a.nextstate,
                })
                .collect();
        }
        m
    }

    /// Returns the machine as a two-tape machine: tape 0 becomes the input
    /// tape and tape 1 the output tape; a one-tape machine becomes an
    /// acceptor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when the machine has more than
    /// two tapes or none (select two tapes first with
    /// [`Self::select_tapes`]).
    pub fn to_fst<M: MutableFst<W> + Default>(&self) -> Result<M> {
        if self.num_tapes == 0 || self.num_tapes > 2 {
            return Err(Error::InvalidOperation(format!(
                "a {}-tape machine is not a two-tape machine; select one or two tapes first",
                self.num_tapes
            )));
        }
        let mut out = M::default();
        out.set_input_symbols(self.symbols[0].clone());
        out.set_output_symbols(self.symbols[self.num_tapes - 1].clone());
        for _ in 0..self.num_states() {
            out.add_state();
        }
        for q in 0..self.num_states() {
            let s = q as StateId;
            if let Some(w) = &self.finals[q] {
                out.set_final(s, w.clone());
            }
            for a in &self.arcs[q] {
                let o = if self.num_tapes == 2 {
                    a.labels[1]
                } else {
                    a.labels[0]
                };
                out.add_arc(s, Arc::new(a.labels[0], o, a.weight.clone(), a.nextstate));
            }
        }
        if let Some(s) = self.start {
            out.set_start(s);
        }
        Ok(out)
    }

    /// Returns the machine restricted to the tapes `tapes`, in that order.
    ///
    /// Tape `k` of the result is tape `tapes[k]` of the machine. When `tapes`
    /// is a permutation of all tapes this permutes the tapes; when it omits
    /// some, it projects onto the rest, and the weight of a tuple of the
    /// result is the sum over the omitted tapes' strings. States, arcs,
    /// weights, and arc order are unchanged.
    ///
    /// # Complexity
    ///
    /// $`O(V + E \cdot k)`$ for `k` selected tapes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when a tape is out of range or
    /// repeated.
    pub fn select_tapes(&self, tapes: &[usize]) -> Result<Self> {
        let mut seen = vec![false; self.num_tapes];
        for &t in tapes {
            if t >= self.num_tapes || std::mem::replace(&mut seen[t], true) {
                return Err(Error::InvalidOperation(format!(
                    "tape {t} is out of range or repeated in a selection from {} tapes",
                    self.num_tapes
                )));
            }
        }
        Ok(MultiTapeFst {
            num_tapes: tapes.len(),
            symbols: tapes.iter().map(|&t| self.symbols[t].clone()).collect(),
            start: self.start,
            finals: self.finals.clone(),
            arcs: self
                .arcs
                .iter()
                .map(|v| {
                    v.iter()
                        .map(|a| MultiTapeArc {
                            labels: tapes.iter().map(|&t| a.labels[t]).collect(),
                            weight: a.weight.clone(),
                            nextstate: a.nextstate,
                        })
                        .collect()
                })
                .collect(),
        })
    }
}

/// Encodes the tapes of `m` other than `shared` as one label (0 when all of
/// them are epsilon) on the tape `encoded_side` of a two-tape machine whose
/// other tape carries the shared tape. Arc order is kept, so arc positions
/// coincide.
fn encode_for_join<W: Semiring>(
    m: &MultiTapeFst<W>,
    shared: usize,
    shared_is_output: bool,
) -> Result<VectorFst<W>> {
    let mut table: FxHashMap<Labels, Label> = FxHashMap::default();
    let mut out = VectorFst::<W>::new();
    for _ in 0..m.num_states() {
        out.add_state();
    }
    for q in 0..m.num_states() {
        let s = q as StateId;
        if let Some(w) = &m.finals[q] {
            out.set_final(s, w.clone());
        }
        for a in &m.arcs[q] {
            let rest: Labels = (0..m.num_tapes)
                .filter(|&t| t != shared)
                .map(|t| a.labels[t])
                .collect();
            let code = if rest.iter().all(|&l| l == 0) {
                0
            } else {
                let next = table.len() as u64 + 1;
                if next > Label::MAX as u64 {
                    return Err(Error::BudgetExceeded {
                        algorithm: "join",
                        limit: Label::MAX as usize,
                    });
                }
                *table.entry(rest).or_insert(next as Label)
            };
            let (i, o) = if shared_is_output {
                (code, a.labels[shared])
            } else {
                (a.labels[shared], code)
            };
            out.add_arc(s, Arc::new(i, o, a.weight.clone(), a.nextstate));
        }
    }
    if let Some(s) = m.start {
        out.set_start(s);
    }
    Ok(out)
}

/// Returns the join of `left` on tape `left_tape` with `right` on tape
/// `right_tape`, with its provenance (leaf 0 is `left`, leaf 1 is `right`,
/// with the arc positions of the multi-tape machines).
///
/// The result's tapes are the tapes of `left` in order, followed by the
/// tapes of `right` other than `right_tape`, in order. The weight of a tuple
/// is the product of the weights of its restrictions in the operands, the
/// shared string appearing once:
///
/// ```math
/// J(x, y) = L(x) \otimes R(y') \quad\text{where } y'_{\text{right\_tape}} = x_{\text{left\_tape}}.
/// ```
///
/// Epsilons on the shared tape are interleaved by the epsilon-sequencing
/// filter, so every pair of matching paths gives one path; the result is
/// computed by [`compose_with_provenance`](crate::algorithms::compose::compose_with_provenance) on two-tape encodings of the
/// operands, and its states and arcs are those of that composition.
///
/// # Semiring requirements
///
/// Commutative.
///
/// # Complexity
///
/// As for composition, plus $`O(E \cdot n)`$ to encode and decode labels.
///
/// # Errors
///
/// Returns [`Error::InvalidOperation`] when a tape index is out of range,
/// and [`Error::SemiringRequirement`] for a non-commutative semiring.
pub fn join_with_provenance<W: Semiring>(
    left: &MultiTapeFst<W>,
    left_tape: usize,
    right: &MultiTapeFst<W>,
    right_tape: usize,
) -> Result<(MultiTapeFst<W>, Provenance)> {
    join_with_options(
        left,
        left_tape,
        right,
        right_tape,
        SequenceFilter::default(),
        &ComposeOptions::default(),
    )
    .map(|(m, p, _)| (m, p))
}

/// Returns the join of two machines on one tape each, as
/// [`join_with_provenance`], under a chosen exact composition filter and
/// [`ComposeOptions`] (state and work budgets), with the
/// [`ComposeStats`](crate::algorithms::compose::ComposeStats) of the
/// expansion.
///
/// Every exact filter ([`SequenceFilter`],
/// [`AltSequenceFilter`](crate::algorithms::compose::AltSequenceFilter),
/// [`MatchFilter`](crate::algorithms::compose::MatchFilter)) gives the same
/// weighted relation.
///
/// # Errors
///
/// As for [`join_with_provenance`], and [`Error::BudgetExceeded`] or
/// [`Error::WorkBudgetExceeded`] when a budget of `options` is exceeded.
pub fn join_with_options<W: Semiring, F: crate::algorithms::compose::ComposeFilter<W>>(
    left: &MultiTapeFst<W>,
    left_tape: usize,
    right: &MultiTapeFst<W>,
    right_tape: usize,
    filter: F,
    options: &ComposeOptions,
) -> Result<(
    MultiTapeFst<W>,
    Provenance,
    crate::algorithms::compose::ComposeStats,
)> {
    if left_tape >= left.num_tapes || right_tape >= right.num_tapes {
        return Err(Error::InvalidOperation(format!(
            "join on tapes {left_tape} and {right_tape} of machines with {} and {} tapes",
            left.num_tapes, right.num_tapes
        )));
    }
    if options.check_symbols {
        crate::utils::check_symbols(
            "join",
            &format!(
                "the symbol table of tape {left_tape} of the left operand differs from tape \
                 {right_tape} of the right operand (set ComposeOptions::check_symbols to false \
                 to join anyway)"
            ),
            left.symbols[left_tape].as_ref(),
            right.symbols[right_tape].as_ref(),
        )?;
    }
    let l = encode_for_join(left, left_tape, true)?;
    let r = encode_for_join(right, right_tape, false)?;
    let (c, prov, stats): (VectorFst<W>, Provenance, _) =
        crate::algorithms::compose::compose_with_provenance_stats(&l, &r, filter, options)?;
    let nl = left.num_tapes;
    let nr = right.num_tapes;
    let mut out = MultiTapeFst::new(nl + nr - 1);
    // the result's tapes: the left operand's, then the right operand's but
    // the shared one, whose table is the left's (or the right's when the
    // left has none)
    out.symbols = left.symbols.clone();
    out.symbols[left_tape] = crate::utils::first_symbols(
        left.symbols[left_tape].as_ref(),
        right.symbols[right_tape].as_ref(),
    );
    out.symbols.extend(
        (0..nr)
            .filter(|&t| t != right_tape)
            .map(|t| right.symbols[t].clone()),
    );
    for _ in 0..c.num_states() {
        out.add_state();
    }
    out.start = c.start();
    let mut a = 0usize;
    for q in c.states() {
        out.finals[q as usize] = c.final_weight(q).cloned();
        for arc in c.arcs_slice(q) {
            let mut labels: Labels = SmallVec::from_elem(0, nl + nr - 1);
            if let Some(r1) = prov.arc_arcs(a, 0).next() {
                let la = &left.arcs[r1.state as usize][r1.position as usize];
                labels[..nl].copy_from_slice(&la.labels);
            }
            if let Some(r2) = prov.arc_arcs(a, 1).next() {
                let ra = &right.arcs[r2.state as usize][r2.position as usize];
                for (k, t) in (0..nr).filter(|&t| t != right_tape).enumerate() {
                    labels[nl + k] = ra.labels[t];
                }
                // On a right move the shared tape reads epsilon, which is
                // also the right arc's label there.
                labels[left_tape] = ra.labels[right_tape].max(labels[left_tape]);
            }
            out.arcs[q as usize].push(MultiTapeArc {
                labels,
                weight: arc.weight.clone(),
                nextstate: arc.nextstate,
            });
            a += 1;
        }
    }
    Ok((out, prov, stats))
}

/// Returns the join of two machines on one tape each. See
/// [`join_with_provenance`].
///
/// # Errors
///
/// As for [`join_with_provenance`].
pub fn join<W: Semiring>(
    left: &MultiTapeFst<W>,
    left_tape: usize,
    right: &MultiTapeFst<W>,
    right_tape: usize,
) -> Result<MultiTapeFst<W>> {
    Ok(join_with_provenance(left, left_tape, right, right_tape)?.0)
}

/// The unmatched part of two tapes: labels read on tape `a` (`ahead_a`) or
/// on tape `b` that the other has not read yet. At most one side is
/// non-empty.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Delay {
    ahead_a: bool,
    pending: Labels,
}

/// Advances a delay by the labels `la` on tape `a` and `lb` on tape `b`;
/// returns `None` when the tapes disagree.
fn advance(d: &Delay, la: Label, lb: Label) -> Option<Delay> {
    // Strings read so far: A = common + (pending if ahead_a), B likewise.
    let mut ahead_a: Vec<Label> = if d.ahead_a {
        d.pending.to_vec()
    } else {
        Vec::new()
    };
    let mut ahead_b: Vec<Label> = if d.ahead_a {
        Vec::new()
    } else {
        d.pending.to_vec()
    };
    if la != 0 {
        ahead_a.push(la);
    }
    if lb != 0 {
        ahead_b.push(lb);
    }
    let k = ahead_a.len().min(ahead_b.len());
    if ahead_a[..k] != ahead_b[..k] {
        return None;
    }
    Some(if ahead_a.len() >= ahead_b.len() {
        Delay {
            ahead_a: true,
            pending: ahead_a[k..].iter().copied().collect(),
        }
    } else {
        Delay {
            ahead_a: false,
            pending: ahead_b[k..].iter().copied().collect(),
        }
    })
}

/// Returns the auto-intersection of `m` on tapes `a` and `b`: the machine
/// whose relation keeps exactly the tuples of `m`'s relation whose strings on
/// tapes `a` and `b` are equal, with their weights.
///
/// The construction pairs each state with the *delay*, the suffix read on
/// one of the two tapes that the other has not yet read; a move that makes
/// the tapes disagree is dropped, and a state is final only with an empty
/// delay. Each path of `m` yields at most one path of the result, so weights
/// are exact in every semiring. States are numbered in breadth-first order
/// of discovery and arcs keep the order of `m`'s arcs.
///
/// # Preconditions
///
/// The delay of every reachable state stays at most `max_delay` labels.
/// This holds for every acyclic machine with `max_delay` at least its
/// longest path, and for the class of machines of Kempe et al. (2006) with a
/// suitable bound; when the auto-intersection is not rational the delay is
/// unbounded. Checked; refused, never truncated.
///
/// # Complexity
///
/// $`O(V \cdot D)`$ states for $`D`$ distinct reachable delays, each arc
/// costing $`O(\text{max\_delay})`$.
///
/// # Errors
///
/// Returns [`Error::InvalidOperation`] when a tape is out of range or
/// `a == b`, and [`Error::Precondition`] when a reachable delay exceeds
/// `max_delay`.
///
/// # References
///
/// \[1\] Kempe, A., Champarnaud, J.-M., Eisner, J., Guingne, F., and Nicart, F.
///     2006. A class of rational n-WFSM auto-intersections. In *Implementation
///     and Application of Automata (CIAA 2005)*. Lecture Notes in Computer
///     Science, Springer, Berlin, 188–198. <https://doi.org/10.1007/11605157_16>
pub fn auto_intersect<W: Semiring>(
    m: &MultiTapeFst<W>,
    a: usize,
    b: usize,
    max_delay: usize,
) -> Result<MultiTapeFst<W>> {
    auto_intersect_with(m, a, b, max_delay, &ComposeOptions::default()).map(|(x, _, _)| x)
}

/// Returns the auto-intersection, as [`auto_intersect`], with its provenance
/// over `m` (one leaf: each state stands for a state of `m`, each arc copies
/// an arc of `m`, each final weight is one of `m`'s) and its
/// [`ComposeStats`](crate::algorithms::compose::ComposeStats) (one state per
/// created state, one examined move per arc of `m` considered), under the
/// state and work budgets of `options`. Against the work budget each new
/// state is also charged the number of labels in its delay buffer, so the
/// memory the buffers hold is bounded by the budget; the reported statistics
/// do not include that charge.
///
/// # Errors
///
/// As for [`auto_intersect`], and [`Error::BudgetExceeded`] or
/// [`Error::WorkBudgetExceeded`] when a budget of `options` is exceeded.
pub fn auto_intersect_with<W: Semiring>(
    m: &MultiTapeFst<W>,
    a: usize,
    b: usize,
    max_delay: usize,
    options: &ComposeOptions,
) -> Result<(
    MultiTapeFst<W>,
    Provenance,
    crate::algorithms::compose::ComposeStats,
)> {
    use crate::algorithms::compose::{ArcRef, ComposeStats, WeightSource};
    if a >= m.num_tapes || b >= m.num_tapes || a == b {
        return Err(Error::InvalidOperation(format!(
            "auto-intersection on tapes {a} and {b} of a {}-tape machine",
            m.num_tapes
        )));
    }
    if options.check_symbols {
        crate::utils::check_symbols(
            "auto_intersect",
            &format!(
                "the symbol tables of tapes {a} and {b} differ (set \
                 ComposeOptions::check_symbols to false to intersect anyway)"
            ),
            m.symbols[a].as_ref(),
            m.symbols[b].as_ref(),
        )?;
    }
    let mut out = MultiTapeFst::new(m.num_tapes);
    out.symbols = m.symbols.clone();
    let mut prov = Provenance::new(1, 0);
    let mut stats = ComposeStats::default();
    let Some(s0) = m.start else {
        return Ok((out, prov, stats));
    };
    let mut ids: FxHashMap<(StateId, Delay), StateId> = FxHashMap::default();
    let mut order: Vec<(StateId, Delay)> = Vec::new();
    let mut buffered = 0usize;
    let empty = Delay {
        ahead_a: true,
        pending: Labels::new(),
    };
    ids.insert((s0, empty.clone()), 0);
    order.push((s0, empty));
    out.add_state();
    out.start = Some(0);
    let mut i = 0;
    while i < order.len() {
        let (q, d) = order[i].clone();
        let s = i as StateId;
        i += 1;
        let mut fin = Vec::new();
        if d.pending.is_empty() {
            out.finals[s as usize] = m.finals[q as usize].clone();
            if out.finals[s as usize].is_some() {
                fin.push((0, q));
            }
        }
        prov.push_state(&[q], &[], &mut fin);
        for (position, arc) in m.arcs[q as usize].iter().enumerate() {
            stats.examined_arcs += 1;
            if let Some(limit) = options.max_work {
                if stats.examined_arcs > limit {
                    return Err(Error::WorkBudgetExceeded {
                        algorithm: "auto-intersection",
                        limit,
                    });
                }
            }
            let Some(nd) = advance(&d, arc.labels[a], arc.labels[b]) else {
                continue;
            };
            if nd.pending.len() > max_delay {
                return Err(Error::Precondition {
                    algorithm: "auto-intersection",
                    message: format!(
                        "the delay between tapes {a} and {b} exceeds {max_delay} labels at state \
                         {}; the auto-intersection may not be rational",
                        arc.nextstate
                    ),
                });
            }
            let key = (arc.nextstate, nd);
            let t = match ids.get(&key) {
                Some(&t) => t,
                None => {
                    if let Some(limit) = options.max_states {
                        if out.num_states() >= limit {
                            return Err(Error::BudgetExceeded {
                                algorithm: "auto-intersection",
                                limit,
                            });
                        }
                    }
                    // the labels a new state buffers are charged to the
                    // work budget, so the buffers' memory is bounded by it
                    buffered = buffered.saturating_add(key.1.pending.len());
                    if let Some(limit) = options.max_work {
                        if stats.examined_arcs.saturating_add(buffered) > limit {
                            return Err(Error::WorkBudgetExceeded {
                                algorithm: "auto-intersection",
                                limit,
                            });
                        }
                    }
                    let t = out.add_state();
                    ids.insert(key.clone(), t);
                    order.push(key);
                    t
                }
            };
            out.arcs[s as usize].push(MultiTapeArc {
                labels: arc.labels.clone(),
                weight: arc.weight.clone(),
                nextstate: t,
            });
            prov.push_arc(&mut [(
                0,
                WeightSource::Arc(ArcRef {
                    state: q,
                    position: position as u32,
                }),
            )]);
        }
    }
    stats.visited_states = out.num_states();
    Ok((out, prov, stats))
}

/// Returns the join of `left` and `right` on the tape pairs `pairs`
/// (`(left tape, right tape)`), the first pair joined exactly and each
/// further pair imposed by [`auto_intersect`] with bound `max_delay` and the
/// duplicated tape then dropped.
///
/// The result's tapes are those of `left` in order, followed by the tapes of
/// `right` not in any pair, in order.
///
/// # Preconditions
///
/// At least one pair; tapes in range and not repeated; for two or more
/// pairs, the delay bound of [`auto_intersect`] (checked; refused).
///
/// # Errors
///
/// Returns [`Error::InvalidOperation`] for an empty, out-of-range, or
/// repeated pair list, and the errors of [`join`] and [`auto_intersect`].
pub fn join_on<W: Semiring>(
    left: &MultiTapeFst<W>,
    right: &MultiTapeFst<W>,
    pairs: &[(usize, usize)],
    max_delay: usize,
) -> Result<MultiTapeFst<W>> {
    let Some(&(l0, r0)) = pairs.first() else {
        return Err(Error::InvalidOperation("join on no tape pair".into()));
    };
    let mut seen_l = vec![false; left.num_tapes];
    let mut seen_r = vec![false; right.num_tapes];
    for &(l, r) in pairs {
        if l >= left.num_tapes
            || r >= right.num_tapes
            || std::mem::replace(&mut seen_l[l], true)
            || std::mem::replace(&mut seen_r[r], true)
        {
            return Err(Error::InvalidOperation(format!(
                "tape pair ({l}, {r}) is out of range or repeated"
            )));
        }
    }
    let mut m = join(left, l0, right, r0)?;
    // Position in the joined machine of right tape t (t != r0).
    let nl = left.num_tapes;
    let right_pos = |t: usize| nl + t - usize::from(t > r0);
    for &(l, r) in &pairs[1..] {
        m = auto_intersect(&m, l, right_pos(r), max_delay)?;
    }
    let drop: Vec<usize> = pairs[1..].iter().map(|&(_, r)| right_pos(r)).collect();
    let keep: Vec<usize> = (0..m.num_tapes).filter(|t| !drop.contains(t)).collect();
    m.select_tapes(&keep)
}

/// Returns the join on several tape pairs, as [`join_on`], with its
/// provenance over `left` and `right` (two leaves) and the
/// [`ComposeStats`](crate::algorithms::compose::ComposeStats) of the join and
/// the auto-intersections, under the state and work budgets of `options`
/// (applied to the total over the steps).
///
/// # Errors
///
/// As for [`join_on`], and [`Error::BudgetExceeded`] or
/// [`Error::WorkBudgetExceeded`] when a budget is exceeded.
pub fn join_on_with<W: Semiring>(
    left: &MultiTapeFst<W>,
    right: &MultiTapeFst<W>,
    pairs: &[(usize, usize)],
    max_delay: usize,
    options: &ComposeOptions,
) -> Result<(
    MultiTapeFst<W>,
    Provenance,
    crate::algorithms::compose::ComposeStats,
)> {
    let Some(&(l0, r0)) = pairs.first() else {
        return Err(Error::InvalidOperation("join on no tape pair".into()));
    };
    let mut seen_l = vec![false; left.num_tapes];
    let mut seen_r = vec![false; right.num_tapes];
    for &(l, r) in pairs {
        if l >= left.num_tapes
            || r >= right.num_tapes
            || std::mem::replace(&mut seen_l[l], true)
            || std::mem::replace(&mut seen_r[r], true)
        {
            return Err(Error::InvalidOperation(format!(
                "tape pair ({l}, {r}) is out of range or repeated"
            )));
        }
    }
    let (mut m, mut prov, mut stats) =
        join_with_options(left, l0, right, r0, SequenceFilter::default(), options)?;
    let nl = left.num_tapes;
    let right_pos = |t: usize| nl + t - usize::from(t > r0);
    for &(l, r) in &pairs[1..] {
        let (m2, p2, s2) = auto_intersect_with(&m, l, right_pos(r), max_delay, options)?;
        let offsets: Vec<usize> = std::iter::once(0)
            .chain((0..m.num_states()).scan(0, |acc, q| {
                *acc += m.arcs[q].len();
                Some(*acc)
            }))
            .collect();
        prov = Provenance::substitute(&p2, &[&prov], &[&offsets])?;
        m = m2;
        stats = stats + s2;
        if let Some(limit) = options.max_states {
            if stats.visited_states > limit {
                return Err(Error::BudgetExceeded {
                    algorithm: "join on several tapes",
                    limit,
                });
            }
        }
        if let Some(limit) = options.max_work {
            if stats.examined_arcs > limit {
                return Err(Error::WorkBudgetExceeded {
                    algorithm: "join on several tapes",
                    limit,
                });
            }
        }
    }
    let drop: Vec<usize> = pairs[1..].iter().map(|&(_, r)| right_pos(r)).collect();
    let keep: Vec<usize> = (0..m.num_tapes).filter(|t| !drop.contains(t)).collect();
    Ok((m.select_tapes(&keep)?, prov, stats))
}

impl<W: Semiring> MultiTapeFst<W> {
    /// Gives this machine the tables of `other`, tape by tape (the machines
    /// have the same number of tapes).
    pub(crate) fn copy_symbols_from(&mut self, other: &MultiTapeFst<W>) {
        self.symbols.clone_from(&other.symbols);
    }

    /// The tables of a union or concatenation of `parts` (each with the same
    /// number of tapes): per tape, the first part's table that is present;
    /// refused when two parts' tables on a tape are incompatible.
    pub(crate) fn joint_symbols(
        algorithm: &'static str,
        parts: &[&MultiTapeFst<W>],
    ) -> Result<Vec<Option<std::sync::Arc<crate::utils::SymbolTable>>>> {
        let t = parts.first().map_or(0, |p| p.num_tapes);
        let mut out = vec![None; t];
        for (tape, slot) in out.iter_mut().enumerate() {
            for p in parts {
                let table = p.symbols[tape].as_ref();
                crate::utils::check_symbols(
                    algorithm,
                    &format!("the symbol tables of tape {tape} of the operands differ"),
                    slot.as_ref(),
                    table,
                )?;
                if slot.is_none() {
                    *slot = table.cloned();
                }
            }
        }
        Ok(out)
    }

    /// Sets every tape's table.
    pub(crate) fn set_all_symbols(
        &mut self,
        symbols: Vec<Option<std::sync::Arc<crate::utils::SymbolTable>>>,
    ) {
        debug_assert_eq!(symbols.len(), self.num_tapes);
        self.symbols = symbols;
    }
}

impl<W: Semiring> crate::utils::TapeSymbols for MultiTapeFst<W> {
    fn num_tapes(&self) -> usize {
        self.num_tapes
    }

    fn tape_symbols(&self, tape: usize) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols.get(tape).and_then(Option::as_ref)
    }

    fn set_tape_symbols(
        &mut self,
        tape: usize,
        table: Option<std::sync::Arc<crate::utils::SymbolTable>>,
    ) -> Result<()> {
        let n = self.num_tapes;
        let slot = self.symbols.get_mut(tape).ok_or_else(|| {
            Error::InvalidOperation(format!("a {n}-tape machine has no tape {tape}"))
        })?;
        *slot = table;
        Ok(())
    }
}

impl<W: crate::interchange::ArrayWeight> MultiTapeFst<W> {
    /// Returns the machine as arrays in the interchange schema, with its
    /// symbol tables.
    pub fn to_arrays(&self) -> crate::interchange::MachineArrays {
        use crate::interchange::{MachineArrays, SCHEMA_VERSION};
        let s = self.num_states();
        let a = self.num_arcs_total();
        let t = self.num_tapes;
        let mut out = MachineArrays {
            schema_version: SCHEMA_VERSION,
            encoding: W::ENCODING,
            num_tapes: t,
            start: self.start.map_or(-1, |q| q as i64),
            final_weights: Vec::with_capacity(s),
            arc_offsets: Vec::with_capacity(s + 1),
            arc_targets: Vec::with_capacity(a),
            arc_labels: vec![0; t * a],
            arc_weights: Vec::with_capacity(a),
            symbols: self.symbols.iter().map(|x| x.as_deref().cloned()).collect(),
        };
        let zero = W::zero().to_f64();
        out.arc_offsets.push(0);
        let mut i = 0;
        for q in 0..s {
            out.final_weights
                .push(self.finals[q].as_ref().map_or(zero, |w| w.to_f64()));
            for arc in &self.arcs[q] {
                out.arc_targets.push(arc.nextstate as i64);
                for (k, &l) in arc.labels.iter().enumerate() {
                    out.arc_labels[k * a + i] = l as i64;
                }
                out.arc_weights.push(arc.weight.to_f64());
                i += 1;
            }
            out.arc_offsets.push(i as i64);
        }
        out
    }

    /// Builds a multi-tape machine from arrays, with their symbol tables.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when the arrays fail
    /// [`MachineArrays::validate`](crate::interchange::MachineArrays::validate),
    /// use an encoding other than `W::ENCODING`, or hold a weight value
    /// [`ArrayWeight::from_f64`](crate::interchange::ArrayWeight::from_f64) refuses.
    pub fn from_arrays(arrays: &crate::interchange::MachineArrays) -> Result<Self> {
        Self::from_arrays_ref(arrays.as_view())
    }

    /// Builds a multi-tape machine from borrowed arrays, with their symbol
    /// tables, copying each value once.
    ///
    /// # Errors
    ///
    /// As for [`Self::from_arrays`].
    pub fn from_arrays_ref(arrays: crate::interchange::MachineArraysRef<'_>) -> Result<Self> {
        arrays.validate()?;
        if arrays.encoding != W::ENCODING {
            return Err(Error::InvalidOperation(format!(
                "arrays hold {:?} weights; the target semiring stores {:?}",
                arrays.encoding,
                W::ENCODING
            )));
        }
        let t = arrays.num_tapes;
        let a = arrays.num_arcs();
        let mut m = MultiTapeFst::new(t);
        for _ in 0..arrays.num_states() {
            m.add_state();
        }
        if arrays.start >= 0 {
            m.start = Some(arrays.start as StateId);
        }
        let mut labels: Labels = SmallVec::from_elem(0, t);
        for q in 0..arrays.num_states() {
            m.set_final(q as StateId, W::from_f64(arrays.final_weights[q])?);
            for i in arrays.arc_offsets[q] as usize..arrays.arc_offsets[q + 1] as usize {
                for (k, l) in labels.iter_mut().enumerate() {
                    *l = arrays.arc_labels[k * a + i] as Label;
                }
                m.arcs[q].push(MultiTapeArc {
                    labels: labels.clone(),
                    weight: W::from_f64(arrays.arc_weights[i])?,
                    nextstate: arrays.arc_targets[i] as StateId,
                });
            }
        }
        m.symbols = arrays
            .symbols
            .iter()
            .map(|x| x.clone().map(std::sync::Arc::new))
            .collect();
        Ok(m)
    }
}
