//! Lookahead composition filters.
//!
//! A lookahead filter wraps another filter and rejects any move into a
//! composed state $`(q_1, q_2)`$ from which no accepting path can start: one
//! where the output labels the left machine can read first from $`q_1`$
//! (through output-epsilon arcs) share no label with the input labels the
//! right machine can read first from $`q_2`$ (through input-epsilon arcs),
//! and the two cannot both reach a final state without reading a shared
//! symbol. That test is necessary for co-accessibility, so the filter
//! removes only states that cannot reach a final state and the composed
//! relation is unchanged.
//!
//! [`PushWeightsFilter`] adds weight pushing: each composed state carries a
//! lookahead weight, and arc and final weights are reweighted by quotients
//! of lookahead weights that telescope along every accepting path, so path
//! weights are unchanged while weight moves toward the start state.
//!
//! The label sets are computed exactly, as sorted label vectors, over the
//! reachable states of each operand when composition starts
//! ([`ComposeFilter::prepare`]). OpenFst stores the same sets as label
//! intervals after relabeling; the sets are equal, the representation
//! differs.
//!
//! # References
//!
//! \[1\] Allauzen, C., Riley, M., and Schalkwyk, J. 2009. A generalized
//!     composition algorithm for weighted finite-state transducers. In
//!     *Proceedings of Interspeech 2009* (Brighton, UK, September 2009).
//!     ISCA, 1203–1206. <https://doi.org/10.21437/Interspeech.2009-348>

use super::filter::{ComposeFilter, Move, StateView};
use super::source::{ArcSource, reachable_states};
use crate::Result;
use crate::fst::{Label, StateId};
use crate::semiring::{DivisibleSemiring, Semiring};
use rustc_hash::FxHashMap;
use std::hash::Hash;

/// First-symbol sets of one operand.
#[derive(Debug, Clone, Default)]
struct Reach {
    /// For each state: the sorted non-epsilon labels readable first.
    labels: FxHashMap<StateId, Vec<Label>>,
    /// States that reach a final state through epsilon arcs only.
    eps_final: FxHashMap<StateId, bool>,
}

impl Reach {
    /// Computes the sets on the tape `output` (left machine) or the input
    /// tape (right machine) by a fixed point over the epsilon subgraph.
    fn compute<W: Semiring, S: ArcSource<W>>(source: &S, output: bool) -> Result<Self> {
        let states = reachable_states(source)?;
        let mut labels: FxHashMap<StateId, Vec<Label>> = FxHashMap::default();
        let mut eps_final: FxHashMap<StateId, bool> = FxHashMap::default();
        // Epsilon predecessors, to propagate changes backwards.
        let mut eps_pred: FxHashMap<StateId, Vec<StateId>> = FxHashMap::default();
        for &s in &states {
            let mut own: Vec<Label> = Vec::new();
            for arc in source.arcs(s)?.iter() {
                let l = if output { arc.olabel } else { arc.ilabel };
                if l == 0 {
                    eps_pred.entry(arc.nextstate).or_default().push(s);
                } else {
                    own.push(l);
                }
            }
            own.sort_unstable();
            own.dedup();
            labels.insert(s, own);
            eps_final.insert(s, source.final_weight(s)?.is_some());
        }
        // Worklist fixed point: a state's sets include those of its epsilon
        // successors.
        let mut work: Vec<StateId> = states.clone();
        while let Some(t) = work.pop() {
            let Some(preds) = eps_pred.get(&t) else {
                continue;
            };
            let t_labels = labels[&t].clone();
            let t_final = eps_final[&t];
            for &p in preds {
                let mut changed = false;
                if t_final && !eps_final[&p] {
                    eps_final.insert(p, true);
                    changed = true;
                }
                let pl = labels.get_mut(&p).expect("reachable state");
                let before = pl.len();
                let merged = merge_sorted(pl, &t_labels);
                if merged.len() != before {
                    *pl = merged;
                    changed = true;
                }
                if changed {
                    work.push(p);
                }
            }
        }
        Ok(Reach { labels, eps_final })
    }

    fn labels(&self, s: StateId) -> &[Label] {
        self.labels.get(&s).map(Vec::as_slice).unwrap_or(&[])
    }

    fn eps_final(&self, s: StateId) -> bool {
        self.eps_final.get(&s).copied().unwrap_or(false)
    }
}

fn merge_sorted(a: &[Label], b: &[Label]) -> Vec<Label> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

fn intersects(a: &[Label], b: &[Label]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

#[derive(Debug, Clone, Default)]
struct Tables {
    left: Reach,
    right: Reach,
}

impl Tables {
    fn viable(&self, q1: StateId, q2: StateId) -> bool {
        intersects(self.left.labels(q1), self.right.labels(q2))
            || (self.left.eps_final(q1) && self.right.eps_final(q2))
    }
}

fn targets<W: Semiring>(mv: &Move<'_, W>, view: (StateId, StateId)) -> (StateId, StateId) {
    match mv {
        Move::Match { left, right } => (left.nextstate, right.nextstate),
        Move::Left(a) => (a.nextstate, view.1),
        Move::Right(a) => (view.0, a.nextstate),
    }
}

/// A label-reachability lookahead filter around an inner filter.
///
/// Moves admitted by the inner filter are rejected when their target state
/// cannot start an accepting path, by the first-symbol test in the module
/// documentation. The composed relation is the inner filter's; only states
/// that cannot reach a final state are left out.
///
/// # Complexity
///
/// Preparation visits every reachable state and arc of both operands and
/// runs a fixed point over their epsilon subgraphs: $`O(E_\epsilon \cdot
/// \Sigma)`$ label-set merges in the worst case, where $`E_\epsilon`$ is the
/// number of epsilon arcs on the shared tape and $`\Sigma`$ the number of
/// distinct shared-tape labels. Each move then costs one sorted-set
/// intersection.
#[derive(Debug, Clone, Default)]
pub struct LookaheadFilter<F> {
    inner: F,
    tables: Tables,
    current: (StateId, StateId),
}

impl<F> LookaheadFilter<F> {
    /// Wraps `inner` with label-reachability lookahead.
    pub fn new(inner: F) -> Self {
        LookaheadFilter {
            inner,
            tables: Tables::default(),
            current: (0, 0),
        }
    }
}

impl<W: Semiring, F: ComposeFilter<W>> ComposeFilter<W> for LookaheadFilter<F> {
    type State = F::State;

    fn prepare<A: ArcSource<W>, B: ArcSource<W>>(&mut self, left: &A, right: &B) -> Result<()> {
        self.inner.prepare(left, right)?;
        self.tables = Tables {
            left: Reach::compute(left, true)?,
            right: Reach::compute(right, false)?,
        };
        Ok(())
    }

    fn start(&self) -> F::State {
        self.inner.start()
    }

    fn set_state(&mut self, view: &StateView<'_, W>, state: &F::State) {
        self.current = (view.left_state, view.right_state);
        self.inner.set_state(view, state);
    }

    fn filter_move(&mut self, mv: &Move<'_, W>, weight: &mut W) -> Option<F::State> {
        let (q1, q2) = targets(mv, self.current);
        if !self.tables.viable(q1, q2) {
            return None;
        }
        self.inner.filter_move(mv, weight)
    }

    fn filter_final(&self, weight: &mut W) {
        self.inner.filter_final(weight)
    }

    fn reweights(&self) -> bool {
        ComposeFilter::<W>::reweights(&self.inner)
    }
}

/// A lookahead filter that also pushes weights toward the start state.
///
/// The lookahead weight of a composed state $`(q_1, q_2)`$ is the sum of
/// the weights of the arcs leaving $`q_2`$ whose input label the left
/// machine can read first from $`q_1`$, plus the right machine's final
/// weight at $`q_2`$ when both can finish without reading; when that sum is
/// zero it is one. The start state's lookahead weight is one. A move from a
/// state with lookahead weight $`u`$ to one with lookahead weight $`v`$ has
/// its weight $`w`$ replaced by $`u^{-1} \otimes w \otimes v`$, and a final
/// weight $`\rho`$ by $`u^{-1} \otimes \rho`$, so the weight of every
/// accepting path is unchanged. The lookahead weight is part of the filter
/// state.
///
/// # Semiring requirements
///
/// Commutative (as for all composition) and weakly divisible
/// ([`DivisibleSemiring`]); weights must be hashable because they are part
/// of the filter state. In floating-point semirings the quotients are
/// rounded, so path weights agree with the unpushed composition to within
/// rounding rather than exactly.
#[derive(Debug, Clone)]
pub struct PushWeightsFilter<W: Semiring, F> {
    inner: LookaheadFilter<F>,
    lookahead: W,
    right_arcs: FxHashMap<StateId, Vec<(Label, W)>>,
    right_final: FxHashMap<StateId, W>,
}

impl<W: Semiring, F> PushWeightsFilter<W, F> {
    /// Wraps `inner` with lookahead and weight pushing.
    pub fn new(inner: F) -> Self {
        PushWeightsFilter {
            inner: LookaheadFilter::new(inner),
            lookahead: W::one(),
            right_arcs: FxHashMap::default(),
            right_final: FxHashMap::default(),
        }
    }
}

impl<W, F> PushWeightsFilter<W, F>
where
    W: DivisibleSemiring + Eq + Hash,
    F: ComposeFilter<W>,
{
    /// Returns the lookahead weight of `(q1, q2)`, which is never zero.
    fn lookahead_weight(&self, q1: StateId, q2: StateId) -> W {
        let reach = self.inner.tables.left.labels(q1);
        let mut w = W::zero();
        if let Some(arcs) = self.right_arcs.get(&q2) {
            for (l, aw) in arcs {
                if reach.binary_search(l).is_ok() {
                    w = w.plus(aw);
                }
            }
        }
        if self.inner.tables.left.eps_final(q1) {
            if let Some(f) = self.right_final.get(&q2) {
                w = w.plus(f);
            }
        }
        if Semiring::is_zero(&w) { W::one() } else { w }
    }

    fn divide_by_lookahead(&self, w: &W) -> W {
        // The lookahead weight is never zero, and a `DivisibleSemiring`
        // divides by every non-zero weight.
        w.divide(&self.lookahead)
            .expect("DivisibleSemiring law: division by a non-zero weight is defined")
    }
}

impl<W, F> ComposeFilter<W> for PushWeightsFilter<W, F>
where
    W: DivisibleSemiring + Eq + Hash,
    F: ComposeFilter<W>,
{
    type State = (F::State, W);

    fn prepare<A: ArcSource<W>, B: ArcSource<W>>(&mut self, left: &A, right: &B) -> Result<()> {
        self.inner.prepare(left, right)?;
        self.right_final.clear();
        self.right_arcs.clear();
        for s in reachable_states(right)? {
            if let Some(f) = right.final_weight(s)? {
                self.right_final.insert(s, f);
            }
            let arcs: Vec<(Label, W)> = right
                .arcs(s)?
                .iter()
                .filter(|a| a.ilabel != 0)
                .map(|a| (a.ilabel, a.weight.clone()))
                .collect();
            self.right_arcs.insert(s, arcs);
        }
        Ok(())
    }

    fn start(&self) -> Self::State {
        (self.inner.start(), W::one())
    }

    fn set_state(&mut self, view: &StateView<'_, W>, state: &Self::State) {
        self.inner.set_state(view, &state.0);
        self.lookahead = state.1.clone();
    }

    fn filter_move(&mut self, mv: &Move<'_, W>, weight: &mut W) -> Option<Self::State> {
        let next = self.inner.filter_move(mv, weight)?;
        let (q1, q2) = targets(mv, self.inner.current);
        let v = self.lookahead_weight(q1, q2);
        *weight = self.divide_by_lookahead(&weight.times(&v));
        Some((next, v))
    }

    fn filter_final(&self, weight: &mut W) {
        self.inner.filter_final(weight);
        *weight = self.divide_by_lookahead(weight);
    }

    fn reweights(&self) -> bool {
        true
    }
}
