//! On-demand composition.

use super::ComposeOptions;
use super::engine::{Engine, Expansion};
use super::filter::ComposeFilter;
use super::provenance::{Provenance, WeightSource};
use super::source::{ArcRef, ArcSource};
use crate::arc::Arc;
use crate::fst::{MutableFst, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};
use std::borrow::Cow;
use std::sync::{Mutex, OnceLock};

/// An append-only table of write-once slots whose references stay valid
/// while the table lives: slot `i` lives in bucket `floor(log2(i + 1))`,
/// and bucket `b` holds `2^b` slots allocated on first use and never moved.
pub(crate) struct SlotTable<T> {
    buckets: [OnceLock<Box<[OnceLock<T>]>>; 32],
}

impl<T> SlotTable<T> {
    pub(crate) fn new() -> Self {
        SlotTable {
            buckets: std::array::from_fn(|_| OnceLock::new()),
        }
    }

    /// Returns slot `i`; `i` must be below `u32::MAX`.
    pub(crate) fn slot(&self, i: u32) -> &OnceLock<T> {
        let i1 = i as u64 + 1;
        let b = (63 - i1.leading_zeros()) as usize;
        let offset = (i1 - (1u64 << b)) as usize;
        let bucket =
            self.buckets[b].get_or_init(|| (0..1usize << b).map(|_| OnceLock::new()).collect());
        &bucket[offset]
    }
}

impl<T> std::fmt::Debug for SlotTable<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotTable").finish_non_exhaustive()
    }
}

/// The composition of two arc sources, expanded state by state when read.
///
/// A state is expanded the first time its arcs, final weight, or provenance
/// is requested: its admitted moves are formed, and the composed states
/// they reach are created (numbered in the order they are discovered) but
/// not expanded. The expansion (arcs, final weight and provenance) is kept
/// for the life of the composition and never evicted, so every later
/// answer is the same and memory grows with the states read. Expansion
/// fails with [`Error::BudgetExceeded`] when it would create more composed
/// states than [`ComposeOptions::max_states`] allows, and with
/// [`Error::WorkBudgetExceeded`] when it would examine more moves than
/// [`ComposeOptions::max_work`] allows; the states expanded before the
/// failure stay readable.
///
/// A `LazyCompose` is itself an [`ArcSource`], so compositions nest: the
/// left operand of a composition may be another composition, which composes
/// three or more machines without building the intermediate machines (see
/// nested `LazyCompose` operands). Leaves are counted left to
/// right, and the provenance of a nested composition refers to leaf arcs.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::compose::{ArcSource, LazyCompose, Leaf, SequenceFilter, ComposeOptions};
///
/// # fn main() -> arcweight::Result<()> {
/// let mut a = VectorFst::<LogWeight>::new();
/// let s0 = a.add_state();
/// let s1 = a.add_state();
/// a.set_start(s0);
/// a.set_final(s1, LogWeight::one());
/// a.add_arc(s0, Arc::new(1, 2, LogWeight::one(), s1));
///
/// let lazy = LazyCompose::new(Leaf(&a), Leaf(&a), SequenceFilter::default(), &ComposeOptions::default())?;
/// let start = lazy.start()?.expect("both operands have a start state");
/// // 1:2 composed with 1:2 matches nothing: label 2 is not read by the right machine.
/// assert!(lazy.arcs(start)?.is_empty());
/// # Ok(())
/// # }
/// ```
pub struct LazyCompose<W: Semiring, A, B, F: ComposeFilter<W>> {
    engine: Mutex<Engine<W, A, B, F>>,
    cache: SlotTable<Expansion<W>>,
    left_leaves: usize,
    num_leaves: usize,
    reweights: bool,
    /// the left operand's input table and the right operand's output table
    symbols: [Option<std::sync::Arc<crate::utils::SymbolTable>>; 2],
}

impl<W, A, B, F> std::fmt::Debug for LazyCompose<W, A, B, F>
where
    W: Semiring,
    F: ComposeFilter<W>,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyCompose")
            .field("num_leaves", &self.num_leaves)
            .finish_non_exhaustive()
    }
}

impl<W, A, B, F> LazyCompose<W, A, B, F>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    F: ComposeFilter<W>,
{
    /// Creates the on-demand composition of `left` and `right` under
    /// `filter`. Only the start state is created.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SemiringRequirement`] when the semiring is not
    /// commutative, any error of the filter's
    /// [`prepare`](ComposeFilter::prepare), and
    /// [`Error::BudgetExceeded`] when the budget is zero.
    pub fn new(left: A, right: B, filter: F, options: &ComposeOptions) -> Result<Self> {
        let left_leaves = left.num_leaves();
        let num_leaves = left_leaves + right.num_leaves();
        let engine = Engine::new(
            left,
            right,
            filter,
            options.matcher,
            options.max_states,
            "on-demand composition",
            options.check_symbols,
        )?
        .with_max_work(options.max_work)
        .with_special(options.special)?;
        let reweights = engine.reweights();
        let symbols = [
            engine.input_symbols().cloned(),
            engine.output_symbols().cloned(),
        ];
        Ok(LazyCompose {
            symbols,
            reweights,
            engine: Mutex::new(engine),
            cache: SlotTable::new(),
            left_leaves,
            num_leaves,
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Engine<W, A, B, F>> {
        // A panic while expanding leaves the table in a consistent state
        // (states are added atomically), so a poisoned lock is still usable.
        self.engine.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Returns the states created and moves examined so far by this
    /// composition and every composition nested in its operands.
    pub fn compose_stats(&self) -> super::ComposeStats {
        ArcSource::stats(self)
    }

    /// Returns the number of composed states discovered so far (expanded or
    /// reached by an expanded state's arcs).
    pub fn num_discovered(&self) -> usize {
        self.lock().num_states()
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

    fn tuple(&self, s: StateId) -> Result<(StateId, StateId, u32)> {
        self.lock()
            .table
            .tuples
            .get(s as usize)
            .copied()
            .ok_or_else(|| Error::InvalidOperation(format!("composed state {s} does not exist")))
    }

    /// Expands every state reachable from the start state and returns the
    /// composed machine with its provenance. States keep their numbers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BudgetExceeded`] when the budget is exceeded, and
    /// any error of the operands.
    pub fn materialize<M: MutableFst<W> + Default>(&self) -> Result<(M, Provenance)> {
        let (m, mut p) = materialize_source(self)?;
        p.set_reweighted(self.reweights);
        Ok((m, p))
    }
}

/// Expands every state of `source` reachable from its start state, in
/// breadth-first order, and returns the machine with its provenance over
/// the source's leaves. Output states are numbered in that order, which for
/// a [`LazyCompose`] is its own numbering.
pub(crate) fn materialize_source<W, S, M>(source: &S) -> Result<(M, Provenance)>
where
    W: Semiring,
    S: ArcSource<W> + ?Sized,
    M: MutableFst<W> + Default,
{
    let n = source.num_leaves();
    let mut out = M::default();
    let mut prov = Provenance::new(n, n - 1);
    out.set_input_symbols(source.input_symbols().cloned());
    out.set_output_symbols(source.output_symbols().cloned());
    let Some(start) = source.start()? else {
        return Ok((out, prov));
    };
    let mut ids: rustc_hash::FxHashMap<StateId, StateId> = rustc_hash::FxHashMap::default();
    let mut order = vec![start];
    ids.insert(start, 0);
    out.add_state();
    let mut leaves = Vec::with_capacity(n);
    let mut filters = Vec::with_capacity(n);
    let mut refs = Vec::new();
    let mut finals = Vec::new();
    let mut final_arcs = Vec::new();
    let mut i = 0;
    while i < order.len() {
        let q = order[i];
        let s = i as StateId;
        i += 1;
        leaves.clear();
        filters.clear();
        finals.clear();
        final_arcs.clear();
        source.leaf_states(q, &mut leaves)?;
        source.filter_states(q, &mut filters)?;
        source.final_leaves(q, &mut |l, f| finals.push((l, f)))?;
        source.final_arc_leaves(q, &mut |l, r| final_arcs.push((l, r)))?;
        prov.push_state_with_final_arcs(&leaves, &filters, &mut finals, &mut final_arcs);
        if let Some(w) = source.final_weight(q)? {
            out.set_final(s, w);
        }
        let arcs = source.arcs(q)?;
        for (p, arc) in arcs.iter().enumerate() {
            let t = match ids.get(&arc.nextstate) {
                Some(&t) => t,
                None => {
                    let t = order.len() as StateId;
                    ids.insert(arc.nextstate, t);
                    order.push(arc.nextstate);
                    out.add_state();
                    t
                }
            };
            out.add_arc(s, Arc::new(arc.ilabel, arc.olabel, arc.weight.clone(), t));
            refs.clear();
            source.arc_leaves(q, p as u32, &mut |l, r| {
                refs.push((l, WeightSource::Arc(r)))
            })?;
            prov.push_arc(&mut refs);
        }
    }
    out.set_start(0);
    Ok((out, prov))
}

impl<W, A, B, F> ArcSource<W> for LazyCompose<W, A, B, F>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    F: ComposeFilter<W>,
{
    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[0].as_ref()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[1].as_ref()
    }

    fn stats(&self) -> super::ComposeStats {
        let engine = self.lock();
        let (left, right, _, _) = engine.parts();
        engine.stats() + left.stats() + right.stats()
    }

    fn start(&self) -> Result<Option<StateId>> {
        Ok(self.lock().start())
    }

    fn final_weight(&self, state: StateId) -> Result<Option<W>> {
        Ok(self.expansion(state)?.final_weight.clone())
    }

    fn arcs(&self, state: StateId) -> Result<Cow<'_, [Arc<W>]>> {
        Ok(Cow::Borrowed(&self.expansion(state)?.arcs))
    }

    fn num_leaves(&self) -> usize {
        self.num_leaves
    }

    fn leaf_states(&self, state: StateId, out: &mut Vec<StateId>) -> Result<()> {
        let (s1, s2, _) = self.tuple(state)?;
        let engine = self.lock();
        engine.left.leaf_states(s1, out)?;
        engine.right.leaf_states(s2, out)
    }

    fn filter_states(&self, state: StateId, out: &mut Vec<u32>) -> Result<()> {
        let (s1, s2, fi) = self.tuple(state)?;
        let engine = self.lock();
        engine.left.filter_states(s1, out)?;
        engine.right.filter_states(s2, out)?;
        out.push(fi);
        Ok(())
    }

    fn final_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, StateId)) -> Result<()> {
        let e = self.expansion(state)?;
        if e.final_weight.is_none() {
            return Ok(());
        }
        let (s1, s2, _) = self.tuple(state)?;
        let ([q1, q2], _) = e.final_states((s1, s2));
        let engine = self.lock();
        engine.left.final_leaves(q1, visit)?;
        let offset = self.left_leaves;
        engine
            .right
            .final_leaves(q2, &mut |l, q| visit(l + offset, q))
    }

    fn final_arc_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, ArcRef)) -> Result<()> {
        let e = self.expansion(state)?;
        if e.final_weight.is_none() {
            return Ok(());
        }
        let (s1, s2, _) = self.tuple(state)?;
        let ([q1, q2], chain) = e.final_states((s1, s2));
        let offset = self.left_leaves;
        let engine = self.lock();
        if let Some((0, arcs)) = chain {
            for r in arcs.iter() {
                engine.left.arc_leaves(r.state, r.position, visit)?;
            }
        }
        engine.left.final_arc_leaves(q1, visit)?;
        if let Some((1, arcs)) = chain {
            for r in arcs.iter() {
                engine
                    .right
                    .arc_leaves(r.state, r.position, &mut |l, a| visit(l + offset, a))?;
            }
        }
        engine
            .right
            .final_arc_leaves(q2, &mut |l, a| visit(l + offset, a))
    }

    fn arc_leaves(
        &self,
        state: StateId,
        position: u32,
        visit: &mut dyn FnMut(usize, ArcRef),
    ) -> Result<()> {
        let (s1, s2, _) = self.tuple(state)?;
        let e = self.expansion(state)?;
        if position as usize >= e.sources.len() {
            return Err(Error::InvalidOperation(format!(
                "composed state {state} has no arc {position}"
            )));
        }
        let engine = self.lock();
        let offset = self.left_leaves;
        e.arc_refs(position as usize, (s1, s2), |op, r| {
            if op == 0 {
                engine.left.arc_leaves(r.state, r.position, visit)
            } else {
                engine
                    .right
                    .arc_leaves(r.state, r.position, &mut |l, a| visit(l + offset, a))
            }
        })
    }

    /// An acceptor when both operands are known acceptors (their
    /// composition reads and writes the same labels); otherwise unknown
    /// without expansion.
    fn known_acceptor(&self) -> Result<Option<bool>> {
        let engine = self.lock();
        let both = engine.left.known_acceptor()? == Some(true)
            && engine.right.known_acceptor()? == Some(true);
        Ok(both.then_some(true))
    }

    fn leaf_arc_weight(&self, leaf: usize, r: ArcRef) -> Result<W> {
        let engine = self.lock();
        if leaf < self.left_leaves {
            engine.left.leaf_arc_weight(leaf, r)
        } else {
            engine.right.leaf_arc_weight(leaf - self.left_leaves, r)
        }
    }

    fn leaf_final_weight(&self, leaf: usize, state: StateId) -> Result<W> {
        let engine = self.lock();
        if leaf < self.left_leaves {
            engine.left.leaf_final_weight(leaf, state)
        } else {
            engine
                .right
                .leaf_final_weight(leaf - self.left_leaves, state)
        }
    }
}
