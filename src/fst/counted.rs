//! A stored machine that counts the reads of each state, for the tests of
//! the caching machines: a read the cache answers does not reach it.

use super::VectorFst;
use super::traits::*;
use crate::properties::FstProperties;
use crate::semiring::Semiring;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// `machine`, counting the calls of `arcs` and `final_weight` per state.
#[derive(Debug)]
pub(crate) struct Counted<W: Semiring> {
    pub(crate) machine: VectorFst<W>,
    arc_reads: Vec<AtomicUsize>,
    final_reads: Vec<AtomicUsize>,
}

impl<W: Semiring> Counted<W> {
    pub(crate) fn new(machine: VectorFst<W>) -> Self {
        let n = machine.num_states();
        Self {
            machine,
            arc_reads: (0..n).map(|_| AtomicUsize::new(0)).collect(),
            final_reads: (0..n).map(|_| AtomicUsize::new(0)).collect(),
        }
    }

    /// The calls of `arcs(state)` so far.
    pub(crate) fn arc_reads(&self, state: StateId) -> usize {
        self.arc_reads[state as usize].load(Relaxed)
    }

    /// The calls of `final_weight(state)` so far.
    pub(crate) fn final_reads(&self, state: StateId) -> usize {
        self.final_reads[state as usize].load(Relaxed)
    }
}

/// A chain of `n` states with one arc each, every state final with weight
/// its number.
pub(crate) fn chain(n: usize) -> VectorFst<crate::semiring::TropicalWeight> {
    use crate::semiring::TropicalWeight;
    let mut f = VectorFst::new();
    for _ in 0..n {
        f.add_state();
    }
    f.set_start(0);
    for q in 0..n as StateId {
        f.set_final(q, TropicalWeight::new(q as f32));
        if (q as usize) + 1 < n {
            f.add_arc(
                q,
                crate::arc::Arc::new(1, 1, TropicalWeight::new(0.5), q + 1),
            );
        }
    }
    f
}

impl<W: Semiring> Fst<W> for Counted<W> {
    type ArcIter<'a>
        = <VectorFst<W> as Fst<W>>::ArcIter<'a>
    where
        Self: 'a;

    fn start(&self) -> Option<StateId> {
        self.machine.start()
    }

    fn final_weight(&self, state: StateId) -> Option<&W> {
        self.final_reads[state as usize].fetch_add(1, Relaxed);
        self.machine.final_weight(state)
    }

    fn num_arcs(&self, state: StateId) -> usize {
        self.machine.num_arcs(state)
    }

    fn num_states(&self) -> usize {
        self.machine.num_states()
    }

    fn properties(&self) -> FstProperties {
        self.machine.properties()
    }

    fn arcs(&self, state: StateId) -> Self::ArcIter<'_> {
        self.arc_reads[state as usize].fetch_add(1, Relaxed);
        self.machine.arcs(state)
    }
}
