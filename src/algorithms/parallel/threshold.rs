//! The size from which each parallel entry point runs in parallel.
//!
//! Every parallel entry point of this module (and
//! [`compose_parallel`](crate::algorithms::compose::compose_parallel)) runs
//! one algorithm, in parallel or on the calling thread. Below its function's
//! threshold it runs on the calling thread, which avoids the cost of
//! dispatching work to the rayon pool on inputs too small to repay it. The
//! result does not depend on the choice: both executions compute the same
//! values in the same order and number states the same way, so the machine,
//! distances or arcs returned are the same, state for state and weight for
//! weight (for [`parallel_relax_arcs`](super::parallel_relax_arcs), the same
//! up to the order of floating-point sums, as between two parallel runs).
//!
//! The threshold is compared with a size measured on the input before any
//! work is done ([`ParallelFunction::size_measure`]). Each default is
//! documented on [`ParallelFunction::default_threshold`] with the
//! measurement it comes from. [`ParallelFunction::set_threshold`] overrides
//! it for the whole process, for instance after measuring the crossover on
//! the machine at hand with `bench-compare --crossover`; `0` always runs in
//! parallel and `usize::MAX` never does. Without the `parallel` feature
//! every entry point runs on the calling thread and the thresholds are
//! unused.

use std::sync::atomic::{AtomicUsize, Ordering};

/// A parallel entry point with a size threshold.
///
/// # Examples
///
/// ```rust
/// use arcweight::algorithms::parallel::ParallelFunction;
///
/// let f = ParallelFunction::Determinize;
/// assert_eq!(f.threshold(), f.default_threshold());
/// // run determinize_parallel in parallel on every input
/// f.set_threshold(0);
/// assert!(!cfg!(feature = "parallel") || f.runs_in_parallel(1));
/// f.reset_threshold();
/// assert_eq!(f.threshold(), f.default_threshold());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum ParallelFunction {
    /// [`compose_parallel`](crate::algorithms::compose::compose_parallel).
    Compose,
    /// [`map_weights_parallel`](super::map_weights_parallel).
    MapWeights,
    /// [`parallel_state_map`](super::parallel_state_map).
    StateMap,
    /// [`collect_arcs_parallel`](super::collect_arcs_parallel).
    CollectArcs,
    /// [`parallel_relax_arcs`](super::parallel_relax_arcs).
    RelaxArcs,
    /// [`shortest_distance_parallel`](super::shortest_distance_parallel).
    ShortestDistance,
    /// [`delta_stepping_shortest_distance`](super::delta_stepping_shortest_distance).
    DeltaStepping,
    /// [`determinize_parallel`](super::determinize_parallel), and the two
    /// determinizations of
    /// [`minimize_with`](crate::algorithms::minimize_with) with
    /// `parallel: true` (measured on each determinization's input).
    Determinize,
    /// [`minimize_parallel`](super::minimize_parallel) (measured on the
    /// trimmed, pushed machine it refines).
    Minimize,
    /// [`merge_equivalent_states_parallel`](super::merge_equivalent_states_parallel).
    MergeEquivalentStates,
}

const COUNT: usize = 10;

/// The defaults, in the order of the variants.
const DEFAULTS: [usize; COUNT] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

static THRESHOLDS: [AtomicUsize; COUNT] = [
    AtomicUsize::new(DEFAULTS[0]),
    AtomicUsize::new(DEFAULTS[1]),
    AtomicUsize::new(DEFAULTS[2]),
    AtomicUsize::new(DEFAULTS[3]),
    AtomicUsize::new(DEFAULTS[4]),
    AtomicUsize::new(DEFAULTS[5]),
    AtomicUsize::new(DEFAULTS[6]),
    AtomicUsize::new(DEFAULTS[7]),
    AtomicUsize::new(DEFAULTS[8]),
    AtomicUsize::new(DEFAULTS[9]),
];

impl ParallelFunction {
    /// Every parallel entry point with a threshold.
    pub const ALL: [ParallelFunction; COUNT] = [
        ParallelFunction::Compose,
        ParallelFunction::MapWeights,
        ParallelFunction::StateMap,
        ParallelFunction::CollectArcs,
        ParallelFunction::RelaxArcs,
        ParallelFunction::ShortestDistance,
        ParallelFunction::DeltaStepping,
        ParallelFunction::Determinize,
        ParallelFunction::Minimize,
        ParallelFunction::MergeEquivalentStates,
    ];

    const fn index(self) -> usize {
        self as usize
    }

    /// The name of the entry point.
    pub const fn name(self) -> &'static str {
        match self {
            ParallelFunction::Compose => "compose_parallel",
            ParallelFunction::MapWeights => "map_weights_parallel",
            ParallelFunction::StateMap => "parallel_state_map",
            ParallelFunction::CollectArcs => "collect_arcs_parallel",
            ParallelFunction::RelaxArcs => "parallel_relax_arcs",
            ParallelFunction::ShortestDistance => "shortest_distance_parallel",
            ParallelFunction::DeltaStepping => "delta_stepping_shortest_distance",
            ParallelFunction::Determinize => "determinize_parallel",
            ParallelFunction::Minimize => "minimize_parallel",
            ParallelFunction::MergeEquivalentStates => "merge_equivalent_states_parallel",
        }
    }

    /// What the threshold is compared with: the sum of the two operands'
    /// numbers of states for composition, the number of entries of
    /// `arcs_by_state` for [`parallel_relax_arcs`](super::parallel_relax_arcs),
    /// and the input's number of states otherwise.
    pub const fn size_measure(self) -> &'static str {
        match self {
            ParallelFunction::Compose => "the sum of the operands' numbers of states",
            ParallelFunction::RelaxArcs => "the number of states in arcs_by_state",
            _ => "the input's number of states",
        }
    }

    /// The threshold this crate sets: every entry point runs in parallel
    /// from size 0.
    pub const fn default_threshold(self) -> usize {
        DEFAULTS[self.index()]
    }

    /// The threshold in effect.
    pub fn threshold(self) -> usize {
        THRESHOLDS[self.index()].load(Ordering::Relaxed)
    }

    /// Sets the threshold for the whole process: from `size` on (in
    /// [`size_measure`](Self::size_measure)), the entry point runs in
    /// parallel. `0` always runs in parallel, `usize::MAX` never.
    pub fn set_threshold(self, size: usize) {
        THRESHOLDS[self.index()].store(size, Ordering::Relaxed);
    }

    /// Restores [`default_threshold`](Self::default_threshold).
    pub fn reset_threshold(self) {
        self.set_threshold(self.default_threshold());
    }

    /// Whether the entry point runs in parallel on an input of `size`: with
    /// the `parallel` feature, when `size` is at least the threshold.
    pub fn runs_in_parallel(self, size: usize) -> bool {
        cfg!(feature = "parallel") && size >= self.threshold()
    }
}
