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

/// The defaults, in the order of the variants: the largest crossover of the
/// three reference runners, or `usize::MAX` where a runner measured none (see
/// [`ParallelFunction::default_threshold`]).
const DEFAULTS: [usize; COUNT] = [
    2048,       // compose_parallel
    262_144,    // map_weights_parallel
    262_144,    // parallel_state_map
    1_048_576,  // collect_arcs_parallel
    usize::MAX, // parallel_relax_arcs
    usize::MAX, // shortest_distance_parallel
    262_144,    // delta_stepping_shortest_distance
    28_651,     // determinize_parallel
    97_537,     // minimize_parallel
    usize::MAX, // merge_equivalent_states_parallel
];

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

    /// The threshold this crate sets, from the crossover measured on the
    /// three GitHub runners of the benchmarks workflow (`bench.yml`, job
    /// `crossover`, run 48538871038, 9 rounds; `bench-compare/src/bin/arcweight-bench-crossover.rs`).
    ///
    /// The crossover of a runner is the smallest size from which the median
    /// time of the entry point run in parallel (threshold 0) was below that
    /// of the same entry point run on the calling thread (threshold
    /// `usize::MAX`) at every larger size measured, sizes doubling. The
    /// default is the largest crossover of the three runners, so that from
    /// it on the parallel run was the faster on each of them; where a runner
    /// measured no crossover the default is `usize::MAX`, and the entry
    /// point runs on the calling thread unless its threshold is set.
    ///
    /// | Entry point | `ubuntu-24.04` | `windows-2025` | `macos-15` | Default |
    /// |---|---:|---:|---:|---:|
    /// | `compose_parallel` | 512 | 1,024 | 2,048 | 2,048 |
    /// | `map_weights_parallel` | 4,096 | 8,192 | 262,144 | 262,144 |
    /// | `parallel_state_map` | 4,096 | 16,384 | 262,144 | 262,144 |
    /// | `collect_arcs_parallel` | 1,048,576 | 8,192 | 65,536 | 1,048,576 |
    /// | `parallel_relax_arcs` | 262,144 | 262,144 | none up to 1,048,576 | `usize::MAX` |
    /// | `shortest_distance_parallel` | 131,072 | none up to 262,144 | none up to 262,144 | `usize::MAX` |
    /// | `delta_stepping_shortest_distance` | 65,536 | 131,072 | 262,144 | 262,144 |
    /// | `determinize_parallel` | 7,019 | 14,174 | 28,651 | 28,651 |
    /// | `minimize_parallel` | 4,315 | 8,069 | 97,537 | 97,537 |
    /// | `merge_equivalent_states_parallel` | none up to 177,093 | 8,069 | 177,093 | `usize::MAX` |
    ///
    /// The runners: `ubuntu-24.04` and `windows-2025`, AMD EPYC (9V74 and
    /// 7763) with 4 logical cores on 2 physical ones; `macos-15`, a virtual
    /// Apple M1 with 3 cores. Sizes are in
    /// [`size_measure`](Self::size_measure), on the inputs the crossover
    /// binary documents (random transducers with 4 arcs per state, a
    /// lexicon trie and its determinization). A machine with more cores, or
    /// an input with more work per state, may cross over sooner: measure it
    /// with `compare.py crossover` and set the threshold with
    /// [`set_threshold`](Self::set_threshold).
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
