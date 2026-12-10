//! The size thresholds of the parallel entry points: each entry point gives
//! the same result below its threshold (on the calling thread) as from it on
//! (on the rayon pool), state for state and weight for weight.
//!
//! The thresholds are process-wide, so this file is a test binary of its
//! own with one test, which sets them in turn and restores the defaults.

use arcweight::algorithms::compose::{ComposeOptions, SequenceFilter, compose_parallel};
use arcweight::algorithms::parallel::{
    ParallelFunction, collect_arcs_parallel, delta_stepping_shortest_distance,
    determinize_parallel, map_weights_parallel, merge_equivalent_states_parallel,
    minimize_parallel, parallel_relax_arcs, parallel_state_map, shortest_distance_parallel,
};
use arcweight::prelude::*;

/// A 64-bit linear congruential generator, so that the machines do not
/// depend on another crate's random numbers.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

type Listing<W> = (
    Option<StateId>,
    Vec<(StateId, W)>,
    Vec<(StateId, u32, u32, W, StateId)>,
);

/// The start, final weights and arcs of a machine, in state and arc order.
fn listing<W: Semiring>(m: &VectorFst<W>) -> Listing<W> {
    let finals = m
        .states()
        .filter_map(|q| m.final_weight(q).map(|w| (q, w.clone())))
        .collect();
    let arcs = m
        .states()
        .flat_map(|q| {
            m.arcs(q)
                .map(move |a| (q, a.ilabel, a.olabel, a.weight.clone(), a.nextstate))
        })
        .collect();
    (m.start(), finals, arcs)
}

/// A random machine of `n` states, `degree` arcs per state over 3 labels,
/// epsilons included, weights 0 to 3 in steps of 1/4; cyclic or with arcs
/// only toward higher states.
fn random<W: Semiring>(
    n: usize,
    degree: usize,
    cyclic: bool,
    seed: u64,
    weight: impl Fn(f64) -> W,
) -> VectorFst<W> {
    let mut rng = Lcg(seed);
    let mut f = VectorFst::<W>::new();
    for _ in 0..n {
        f.add_state();
    }
    if n == 0 {
        return f;
    }
    f.set_start(0);
    for q in 0..n {
        if q == n - 1 || rng.below(4) == 0 {
            f.set_final(q as StateId, weight(rng.below(13) as f64 / 4.0));
        }
        for _ in 0..degree {
            let t = if cyclic {
                rng.below(n as u64) as usize
            } else if q + 1 < n {
                q + 1 + rng.below((n - q - 1) as u64) as usize
            } else {
                continue;
            };
            let i = rng.below(4) as u32;
            let o = rng.below(4) as u32;
            let w = weight(rng.below(13) as f64 / 4.0);
            f.add_arc(q as StateId, Arc::new(i, o, w, t as StateId));
        }
    }
    f
}

/// A weighted acceptor of `n` states that determinizes to a trie: random
/// words over 4 letters, each its own chain from the start state, so that
/// the start state is nondeterministic.
fn chains<W: Semiring>(n: usize, seed: u64, weight: impl Fn(f64) -> W) -> VectorFst<W> {
    let mut rng = Lcg(seed);
    let mut f = VectorFst::<W>::new();
    let start = f.add_state();
    f.set_start(start);
    while f.num_states() < n {
        let len = 1 + rng.below(6) as usize;
        let mut q = start;
        for _ in 0..len.min(n - f.num_states()) {
            let t = f.add_state();
            let l = 1 + rng.below(4) as u32;
            f.add_arc(q, Arc::new(l, l, weight(rng.below(9) as f64 / 4.0), t));
            q = t;
        }
        if q != start {
            f.set_final(q, weight(rng.below(9) as f64 / 4.0));
        }
    }
    f
}

/// A deterministic acceptor of exactly `n` states, every one on an
/// accepting path: a trie of random words of up to 8 letters over 8
/// letters (room for 19 million states), with weights.
fn trie<W: Semiring>(n: usize, seed: u64, weight: impl Fn(f64) -> W) -> VectorFst<W> {
    let mut rng = Lcg(seed);
    let mut f = VectorFst::<W>::new();
    let start = f.add_state();
    f.set_start(start);
    let mut children = std::collections::HashMap::new();
    while f.num_states() < n {
        let len = 1 + rng.below(8);
        let mut q = start;
        for _ in 0..len {
            let l = 1 + rng.below(8) as u32;
            q = match children.get(&(q, l)) {
                Some(&t) => t,
                None if f.num_states() < n => {
                    let t = f.add_state();
                    f.add_arc(q, Arc::new(l, l, weight(rng.below(5) as f64 / 4.0), t));
                    children.insert((q, l), t);
                    t
                }
                None => break,
            };
        }
        if q != start {
            f.set_final(q, weight(rng.below(5) as f64 / 4.0));
        }
    }
    // every leaf is final, so every state is on an accepting path
    for q in 0..n as StateId {
        if f.num_arcs(q) == 0 && f.final_weight(q).is_none() {
            f.set_final(q, W::one());
        }
    }
    f
}

fn tw(w: f64) -> TropicalWeight {
    TropicalWeight::new(w as f32)
}

fn lw(w: f64) -> LogWeight {
    LogWeight::new(w)
}

/// Runs `f` on the calling thread and on the rayon pool by setting the
/// threshold of `function` above and below every size, and requires the
/// same result.
fn same_both_ways<R: PartialEq + std::fmt::Debug>(
    function: ParallelFunction,
    what: &str,
    f: impl Fn() -> R,
) {
    function.set_threshold(usize::MAX);
    assert!(!function.runs_in_parallel(usize::MAX - 1));
    let serial = f();
    function.set_threshold(0);
    assert_eq!(function.runs_in_parallel(0), cfg!(feature = "parallel"));
    let parallel = f();
    function.reset_threshold();
    assert_eq!(serial, parallel, "{}: {what}", function.name());
}

/// The sizes just below and at the default threshold of `function`, for
/// every default but `usize::MAX` (never parallel by default, so there is
/// no boundary to cross).
fn either_side(function: ParallelFunction) -> Option<[usize; 2]> {
    let t = function.default_threshold();
    assert!(
        t > 4,
        "{}: a default of {t} leaves no input below it",
        function.name()
    );
    (t != usize::MAX).then(|| [t - 1, t])
}

/// Requires that `run` at a size just below the default threshold and at
/// it gives the result of the same input with the threshold out of reach.
fn same_at_the_default<R: PartialEq + std::fmt::Debug>(
    function: ParallelFunction,
    run: impl Fn(usize) -> R,
) {
    let Some(sizes) = either_side(function) else {
        return;
    };
    function.reset_threshold();
    assert!(!function.runs_in_parallel(sizes[0]));
    assert_eq!(
        function.runs_in_parallel(sizes[1]),
        cfg!(feature = "parallel")
    );
    for size in sizes {
        let by_default = run(size);
        function.set_threshold(usize::MAX);
        let serial = run(size);
        function.reset_threshold();
        assert_eq!(by_default, serial, "{} at size {size}", function.name());
    }
}

#[test]
fn every_parallel_entry_point_is_the_same_on_both_sides_of_its_threshold() {
    use ParallelFunction as P;

    for f in P::ALL {
        assert_eq!(f.threshold(), f.default_threshold(), "{}", f.name());
    }

    // composition: transducers with epsilons, tropical and log
    let compose_of = |n: usize| {
        let a = random(n / 2, 3, true, 1, tw);
        let b = random(n - n / 2, 3, true, 2, tw);
        let m: VectorFst<TropicalWeight> = compose_parallel(
            &a,
            &b,
            SequenceFilter::default(),
            &ComposeOptions::default(),
        )
        .unwrap();
        listing(&m)
    };
    for n in [6, 40, 400] {
        same_both_ways(P::Compose, &format!("{n} states"), || compose_of(n));
    }
    // at the default: a large left operand and a right one of 4 states, so
    // that the composition stays small
    same_at_the_default(P::Compose, |n: usize| {
        let a = random(n - 4, 3, true, 1, tw);
        let b = random(4, 2, true, 2, tw);
        let m: VectorFst<TropicalWeight> = compose_parallel(
            &a,
            &b,
            SequenceFilter::default(),
            &ComposeOptions::default(),
        )
        .unwrap();
        listing(&m)
    });
    let (a, b) = (random(60, 3, true, 3, lw), random(60, 3, true, 4, lw));
    same_both_ways(P::Compose, "log", || {
        let m: VectorFst<LogWeight> = compose_parallel(
            &a,
            &b,
            SequenceFilter::default(),
            &ComposeOptions::default(),
        )
        .unwrap();
        listing(&m)
    });

    // weight mapping, state map and arc collection
    let mapped = |n: usize| {
        let f = random(n, 4, true, 5, lw);
        let m: VectorFst<LogWeight> =
            map_weights_parallel(&f, |w| w.times(&LogWeight::new(0.5))).unwrap();
        listing(&m)
    };
    for n in [1, 50, 3000] {
        same_both_ways(P::MapWeights, &format!("{n} states"), || mapped(n));
    }
    same_at_the_default(P::MapWeights, mapped);
    let state_sums = |n: usize| {
        let f = random(n, 4, true, 6, lw);
        parallel_state_map(&f, |q, f: &VectorFst<LogWeight>| {
            f.arcs(q).fold(LogWeight::zero(), |s, a| s.plus(&a.weight))
        })
    };
    for n in [1, 50, 3000] {
        same_both_ways(P::StateMap, &format!("{n} states"), || state_sums(n));
    }
    same_at_the_default(P::StateMap, state_sums);
    let arcs_of = |n: usize| collect_arcs_parallel(&random(n, 4, true, 7, tw));
    for n in [1, 50, 3000] {
        same_both_ways(P::CollectArcs, &format!("{n} states"), || arcs_of(n));
    }
    same_at_the_default(P::CollectArcs, arcs_of);

    // relaxation: exact in the tropical semiring, whatever the order of sums
    let relaxed = |n: usize| {
        let f = random(n, 4, true, 8, tw);
        let mut rng = Lcg(9);
        let d: Vec<TropicalWeight> = (0..n)
            .map(|_| match rng.below(5) {
                0 => TropicalWeight::zero(),
                k => tw(k as f64),
            })
            .collect();
        parallel_relax_arcs(&d, &collect_arcs_parallel(&f))
    };
    for n in [1, 50, 3000] {
        same_both_ways(P::RelaxArcs, &format!("{n} states"), || relaxed(n));
    }
    same_at_the_default(P::RelaxArcs, relaxed);

    // shortest distances: cyclic, tropical and log; delta stepping, tropical
    let distances = |n: usize| shortest_distance_parallel(&random(n, 3, true, 10, tw)).unwrap();
    for n in [1, 60, 2000] {
        same_both_ways(P::ShortestDistance, &format!("{n} states"), || distances(n));
    }
    same_at_the_default(P::ShortestDistance, distances);
    let acyclic_log = random(300, 3, false, 11, lw);
    same_both_ways(P::ShortestDistance, "acyclic log", || {
        shortest_distance_parallel(&acyclic_log).unwrap()
    });
    let stepped =
        |n: usize| delta_stepping_shortest_distance(&random(n, 3, true, 12, tw), 1.0).unwrap();
    for n in [1, 60, 2000] {
        same_both_ways(P::DeltaStepping, &format!("{n} states"), || stepped(n));
    }
    same_at_the_default(P::DeltaStepping, stepped);

    // determinization and the two refinements
    let determinized = |n: usize| {
        let m: VectorFst<LogWeight> = determinize_parallel(&chains(n, 13, lw)).unwrap();
        listing(&m)
    };
    for n in [2, 80, 3000] {
        same_both_ways(P::Determinize, &format!("{n} states"), || determinized(n));
    }
    same_at_the_default(P::Determinize, determinized);
    let minimized = |n: usize| {
        let m: VectorFst<LogWeight> = minimize_parallel(&trie(n, 14, lw)).unwrap();
        listing(&m)
    };
    for n in [2, 80, 3000] {
        same_both_ways(P::Minimize, &format!("{n} states"), || minimized(n));
    }
    same_at_the_default(P::Minimize, minimized);
    let merged = |n: usize| {
        let m: VectorFst<TropicalWeight> =
            merge_equivalent_states_parallel(&trie(n, 15, tw)).unwrap();
        listing(&m)
    };
    for n in [2, 80, 3000] {
        same_both_ways(P::MergeEquivalentStates, &format!("{n} states"), || {
            merged(n)
        });
    }
    same_at_the_default(P::MergeEquivalentStates, merged);

    for f in P::ALL {
        assert_eq!(f.threshold(), f.default_threshold(), "{}", f.name());
    }
}
