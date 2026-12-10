//! Shortest distance against the oracle.

use arcweight::prelude::*;

/// One start state with a self-loop of probability 1/2 and final weight 1:
/// the distance to it is the geometric series 1 + 1/2 + 1/4 + ... = 2.
/// 0.3.0 added the full distance on every relaxation pass, so the value
/// grew without bound and the call failed to converge.
#[test]
fn cyclic_probability_distance_is_the_geometric_series() {
    let mut f = VectorFst::<ProbabilityWeight>::new();
    let s = f.add_state();
    f.set_start(s);
    f.set_final(s, ProbabilityWeight::one());
    f.add_arc(s, Arc::new(1, 1, ProbabilityWeight::new(0.5), s));
    let d = shortest_distance(&f).unwrap();
    assert!((d[0].value() - 2.0).abs() < 1e-6, "{:?}", d);
}

use crate::machines::{self, Bridge, GenParams, Spec, acyclic_spec, cyclic_spec};
use crate::oracle::{self, OArc, OMachine, OSemiring, Rational};
use arcweight::algorithms::distance::{
    Direction, DistanceMethod, QueueDiscipline, ShortestDistanceOptions, shortest_distance_with,
};
use proptest::prelude::*;

/// The oracle's forward distance of state `q`: the total of the relation of
/// the machine with `q` as its only final state (weight one).
fn oracle_forward<W: Bridge>(s: &Spec, q: usize) -> W::O {
    let mut m = machines::spec_oracle::<W>(s);
    m.finals = vec![None; m.num_states];
    m.finals[q] = Some(W::O::one());
    oracle::total(&oracle::relation(&m, m.num_states))
}

/// The oracle's reverse distance of state `q`: the total of the relation
/// of the machine started at `q`.
fn oracle_reverse<W: Bridge>(s: &Spec, q: usize) -> W::O {
    let mut m = machines::spec_oracle::<W>(s);
    m.start = Some(q);
    oracle::total(&oracle::relation(&m, m.num_states))
}

fn all_options() -> Vec<ShortestDistanceOptions> {
    let mut v = Vec::new();
    for direction in [Direction::Forward, Direction::Reverse] {
        for method in [
            DistanceMethod::Auto,
            DistanceMethod::Exact,
            DistanceMethod::Iterative,
        ] {
            for queue in [
                QueueDiscipline::Fifo,
                QueueDiscipline::Lifo,
                QueueDiscipline::StateOrder,
            ] {
                v.push(ShortestDistanceOptions {
                    direction,
                    method,
                    queue,
                    delta: 1e-12,
                    ..ShortestDistanceOptions::default()
                });
            }
        }
    }
    v
}

fn check_acyclic<W: Bridge>(s: &Spec) -> std::result::Result<(), String> {
    let f = machines::build::<W>(s);
    for o in all_options() {
        if o.method == DistanceMethod::Exact {
            continue; // no cyclic component; same code path as Auto
        }
        let d = shortest_distance_with(&f, &o).map_err(|e| e.to_string())?;
        for q in 0..s.num_states {
            let e = match o.direction {
                Direction::Forward => oracle_forward::<W>(s, q),
                Direction::Reverse => oracle_reverse::<W>(s, q),
            };
            if !e.close(&d[q].to_oracle()) {
                return Err(format!("{o:?} state {q}: expected {e:?}, got {}", d[q]));
            }
        }
    }
    Ok(())
}

/// A cyclic spec realized over the reals with every state's outgoing
/// weights summing to at most 7/8, so every geometric series converges.
fn real_machine(s: &Spec) -> (VectorFst<ProbabilityWeight>, OMachine<Rational>) {
    let mut outdeg = vec![0i128; s.num_states];
    for a in &s.arcs {
        outdeg[a.0] += 1;
    }
    let w = |code: u8, src: usize| Rational::new(code as i128 * 7, 24 * outdeg[src].max(1));
    let mut f = VectorFst::<ProbabilityWeight>::new();
    for _ in 0..s.num_states {
        f.add_state();
    }
    f.set_start(0);
    let mut m = OMachine {
        num_states: s.num_states,
        start: Some(0),
        finals: vec![None; s.num_states],
        arcs: Vec::new(),
    };
    for (q, c) in s.finals.iter().enumerate() {
        if let Some(c) = c {
            let r = Rational::new(*c as i128, 4);
            f.set_final(q as StateId, ProbabilityWeight::new(r.to_f64()));
            m.finals[q] = Some(r);
        }
    }
    for &(p, i, o, c, q) in &s.arcs {
        let r = w(c, p);
        f.add_arc(
            p as StateId,
            Arc::new(i, o, ProbabilityWeight::new(r.to_f64()), q as StateId),
        );
        m.arcs.push(OArc {
            src: p,
            ilabel: i,
            olabel: o,
            weight: r,
            dst: q,
        });
    }
    (f, m)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn acyclic_distances_match_oracle(s in acyclic_spec(GenParams::default())) {
        check_acyclic::<IntegerWeight>(&s).map_err(TestCaseError::fail)?;
        check_acyclic::<LogWeight>(&s).map_err(TestCaseError::fail)?;
        check_acyclic::<TropicalWeight>(&s).map_err(TestCaseError::fail)?;
        check_acyclic::<Tropical64Weight>(&s).map_err(TestCaseError::fail)?;
        check_acyclic::<ProbabilityWeight>(&s).map_err(TestCaseError::fail)?;
        check_acyclic::<BooleanWeight>(&s).map_err(TestCaseError::fail)?;
    }

    /// Cyclic machines over the reals: every method, queue, and direction
    /// agrees with the exact rational solution of the linear system.
    #[test]
    fn cyclic_real_distances_match_exact_solution(s in cyclic_spec(GenParams::default())) {
        let (f, m) = real_machine(&s);
        let fwd = oracle::real_distances(&m).expect("I - M is invertible when row sums < 1");
        let rev = oracle::real_reverse_distances(&m).expect("invertible");
        for o in all_options() {
            let d = shortest_distance_with(&f, &o).map_err(|e| TestCaseError::fail(e.to_string()))?;
            let expected = if o.direction == Direction::Forward { &fwd } else { &rev };
            for q in 0..s.num_states {
                let (e, g) = (expected[q].to_f64(), *d[q].value());
                // Only states reachable (forward) or coaccessible (reverse)
                // have non-zero values; the linear system agrees on the rest.
                prop_assert!((e - g).abs() <= 1e-9 * e.abs().max(1.0), "{:?} state {}: {} vs {}", o, q, e, g);
            }
        }
    }

    /// Tropical distances on cyclic machines with non-negative weights match
    /// Bellman–Ford.
    #[test]
    fn cyclic_tropical_distances_match_bellman_ford(s in cyclic_spec(GenParams::default())) {
        let f = machines::build::<TropicalWeight>(&s);
        let expected = oracle::bellman_ford(&machines::spec_oracle::<TropicalWeight>(&s)).unwrap();
        for o in all_options().into_iter().filter(|o| o.direction == Direction::Forward) {
            let d = shortest_distance_with(&f, &o).map_err(|e| TestCaseError::fail(e.to_string()))?;
            for q in 0..s.num_states {
                prop_assert!(expected[q].close(&d[q].to_oracle()), "{:?} state {}", o, q);
            }
        }
        // the same in 64 bits
        let f = machines::build::<Tropical64Weight>(&s);
        for o in all_options().into_iter().filter(|o| o.direction == Direction::Forward) {
            let d = shortest_distance_with(&f, &o).map_err(|e| TestCaseError::fail(e.to_string()))?;
            for q in 0..s.num_states {
                prop_assert!(expected[q].close(&d[q].to_oracle()), "{:?} state {} (64-bit)", o, q);
            }
        }
    }
}

#[test]
fn divergent_cycles_are_refused() {
    // Probability self-loop of weight 1: the series diverges.
    let mut f = VectorFst::<ProbabilityWeight>::new();
    let s = f.add_state();
    f.set_start(s);
    f.add_arc(s, Arc::new(1, 1, ProbabilityWeight::new(1.0), s));
    for method in [
        DistanceMethod::Auto,
        DistanceMethod::Exact,
        DistanceMethod::Iterative,
    ] {
        let o = ShortestDistanceOptions {
            method,
            max_relaxations: Some(10_000),
            ..Default::default()
        };
        let r = shortest_distance_with(&f, &o);
        assert!(
            matches!(r, Err(Error::Precondition { .. })),
            "{method:?}: {r:?}"
        );
    }
    // Negative tropical cycle.
    let mut t = VectorFst::<TropicalWeight>::new();
    let a = t.add_state();
    let b = t.add_state();
    t.set_start(a);
    t.add_arc(a, Arc::new(1, 1, TropicalWeight::new(1.0), b));
    t.add_arc(b, Arc::new(1, 1, TropicalWeight::new(-2.0), a));
    for method in [
        DistanceMethod::Auto,
        DistanceMethod::Exact,
        DistanceMethod::Iterative,
    ] {
        let o = ShortestDistanceOptions {
            method,
            max_relaxations: Some(10_000),
            ..Default::default()
        };
        let r = shortest_distance_with(&t, &o);
        assert!(
            matches!(r, Err(Error::Precondition { .. })),
            "{method:?}: {r:?}"
        );
    }
}

#[test]
fn exact_refuses_unknown_closure() {
    // The string semiring does not implement closure.
    let mut f = VectorFst::<StringWeight>::new();
    let s = f.add_state();
    f.set_start(s);
    f.add_arc(s, Arc::new(1, 1, StringWeight::from_string("a"), s));
    let o = ShortestDistanceOptions {
        method: DistanceMethod::Exact,
        ..Default::default()
    };
    assert!(matches!(
        shortest_distance_with(&f, &o),
        Err(Error::Precondition { .. })
    ));
}

/// A queue that pops in a pseudo-random order (a legal queue).
struct Shuffled {
    items: Vec<usize>,
    state: u64,
}

impl arcweight::algorithms::DistanceQueue for Shuffled {
    fn push(&mut self, s: usize) {
        self.items.push(s);
    }
    fn pop(&mut self) -> Option<usize> {
        if self.items.is_empty() {
            return None;
        }
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let i = (self.state >> 33) as usize % self.items.len();
        Some(self.items.swap_remove(i))
    }
}

/// A faulty queue: forgets the `nth` state pushed to it.
struct Forgetful {
    items: std::collections::VecDeque<usize>,
    pushes: usize,
    nth: usize,
}

impl arcweight::algorithms::DistanceQueue for Forgetful {
    fn push(&mut self, s: usize) {
        self.pushes += 1;
        if self.pushes != self.nth {
            self.items.push_back(s);
        }
    }
    fn pop(&mut self) -> Option<usize> {
        self.items.pop_front()
    }
}

/// A faulty queue: returns a state outside the component.
struct OutOfRange(bool);

impl arcweight::algorithms::DistanceQueue for OutOfRange {
    fn push(&mut self, _: usize) {}
    fn pop(&mut self) -> Option<usize> {
        if std::mem::replace(&mut self.0, true) {
            None
        } else {
            Some(usize::MAX)
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    /// Fault injection into the scheduler of the iterative method. Any pop
    /// order is legal: a shuffled queue gives the exact solution (both
    /// directions). A queue that loses a state is a fault: over the run,
    /// the oracle comparison catches it on some machine (recorded and
    /// asserted below, since a lost state whose residual is later re-added
    /// can be harmless on one machine).
    #[test]
    fn scheduler_faults_are_detected(s in cyclic_spec(GenParams::default()), seed in any::<u64>()) {
        use arcweight::algorithms::{DistanceQueue, shortest_distance_with_queue};
        let (f, m) = real_machine(&s);
        let fwd = oracle::real_distances(&m).expect("invertible");
        let rev = oracle::real_reverse_distances(&m).expect("invertible");
        for direction in [Direction::Forward, Direction::Reverse] {
            let o = ShortestDistanceOptions {
                method: DistanceMethod::Iterative,
                direction,
                delta: 1e-13,
                ..ShortestDistanceOptions::default()
            };
            let expected = if direction == Direction::Forward { &fwd } else { &rev };
            let close = |d: &[ProbabilityWeight]| {
                (0..s.num_states).all(|q| {
                    let (e, g) = (expected[q].to_f64(), *d[q].value());
                    (e - g).abs() <= 1e-9 * e.abs().max(1.0)
                })
            };
            let d = shortest_distance_with_queue(&f, &o, &mut |_| {
                Box::new(Shuffled { items: Vec::new(), state: seed }) as Box<dyn DistanceQueue>
            })
            .map_err(|e| TestCaseError::fail(e.to_string()))?;
            prop_assert!(close(&d), "shuffled queue: {:?}", direction);
            for nth in 1..=3 {
                let d = shortest_distance_with_queue(&f, &o, &mut |_| {
                    Box::new(Forgetful { items: Default::default(), pushes: 0, nth }) as Box<dyn DistanceQueue>
                })
                .map_err(|e| TestCaseError::fail(e.to_string()))?;
                if !close(&d) {
                    FAULTS_CAUGHT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }
}

static FAULTS_CAUGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The forgetful queue is caught: on the one-state self-loop of weight 1/2
/// with final weight one, losing the first push leaves the distance at the
/// initial 1 instead of 2; and a queue returning a state outside the
/// component is refused.
#[test]
fn a_lost_state_gives_a_wrong_distance_and_a_bad_state_is_refused() {
    use arcweight::algorithms::{DistanceQueue, shortest_distance_with_queue};
    let mut f = VectorFst::<ProbabilityWeight>::new();
    let s = f.add_state();
    f.set_start(s);
    f.set_final(s, ProbabilityWeight::one());
    f.add_arc(s, Arc::new(1, 1, ProbabilityWeight::new(0.5), s));
    let o = ShortestDistanceOptions {
        method: DistanceMethod::Iterative,
        ..Default::default()
    };
    let good = shortest_distance_with(&f, &o).unwrap();
    assert!((good[0].value() - 2.0).abs() < 1e-5);
    let lost = shortest_distance_with_queue(&f, &o, &mut |_| {
        Box::new(Forgetful {
            items: Default::default(),
            pushes: 0,
            nth: 1,
        }) as Box<dyn DistanceQueue>
    })
    .unwrap();
    assert_eq!(*lost[0].value(), 1.0);
    let bad = shortest_distance_with_queue(&f, &o, &mut |_| {
        Box::new(OutOfRange(false)) as Box<dyn DistanceQueue>
    });
    assert!(matches!(bad, Err(Error::InvalidOperation(_))));
    // the components closed exactly do not use the queue
    let exact = ShortestDistanceOptions {
        method: DistanceMethod::Exact,
        ..Default::default()
    };
    let d = shortest_distance_with_queue(&f, &exact, &mut |_| {
        Box::new(OutOfRange(false)) as Box<dyn DistanceQueue>
    })
    .unwrap();
    assert!((d[0].value() - 2.0).abs() < 1e-12);
}

/// Over the random machines of `scheduler_faults_are_detected`, the oracle
/// catches the forgetful queue (runs after it in the same process when the
/// suite runs; alone it reruns the property first).
#[test]
fn scheduler_faults_are_caught_over_random_machines() {
    scheduler_faults_are_detected();
    assert!(FAULTS_CAUGHT.load(std::sync::atomic::Ordering::Relaxed) > 0);
}

/// Bellman-Ford from several sources at once (`init[q]` is the value at
/// `q` before any arc, `f64::INFINITY` for none): `None` when a negative
/// cycle can be reached from a source, otherwise the shortest distances.
fn multi_source_bellman_ford(
    n: usize,
    arcs: &[(usize, usize, f64)],
    init: Vec<f64>,
) -> Option<Vec<f64>> {
    let mut d = init;
    for _ in 0..=n {
        let mut changed = false;
        for &(u, v, w) in arcs {
            if d[u] + w < d[v] {
                d[v] = d[u] + w;
                changed = true;
            }
        }
        if !changed {
            return Some(d);
        }
    }
    None
}

#[test]
fn an_unreachable_negative_cycle_is_not_refused() {
    // states 0 (start), 1, 2; arcs 1 -> 2 and 2 -> 1 of weight -1: no path
    // from the start reaches the cycle, so the forward distances are one at
    // the start and zero elsewhere; no final state, so every reverse
    // distance is zero
    let mut t = VectorFst::<TropicalWeight>::new();
    for _ in 0..3 {
        t.add_state();
    }
    t.set_start(0);
    t.add_arc(1, Arc::new(1, 1, TropicalWeight::new(-1.0), 2));
    t.add_arc(2, Arc::new(1, 1, TropicalWeight::new(-1.0), 1));
    for o in all_options() {
        let d = shortest_distance_with(&t, &o).unwrap_or_else(|e| panic!("{o:?}: {e}"));
        let expected = match o.direction {
            Direction::Forward => vec![
                TropicalWeight::one(),
                TropicalWeight::zero(),
                TropicalWeight::zero(),
            ],
            Direction::Reverse => vec![TropicalWeight::zero(); 3],
        };
        assert_eq!(d, expected, "{o:?}");
    }
    // a final state at the start, still unreachable from the cycle: the
    // reverse distances are one at the start and zero on the cycle
    t.set_final(0, TropicalWeight::one());
    for o in all_options()
        .into_iter()
        .filter(|o| o.direction == Direction::Reverse)
    {
        let d = shortest_distance_with(&t, &o).unwrap_or_else(|e| panic!("{o:?}: {e}"));
        assert_eq!(
            d,
            vec![
                TropicalWeight::one(),
                TropicalWeight::zero(),
                TropicalWeight::zero()
            ],
            "{o:?}"
        );
    }
    // once the start reaches the cycle, forward distances diverge
    t.add_arc(0, Arc::new(1, 1, TropicalWeight::new(0.0), 1));
    for o in all_options()
        .into_iter()
        .filter(|o| o.direction == Direction::Forward)
    {
        let o = ShortestDistanceOptions {
            max_relaxations: Some(10_000),
            ..o
        };
        let r = shortest_distance_with(&t, &o);
        assert!(matches!(r, Err(Error::Precondition { .. })), "{o:?}: {r:?}");
    }
    // and once the cycle reaches the final state, reverse distances do
    t.add_arc(2, Arc::new(1, 1, TropicalWeight::new(0.0), 0));
    for o in all_options()
        .into_iter()
        .filter(|o| o.direction == Direction::Reverse)
    {
        let o = ShortestDistanceOptions {
            max_relaxations: Some(10_000),
            ..o
        };
        let r = shortest_distance_with(&t, &o);
        assert!(matches!(r, Err(Error::Precondition { .. })), "{o:?}: {r:?}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// Tropical distances with negative weights: every method refuses
    /// exactly when a negative cycle lies on a path from the start (forward)
    /// or to a final state (reverse), and otherwise matches Bellman-Ford,
    /// however many negative cycles lie off those paths.
    #[test]
    fn negative_cycles_are_refused_only_on_a_counted_path(
        s in cyclic_spec(GenParams::default()),
        shift in 1u8..=3,
    ) {
        // codes 1..=3 become weights 1 - shift ..= 3 - shift
        let shifted = |c: u8| f64::from(c) - f64::from(shift);
        let n = s.num_states;
        let mut f = VectorFst::<TropicalWeight>::new();
        for _ in 0..n {
            f.add_state();
        }
        f.set_start(s.start as StateId);
        let mut forward = Vec::new();
        for &(src, il, ol, c, dst) in &s.arcs {
            f.add_arc(src as StateId, Arc::new(il, ol, TropicalWeight::new(shifted(c) as f32), dst as StateId));
            forward.push((src, dst, shifted(c)));
        }
        let mut finals = vec![f64::INFINITY; n];
        for (q, w) in s.finals.iter().enumerate() {
            if let Some(c) = w {
                f.set_final(q as StateId, TropicalWeight::new(shifted(*c) as f32));
                finals[q] = shifted(*c);
            }
        }
        let mut init = vec![f64::INFINITY; n];
        init[s.start] = 0.0;
        let reverse: Vec<_> = forward.iter().map(|&(u, v, w)| (v, u, w)).collect();
        for o in all_options() {
            let o = ShortestDistanceOptions { max_relaxations: Some(100_000), ..o };
            let expected = match o.direction {
                Direction::Forward => multi_source_bellman_ford(n, &forward, init.clone()),
                Direction::Reverse => multi_source_bellman_ford(n, &reverse, finals.clone()),
            };
            let got = shortest_distance_with(&f, &o);
            match (expected, got) {
                (None, Err(Error::Precondition { .. })) => {}
                (Some(e), Ok(d)) => {
                    for q in 0..n {
                        let x = f64::from(*d[q].value());
                        prop_assert!(e[q] == x || (e[q] - x).abs() < 1e-4, "{:?} state {}: {} / {}", o, q, e[q], x);
                    }
                }
                (e, g) => prop_assert!(false, "{:?}: expected {:?}, got {:?}", o, e, g),
            }
        }
    }
}

// === Shortest-first order and the relaxation budget (KW-48) ===

/// A seeded cyclic tropical acceptor like the benchmark generator's
/// `random(n, 4, ..)`: every state has four arcs to states drawn uniformly,
/// with costs in `[0, 4)`; state 0 is the start. Most states form one
/// strongly connected component.
fn random_nonnegative(n: usize, seed: u64) -> VectorFst<TropicalWeight> {
    let mut x = seed;
    let mut next = move || {
        // SplitMix64
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut f = VectorFst::<TropicalWeight>::new();
    for _ in 0..n {
        f.add_state();
    }
    f.set_start(0);
    for q in 0..n {
        for _ in 0..4 {
            let t = (next() % n as u64) as StateId;
            let c = (next() >> 40) as f32 / (1u64 << 24) as f32 * 4.0;
            f.add_arc(q as StateId, Arc::new(1, 1, TropicalWeight::new(c), t));
        }
    }
    f
}

/// First-in first-out Bellman-Ford in `f32` with the tropical product's
/// rounding: the least fixed point of `d[v] = min(d[v], d[u] + w)`.
fn bellman_ford_f32(f: &VectorFst<TropicalWeight>) -> Vec<f32> {
    let n = f.num_states();
    let mut d = vec![f32::INFINITY; n];
    let mut queued = vec![false; n];
    let mut queue = std::collections::VecDeque::new();
    let s = f.start().unwrap() as usize;
    d[s] = 0.0;
    queue.push_back(s);
    queued[s] = true;
    while let Some(u) = queue.pop_front() {
        queued[u] = false;
        for a in f.arcs(u as StateId) {
            let v = a.nextstate as usize;
            let x = d[u] + *a.weight.value();
            if x < d[v] {
                d[v] = x;
                if !queued[v] {
                    queued[v] = true;
                    queue.push_back(v);
                }
            }
        }
    }
    d
}

/// KW-48: the default options closed this component of about 128,000
/// states and 512,000 arcs by iteration and refused it after a fixed
/// 1,000,000 relaxations. Its costs are nonnegative, so the default now
/// closes it in shortest-first order, exactly: Dijkstra and Bellman-Ford
/// reach the same least fixed point of the same `f32` relaxations (rounding
/// is monotone), so the distances agree bit for bit. The iterative method
/// with the scaled budget converges too.
#[test]
fn a_large_nonnegative_tropical_component_is_closed_in_shortest_first_order() {
    let f = random_nonnegative(131_072, 48);
    let expected = bellman_ford_f32(&f);
    for method in [DistanceMethod::Auto, DistanceMethod::ShortestFirst] {
        let o = ShortestDistanceOptions {
            method,
            ..Default::default()
        };
        let d = shortest_distance_with(&f, &o).unwrap();
        for (q, (got, want)) in d.iter().zip(&expected).enumerate() {
            assert_eq!(
                got.value().to_bits(),
                want.to_bits(),
                "{method:?}, state {q}"
            );
        }
    }
    let o = ShortestDistanceOptions {
        method: DistanceMethod::Iterative,
        ..Default::default()
    };
    let d = shortest_distance_with(&f, &o).unwrap();
    for (q, (got, want)) in d.iter().zip(&expected).enumerate() {
        if want.is_infinite() {
            assert!(
                Semiring::is_zero(got),
                "iterative, state {q} is not reachable: {got}"
            );
            continue;
        }
        // the iterative method takes minima of path sums, so it is never
        // below the least fixed point
        assert!(
            *got.value() >= *want,
            "iterative, state {q}: {got} < {want}"
        );
        assert!(
            *got.value() - *want <= 1e-3,
            "iterative, state {q}: {got} vs {want}"
        );
    }
}

#[test]
fn shortest_first_refuses_where_it_does_not_apply() {
    // a negative cost inside a component: the path sum exists, but
    // extending a path can improve it
    let mut t = VectorFst::<TropicalWeight>::new();
    let (a, b) = (t.add_state(), t.add_state());
    t.set_start(a);
    t.add_arc(a, Arc::new(1, 1, TropicalWeight::new(2.0), b));
    t.add_arc(b, Arc::new(1, 1, TropicalWeight::new(-1.0), a));
    let o = ShortestDistanceOptions {
        method: DistanceMethod::ShortestFirst,
        ..Default::default()
    };
    assert!(matches!(
        shortest_distance_with(&t, &o),
        Err(Error::Precondition { .. })
    ));
    // the same machine under Auto: exact elimination, the true distances
    let d = shortest_distance(&t).unwrap();
    assert_eq!(d, vec![TropicalWeight::new(0.0), TropicalWeight::new(2.0)]);
    // the log semiring has no path property
    let mut l = VectorFst::<LogWeight>::new();
    let s = l.add_state();
    l.set_start(s);
    l.add_arc(s, Arc::new(1, 1, LogWeight::new(1.0), s));
    assert!(matches!(
        shortest_distance_with(&l, &o),
        Err(Error::Precondition { .. })
    ));
}

#[test]
fn the_relaxation_budget_scales_with_the_component() {
    let o = ShortestDistanceOptions::default();
    assert_eq!(o.max_relaxations, None);
    // path property: (m + 1) passes over the arcs
    assert_eq!(
        o.relaxation_budget(128_445, 514_000, true),
        128_446 * 514_000
    );
    // otherwise 1000 passes, at least one million
    assert_eq!(o.relaxation_budget(10, 30, false), 1_000_000);
    assert_eq!(o.relaxation_budget(128_445, 514_000, false), 514_000_000);
    let fixed = ShortestDistanceOptions {
        max_relaxations: Some(7),
        ..o
    };
    assert_eq!(fixed.relaxation_budget(128_445, 514_000, true), 7);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// Shortest-first order against exact elimination, in both directions:
    /// nonnegative tropical costs (equal to Bellman-Ford's least fixed
    /// point, which exact elimination also reaches here within rounding)
    /// and the max-min semiring, where every arc qualifies and both
    /// computations are exact.
    #[test]
    fn shortest_first_matches_exact_elimination(s in cyclic_spec(GenParams::default())) {
        let t = machines::build::<TropicalWeight>(&s);
        // the same machine with each cost read as a max-min weight
        let mut m = VectorFst::<arcweight::semiring::MaxWeight>::new();
        for q in t.states() {
            m.add_state();
            if let Some(w) = t.final_weight(q) {
                m.set_final(q, arcweight::semiring::MaxWeight::new(*w.value()));
            }
        }
        for q in t.states() {
            for a in t.arcs(q) {
                let w = arcweight::semiring::MaxWeight::new(*a.weight.value());
                m.add_arc(q, Arc::new(a.ilabel, a.olabel, w, a.nextstate));
            }
        }
        if let Some(st) = t.start() {
            m.set_start(st);
        }
        for direction in [Direction::Forward, Direction::Reverse] {
            let first = ShortestDistanceOptions {
                direction,
                method: DistanceMethod::ShortestFirst,
                ..Default::default()
            };
            let exact = ShortestDistanceOptions {
                direction,
                method: DistanceMethod::Exact,
                ..Default::default()
            };
            let a = shortest_distance_with(&t, &first).unwrap();
            let b = shortest_distance_with(&t, &exact).unwrap();
            for (x, y) in a.iter().zip(&b) {
                prop_assert!(x.approx_eq(y, 1e-4), "{:?}: {} vs {}", direction, x, y);
            }
            let a = shortest_distance_with(&m, &first).unwrap();
            let b = shortest_distance_with(&m, &exact).unwrap();
            prop_assert_eq!(a, b, "{:?}", direction);
        }
    }
}

/// A `side` by `side` grid whose states are joined to their four
/// neighbours in both directions, with seeded costs in `[0, 4)` in steps of
/// 1/16; state 0 is the start and the last state is final. Its paths are
/// long, so first-in first-out relaxation improves most states many times
/// before they settle.
fn grid(side: usize, seed: u64) -> VectorFst<TropicalWeight> {
    let mut x = seed;
    let mut cost = move || {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((x >> 33) % 64) as f32 / 16.0
    };
    let mut f = VectorFst::<TropicalWeight>::new();
    for _ in 0..side * side {
        f.add_state();
    }
    f.set_start(0);
    f.set_final((side * side - 1) as StateId, TropicalWeight::one());
    for r in 0..side {
        for c in 0..side {
            let q = (r * side + c) as StateId;
            let mut next = Vec::new();
            if r > 0 {
                next.push((r - 1) * side + c);
            }
            if r + 1 < side {
                next.push((r + 1) * side + c);
            }
            if c > 0 {
                next.push(r * side + c - 1);
            }
            if c + 1 < side {
                next.push(r * side + c + 1);
            }
            for t in next {
                f.add_arc(q, Arc::new(1, 1, TropicalWeight::new(cost()), t as StateId));
            }
        }
    }
    f
}

/// Asserts that the default options and shortest-first order give the
/// same distances, bit for bit, in both directions, and that they are
/// Bellman-Ford's forward distances.
fn assert_auto_is_shortest_first(f: &VectorFst<TropicalWeight>, what: &str) {
    for direction in [Direction::Forward, Direction::Reverse] {
        let auto = ShortestDistanceOptions {
            direction,
            exact_threshold: 0,
            ..Default::default()
        };
        let first = ShortestDistanceOptions {
            method: DistanceMethod::ShortestFirst,
            ..auto
        };
        let a = shortest_distance_with(f, &auto).unwrap();
        let b = shortest_distance_with(f, &first).unwrap();
        let bits = |d: &[TropicalWeight]| d.iter().map(|w| w.value().to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b), "{what}, {direction:?}");
        if direction == Direction::Forward {
            let bf: Vec<u32> = bellman_ford_f32(f).iter().map(|x| x.to_bits()).collect();
            assert_eq!(bits(&a), bf, "{what}: Bellman-Ford");
        }
    }
}

/// The default closes a large component by first-in first-out relaxation
/// for a few passes over its arcs, then continues in shortest-first order
/// from the values reached, with the states still queued pending. Both
/// branches give the shortest-first distances: the random machines settle
/// within the passes, and the grids, whose long paths need many more passes
/// (about 4 per arc at 100 by 100 and 18 at 300 by 300, measured), switch
/// to shortest-first order part way.
#[test]
fn auto_relaxes_first_in_first_out_and_continues_in_shortest_first_order() {
    for (n, seed) in [(5_000, 8), (20_000, 9)] {
        assert_auto_is_shortest_first(&random_nonnegative(n, seed), "random");
    }
    for (side, seed) in [(100, 7), (160, 11)] {
        assert_auto_is_shortest_first(&grid(side, seed), "grid");
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// The default against shortest-first order on random machines with
    /// nonnegative costs, every component closed without exact
    /// elimination: the same distances, bit for bit, in both directions.
    #[test]
    fn auto_matches_shortest_first_bit_for_bit(s in cyclic_spec(GenParams::default())) {
        let t = machines::build::<TropicalWeight>(&s);
        if t.states().all(|q| t.arcs(q).all(|a| *a.weight.value() >= 0.0)) && t.start().is_some() {
            assert_auto_is_shortest_first(&t, "random spec");
        }
    }
}
