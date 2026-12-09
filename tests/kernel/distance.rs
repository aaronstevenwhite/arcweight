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
            max_relaxations: 10_000,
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
            max_relaxations: 10_000,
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
