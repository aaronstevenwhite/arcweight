//! Posteriors, entropy, expectation, and variance against path enumeration.

use crate::machines::{GenParams, Spec, acyclic_spec};
use arcweight::algorithms::expectation::{
    arc_posteriors, entropy, expectation, total_weight, variance,
};
use arcweight::prelude::*;
use arcweight::semiring::{ExpectationWeight, SecondOrderExpectationWeight};
use proptest::prelude::*;

/// Every accepting path as (probability weight, arc indices used), with arc
/// indices in state-major order, by enumeration on an acyclic spec realized
/// over the reals with weight code/4.
fn paths(s: &Spec) -> Vec<(f64, Vec<usize>)> {
    // State-major arc numbering of the spec, as `build` lays arcs out.
    let mut order: Vec<usize> = (0..s.arcs.len()).collect();
    order.sort_by_key(|&i| s.arcs[i].0);
    let mut index = vec![0; s.arcs.len()];
    for (k, &i) in order.iter().enumerate() {
        index[i] = k;
    }
    let mut out = Vec::new();
    let mut stack = vec![(s.start, 1.0f64, Vec::new())];
    while let Some((q, w, used)) = stack.pop() {
        if let Some(c) = s.finals[q] {
            out.push((w * c as f64 / 4.0, used.clone()));
        }
        for (i, a) in s.arcs.iter().enumerate() {
            if a.0 == q {
                let mut u = used.clone();
                u.push(index[i]);
                stack.push((a.4, w * a.3 as f64 / 4.0, u));
            }
        }
    }
    out
}

fn build(s: &Spec) -> VectorFst<ProbabilityWeight> {
    let mut f = VectorFst::<ProbabilityWeight>::new();
    for _ in 0..s.num_states {
        f.add_state();
    }
    f.set_start(s.start as StateId);
    for (q, c) in s.finals.iter().enumerate() {
        if let Some(c) = c {
            f.set_final(q as StateId, ProbabilityWeight::new(*c as f64 / 4.0));
        }
    }
    for &(p, i, o, c, q) in &s.arcs {
        f.add_arc(
            p as StateId,
            Arc::new(i, o, ProbabilityWeight::new(c as f64 / 4.0), q as StateId),
        );
    }
    f
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn expectations_match_enumeration(
        s in acyclic_spec(GenParams::default()),
        values in prop::collection::vec(-3.0f64..3.0, 8),
    ) {
        let f = build(&s);
        let ps = paths(&s);
        let z: f64 = ps.iter().map(|p| p.0).sum();
        prop_assert!(close(total_weight(&f).unwrap(), z));
        if z == 0.0 {
            prop_assert!(arc_posteriors(&f).is_err());
            prop_assert!(entropy(&f).is_err());
            return Ok(());
        }
        let n = f.num_arcs_total();
        let mut post = vec![0.0; n];
        for (w, used) in &ps {
            for &e in used {
                post[e] += w / z;
            }
        }
        let got = arc_posteriors(&f).unwrap();
        for e in 0..n {
            prop_assert!(close(got[e], post[e]), "arc {}: {} vs {}", e, got[e], post[e]);
        }
        let h: f64 = ps.iter().filter(|p| p.0 > 0.0).map(|(w, _)| -(w / z) * (w / z).ln()).sum();
        prop_assert!(close(entropy(&f).unwrap(), h), "entropy {} vs {}", entropy(&f).unwrap(), h);
        let x = &values[..n];
        let xs: Vec<(f64, f64)> = ps.iter().map(|(w, u)| (w / z, u.iter().map(|&e| x[e]).sum())).collect();
        let mean: f64 = xs.iter().map(|(p, v)| p * v).sum();
        let var: f64 = xs.iter().map(|(p, v)| p * (v - mean).powi(2)).sum();
        prop_assert!(close(expectation(&f, x).unwrap(), mean));
        prop_assert!((variance(&f, x).unwrap() - var).abs() < 1e-9 * var.abs().max(1.0));
    }

    /// Semiring laws of the expectation semirings on small integers (exact
    /// in f64).
    #[test]
    fn expectation_semiring_laws(v in prop::collection::vec(-4i32..5, 12)) {
        let e = |i: usize| ExpectationWeight::from_parts(v[i] as f64, v[i + 1] as f64);
        let (a, b, c) = (e(0), e(2), e(4));
        prop_assert_eq!(a.times(&b).times(&c), a.times(&b.times(&c)));
        prop_assert_eq!(a.times(&b.plus(&c)), a.times(&b).plus(&a.times(&c)));
        prop_assert_eq!(a.times(&b), b.times(&a));
        prop_assert_eq!(a.times(&ExpectationWeight::one()), a);
        let s = |i: usize| SecondOrderExpectationWeight::from_parts(v[i] as f64, v[i + 1] as f64, v[i + 2] as f64, v[i + 3] as f64);
        let (a, b, c) = (s(0), s(4), s(8));
        prop_assert_eq!(a.times(&b).times(&c), a.times(&b.times(&c)));
        prop_assert_eq!(a.times(&b.plus(&c)), a.times(&b).plus(&a.times(&c)));
        prop_assert_eq!(a.times(&b), b.times(&a));
    }
}

#[test]
fn log_weights_and_refusals() {
    // The log encoding gives the same posteriors as probabilities.
    let mut f = VectorFst::<LogWeight>::new();
    let s = f.add_state();
    let t = f.add_state();
    f.set_start(s);
    f.set_final(t, LogWeight::one());
    f.add_arc(s, Arc::new(1, 1, LogWeight::new(-(0.25f64).ln()), t));
    f.add_arc(s, Arc::new(2, 2, LogWeight::new(-(0.75f64).ln()), t));
    let p = arc_posteriors(&f).unwrap();
    assert!(close(p[0], 0.25) && close(p[1], 0.75));
    // Tropical weights define no distribution.
    let mut g = VectorFst::<TropicalWeight>::new();
    let s = g.add_state();
    g.set_start(s);
    g.set_final(s, TropicalWeight::one());
    assert!(matches!(
        entropy(&g),
        Err(Error::SemiringRequirement { .. })
    ));
    // Wrong number of arc values.
    assert!(expectation(&f, &[1.0]).is_err());
}
