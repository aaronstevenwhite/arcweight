//! Plan evaluation: totals against path sums computed independently of the
//! evaluator (enumeration for acyclic plans, a dense linear solve for cyclic
//! ones), gradients against central finite differences and arc posteriors,
//! tied weights, batches, the empty plan, and divergence.

use crate::machines::{GenParams, acyclic_spec, cyclic_spec};
use crate::plan::{leaf, recipe};
use arcweight::multitape::MultiTapeFst;
use arcweight::plan::{
    EvalOptions, EvalSemiring, Plan, PlanEvaluator, PlanOptions, Recipe, compile_plan,
    evaluate_batch, flatten_leaf_weights,
};
use arcweight::prelude::*;
use proptest::prelude::*;

fn small() -> GenParams {
    GenParams {
        max_states: 4,
        max_arcs: 5,
        ..GenParams::default()
    }
}

/// Scales every arc weight by `1 / (8 * out-degree)` so that every state's
/// outgoing arc weights sum to at most 3/8: every cycle sum converges.
fn damped(m: &MultiTapeFst<RealWeight>) -> MultiTapeFst<RealWeight> {
    let mut out = MultiTapeFst::<RealWeight>::new(m.num_tapes());
    for _ in 0..m.num_states() {
        out.add_state();
    }
    if let Some(s) = m.start() {
        out.set_start(s);
    }
    for q in 0..m.num_states() as StateId {
        if let Some(w) = m.final_weight(q) {
            out.set_final(q, *w);
        }
        let k = m.arcs(q).len() as f64;
        for a in m.arcs(q) {
            out.add_arc(
                q,
                &a.labels,
                RealWeight::new(a.weight.value() / (8.0 * k)),
                a.nextstate,
            )
            .unwrap();
        }
    }
    out
}

fn to_log(m: &MultiTapeFst<RealWeight>) -> MultiTapeFst<LogWeight> {
    let mut out = MultiTapeFst::<LogWeight>::new(m.num_tapes());
    for _ in 0..m.num_states() {
        out.add_state();
    }
    if let Some(s) = m.start() {
        out.set_start(s);
    }
    for q in 0..m.num_states() as StateId {
        if let Some(w) = m.final_weight(q) {
            out.set_final(q, LogWeight::new(-w.value().ln()));
        }
        for a in m.arcs(q) {
            out.add_arc(
                q,
                &a.labels,
                LogWeight::new(-a.weight.value().ln()),
                a.nextstate,
            )
            .unwrap();
        }
    }
    out
}

/// The path sum of a machine with real weights, by a dense solve of
/// `x (I - M) = e_start` with partial pivoting (no code shared with the
/// evaluator), then `Z = x . rho`.
fn path_sum(states: usize, start: Option<usize>, arcs: &[(usize, f64, usize)], rho: &[f64]) -> f64 {
    let Some(s) = start else { return 0.0 };
    let n = states;
    // rows: equations for x_j: x_j - sum_i x_i M[i][j] = e_j.
    let mut a = vec![vec![0.0f64; n + 1]; n];
    for j in 0..n {
        a[j][j] = 1.0;
    }
    for &(p, w, q) in arcs {
        a[q][p] -= w;
    }
    a[s][n] = 1.0;
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))
            .unwrap();
        a.swap(col, piv);
        let p = a[col][col];
        for k in 0..=n {
            a[col][k] /= p;
        }
        for r in 0..n {
            if r != col && a[r][col] != 0.0 {
                let f = a[r][col];
                for k in 0..=n {
                    a[r][k] -= f * a[col][k];
                }
            }
        }
    }
    (0..n).map(|i| a[i][n] * rho[i]).sum()
}

fn plan_path_sum(plan: &Plan<RealWeight>) -> f64 {
    let m = &plan.machine;
    let mut arcs = Vec::new();
    let mut rho = vec![0.0; m.num_states()];
    for q in 0..m.num_states() as StateId {
        if let Some(w) = m.final_weight(q) {
            rho[q as usize] = *w.value();
        }
        for a in m.arcs(q) {
            arcs.push((q as usize, *a.weight.value(), a.nextstate as usize));
        }
    }
    path_sum(m.num_states(), m.start().map(|s| s as usize), &arcs, &rho)
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
}

/// Checks one plan in both semirings: the total against the independent
/// path sum, the gradient against central differences, and the log
/// semiring's counts against the real semiring's.
fn check(
    inputs: &[MultiTapeFst<RealWeight>],
    r: &Recipe,
    observation: &[Option<Vec<u32>>],
    exact_threshold: usize,
) -> std::result::Result<(), TestCaseError> {
    let budget = PlanOptions {
        max_states: Some(300),
        max_work: Some(20_000),
        ..PlanOptions::default()
    };
    let plan = match compile_plan(inputs, r, observation, &budget) {
        Ok(p) => p,
        Err(_) => return Ok(()), // malformed random recipes are refused elsewhere
    };
    let real_opts = EvalOptions {
        semiring: EvalSemiring::Real,
        exact_threshold,
        ..EvalOptions::default()
    };
    let ev = PlanEvaluator::new(&plan, inputs, real_opts).unwrap();
    let arrays: Vec<_> = inputs.iter().map(|m| m.to_arrays()).collect();
    let theta = flatten_leaf_weights(&arrays.iter().collect::<Vec<_>>());
    prop_assert_eq!(theta.len(), ev.layout().len);
    let out = ev.evaluate(&theta).unwrap();
    let z = plan_path_sum(&plan);
    prop_assert!(
        close(out.totals.total, z, 1e-9),
        "real total {} vs {}",
        out.totals.total,
        z
    );
    prop_assert!(plan.machine.num_states() == 0 || plan.machine.start() == Some(0));

    // central differences of ln Z.
    if z > 0.0 {
        let h = 1e-6;
        for s in 0..theta.len() {
            let mut tp = theta.clone();
            let mut tm = theta.clone();
            tp[s] += h;
            tm[s] -= h;
            let zp = ev.evaluate(&tp).unwrap().totals.total;
            let zm = ev.evaluate(&tm).unwrap().totals.total;
            let fd = (zp - zm) / (2.0 * h) / z;
            prop_assert!(
                close(out.gradient[s], fd, 1e-5),
                "slot {}: {} vs {}",
                s,
                out.gradient[s],
                fd
            );
        }
    } else {
        prop_assert!(out.gradient.iter().all(|g| *g == 0.0));
    }

    // the log semiring on the same weights: same total, counts equal to the
    // real semiring's, gradient = -counts.
    let log_inputs: Vec<_> = inputs.iter().map(to_log).collect();
    let lplan = compile_plan(&log_inputs, r, observation, &budget).unwrap();
    let lev = PlanEvaluator::new(
        &lplan,
        &log_inputs,
        EvalOptions {
            semiring: EvalSemiring::Log,
            ..real_opts
        },
    )
    .unwrap();
    let larrays: Vec<_> = log_inputs.iter().map(|m| m.to_arrays()).collect();
    let ltheta = flatten_leaf_weights(&larrays.iter().collect::<Vec<_>>());
    let lout = lev.evaluate(&ltheta).unwrap();
    if z > 0.0 {
        prop_assert!(
            close(lout.totals.total, -z.ln(), 1e-9),
            "log total {} vs {}",
            lout.totals.total,
            -z.ln()
        );
        for s in 0..theta.len() {
            prop_assert!(
                close(lout.counts[s], out.counts[s], 1e-7),
                "count {}: {} vs {}",
                s,
                lout.counts[s],
                out.counts[s]
            );
            prop_assert!(lout.gradient[s] == -lout.counts[s]);
        }
    } else {
        prop_assert_eq!(lout.totals.total, f64::INFINITY);
        prop_assert!(lout.gradient.iter().all(|g| *g == 0.0));
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn evaluation_of_acyclic_plans(
        l0 in acyclic_spec(small()),
        l1 in acyclic_spec(small()),
        r in recipe(2, 2, 2),
        obs in prop::option::of(prop::collection::vec(1u32..=3, 0..=2)),
    ) {
        let inputs = [damped(&leaf::<RealWeight>(&l0)), damped(&leaf::<RealWeight>(&l1))];
        check(&inputs, &r, &[obs, None], 64)?;
    }

    #[test]
    fn evaluation_of_cyclic_plans_exact_and_iterative(
        l0 in cyclic_spec(small()),
        l1 in cyclic_spec(small()),
        r in recipe(2, 1, 2),
    ) {
        let inputs = [damped(&leaf::<RealWeight>(&l0)), damped(&leaf::<RealWeight>(&l1))];
        check(&inputs, &r, &[], 64)?;
        check(&inputs, &r, &[], 0)?;
    }

    #[test]
    fn counts_are_arc_posteriors_summed_over_tied_occurrences(
        l0 in cyclic_spec(small()),
    ) {
        // one input used twice: every count is the sum of the arc posteriors
        // of the plan arcs whose provenance names that leaf arc.
        let inputs = [damped(&leaf::<RealWeight>(&l0))];
        let r = Recipe::Union(vec![Recipe::Leaf(0), Recipe::Concat(vec![Recipe::Leaf(0), Recipe::Leaf(0)])]);
        let plan = compile_plan(&inputs, &r, &[], &PlanOptions::default()).unwrap();
        let ev = PlanEvaluator::new(&plan, &inputs, EvalOptions { semiring: EvalSemiring::Real, ..EvalOptions::default() }).unwrap();
        let arrays = [inputs[0].to_arrays()];
        let theta = flatten_leaf_weights(&[&arrays[0]]);
        let out = ev.evaluate(&theta).unwrap();
        let fst = plan.machine.to_fst().unwrap();
        let fst: VectorFst<RealWeight> = fst;
        if plan_path_sum(&plan) > 0.0 {
            let post = arcweight::algorithms::expectation::arc_posteriors(&fst).unwrap();
            let mut expected = vec![0.0; ev.layout().arcs[0] + arrays[0].arc_weights.len()];
            let offsets = plan.leaf_arc_offsets(&inputs);
            for (a, p) in post.iter().enumerate() {
                for leaf_k in 0..plan.leaf_inputs.len() {
                    for r in plan.provenance.arc_arcs(a, leaf_k) {
                        let g = offsets[leaf_k][r.state as usize] as usize + r.position as usize;
                        expected[g] += p;
                    }
                }
            }
            for (s, e) in expected.iter().enumerate() {
                prop_assert!(close(out.counts[s], *e, 1e-7), "slot {}: {} vs {}", s, out.counts[s], e);
            }
        }
    }

    #[test]
    fn batches_equal_single_evaluations_under_permutation(
        l0 in acyclic_spec(small()),
        l1 in cyclic_spec(small()),
        seed in 0u64..1000,
    ) {
        let inputs = [damped(&leaf::<RealWeight>(&l0)), damped(&leaf::<RealWeight>(&l1))];
        let r = Recipe::Union(vec![Recipe::Leaf(0), Recipe::Leaf(1)]);
        let plan = compile_plan(&inputs, &r, &[], &PlanOptions::default()).unwrap();
        let ev = PlanEvaluator::new(&plan, &inputs, EvalOptions { semiring: EvalSemiring::Real, ..EvalOptions::default() }).unwrap();
        let arrays: Vec<_> = inputs.iter().map(|m| m.to_arrays()).collect();
        let base = flatten_leaf_weights(&arrays.iter().collect::<Vec<_>>());
        let thetas: Vec<Vec<f64>> = (0..12u64).map(|i| {
            base.iter().enumerate().map(|(j, v)| v * (1.0 + ((i * 7 + j as u64 + seed) % 5) as f64 / 10.0)).collect()
        }).collect();
        let single: Vec<_> = thetas.iter().map(|t| ev.evaluate(t).unwrap()).collect();
        let refs: Vec<&[f64]> = thetas.iter().map(Vec::as_slice).collect();
        let many: Vec<_> = ev.evaluate_many(&refs).into_iter().map(|r| r.unwrap()).collect();
        prop_assert_eq!(&many, &single);
        // a permuted batch over the same evaluator gives the permuted results.
        let perm: Vec<usize> = (0..12).map(|i| (i * 5 + seed as usize) % 12).collect();
        let jobs: Vec<(&PlanEvaluator, &[f64])> = perm.iter().map(|&i| (&ev, thetas[i].as_slice())).collect();
        let batch: Vec<_> = evaluate_batch(&jobs).into_iter().map(|r| r.unwrap()).collect();
        for (k, &i) in perm.iter().enumerate() {
            prop_assert_eq!(&batch[k], &single[i]);
        }
    }
}

fn one_state_loop(w: f64) -> MultiTapeFst<RealWeight> {
    let mut m = MultiTapeFst::<RealWeight>::new(2);
    let s = m.add_state();
    m.set_start(s);
    m.set_final(s, RealWeight::one());
    m.add_arc(s, &[1, 1], RealWeight::new(w), s).unwrap();
    m
}

#[test]
fn a_self_loop_is_the_geometric_series_with_its_derivative() {
    // Z = 1 / (1 - w), d ln Z / d w = 1 / (1 - w), count of the loop
    // = w / (1 - w).
    let m = one_state_loop(0.25);
    let plan = compile_plan(
        std::slice::from_ref(&m),
        &Recipe::Leaf(0),
        &[],
        &PlanOptions::default(),
    )
    .unwrap();
    for (sr, theta) in [
        (EvalSemiring::Real, vec![0.25, 1.0]),
        (EvalSemiring::Log, vec![-(0.25f64).ln(), 0.0]),
    ] {
        for threshold in [0, 64] {
            let ev = PlanEvaluator::new(
                &plan,
                std::slice::from_ref(&m),
                EvalOptions {
                    semiring: sr,
                    exact_threshold: threshold,
                    ..EvalOptions::default()
                },
            )
            .unwrap();
            let out = ev.evaluate(&theta).unwrap();
            assert!(
                (out.totals.log_total - (4.0f64 / 3.0).ln()).abs() < 1e-10,
                "{sr:?} {threshold}"
            );
            assert!((out.counts[0] - 1.0 / 3.0).abs() < 1e-10);
            assert!((out.counts[1] - 1.0).abs() < 1e-10);
            if threshold == 0 {
                assert!(out.totals.residual <= 1e-12 && out.totals.residual >= 0.0);
            } else {
                assert_eq!(out.totals.residual, 0.0);
            }
        }
    }
}

#[test]
fn divergent_cycles_are_refused() {
    let m = one_state_loop(1.0);
    let plan = compile_plan(
        std::slice::from_ref(&m),
        &Recipe::Leaf(0),
        &[],
        &PlanOptions::default(),
    )
    .unwrap();
    for threshold in [0, 64] {
        let ev = PlanEvaluator::new(
            &plan,
            std::slice::from_ref(&m),
            EvalOptions {
                semiring: EvalSemiring::Real,
                exact_threshold: threshold,
                max_iterations: 1000,
                ..EvalOptions::default()
            },
        )
        .unwrap();
        assert!(matches!(
            ev.evaluate(&[1.0, 1.0]),
            Err(Error::Precondition { .. })
        ));
        let lev = PlanEvaluator::new(
            &plan,
            std::slice::from_ref(&m),
            EvalOptions {
                semiring: EvalSemiring::Log,
                exact_threshold: threshold,
                max_iterations: 1000,
                ..EvalOptions::default()
            },
        )
        .unwrap();
        assert!(matches!(
            lev.evaluate(&[0.0, 0.0]),
            Err(Error::Precondition { .. })
        ));
    }
}

#[test]
fn an_empty_plan_has_zero_weight_and_zero_derivatives() {
    // observing a word the leaf cannot read empties the plan.
    let m = one_state_loop(0.5);
    let plan = compile_plan(
        std::slice::from_ref(&m),
        &Recipe::Leaf(0),
        &[Some(vec![2]), None],
        &PlanOptions::default(),
    )
    .unwrap();
    // no accepting path: the plan is its start state alone (requested by
    // the Quivers engine: a machine has a start state), not final, without
    // arcs, standing for no leaf state, in one acyclic component.
    assert_eq!(plan.machine.num_states(), 1);
    assert_eq!(plan.machine.start(), Some(0));
    assert!(plan.machine.final_weight(0).is_none());
    assert!(plan.machine.arcs(0).is_empty());
    assert!(
        plan.provenance
            .leaf_states(0)
            .iter()
            .all(|&q| q == arcweight::fst::NO_STATE_ID)
    );
    assert_eq!(plan.components, vec![0]);
    assert_eq!(plan.component_cyclic, vec![false]);
    let arrays = plan.provenance_arrays(std::slice::from_ref(&m)).unwrap();
    assert!(arrays.state_leaves.iter().all(|&q| q == -1));
    for (sr, theta, total) in [
        (EvalSemiring::Real, vec![0.5, 1.0], 0.0),
        (EvalSemiring::Log, vec![0.7, 0.0], f64::INFINITY),
    ] {
        let ev = PlanEvaluator::new(
            &plan,
            std::slice::from_ref(&m),
            EvalOptions {
                semiring: sr,
                ..EvalOptions::default()
            },
        )
        .unwrap();
        let out = ev.evaluate(&theta).unwrap();
        assert_eq!(out.totals.total, total);
        assert_eq!(out.totals.log_total, f64::NEG_INFINITY);
        assert!(out.gradient.iter().chain(&out.counts).all(|g| *g == 0.0));
    }
}

#[test]
fn zero_weights_give_no_nan() {
    // a zero arc (log +inf) next to a live one.
    let mut m = MultiTapeFst::<RealWeight>::new(2);
    let (s, t) = (m.add_state(), m.add_state());
    m.set_start(s);
    m.set_final(t, RealWeight::one());
    m.add_arc(s, &[1, 1], RealWeight::new(0.5), t).unwrap();
    m.add_arc(s, &[2, 2], RealWeight::new(0.5), t).unwrap();
    let plan = compile_plan(
        std::slice::from_ref(&m),
        &Recipe::Leaf(0),
        &[],
        &PlanOptions::default(),
    )
    .unwrap();
    let ev = PlanEvaluator::new(&plan, std::slice::from_ref(&m), EvalOptions::default()).unwrap();
    let out = ev
        .evaluate(&[0.0, f64::INFINITY, f64::INFINITY, 0.0])
        .unwrap();
    assert_eq!(out.totals.total, 0.0);
    assert!(out.gradient.iter().all(|g| !g.is_nan()));
    assert_eq!(out.counts, vec![1.0, 0.0, 0.0, 1.0]);
    let rev = PlanEvaluator::new(
        &plan,
        &[m],
        EvalOptions {
            semiring: EvalSemiring::Real,
            ..EvalOptions::default()
        },
    )
    .unwrap();
    let out = rev.evaluate(&[1.0, 0.0, 0.0, 1.0]).unwrap();
    // d ln Z / d theta_1 = beta(t) * alpha(s) / Z = 1 even though theta_1 = 0.
    assert_eq!(out.gradient, vec![1.0, 1.0, 0.0, 1.0]);
}
