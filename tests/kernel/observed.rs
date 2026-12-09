//! Direct evaluation of fully observed recipes against the materialized
//! plan: `ObservedEvaluator` must give the totals, gradients and counts of
//! `compile_plan` followed by `PlanEvaluator`, in both semirings, on random
//! cyclic leaves with epsilon arcs and all-epsilon cycles, random recipes,
//! and random observations; and refuse exactly what the plan path refuses.

use crate::machines::{GenParams, cyclic_spec};
use crate::plan::{leaf, recipe};
use arcweight::multitape::MultiTapeFst;
use arcweight::plan::{
    EvalOptions, EvalSemiring, ObservedEvaluator, PlanEvaluator, PlanOptions, Recipe, compile_plan,
    flatten_leaf_weights,
};
use arcweight::prelude::*;
use proptest::prelude::*;

fn small() -> GenParams {
    GenParams {
        max_states: 4,
        max_arcs: 6,
        max_label: 3,
        epsilon_percent: 40,
    }
}

/// Scales every arc weight by `1 / (8 * out-degree)`, so every cycle sum
/// converges.
fn damped(m: &MultiTapeFst<RealWeight>) -> MultiTapeFst<RealWeight> {
    map_weights(m, |w, k| w / (8.0 * k))
}

fn map_weights(
    m: &MultiTapeFst<RealWeight>,
    f: impl Fn(f64, f64) -> f64,
) -> MultiTapeFst<RealWeight> {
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
                RealWeight::new(f(*a.weight.value(), k)),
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

fn close(a: f64, b: f64, tol: f64) -> bool {
    a == b || (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
}

fn budget() -> PlanOptions {
    PlanOptions {
        max_states: Some(400),
        max_work: Some(40_000),
        ..PlanOptions::default()
    }
}

/// Compares the two paths on one case in one semiring.
fn compare<W: Semiring + arcweight::interchange::ArrayWeight>(
    inputs: &[MultiTapeFst<W>],
    r: &Recipe,
    words: &[Vec<u32>],
    options: EvalOptions,
    tol: f64,
) -> std::result::Result<(), TestCaseError> {
    let observation: Vec<Option<Vec<u32>>> = words.iter().cloned().map(Some).collect();
    let plan = match compile_plan(inputs, r, &observation, &budget()) {
        Ok(p) => p,
        // malformed random recipes and budget refusals are tested elsewhere
        Err(_) => return Ok(()),
    };
    let arrays: Vec<_> = inputs.iter().map(|m| m.to_arrays()).collect();
    let theta = flatten_leaf_weights(&arrays.iter().collect::<Vec<_>>());
    let pe = PlanEvaluator::new(&plan, inputs, options).unwrap();
    let want = pe.evaluate(&theta);
    // the direct path's state budget bounds the dense product of states and
    // cells, which is larger than the reachable part the plan counts; the
    // expansion of the recipe itself is the same and fits.
    let direct_budget = PlanOptions {
        max_states: Some(100_000),
        ..budget()
    };
    let oe = ObservedEvaluator::new(inputs, r, &direct_budget, options)
        .map_err(|e| TestCaseError::fail(format!("direct build: {e}")))?;
    prop_assert_eq!(oe.layout(), pe.layout());
    let got = oe.evaluate(words, &theta);
    match (want, got) {
        (Err(Error::Precondition { .. }), Err(Error::Precondition { .. })) => Ok(()),
        (Ok(w), Ok(g)) => {
            prop_assert!(
                close(w.totals.total, g.totals.total, tol),
                "total {} vs {}",
                w.totals.total,
                g.totals.total
            );
            prop_assert!(
                close(w.totals.log_total, g.totals.log_total, tol),
                "log total {} vs {}",
                w.totals.log_total,
                g.totals.log_total
            );
            for s in 0..theta.len() {
                prop_assert!(
                    close(w.gradient[s], g.gradient[s], tol),
                    "gradient {}: {} vs {}",
                    s,
                    w.gradient[s],
                    g.gradient[s]
                );
                prop_assert!(
                    close(w.counts[s], g.counts[s], tol),
                    "count {}: {} vs {}",
                    s,
                    w.counts[s],
                    g.counts[s]
                );
            }
            // the workspace form gives the same numbers again
            let mut ws = oe.workspace();
            let mut grad = vec![0.0; theta.len()];
            let mut counts = vec![0.0; theta.len()];
            let refs: Vec<&[u32]> = words.iter().map(Vec::as_slice).collect();
            let t = oe
                .evaluate_into(&mut ws, &refs, &theta, &mut grad, Some(&mut counts))
                .unwrap();
            prop_assert_eq!(t, g.totals);
            prop_assert_eq!(grad, g.gradient);
            prop_assert_eq!(counts, g.counts);
            Ok(())
        }
        (w, g) => Err(TestCaseError::fail(format!(
            "plan path {:?} but direct path {:?}",
            w.map(|e| e.totals),
            g.map(|e| e.totals)
        ))),
    }
}

fn check(
    inputs: &[MultiTapeFst<RealWeight>],
    r: &Recipe,
    words: &[Vec<u32>],
    exact_threshold: usize,
) -> std::result::Result<(), TestCaseError> {
    let tol = if exact_threshold == 0 { 1e-8 } else { 1e-9 };
    let real = EvalOptions {
        semiring: EvalSemiring::Real,
        exact_threshold,
        ..EvalOptions::default()
    };
    compare(inputs, r, words, real, tol)?;
    let log_inputs: Vec<_> = inputs.iter().map(to_log).collect();
    let log = EvalOptions {
        semiring: EvalSemiring::Log,
        ..real
    };
    compare(&log_inputs, r, words, log, tol)
}

/// The words of a random accepting path of the recipe's unobserved plan
/// (a walk chosen by `seed`), or `None` when there is none within 12 arcs.
fn path_words(inputs: &[MultiTapeFst<RealWeight>], r: &Recipe, seed: u64) -> Option<Vec<Vec<u32>>> {
    let plan = compile_plan(inputs, r, &[], &budget()).ok()?;
    let m = &plan.machine;
    let mut q = m.start()?;
    let mut words = vec![Vec::new(); m.num_tapes()];
    let mut x = seed | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for step in 0..12 {
        let arcs = m.arcs(q);
        if m.final_weight(q).is_some() && (arcs.is_empty() || next() % 3 == 0 || step >= 6) {
            return Some(words);
        }
        if arcs.is_empty() {
            return None;
        }
        let a = &arcs[(next() % arcs.len() as u64) as usize];
        for (t, &l) in a.labels.iter().enumerate() {
            if l != 0 {
                words[t].push(l);
            }
        }
        q = a.nextstate;
    }
    m.final_weight(q).map(|_| words)
}

fn word() -> impl Strategy<Value = Vec<u32>> {
    prop::collection::vec(1u32..=3, 0..=3)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 192, ..ProptestConfig::default() })]

    #[test]
    fn a_leaf_observed_on_both_tapes(
        l0 in cyclic_spec(small()),
        w0 in word(),
        w1 in word(),
        seed in any::<u64>(),
    ) {
        let inputs = [damped(&leaf::<RealWeight>(&l0))];
        let r = Recipe::Leaf(0);
        let words = path_words(&inputs, &r, seed).unwrap_or(vec![w0, w1]);
        check(&inputs, &r, &words, 64)?;
        check(&inputs, &r, &words, 0)?;
    }

    #[test]
    fn recipes_observed_on_every_tape(
        l0 in cyclic_spec(small()),
        l1 in cyclic_spec(small()),
        r in recipe(2, 2, 2),
        w0 in word(),
        w1 in word(),
        seed in any::<u64>(),
    ) {
        let inputs = [damped(&leaf::<RealWeight>(&l0)), damped(&leaf::<RealWeight>(&l1))];
        let words = path_words(&inputs, &r, seed).unwrap_or(vec![w0, w1]);
        check(&inputs, &r, &words, 64)?;
    }

    #[test]
    fn one_and_three_tape_results(
        l0 in cyclic_spec(small()),
        l1 in cyclic_spec(small()),
        r1 in recipe(1, 1, 2),
        r3 in recipe(3, 1, 2),
        w0 in word(),
        w1 in word(),
        w2 in word(),
    ) {
        let inputs = [damped(&leaf::<RealWeight>(&l0)), damped(&leaf::<RealWeight>(&l1))];
        let words1 = path_words(&inputs, &r1, w1.len() as u64 + 7).unwrap_or(vec![w0.clone()]);
        check(&inputs, &r1, &words1, 64)?;
        let words3 = path_words(&inputs, &r3, w2.len() as u64 + 11).unwrap_or(vec![w0, w1, w2]);
        check(&inputs, &r3, &words3, 64)?;
    }

    #[test]
    fn negative_real_weights(l0 in cyclic_spec(small()), w0 in word(), w1 in word()) {
        let inputs = [map_weights(&leaf::<RealWeight>(&l0), |w, k| (1.5 - w) / (4.0 * k))];
        let real = EvalOptions { semiring: EvalSemiring::Real, ..EvalOptions::default() };
        compare(&inputs, &Recipe::Leaf(0), &[w0, w1], real, 1e-9)?;
    }

    #[test]
    fn divergent_cycles_are_refused_alike(
        l0 in cyclic_spec(small()),
        w0 in word(),
        w1 in word(),
        seed in any::<u64>(),
    ) {
        // weights up to 1.5: some cycles diverge, some do not, some are dead
        let inputs = [map_weights(&leaf::<RealWeight>(&l0), |w, _| w)];
        let r = Recipe::Leaf(0);
        let words = path_words(&inputs, &r, seed).unwrap_or(vec![w0, w1]);
        check(&inputs, &r, &words, 64)?;
        check(&inputs, &r, &words, 0)?;
    }
}

/// A one-state machine with an all-epsilon loop of weight `loop_w` and arcs
/// 1:1 of weight `arc_w`, final with weight one.
fn loop_machine(loop_w: f64, arc_w: f64) -> MultiTapeFst<RealWeight> {
    let mut m = MultiTapeFst::<RealWeight>::new(2);
    m.add_state();
    m.set_start(0);
    m.set_final(0, RealWeight::one());
    m.add_arc(0, &[0, 0], RealWeight::new(loop_w), 0).unwrap();
    m.add_arc(0, &[1, 1], RealWeight::new(arc_w), 0).unwrap();
    m
}

#[test]
fn an_epsilon_loop_is_closed_in_every_cell() {
    // Z for ("1", "1"): (1/(1-x)) a (1/(1-x)) with x = 1/2, a = 1/4: 1.
    let inputs = [loop_machine(0.5, 0.25)];
    let real = EvalOptions {
        semiring: EvalSemiring::Real,
        ..EvalOptions::default()
    };
    let oe = ObservedEvaluator::new(&inputs, &Recipe::Leaf(0), &budget(), real).unwrap();
    let out = oe.evaluate(&[vec![1], vec![1]], &[0.5, 0.25, 1.0]).unwrap();
    assert!((out.totals.total - 1.0).abs() < 1e-12, "{:?}", out.totals);
    // expected uses of the loop: 2 x/(1-x) = 2; of the arc: 1.
    assert!((out.counts[0] - 2.0).abs() < 1e-12, "{:?}", out.counts);
    assert!((out.counts[1] - 1.0).abs() < 1e-12);
    // a diverging loop is refused.
    let bad = [loop_machine(1.0, 0.25)];
    let oe = ObservedEvaluator::new(&bad, &Recipe::Leaf(0), &budget(), real).unwrap();
    assert!(matches!(
        oe.evaluate(&[vec![1], vec![1]], &[1.0, 0.25, 1.0]),
        Err(Error::Precondition { .. })
    ));
}

#[test]
fn extreme_log_costs_use_log_space() {
    // one path reading 1:1 with cost 900 then 2:2 with cost -100 (beyond the
    // range of f64 masses on its own): -ln Z = 800 exactly as the plan path.
    let mut m = MultiTapeFst::<LogWeight>::new(2);
    for _ in 0..3 {
        m.add_state();
    }
    m.set_start(0);
    m.set_final(2, LogWeight::one());
    m.add_arc(0, &[1, 1], LogWeight::new(900.0), 1).unwrap();
    m.add_arc(1, &[2, 2], LogWeight::new(-100.0), 2).unwrap();
    m.add_arc(0, &[1, 1], LogWeight::new(901.0), 1).unwrap();
    let inputs = [m];
    let log = EvalOptions::default();
    let words = vec![vec![1, 2], vec![1, 2]];
    let observation: Vec<_> = words.iter().cloned().map(Some).collect();
    let plan = compile_plan(&inputs, &Recipe::Leaf(0), &observation, &budget()).unwrap();
    let theta = flatten_leaf_weights(&[&inputs[0].to_arrays()]);
    let want = PlanEvaluator::new(&plan, &inputs, log)
        .unwrap()
        .evaluate(&theta)
        .unwrap();
    let oe = ObservedEvaluator::new(&inputs, &Recipe::Leaf(0), &budget(), log).unwrap();
    let got = oe.evaluate(&words, &theta).unwrap();
    assert!(close(want.totals.total, got.totals.total, 1e-12));
    assert!((got.totals.total - (800.0 - (1.0 + (-1.0f64).exp()).ln())).abs() < 1e-9);
    for s in 0..theta.len() {
        assert!(close(want.counts[s], got.counts[s], 1e-12), "{s}");
        assert!(close(want.gradient[s], got.gradient[s], 1e-12), "{s}");
    }
}

#[test]
fn requests_are_checked() {
    let inputs = [loop_machine(0.5, 0.25)];
    let opts = EvalOptions::default();
    let oe = ObservedEvaluator::new(&inputs, &Recipe::Leaf(0), &budget(), opts).unwrap();
    assert_eq!(oe.num_tapes(), 2);
    let theta = [0.5, 0.25, 0.0];
    // one word per tape, no epsilon in a word, theta of the layout's length
    assert!(oe.evaluate(&[vec![1]], &theta).is_err());
    assert!(oe.evaluate(&[vec![0], vec![1]], &theta).is_err());
    assert!(oe.evaluate(&[vec![1], vec![1]], &theta[..2]).is_err());
    // the product of states and positions is held to the state budget
    let tight = PlanOptions {
        max_states: Some(3),
        ..PlanOptions::default()
    };
    let oe = ObservedEvaluator::new(&inputs, &Recipe::Leaf(0), &tight, opts).unwrap();
    assert!(matches!(
        oe.evaluate(&[vec![1, 1], vec![1, 1]], &theta),
        Err(Error::BudgetExceeded { .. })
    ));
    // a label the machine never reads gives zero weight, not an error
    let oe = ObservedEvaluator::new(&inputs, &Recipe::Leaf(0), &budget(), opts).unwrap();
    let out = oe.evaluate(&[vec![9], vec![1]], &theta).unwrap();
    assert_eq!(out.totals.total, f64::INFINITY);
    assert!(out.gradient.iter().all(|g| *g == 0.0));
}

#[test]
fn many_jobs_equal_single_evaluations() {
    let inputs = [loop_machine(0.25, 0.5)];
    let opts = EvalOptions::default();
    let oe = ObservedEvaluator::new(&inputs, &Recipe::Leaf(0), &budget(), opts).unwrap();
    let words: Vec<Vec<Vec<u32>>> = (0..7)
        .map(|n| vec![vec![1; n], vec![1; (n + 1) % 4]])
        .collect();
    let thetas: Vec<Vec<f64>> = (0..7)
        .map(|i| vec![0.5 + i as f64 * 0.1, 0.25, 0.0])
        .collect();
    let jobs: Vec<(&[Vec<u32>], &[f64])> = words
        .iter()
        .zip(&thetas)
        .map(|(w, t)| (w.as_slice(), t.as_slice()))
        .collect();
    let many = oe.evaluate_many(&jobs);
    for (i, r) in many.into_iter().enumerate() {
        assert_eq!(r.unwrap(), oe.evaluate(&words[i], &thetas[i]).unwrap());
    }
}
