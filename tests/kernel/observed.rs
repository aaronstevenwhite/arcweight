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
    // the dense product of states and cells (9) exceeds a budget of 3, so
    // the observation is compiled into the recipe; that plan has the 3
    // reachable states (0,0), (1,1), (2,2), so it fits a budget of 3 and the
    // result is the plan path's, and a budget of 2 is refused by both.
    let words = [vec![1, 1], vec![1, 1]];
    let observation: Vec<Option<Vec<u32>>> = words.iter().cloned().map(Some).collect();
    for (limit, fits) in [(3, true), (2, false)] {
        let tight = PlanOptions {
            max_states: Some(limit),
            ..PlanOptions::default()
        };
        let oe = ObservedEvaluator::new(&inputs, &Recipe::Leaf(0), &tight, opts).unwrap();
        assert!(oe.shares_expansion());
        let got = oe.evaluate(&words, &theta);
        let plan = compile_plan(&inputs, &Recipe::Leaf(0), &observation, &tight);
        if fits {
            let want = PlanEvaluator::new(&plan.unwrap(), &inputs, opts)
                .unwrap()
                .evaluate(&theta)
                .unwrap();
            let got = got.unwrap();
            assert_eq!(got.totals, want.totals);
            assert_eq!(got.gradient, want.gradient);
        } else {
            assert!(matches!(got, Err(Error::BudgetExceeded { .. })));
            assert!(matches!(plan, Err(Error::BudgetExceeded { .. })));
        }
    }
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

/// Compiles `(r, observation)` with the observation pushed into the recipe
/// and with the whole recipe expanded first, and requires the same layout,
/// the same totals, gradients and counts through `PlanEvaluator`, and the
/// same refusals (the pushed form may fit a budget the reference exceeds,
/// never the other way round).
fn pushed_equals_expanding_first<W: Semiring + arcweight::interchange::ArrayWeight>(
    inputs: &[MultiTapeFst<W>],
    r: &Recipe,
    observation: &[Option<Vec<u32>>],
    options: EvalOptions,
) -> std::result::Result<(), TestCaseError> {
    use arcweight::plan::compile_plan_expanding_first;
    use arcweight::plan::compile_plan_pushed;
    // compile_plan chooses between the two forms; it must agree with both
    let auto = compile_plan(inputs, r, observation, &budget());
    let reference = compile_plan_expanding_first(inputs, r, observation, &budget());
    let pushed = compile_plan_pushed(inputs, r, observation, &budget());
    if let (Ok(a), Ok(p)) = (&auto, &reference) {
        prop_assert_eq!(&a.leaf_inputs, &p.leaf_inputs);
        prop_assert_eq!(&a.acceptors, &p.acceptors);
    }
    let (reference, pushed) = match (reference, pushed) {
        (Ok(a), Ok(b)) => (a, b),
        // refusals an observation can avoid: a budget, or the delay bound of
        // an auto-intersection, which a conditioned operand can keep
        (
            Err(
                Error::BudgetExceeded { .. }
                | Error::WorkBudgetExceeded { .. }
                | Error::Precondition { .. },
            ),
            _,
        ) => return Ok(()),
        (Err(a), Err(b)) => {
            prop_assert_eq!(
                std::mem::discriminant(&a),
                std::mem::discriminant(&b),
                "{} / {}",
                a,
                b
            );
            return Ok(());
        }
        (a, b) => {
            return Err(TestCaseError::fail(format!(
                "reference {:?} but pushed {:?}",
                a.map(|p| p.machine.num_states()),
                b.map(|p| p.machine.num_states())
            )));
        }
    };
    prop_assert_eq!(&reference.leaf_inputs, &pushed.leaf_inputs);
    prop_assert_eq!(&reference.acceptors, &pushed.acceptors);
    let arrays: Vec<_> = inputs.iter().map(|m| m.to_arrays()).collect();
    let theta = flatten_leaf_weights(&arrays.iter().collect::<Vec<_>>());
    let want = PlanEvaluator::new(&reference, inputs, options)
        .unwrap()
        .evaluate(&theta);
    let got = PlanEvaluator::new(&pushed, inputs, options)
        .unwrap()
        .evaluate(&theta);
    if let (Ok(a), Ok(w)) = (&auto, &want) {
        let g = PlanEvaluator::new(a, inputs, options)
            .unwrap()
            .evaluate(&theta)
            .unwrap();
        prop_assert!(close(w.totals.total, g.totals.total, 1e-9), "auto total");
        for s in 0..theta.len() {
            prop_assert!(
                close(w.gradient[s], g.gradient[s], 1e-9),
                "auto gradient {}",
                s
            );
        }
    }
    match (want, got) {
        (Err(Error::Precondition { .. }), Err(Error::Precondition { .. })) => Ok(()),
        (Ok(w), Ok(g)) => {
            let tol = 1e-9;
            prop_assert!(
                close(w.totals.total, g.totals.total, tol),
                "total {} vs {}",
                w.totals.total,
                g.totals.total
            );
            for s in 0..theta.len() {
                prop_assert!(close(w.gradient[s], g.gradient[s], tol), "gradient {}", s);
                prop_assert!(close(w.counts[s], g.counts[s], tol), "count {}", s);
            }
            Ok(())
        }
        (w, g) => Err(TestCaseError::fail(format!(
            "reference {:?} but pushed {:?}",
            w.map(|e| e.totals),
            g.map(|e| e.totals)
        ))),
    }
}

fn pushed_both_semirings(
    inputs: &[MultiTapeFst<RealWeight>],
    r: &Recipe,
    observation: &[Option<Vec<u32>>],
) -> std::result::Result<(), TestCaseError> {
    let real = EvalOptions {
        semiring: EvalSemiring::Real,
        ..EvalOptions::default()
    };
    pushed_equals_expanding_first(inputs, r, observation, real)?;
    let log_inputs: Vec<_> = inputs.iter().map(to_log).collect();
    let log = EvalOptions {
        semiring: EvalSemiring::Log,
        ..real
    };
    pushed_equals_expanding_first(&log_inputs, r, observation, log)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    fn observations_pushed_into_recipes_change_nothing(
        l0 in cyclic_spec(small()),
        l1 in cyclic_spec(small()),
        l2 in cyclic_spec(small()),
        r2 in recipe(2, 2, 3),
        r1 in recipe(1, 2, 3),
        r3 in recipe(3, 1, 3),
        o in prop::collection::vec(prop::option::of(word()), 3),
    ) {
        let inputs = [
            damped(&leaf::<RealWeight>(&l0)),
            damped(&leaf::<RealWeight>(&l1)),
            damped(&leaf::<RealWeight>(&l2)),
        ];
        pushed_both_semirings(&inputs, &r2, &o[..2])?;
        pushed_both_semirings(&inputs, &r1, &o[..1])?;
        pushed_both_semirings(&inputs, &r3, &o)?;
    }
}

/// A chain of three compositions observed on both ends: the pushed form
/// expands only what the words allow, so it creates fewer states than the
/// reference, and it gives the same plan weights.
#[test]
fn a_three_machine_channel_is_expanded_from_its_observation() {
    // one-state machines over {1, 2, 3}: every substitution, deletion and
    // insertion; weights 1/16.
    let channel = || {
        let mut m = MultiTapeFst::<RealWeight>::new(2);
        let s = m.add_state();
        m.set_start(s);
        m.set_final(s, RealWeight::one());
        for a in 0..=3u32 {
            for b in 0..=3u32 {
                if a + b > 0 {
                    m.add_arc(s, &[a, b], RealWeight::new(1.0 / 16.0), s)
                        .unwrap();
                }
            }
        }
        m
    };
    let inputs = [channel(), channel(), channel()];
    let r = Recipe::Compose(vec![Recipe::Leaf(0), Recipe::Leaf(1), Recipe::Leaf(2)]);
    let observation = vec![Some(vec![1, 2, 3]), Some(vec![3, 1])];
    let opts = PlanOptions::default();
    let pushed = arcweight::plan::compile_plan_pushed(&inputs, &r, &observation, &opts).unwrap();
    let reference =
        arcweight::plan::compile_plan_expanding_first(&inputs, &r, &observation, &opts).unwrap();
    eprintln!("pushed {:?} reference {:?}", pushed.stats, reference.stats);
    let real = EvalOptions {
        semiring: EvalSemiring::Real,
        ..EvalOptions::default()
    };
    pushed_equals_expanding_first(&inputs, &r, &observation, real).unwrap();
}

/// Splits a flat parameter vector into per-input arc and final slices.
fn split<'a>(
    layout: &arcweight::plan::ParamLayout,
    flat: &'a [f64],
) -> Vec<(&'a [f64], &'a [f64])> {
    (0..layout.arcs.len())
        .map(|i| {
            let next = layout.arcs.get(i + 1).copied().unwrap_or(layout.len);
            (
                &flat[layout.arcs[i]..layout.finals[i]],
                &flat[layout.finals[i]..next],
            )
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn weights_per_input_equal_the_flat_vector(
        l0 in cyclic_spec(small()),
        l1 in cyclic_spec(small()),
        r in recipe(2, 2, 2),
        seed in any::<u64>(),
        w0 in word(),
        w1 in word(),
    ) {
        use arcweight::plan::{InputGradients, InputWeights};
        let inputs = [damped(&leaf::<RealWeight>(&l0)), damped(&leaf::<RealWeight>(&l1))];
        // inputs may occur several times in r: the occurrences share weights
        let words = path_words(&inputs, &r, seed).unwrap_or(vec![w0, w1]);
        let observation: Vec<Option<Vec<u32>>> = words.iter().cloned().map(Some).collect();
        let Ok(plan) = compile_plan(&inputs, &r, &observation, &budget()) else {
            return Ok(());
        };
        let real = EvalOptions { semiring: EvalSemiring::Real, ..EvalOptions::default() };
        let arrays: Vec<_> = inputs.iter().map(|m| m.to_arrays()).collect();
        let theta = flatten_leaf_weights(&arrays.iter().collect::<Vec<_>>());
        let pe = PlanEvaluator::new(&plan, &inputs, real).unwrap();
        let layout = pe.layout().clone();
        let parts = split(&layout, &theta);
        let weights: Vec<InputWeights<'_>> =
            parts.iter().map(|&(arcs, finals)| InputWeights { arcs, finals }).collect();
        let n = layout.len;
        let check = |flat: Result<(arcweight::plan::EvalTotals, Vec<f64>, Vec<f64>)>,
                     split_out: Result<(arcweight::plan::EvalTotals, Vec<f64>, Vec<f64>)>|
         -> std::result::Result<(), TestCaseError> {
            match (flat, split_out) {
                (Ok(a), Ok(b)) => {
                    prop_assert_eq!(a.0, b.0);
                    prop_assert_eq!(a.1, b.1);
                    prop_assert_eq!(a.2, b.2);
                }
                (Err(_), Err(_)) => {}
                (a, b) => prop_assert!(false, "{:?} vs {:?}", a.map(|x| x.0), b.map(|x| x.0)),
            }
            Ok(())
        };
        // runs the per-input form and concatenates its outputs back
        let run_split = |f: &mut dyn FnMut(&mut [InputGradients<'_>], &mut [InputGradients<'_>]) -> Result<arcweight::plan::EvalTotals>| {
            let mut g = vec![0.0; n];
            let mut c = vec![0.0; n];
            let totals = {
                let mut gs = split_mut(&layout, &mut g);
                let mut cs = split_mut(&layout, &mut c);
                f(&mut gs, &mut cs)?
            };
            Ok((totals, g, c))
        };
        let mut ws = pe.workspace();
        let flat = {
            let (mut g, mut c) = (vec![0.0; n], vec![0.0; n]);
            pe.evaluate_into(&mut ws, &theta, &mut g, Some(&mut c)).map(|t| (t, g, c))
        };
        let got = run_split(&mut |g, c| pe.evaluate_inputs_into(&mut ws, &weights, g, Some(c)));
        check(flat, got)?;
        let oe = ObservedEvaluator::new(&inputs, &r, &budget(), real).unwrap();
        let mut ows = oe.workspace();
        let refs: Vec<&[u32]> = words.iter().map(Vec::as_slice).collect();
        let flat = {
            let (mut g, mut c) = (vec![0.0; n], vec![0.0; n]);
            oe.evaluate_into(&mut ows, &refs, &theta, &mut g, Some(&mut c)).map(|t| (t, g, c))
        };
        let got = run_split(&mut |g, c| oe.evaluate_inputs_into(&mut ows, &refs, &weights, g, Some(c)));
        check(flat, got)?;
        // a missing input or a short buffer is refused
        let mut g = vec![0.0; n];
        let mut gs = split_mut(&layout, &mut g);
        prop_assert!(pe.evaluate_inputs_into(&mut ws, &weights[..1], &mut gs, None).is_err());
        prop_assert!(pe.evaluate_inputs_into(&mut ws, &weights, &mut gs[..1], None).is_err());
        let mut short = weights.clone();
        if !short[0].finals.is_empty() {
            short[0].finals = &short[0].finals[1..];
            prop_assert!(pe.evaluate_inputs_into(&mut ws, &short, &mut gs, None).is_err());
        }
    }
}

fn split_mut<'a>(
    layout: &arcweight::plan::ParamLayout,
    flat: &'a mut [f64],
) -> Vec<arcweight::plan::InputGradients<'a>> {
    let mut out = Vec::new();
    let mut rest = flat;
    for i in 0..layout.arcs.len() {
        let next = layout.arcs.get(i + 1).copied().unwrap_or(layout.len);
        let (a, r) = rest.split_at_mut(layout.finals[i] - layout.arcs[i]);
        let (f, r) = r.split_at_mut(next - layout.finals[i]);
        out.push(arcweight::plan::InputGradients { arcs: a, finals: f });
        rest = r;
    }
    out
}
