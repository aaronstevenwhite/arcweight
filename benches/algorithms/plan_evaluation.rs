//! Plan evaluation on edit-transducer plans.
//!
//! Input family: a one-state edit transducer over an alphabet of 30 symbols
//! (30 matches, 870 substitutions, 30 deletions, 30 insertions; log
//! weights), observed on both tapes with a pair of strings of equal length
//! `n` drawn from a fixed-seed generator. The plan is the grid of
//! `(n + 1)^2` alignment states. Groups:
//! - `plan_evaluation/compile/n`: `compile_plan` for one pair;
//! - `plan_evaluation/evaluate/n`: one `PlanEvaluator::evaluate_into` call
//!   (total and gradient) on a compiled plan, workspace reused;
//! - `plan_evaluation/batch256/n50`: 256 pairs of length 50, compiled
//!   beforehand, evaluated with `evaluate_batch`;
//! - `plan_evaluation/batch256/n50/compile`: the 256 plans compiled with
//!   `compile_plan_batch`;
//! - `plan_evaluation/direct/n`: one `ObservedEvaluator::evaluate_into` call
//!   (total, gradient, and counts) for one pair, without a plan, evaluator
//!   and workspace reused;
//! - `plan_evaluation/batch256/n50/direct`: end to end for 256 pairs of
//!   length 50: `ObservedEvaluator::new` once, then `evaluate_many` (total,
//!   gradient, and counts for every pair).
//!
//! The channel groups use a composition of three machines over an alphabet
//! of 5 symbols, observed on both ends with a pair of strings of length `n`:
//! a context-dependent substitution machine whose state is the previous
//! input symbol (6 states, 35 arcs each), the one-state edit transducer
//! over the same alphabet, and the substitution machine whose state is the
//! previous output symbol. The unobserved composition has about 160
//! states and 50,000 arcs; the observed part has `O(n^2)` states. Groups:
//! - `plan_evaluation/channel/expanding_first/n`: compile with the whole
//!   recipe expanded before the observation, then evaluate (total and
//!   gradient);
//! - `plan_evaluation/channel/compile_plan/n`: `compile_plan` (which
//!   pushes the observation into the composition when the unobserved
//!   expansion costs more than `PROBE_WORK_PER_CELL` per cell), then
//!   evaluate;
//! - `plan_evaluation/channel/shared/n`: one evaluation (total, gradient,
//!   counts) by an `ObservedEvaluator` built once over the unobserved
//!   composition (its build is `plan_evaluation/channel/shared_build`);
//! - `plan_evaluation/channel/new_pushed/n`: one evaluation by an
//!   `ObservedEvaluator::new_pushed`.

use arcweight::multitape::MultiTapeFst;
use arcweight::plan::{
    EvalOptions, EvalSemiring, ObservedEvaluator, PlanEvaluator, PlanJob, PlanOptions, Recipe,
    compile_plan, compile_plan_batch, compile_plan_expanding_first, evaluate_batch,
    flatten_leaf_weights,
};
use arcweight::prelude::*;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

const SIGMA: u32 = 30;

fn edit_transducer() -> MultiTapeFst<LogWeight> {
    let mut m = MultiTapeFst::<LogWeight>::new(2);
    let s = m.add_state();
    m.set_start(s);
    m.set_final(s, LogWeight::new(0.0));
    for a in 1..=SIGMA {
        for b in 1..=SIGMA {
            let c = if a == b { 0.1 } else { 3.0 };
            m.add_arc(s, &[a, b], LogWeight::new(c), s).unwrap();
        }
        m.add_arc(s, &[a, 0], LogWeight::new(4.0), s).unwrap();
        m.add_arc(s, &[0, a], LogWeight::new(4.0), s).unwrap();
    }
    m
}

fn words(n: usize, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % SIGMA as u64) as u32 + 1
    };
    let a: Vec<u32> = (0..n).map(|_| next()).collect();
    // the second word: the first with every fifth symbol changed.
    let b: Vec<u32> = a
        .iter()
        .enumerate()
        .map(|(i, &c)| if i % 5 == 0 { c % SIGMA + 1 } else { c })
        .collect();
    (a, b)
}

const CHANNEL_SIGMA: u32 = 5;

/// Substitution, deletion and insertion with weights that depend on the
/// previous symbol of tape `context` (0: input, 1: output); state `p` is
/// that symbol (0 at the start).
fn context_channel(context: usize) -> MultiTapeFst<LogWeight> {
    let k = CHANNEL_SIGMA;
    let mut m = MultiTapeFst::<LogWeight>::new(2);
    for _ in 0..=k {
        m.add_state();
    }
    m.set_start(0);
    for p in 0..=k {
        m.set_final(p, LogWeight::new(0.0));
        for a in 1..=k {
            for b in 1..=k {
                let c = if a == b {
                    0.2
                } else {
                    2.5 + 0.1 * f64::from((p + a + b) % 3)
                };
                let next = if context == 0 { a } else { b };
                m.add_arc(p, &[a, b], LogWeight::new(c), next).unwrap();
            }
            // deletion and insertion
            let del = if context == 0 { a } else { p };
            m.add_arc(p, &[a, 0], LogWeight::new(4.0), del).unwrap();
            let ins = if context == 1 { a } else { p };
            m.add_arc(p, &[0, a], LogWeight::new(4.0), ins).unwrap();
        }
    }
    m
}

fn channel_edit() -> MultiTapeFst<LogWeight> {
    let k = CHANNEL_SIGMA;
    let mut m = MultiTapeFst::<LogWeight>::new(2);
    let s = m.add_state();
    m.set_start(s);
    m.set_final(s, LogWeight::new(0.0));
    for a in 1..=k {
        for b in 1..=k {
            let c = if a == b { 0.1 } else { 3.0 };
            m.add_arc(s, &[a, b], LogWeight::new(c), s).unwrap();
        }
        m.add_arc(s, &[a, 0], LogWeight::new(4.0), s).unwrap();
        m.add_arc(s, &[0, a], LogWeight::new(4.0), s).unwrap();
    }
    m
}

fn channel_words(n: usize, seed: u64) -> [Vec<u32>; 2] {
    let (a, b) = words(n, seed);
    let k = CHANNEL_SIGMA;
    [
        a.iter().map(|&x| (x - 1) % k + 1).collect(),
        b.iter().map(|&x| (x - 1) % k + 1).collect(),
    ]
}

fn channel(c: &mut Criterion) {
    let inputs = [context_channel(0), channel_edit(), context_channel(1)];
    let recipe = Recipe::Compose(vec![Recipe::Leaf(0), Recipe::Leaf(1), Recipe::Leaf(2)]);
    let arrays: Vec<_> = inputs.iter().map(|m| m.to_arrays()).collect();
    let theta = flatten_leaf_weights(&arrays.iter().collect::<Vec<_>>());
    let opts = PlanOptions::default();
    let mut group = c.benchmark_group("plan_evaluation/channel");
    group
        .measurement_time(Duration::from_secs(8))
        .sample_size(10);
    group.bench_function("shared_build", |bch| {
        bch.iter(|| black_box(ObservedEvaluator::new(&inputs, &recipe, &opts, options()).unwrap()))
    });
    let shared = ObservedEvaluator::new(&inputs, &recipe, &opts, options()).unwrap();
    assert!(shared.shares_expansion());
    let pushed = ObservedEvaluator::new_pushed(&inputs, &recipe, &opts, options()).unwrap();
    let mut grad = vec![0.0; theta.len()];
    let mut counts = vec![0.0; theta.len()];
    for n in [10usize, 50, 100] {
        let w = channel_words(n, n as u64);
        let obs = [Some(w[0].clone()), Some(w[1].clone())];
        let refs: [&[u32]; 2] = [&w[0], &w[1]];
        group.bench_with_input(BenchmarkId::new("expanding_first", n), &n, |bch, _| {
            bch.iter(|| {
                let plan = compile_plan_expanding_first(&inputs, &recipe, &obs, &opts).unwrap();
                let ev = PlanEvaluator::new(&plan, &inputs, options()).unwrap();
                black_box(ev.evaluate(&theta).unwrap().totals)
            })
        });
        group.bench_with_input(BenchmarkId::new("compile_plan", n), &n, |bch, _| {
            bch.iter(|| {
                let plan = compile_plan(&inputs, &recipe, &obs, &opts).unwrap();
                let ev = PlanEvaluator::new(&plan, &inputs, options()).unwrap();
                black_box(ev.evaluate(&theta).unwrap().totals)
            })
        });
        let mut ws = shared.workspace();
        group.bench_with_input(BenchmarkId::new("shared", n), &n, |bch, _| {
            bch.iter(|| {
                black_box(
                    shared
                        .evaluate_into(&mut ws, &refs, &theta, &mut grad, Some(&mut counts))
                        .unwrap(),
                )
            })
        });
        let mut ws = pushed.workspace();
        group.bench_with_input(BenchmarkId::new("new_pushed", n), &n, |bch, _| {
            bch.iter(|| {
                black_box(
                    pushed
                        .evaluate_into(&mut ws, &refs, &theta, &mut grad, Some(&mut counts))
                        .unwrap(),
                )
            })
        });
    }
    group.finish();
}

fn options() -> EvalOptions {
    EvalOptions {
        semiring: EvalSemiring::Log,
        ..EvalOptions::default()
    }
}

fn bench(c: &mut Criterion) {
    let edit = edit_transducer();
    let inputs = [edit.clone()];
    let theta = flatten_leaf_weights(&[&edit.to_arrays()]);
    let mut group = c.benchmark_group("plan_evaluation");
    group
        .measurement_time(Duration::from_secs(8))
        .sample_size(10);
    for n in [50usize, 100, 1000] {
        let (a, b) = words(n, n as u64);
        let obs = [Some(a), Some(b)];
        group.bench_with_input(BenchmarkId::new("compile", n), &n, |bch, _| {
            bch.iter(|| {
                compile_plan(&inputs, &Recipe::Leaf(0), &obs, &PlanOptions::default()).unwrap()
            })
        });
        let plan = compile_plan(&inputs, &Recipe::Leaf(0), &obs, &PlanOptions::default()).unwrap();
        let ev = PlanEvaluator::new(&plan, &inputs, options()).unwrap();
        let mut ws = ev.workspace();
        let mut grad = vec![0.0; ev.layout().len];
        group.bench_with_input(BenchmarkId::new("evaluate", n), &n, |bch, _| {
            bch.iter(|| black_box(ev.evaluate_into(&mut ws, &theta, &mut grad, None).unwrap()))
        });
        let direct = ObservedEvaluator::new(
            &inputs,
            &Recipe::Leaf(0),
            &PlanOptions::default(),
            options(),
        )
        .unwrap();
        let mut dws = direct.workspace();
        let mut counts = vec![0.0; direct.layout().len];
        let w: [&[u32]; 2] = [obs[0].as_deref().unwrap(), obs[1].as_deref().unwrap()];
        group.bench_with_input(BenchmarkId::new("direct", n), &n, |bch, _| {
            bch.iter(|| {
                black_box(
                    direct
                        .evaluate_into(&mut dws, &w, &theta, &mut grad, Some(&mut counts))
                        .unwrap(),
                )
            })
        });
    }
    let plans: Vec<_> = (0..256u64)
        .map(|i| {
            let (a, b) = words(50, 1000 + i);
            let plan = compile_plan(
                &inputs,
                &Recipe::Leaf(0),
                &[Some(a), Some(b)],
                &PlanOptions::default(),
            )
            .unwrap();
            PlanEvaluator::new(&plan, &inputs, options()).unwrap()
        })
        .collect();
    let jobs: Vec<(&PlanEvaluator, &[f64])> = plans.iter().map(|e| (e, theta.as_slice())).collect();
    let pairs: Vec<[Option<Vec<u32>>; 2]> = (0..256u64)
        .map(|i| {
            let (a, b) = words(50, 1000 + i);
            [Some(a), Some(b)]
        })
        .collect();
    let recipe = Recipe::Leaf(0);
    let cjobs: Vec<PlanJob<'_, LogWeight>> = pairs
        .iter()
        .map(|o| (&inputs[..], &recipe, &o[..]))
        .collect();
    group.bench_function("batch256/n50/compile", |bch| {
        bch.iter(|| black_box(compile_plan_batch(&cjobs, &PlanOptions::default())))
    });
    group.bench_function("batch256/n50", |bch| {
        bch.iter(|| black_box(evaluate_batch(&jobs)))
    });
    let word_pairs: Vec<[Vec<u32>; 2]> = (0..256u64)
        .map(|i| {
            let (a, b) = words(50, 1000 + i);
            [a, b]
        })
        .collect();
    let djobs: Vec<(&[Vec<u32>], &[f64])> = word_pairs
        .iter()
        .map(|w| (&w[..], theta.as_slice()))
        .collect();
    group.bench_function("batch256/n50/direct", |bch| {
        bch.iter(|| {
            let ev = ObservedEvaluator::new(&inputs, &recipe, &PlanOptions::default(), options())
                .unwrap();
            black_box(ev.evaluate_many(&djobs))
        })
    });
    group.finish();
}

criterion_group!(benches, bench, channel);
criterion_main!(benches);
