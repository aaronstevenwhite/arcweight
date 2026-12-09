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

use arcweight::multitape::MultiTapeFst;
use arcweight::plan::{
    EvalOptions, EvalSemiring, ObservedEvaluator, PlanEvaluator, PlanJob, PlanOptions, Recipe,
    compile_plan, compile_plan_batch, evaluate_batch, flatten_leaf_weights,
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

criterion_group!(benches, bench);
criterion_main!(benches);
