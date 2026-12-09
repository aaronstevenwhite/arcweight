//! Parallel vs sequential composition benchmarks
//! Measures speedup from parallel composition implementation

use arcweight::algorithms::compose::{SequenceFilter, compose_parallel};
use arcweight::prelude::*;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

fn create_dense_fst(states: usize, arcs_per_state: usize) -> VectorFst<TropicalWeight> {
    let mut fst = VectorFst::new();
    let mut state_ids = Vec::with_capacity(states);

    for _ in 0..states {
        state_ids.push(fst.add_state());
    }

    fst.set_start(state_ids[0]);
    fst.set_final(state_ids[states - 1], TropicalWeight::one());

    for i in 0..states - 1 {
        for j in 0..arcs_per_state {
            fst.add_arc(
                state_ids[i],
                Arc::new(
                    (j % 10 + 1) as u32, // Labels 1-10
                    (j % 10 + 1) as u32,
                    TropicalWeight::new((j as f32) * 0.1),
                    state_ids[i + 1],
                ),
            );
        }
    }

    fst
}

pub fn bench_composition_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("composition_scaling");
    group.measurement_time(Duration::from_secs(10));

    // Test composition with increasing FST sizes
    for states in [50, 100, 200, 500].iter() {
        let fst1 = create_dense_fst(*states, 5);
        let fst2 = create_dense_fst(*states, 5);

        group.bench_with_input(BenchmarkId::new("sequential", states), states, |b, _| {
            b.iter(|| {
                let result: VectorFst<TropicalWeight> =
                    compose(black_box(&fst1), black_box(&fst2)).unwrap();
                black_box(result);
            })
        });

        group.bench_with_input(BenchmarkId::new("parallel", states), states, |b, _| {
            b.iter(|| {
                let result: VectorFst<TropicalWeight> = compose_parallel(
                    black_box(&fst1),
                    black_box(&fst2),
                    SequenceFilter::default(),
                    &ComposeOptions::default(),
                )
                .unwrap();
                black_box(result);
            })
        });
    }

    group.finish();
}

pub fn bench_composition_arc_density(c: &mut Criterion) {
    let mut group = c.benchmark_group("composition_arc_density");
    group.measurement_time(Duration::from_secs(10));

    // Fixed state count, varying arc density
    let states = 100;
    for arcs_per_state in [2, 5, 10, 20].iter() {
        let fst1 = create_dense_fst(states, *arcs_per_state);
        let fst2 = create_dense_fst(states, *arcs_per_state);

        group.bench_with_input(
            BenchmarkId::new("arcs_per_state", arcs_per_state),
            arcs_per_state,
            |b, _| {
                b.iter(|| {
                    let result: VectorFst<TropicalWeight> =
                        compose(black_box(&fst1), black_box(&fst2)).unwrap();
                    black_box(result);
                })
            },
        );
    }

    group.finish();
}

pub fn bench_composition_chain(c: &mut Criterion) {
    let mut group = c.benchmark_group("composition_chain");
    group.measurement_time(Duration::from_secs(10));

    let fst1 = create_dense_fst(50, 5);
    let fst2 = create_dense_fst(50, 5);
    let fst3 = create_dense_fst(50, 5);

    group.bench_function("two_way", |b| {
        b.iter(|| {
            let result: VectorFst<TropicalWeight> =
                compose(black_box(&fst1), black_box(&fst2)).unwrap();
            black_box(result);
        })
    });

    group.bench_function("three_way", |b| {
        b.iter(|| {
            let intermediate: VectorFst<TropicalWeight> =
                compose(black_box(&fst1), black_box(&fst2)).unwrap();
            let result: VectorFst<TropicalWeight> =
                compose(black_box(&intermediate), black_box(&fst3)).unwrap();
            black_box(result);
        })
    });

    group.finish();
}

criterion_group!(parallel_vs_serial, bench_parallel_vs_serial);
criterion_group!(
    benches,
    bench_composition_scaling,
    bench_composition_arc_density,
    bench_composition_chain
);
criterion_main!(parallel_vs_serial, benches);

/// A machine with wide breadth-first frontiers: `states` states, each with
/// `arcs` arcs to pseudo-random states (fixed-seed linear congruential
/// generator), labels 1..=20, epsilons on one arc in eight.
fn create_random_fst(states: usize, arcs: usize, seed: u64) -> VectorFst<TropicalWeight> {
    let mut x = seed;
    let mut next = move || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) as usize
    };
    let mut fst = VectorFst::new();
    for _ in 0..states {
        fst.add_state();
    }
    fst.set_start(0);
    for s in 0..states {
        if next() % 4 == 0 {
            fst.set_final(s as u32, TropicalWeight::one());
        }
        for _ in 0..arcs {
            let l = |v: usize| {
                if v.is_multiple_of(8) {
                    0
                } else {
                    (v % 20 + 1) as u32
                }
            };
            let (i, o) = (l(next()), l(next()));
            let w = TropicalWeight::new((next() % 10) as f32 * 0.5);
            fst.add_arc(s as u32, Arc::new(i, o, w, (next() % states) as u32));
        }
    }
    fst
}

pub fn bench_parallel_vs_serial(c: &mut Criterion) {
    let mut group = c.benchmark_group("compose_parallel_vs_serial");
    group
        .measurement_time(Duration::from_secs(10))
        .sample_size(10);
    for states in [100usize, 300] {
        let a = create_random_fst(states, 8, 1);
        let b = create_random_fst(states, 8, 2);
        group.bench_with_input(BenchmarkId::new("serial", states), &states, |bch, _| {
            bch.iter(|| {
                let r: VectorFst<TropicalWeight> = compose(black_box(&a), black_box(&b)).unwrap();
                black_box(r);
            })
        });
        group.bench_with_input(BenchmarkId::new("parallel", states), &states, |bch, _| {
            bch.iter(|| {
                let r: VectorFst<TropicalWeight> = compose_parallel(
                    black_box(&a),
                    black_box(&b),
                    SequenceFilter::default(),
                    &ComposeOptions::default(),
                )
                .unwrap();
                black_box(r);
            })
        });
    }
    group.finish();
}
