//! Minimization algorithm benchmarks
//! Compares Hopcroft's O(n log n) vs current implementation

use arcweight::prelude::*;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::hint::black_box;
use std::time::Duration;

// Create FST with many equivalent states (good for minimization)
fn create_minimizable_fst(states: usize, redundancy: usize) -> VectorFst<TropicalWeight> {
    let mut fst = VectorFst::new();
    let mut state_ids = Vec::new();

    // Create states with redundancy (multiple equivalent paths)
    for _ in 0..states * redundancy {
        state_ids.push(fst.add_state());
    }

    fst.set_start(state_ids[0]);

    // Create redundant paths
    for r in 0..redundancy {
        let offset = r * states;
        fst.set_final(state_ids[offset + states - 1], TropicalWeight::one());

        for i in 0..states - 1 {
            fst.add_arc(
                state_ids[offset + i],
                Arc::new(
                    (i % 5 + 1) as u32,
                    (i % 5 + 1) as u32,
                    TropicalWeight::new(1.0),
                    state_ids[offset + i + 1],
                ),
            );
        }
    }

    // Connect redundant paths at the start
    for r in 1..redundancy {
        fst.add_arc(
            state_ids[0],
            Arc::epsilon(TropicalWeight::one(), state_ids[r * states]),
        );
    }

    fst
}

// Create already-minimal FST
fn create_minimal_fst(states: usize) -> VectorFst<TropicalWeight> {
    let mut fst = VectorFst::new();
    let mut state_ids = Vec::new();

    for _ in 0..states {
        state_ids.push(fst.add_state());
    }

    fst.set_start(state_ids[0]);
    fst.set_final(state_ids[states - 1], TropicalWeight::one());

    // Each state has unique transitions
    for i in 0..states - 1 {
        fst.add_arc(
            state_ids[i],
            Arc::new(
                (i + 1) as u32, // Unique label
                (i + 1) as u32,
                TropicalWeight::new(1.0),
                state_ids[i + 1],
            ),
        );
    }

    fst
}

pub fn bench_minimization_reducible(c: &mut Criterion) {
    let mut group = c.benchmark_group("minimization_reducible");
    group.measurement_time(Duration::from_secs(10));

    for (states, redundancy) in [(50, 4), (100, 4), (200, 4), (100, 8)].iter() {
        let fst = create_minimizable_fst(*states, *redundancy);
        let total_states = states * redundancy;

        group.bench_with_input(
            BenchmarkId::new("current", format!("{}x{}", states, redundancy)),
            &total_states,
            |b, _| {
                b.iter(|| {
                    let result: VectorFst<TropicalWeight> = minimize(black_box(&fst)).unwrap();
                    black_box(result);
                })
            },
        );

        // Hopcroft benchmark placeholder - will be added after implementation
    }

    group.finish();
}

pub fn bench_minimization_already_minimal(c: &mut Criterion) {
    let mut group = c.benchmark_group("minimization_already_minimal");
    group.measurement_time(Duration::from_secs(10));

    for states in [100, 500, 1000, 2000].iter() {
        let fst = create_minimal_fst(*states);

        group.bench_with_input(BenchmarkId::new("current", states), states, |b, _| {
            b.iter(|| {
                let result: VectorFst<TropicalWeight> = minimize(black_box(&fst)).unwrap();
                black_box(result);
            })
        });
    }

    group.finish();
}

pub fn bench_minimization_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("minimization_scaling");
    group.measurement_time(Duration::from_secs(10));

    for states in [50, 100, 200, 500, 1000].iter() {
        let fst = create_minimizable_fst(*states, 2);

        group.bench_with_input(BenchmarkId::new("current", states), states, |b, _| {
            b.iter(|| {
                let result: VectorFst<TropicalWeight> = minimize(black_box(&fst)).unwrap();
                black_box(result);
            })
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_minimization_reducible,
    bench_minimization_already_minimal,
    bench_minimization_scaling
);
criterion_main!(benches);
