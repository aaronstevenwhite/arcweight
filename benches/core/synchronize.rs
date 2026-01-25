//! Synchronize operation benchmarks
//!
//! These benchmarks measure the performance of FST synchronization operations
//! across different FST sizes and structures.

use arcweight::algorithms::synchronize;
use arcweight::prelude::*;
use criterion::{criterion_group, criterion_main, Criterion};
use std::hint::black_box;

/// Create a transducer FST with different input and output labels
fn create_transducer_fst(n: usize) -> VectorFst<TropicalWeight> {
    let mut fst = VectorFst::new();
    let mut states = Vec::new();

    for _ in 0..=n {
        states.push(fst.add_state());
    }

    fst.set_start(states[0]);
    fst.set_final(states[n], TropicalWeight::one());

    for i in 0..n {
        fst.add_arc(
            states[i],
            Arc::new(
                (i + 1) as u32,
                ((i + 1) * 2) as u32, // different output labels
                TropicalWeight::new(1.0),
                states[i + 1],
            ),
        );
    }

    fst
}

/// Create a branching transducer FST
fn create_branching_transducer_fst(states: usize, branches: usize) -> VectorFst<TropicalWeight> {
    let mut fst = VectorFst::new();

    if states == 0 {
        return fst;
    }

    // Add states
    let state_ids: Vec<_> = (0..states).map(|_| fst.add_state()).collect();

    // Set start state
    fst.set_start(state_ids[0]);
    fst.set_final(state_ids[states - 1], TropicalWeight::one());

    // Add branching transitions with different input/output labels
    for i in 0..states - 1 {
        for j in 0..branches.min(states - i - 1) {
            let target_state = state_ids[i + j + 1];
            fst.add_arc(
                state_ids[i],
                Arc::new(
                    ((i + j) % 26 + 97) as u32,
                    ((i + j + 10) % 26 + 97) as u32, // different output
                    TropicalWeight::new((j + 1) as f32),
                    target_state,
                ),
            );
        }
    }

    fst
}

fn bench_synchronize_linear(c: &mut Criterion) {
    let mut group = c.benchmark_group("synchronize_linear");

    for size in [10, 100, 500, 1000].iter() {
        let fst = create_transducer_fst(*size);

        group.bench_function(format!("linear_{size}"), |b| {
            b.iter(|| {
                let result: VectorFst<TropicalWeight> = synchronize(black_box(&fst)).unwrap();
                black_box(result)
            })
        });
    }

    group.finish();
}

fn bench_synchronize_branching(c: &mut Criterion) {
    let mut group = c.benchmark_group("synchronize_branching");

    for size in [10, 100, 500].iter() {
        let fst = create_branching_transducer_fst(*size, 3);

        group.bench_function(format!("branching_{size}"), |b| {
            b.iter(|| {
                let result: VectorFst<TropicalWeight> = synchronize(black_box(&fst)).unwrap();
                black_box(result)
            })
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_synchronize_linear,
    bench_synchronize_branching
);
criterion_main!(benches);
