//! Projection operation benchmarks
//!
//! These benchmarks measure the performance of FST projection operations
//! (project_input and project_output) across different FST sizes and structures.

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

/// Create a linear FST with the specified number of states
fn create_linear_fst(size: usize) -> VectorFst<TropicalWeight> {
    let mut fst = VectorFst::new();

    if size == 0 {
        return fst;
    }

    // Add states
    let states: Vec<_> = (0..size).map(|_| fst.add_state()).collect();

    // Set start and final states
    fst.set_start(states[0]);
    fst.set_final(states[size - 1], TropicalWeight::one());

    // Add transitions in a chain
    for i in 0..size - 1 {
        fst.add_arc(
            states[i],
            Arc::new(
                (i % 26 + 97) as u32,
                (i % 26 + 97) as u32,
                TropicalWeight::new(1.0),
                states[i + 1],
            ),
        );
    }

    fst
}

fn bench_project_input_linear(c: &mut Criterion) {
    let mut group = c.benchmark_group("project_input_linear");

    for size in [10, 100, 1000, 5000].iter() {
        let fst = create_transducer_fst(*size);

        group.bench_function(format!("linear_{size}"), |b| {
            b.iter(|| {
                let result: VectorFst<TropicalWeight> = project(black_box(&fst), ProjectTape::Input).unwrap();
                black_box(result)
            })
        });
    }

    group.finish();
}

fn bench_project_output_linear(c: &mut Criterion) {
    let mut group = c.benchmark_group("project_output_linear");

    for size in [10, 100, 1000, 5000].iter() {
        let fst = create_transducer_fst(*size);

        group.bench_function(format!("linear_{size}"), |b| {
            b.iter(|| {
                let result: VectorFst<TropicalWeight> = project(black_box(&fst), ProjectTape::Output).unwrap();
                black_box(result)
            })
        });
    }

    group.finish();
}

fn bench_project_input_acceptor(c: &mut Criterion) {
    let mut group = c.benchmark_group("project_input_acceptor");

    for size in [100, 1000, 5000].iter() {
        let fst = create_linear_fst(*size);

        group.bench_function(format!("acceptor_{size}"), |b| {
            b.iter(|| {
                let result: VectorFst<TropicalWeight> = project(black_box(&fst), ProjectTape::Input).unwrap();
                black_box(result)
            })
        });
    }

    group.finish();
}

fn bench_project_output_acceptor(c: &mut Criterion) {
    let mut group = c.benchmark_group("project_output_acceptor");

    for size in [100, 1000, 5000].iter() {
        let fst = create_linear_fst(*size);

        group.bench_function(format!("acceptor_{size}"), |b| {
            b.iter(|| {
                let result: VectorFst<TropicalWeight> = project(black_box(&fst), ProjectTape::Output).unwrap();
                black_box(result)
            })
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_project_input_linear,
    bench_project_output_linear,
    bench_project_input_acceptor,
    bench_project_output_acceptor
);
criterion_main!(benches);
