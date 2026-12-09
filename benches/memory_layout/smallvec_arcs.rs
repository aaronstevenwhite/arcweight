//! SmallVec vs Vec benchmark for arc storage
//! Tests the performance impact of inline arc storage

use arcweight::prelude::*;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// Helper to create FST with varying arcs per state
fn create_fst_with_arcs_per_state(
    states: usize,
    arcs_per_state: usize,
) -> VectorFst<TropicalWeight> {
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
                    (j + 1) as u32,
                    (j + 1) as u32,
                    TropicalWeight::new(j as f32),
                    state_ids[i + 1],
                ),
            );
        }
    }

    fst
}

pub fn bench_fst_construction_varying_arcs(c: &mut Criterion) {
    let mut group = c.benchmark_group("fst_construction_arcs_per_state");
    group.measurement_time(Duration::from_secs(10));

    // Test with 1-8 arcs per state (SmallVec sweet spot)
    for arcs_per_state in [1, 2, 4, 8, 16, 32].iter() {
        group.bench_with_input(
            BenchmarkId::new("arcs_per_state", arcs_per_state),
            arcs_per_state,
            |b, &aps| {
                b.iter(|| {
                    let fst = create_fst_with_arcs_per_state(1000, aps);
                    black_box(fst);
                })
            },
        );
    }

    group.finish();
}

pub fn bench_arc_iteration_varying_arcs(c: &mut Criterion) {
    let mut group = c.benchmark_group("arc_iteration_arcs_per_state");
    group.measurement_time(Duration::from_secs(10));

    for arcs_per_state in [1, 2, 4, 8, 16, 32].iter() {
        let fst = create_fst_with_arcs_per_state(1000, *arcs_per_state);

        group.bench_with_input(
            BenchmarkId::new("arcs_per_state", arcs_per_state),
            arcs_per_state,
            |b, _| {
                b.iter(|| {
                    let mut sum = TropicalWeight::zero();
                    for state in fst.states() {
                        for arc in fst.arcs(state) {
                            sum = sum.plus(&arc.weight);
                        }
                    }
                    black_box(sum);
                })
            },
        );
    }

    group.finish();
}

pub fn bench_arc_modification_varying_arcs(c: &mut Criterion) {
    let mut group = c.benchmark_group("arc_modification_arcs_per_state");
    group.measurement_time(Duration::from_secs(10));

    for arcs_per_state in [1, 2, 4, 8, 16, 32].iter() {
        let template_fst = create_fst_with_arcs_per_state(500, *arcs_per_state);

        group.bench_with_input(
            BenchmarkId::new("clone_and_modify", arcs_per_state),
            arcs_per_state,
            |b, _| {
                b.iter(|| {
                    let mut fst = template_fst.clone();
                    // Add one more arc to each state
                    for state in 0..fst.num_states() - 1 {
                        fst.add_arc(
                            state as u32,
                            Arc::new(99, 99, TropicalWeight::new(99.0), state as u32 + 1),
                        );
                    }
                    black_box(fst);
                })
            },
        );
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_fst_construction_varying_arcs,
    bench_arc_iteration_varying_arcs,
    bench_arc_modification_varying_arcs
);
criterion_main!(benches);
