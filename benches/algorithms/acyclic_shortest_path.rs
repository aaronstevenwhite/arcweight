//! Shortest path algorithm benchmarks
//! Compares acyclic-specialized O(V+E) vs general Dijkstra

use arcweight::algorithms::ShortestPathConfig;
use arcweight::prelude::*;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// Create strictly acyclic (topologically sorted) FST
fn create_acyclic_fst(states: usize, arcs_per_state: usize) -> VectorFst<TropicalWeight> {
    let mut fst = VectorFst::new();
    let mut state_ids = Vec::new();

    for _ in 0..states {
        state_ids.push(fst.add_state());
    }

    fst.set_start(state_ids[0]);
    fst.set_final(state_ids[states - 1], TropicalWeight::one());

    // Arcs only go forward (strictly acyclic)
    for i in 0..states - 1 {
        for j in 0..arcs_per_state {
            let target = (i + 1 + (j % 3)).min(states - 1);
            fst.add_arc(
                state_ids[i],
                Arc::new(
                    (j + 1) as u32,
                    (j + 1) as u32,
                    TropicalWeight::new((j + 1) as f32),
                    state_ids[target],
                ),
            );
        }
    }

    fst
}

// Create FST with cycles
fn create_cyclic_fst(states: usize) -> VectorFst<TropicalWeight> {
    let mut fst = VectorFst::new();
    let mut state_ids = Vec::new();

    for _ in 0..states {
        state_ids.push(fst.add_state());
    }

    fst.set_start(state_ids[0]);
    fst.set_final(state_ids[states - 1], TropicalWeight::one());

    // Forward arcs
    for i in 0..states - 1 {
        fst.add_arc(
            state_ids[i],
            Arc::new(1, 1, TropicalWeight::new(1.0), state_ids[i + 1]),
        );
    }

    // Back edges creating cycles
    for i in (states / 2)..states - 1 {
        if i >= states / 4 {
            fst.add_arc(
                state_ids[i],
                Arc::new(2, 2, TropicalWeight::new(10.0), state_ids[i - states / 4]),
            );
        }
    }

    fst
}

pub fn bench_shortest_path_acyclic(c: &mut Criterion) {
    let mut group = c.benchmark_group("shortest_path_acyclic");
    group.measurement_time(Duration::from_secs(10));

    for states in [100, 500, 1000, 5000, 10000].iter() {
        let fst = create_acyclic_fst(*states, 3);

        group.bench_with_input(
            BenchmarkId::new("general_algorithm", states),
            states,
            |b, _| {
                b.iter(|| {
                    let config = ShortestPathConfig::default();
                    let result: VectorFst<TropicalWeight> =
                        shortest_path(black_box(&fst), config).unwrap();
                    black_box(result);
                })
            },
        );

        // Acyclic-specialized algorithm placeholder
        // Will compare after implementation
    }

    group.finish();
}

pub fn bench_shortest_path_cyclic(c: &mut Criterion) {
    let mut group = c.benchmark_group("shortest_path_cyclic");
    group.measurement_time(Duration::from_secs(10));

    for states in [100, 500, 1000, 2000].iter() {
        let fst = create_cyclic_fst(*states);

        group.bench_with_input(
            BenchmarkId::new("general_algorithm", states),
            states,
            |b, _| {
                b.iter(|| {
                    let config = ShortestPathConfig::default();
                    let result: VectorFst<TropicalWeight> =
                        shortest_path(black_box(&fst), config).unwrap();
                    black_box(result);
                })
            },
        );
    }

    group.finish();
}

pub fn bench_k_shortest_paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("k_shortest_paths");
    group.measurement_time(Duration::from_secs(10));

    let fst = create_acyclic_fst(500, 5);

    for k in [1, 5, 10, 50, 100].iter() {
        group.bench_with_input(BenchmarkId::new("k", k), k, |b, &k| {
            b.iter(|| {
                let config = ShortestPathConfig {
                    nshortest: k,
                    ..ShortestPathConfig::default()
                };
                let result: VectorFst<TropicalWeight> =
                    shortest_path(black_box(&fst), config).unwrap();
                black_box(result);
            })
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_shortest_path_acyclic,
    bench_shortest_path_cyclic,
    bench_k_shortest_paths
);
criterion_main!(benches);
