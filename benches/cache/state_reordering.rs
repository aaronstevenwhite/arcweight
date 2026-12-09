//! State reordering benchmarks
//! Compares cache-optimized vs original state ordering

use arcweight::prelude::*;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::collections::VecDeque;
use std::hint::black_box;
use std::time::Duration;

// Create FST with random state connections (poor locality)
fn create_random_connectivity_fst(states: usize) -> VectorFst<TropicalWeight> {
    let mut fst = VectorFst::new();
    let mut state_ids = Vec::new();

    for _ in 0..states {
        state_ids.push(fst.add_state());
    }

    fst.set_start(state_ids[0]);
    fst.set_final(state_ids[states - 1], TropicalWeight::one());

    // Create connections with poor locality
    for i in 0..states - 1 {
        // Jump to random-ish states
        let targets = [
            (i + 1) % states,
            (i * 7 + 3) % states,
            (i * 13 + 7) % states,
        ];

        for (j, &target) in targets.iter().enumerate() {
            if target > i && target < states {
                fst.add_arc(
                    state_ids[i],
                    Arc::new(
                        (j + 1) as u32,
                        (j + 1) as u32,
                        TropicalWeight::new(1.0),
                        state_ids[target],
                    ),
                );
            }
        }
    }

    fst
}

pub fn bench_bfs_traversal_locality(c: &mut Criterion) {
    let mut group = c.benchmark_group("bfs_traversal_locality");
    group.measurement_time(Duration::from_secs(10));

    for states in [500, 1000, 5000, 10000].iter() {
        let fst = create_random_connectivity_fst(*states);

        group.bench_with_input(
            BenchmarkId::new("original_order", states),
            states,
            |b, _| {
                b.iter(|| {
                    // BFS traversal
                    let mut visited = vec![false; fst.num_states()];
                    let mut queue = VecDeque::new();
                    let mut sum = TropicalWeight::zero();

                    if let Some(start) = fst.start() {
                        queue.push_back(start);
                        visited[start as usize] = true;
                    }

                    while let Some(state) = queue.pop_front() {
                        for arc in fst.arcs(state) {
                            sum = sum.plus(&arc.weight);
                            if !visited[arc.nextstate as usize] {
                                visited[arc.nextstate as usize] = true;
                                queue.push_back(arc.nextstate);
                            }
                        }
                    }

                    black_box(sum);
                })
            },
        );

        // Reordered FST benchmark placeholder
        // Will compare after cache_optimization::reorder_for_locality implementation
    }

    group.finish();
}

pub fn bench_composition_locality_impact(c: &mut Criterion) {
    let mut group = c.benchmark_group("composition_locality_impact");
    group.measurement_time(Duration::from_secs(10));

    for states in [50, 100, 200].iter() {
        let fst1 = create_random_connectivity_fst(*states);
        let fst2 = create_random_connectivity_fst(*states);

        group.bench_with_input(
            BenchmarkId::new("original_order", states),
            states,
            |b, _| {
                b.iter(|| {
                    let result: VectorFst<TropicalWeight> =
                        compose_default(black_box(&fst1), black_box(&fst2)).unwrap();
                    black_box(result);
                })
            },
        );
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_bfs_traversal_locality,
    bench_composition_locality_impact
);
criterion_main!(benches);
