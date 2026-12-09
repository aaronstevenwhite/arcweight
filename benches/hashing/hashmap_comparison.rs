//! HashMap implementation comparison
//! Benchmarks FxHashMap vs std::collections::HashMap for FST operations

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::collections::HashMap;
use std::hint::black_box;
use std::time::Duration;

// Simulate state pair lookups during composition
pub fn bench_state_pair_lookup(c: &mut Criterion) {
    let mut group = c.benchmark_group("state_pair_lookup");
    group.measurement_time(Duration::from_secs(10));

    for size in [1000, 10000, 100000].iter() {
        // Pre-populate maps with state pairs
        let mut std_map: HashMap<(u32, u32, ()), u32> = HashMap::new();
        for i in 0..*size as u32 {
            std_map.insert((i, i, ()), i);
        }

        group.bench_with_input(BenchmarkId::new("std_hashmap", size), size, |b, &n| {
            b.iter(|| {
                let mut hits = 0u32;
                for i in 0..n as u32 {
                    if std_map.contains_key(&(i, i, ())) {
                        hits += 1;
                    }
                }
                black_box(hits);
            })
        });

        // Note: FxHashMap benchmark would go here after implementation
        // This establishes the baseline for comparison
    }

    group.finish();
}

pub fn bench_state_pair_insert(c: &mut Criterion) {
    let mut group = c.benchmark_group("state_pair_insert");
    group.measurement_time(Duration::from_secs(10));

    for size in [1000, 10000, 100000].iter() {
        group.bench_with_input(BenchmarkId::new("std_hashmap", size), size, |b, &n| {
            b.iter(|| {
                let mut map: HashMap<(u32, u32, ()), u32> = HashMap::with_capacity(n);
                for i in 0..n as u32 {
                    map.insert((i, i, ()), i);
                }
                black_box(map);
            })
        });
    }

    group.finish();
}

// Simulate composition-like workload
pub fn bench_composition_hashmap_pattern(c: &mut Criterion) {
    let mut group = c.benchmark_group("composition_hashmap_pattern");
    group.measurement_time(Duration::from_secs(10));

    for size in [100, 500, 1000].iter() {
        group.bench_with_input(BenchmarkId::new("std_hashmap", size), size, |b, &n| {
            b.iter(|| {
                let mut state_map: HashMap<(u32, u32, ()), u32> = HashMap::new();
                let mut next_state = 0u32;

                // Simulate BFS over state pairs
                for s1 in 0..n as u32 {
                    for s2 in 0..n as u32 {
                        let key = (s1, s2, ());
                        state_map.entry(key).or_insert_with(|| {
                            let state = next_state;
                            next_state += 1;
                            state
                        });
                    }
                }
                black_box(state_map);
            })
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_state_pair_lookup,
    bench_state_pair_insert,
    bench_composition_hashmap_pattern
);
criterion_main!(benches);
