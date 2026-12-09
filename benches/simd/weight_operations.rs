//! SIMD weight operation benchmarks
//! Compares SIMD-accelerated vs scalar weight computations

use arcweight::optimization::SimdOps;
use arcweight::prelude::*;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

fn create_weight_arrays(n: usize) -> (Vec<TropicalWeight>, Vec<TropicalWeight>) {
    let left: Vec<TropicalWeight> = (0..n).map(|i| TropicalWeight::new(i as f32)).collect();
    let right: Vec<TropicalWeight> = (0..n)
        .map(|i| TropicalWeight::new((n - i) as f32))
        .collect();
    (left, right)
}

pub fn bench_simd_plus(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd_plus");
    group.measurement_time(Duration::from_secs(10));

    for size in [100, 1000, 10000, 100000].iter() {
        let (left, right) = create_weight_arrays(*size);
        let mut result = vec![TropicalWeight::zero(); *size];

        group.bench_with_input(BenchmarkId::new("simd", size), size, |b, _| {
            b.iter(|| {
                TropicalWeight::simd_plus(black_box(&left), black_box(&right), &mut result);
                black_box(&result);
            })
        });

        group.bench_with_input(BenchmarkId::new("scalar", size), size, |b, _| {
            b.iter(|| {
                for i in 0..*size {
                    result[i] = left[i].plus(&right[i]);
                }
                black_box(&result);
            })
        });
    }

    group.finish();
}

pub fn bench_simd_times(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd_times");
    group.measurement_time(Duration::from_secs(10));

    for size in [100, 1000, 10000, 100000].iter() {
        let (left, right) = create_weight_arrays(*size);
        let mut result = vec![TropicalWeight::zero(); *size];

        group.bench_with_input(BenchmarkId::new("simd", size), size, |b, _| {
            b.iter(|| {
                TropicalWeight::simd_times(black_box(&left), black_box(&right), &mut result);
                black_box(&result);
            })
        });

        group.bench_with_input(BenchmarkId::new("scalar", size), size, |b, _| {
            b.iter(|| {
                for i in 0..*size {
                    result[i] = left[i].times(&right[i]);
                }
                black_box(&result);
            })
        });
    }

    group.finish();
}

pub fn bench_simd_min(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd_min");
    group.measurement_time(Duration::from_secs(10));

    for size in [100, 1000, 10000, 100000].iter() {
        let (weights, _) = create_weight_arrays(*size);

        group.bench_with_input(BenchmarkId::new("simd", size), size, |b, _| {
            b.iter(|| {
                let result = TropicalWeight::simd_min(black_box(&weights));
                black_box(result);
            })
        });

        group.bench_with_input(BenchmarkId::new("scalar", size), size, |b, _| {
            b.iter(|| {
                let mut min = TropicalWeight::zero();
                for w in &weights {
                    min = min.plus(w);
                }
                black_box(min);
            })
        });
    }

    group.finish();
}

pub fn bench_simd_batch_weight_op(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd_batch_weight");
    group.measurement_time(Duration::from_secs(10));

    for size in [100, 1000, 10000].iter() {
        // Create arcs for batch processing
        let arcs: Vec<Arc<TropicalWeight>> = (0..*size)
            .map(|i| Arc::new(i as u32, i as u32, TropicalWeight::new(i as f32), 0))
            .collect();

        group.bench_with_input(BenchmarkId::new("batch_simd", size), size, |b, _| {
            b.iter(|| {
                let mut arcs = arcs.clone();
                arcweight::optimization::vectorized_arcs::batch_weight_operation(
                    &mut arcs,
                    |weights| {
                        for w in weights.iter_mut() {
                            *w = w.times(&TropicalWeight::new(2.0));
                        }
                    },
                );
                black_box(arcs);
            })
        });

        group.bench_with_input(BenchmarkId::new("individual", size), size, |b, _| {
            b.iter(|| {
                let mut arcs = arcs.clone();
                for arc in arcs.iter_mut() {
                    arc.weight = arc.weight.times(&TropicalWeight::new(2.0));
                }
                black_box(arcs);
            })
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_simd_plus,
    bench_simd_times,
    bench_simd_min,
    bench_simd_batch_weight_op
);
criterion_main!(benches);
