//! Serialization format benchmarks
//! Compares rkyv zero-copy vs bincode deserialization

#[cfg(feature = "serde")]
use arcweight::prelude::*;
#[cfg(feature = "serde")]
use criterion::BenchmarkId;
use criterion::{Criterion, criterion_group, criterion_main};
#[cfg(feature = "serde")]
use std::hint::black_box;
#[cfg(feature = "serde")]
use std::io::Cursor;
#[cfg(feature = "serde")]
use std::time::Duration;

#[cfg(feature = "serde")]
fn create_test_fst(states: usize, arcs_per_state: usize) -> VectorFst<TropicalWeight> {
    let mut fst = VectorFst::new();
    let mut state_ids = Vec::new();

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
                    TropicalWeight::new((j + 1) as f32),
                    state_ids[i + 1],
                ),
            );
        }
    }

    fst
}

#[cfg(feature = "serde")]
pub fn bench_serialization_size(c: &mut Criterion) {
    let mut group = c.benchmark_group("serialization_formats");
    group.measurement_time(Duration::from_secs(10));

    for (states, arcs_per_state) in [(100, 5), (1000, 5), (5000, 3), (10000, 3)].iter() {
        let fst = create_test_fst(*states, *arcs_per_state);
        let label = format!("{}s_{}a", states, arcs_per_state);

        // Binary format serialization
        group.bench_with_input(
            BenchmarkId::new("binary_serialize", &label),
            &label,
            |b, _| {
                b.iter(|| {
                    let mut buffer = Vec::new();
                    write_binary(&fst, &mut buffer).unwrap();
                    black_box(buffer);
                })
            },
        );

        // Binary format deserialization
        let mut binary_data = Vec::new();
        write_binary(&fst, &mut binary_data).unwrap();

        group.bench_with_input(
            BenchmarkId::new("binary_deserialize", &label),
            &label,
            |b, _| {
                b.iter(|| {
                    let mut cursor = Cursor::new(&binary_data);
                    let result: VectorFst<TropicalWeight> = read_binary(&mut cursor).unwrap();
                    black_box(result);
                })
            },
        );

        // Text format for comparison
        group.bench_with_input(
            BenchmarkId::new("text_serialize", &label),
            &label,
            |b, _| {
                b.iter(|| {
                    let mut buffer = Vec::new();
                    write_text(&fst, &mut buffer, None, None).unwrap();
                    black_box(buffer);
                })
            },
        );

        // rkyv zero-copy placeholder - will be added after implementation
    }

    group.finish();
}

#[cfg(feature = "serde")]
pub fn bench_deserialization_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("deserialization_scaling");
    group.measurement_time(Duration::from_secs(10));

    for states in [100, 500, 1000, 5000, 10000, 50000].iter() {
        let fst = create_test_fst(*states, 3);

        let mut binary_data = Vec::new();
        write_binary(&fst, &mut binary_data).unwrap();

        group.bench_with_input(BenchmarkId::new("binary", states), states, |b, _| {
            b.iter(|| {
                let mut cursor = Cursor::new(&binary_data);
                let result: VectorFst<TropicalWeight> = read_binary(&mut cursor).unwrap();
                black_box(result);
            })
        });
    }

    group.finish();
}

#[cfg(feature = "serde")]
criterion_group!(
    benches,
    bench_serialization_size,
    bench_deserialization_scaling
);

#[cfg(not(feature = "serde"))]
fn bench_dummy(_c: &mut Criterion) {}

#[cfg(not(feature = "serde"))]
criterion_group!(benches, bench_dummy);

criterion_main!(benches);
