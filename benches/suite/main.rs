//! The ArcWeight benchmark suite: one Criterion binary, grouped by algorithm and input
//! family.
//!
//! Benchmark ids read `<algorithm>/<family>/<size>`. Inputs come from [`inputs`] with
//! fixed seeds; each benchmark returns the algorithm's result from the measured closure,
//! so the work cannot be optimized away. Run with
//!
//! ```text
//! cargo bench --bench suite                 # every benchmark, wall clock
//! cargo bench --bench suite -- compose/     # one group
//! ```
//!
//! The suite also runs under CodSpeed in CI (`codspeed-criterion-compat` stands in for
//! Criterion), where instruction counts gate pull requests. See `docs/benchmarks.md`.

// The `fast-alloc` feature makes this program use mimalloc.
#[cfg(feature = "fast-alloc")]
#[global_allocator]
static ALLOCATOR: arcweight::FastAlloc = arcweight::FastAlloc;

use std::hint::black_box;

use arcweight::algorithms::ArcSortType;
use arcweight::prelude::*;
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};

mod coverage;
mod inputs;
mod plan_evaluation;

fn trop(w: f32) -> TropicalWeight {
    TropicalWeight::new(w)
}

fn log(w: f32) -> LogWeight {
    LogWeight::new(f64::from(w))
}

fn compose(c: &mut Criterion) {
    let mut g = c.benchmark_group("compose");
    for &n in &[200usize, 1000] {
        let a = inputs::random(n, 4, 20, 0, false, 1, trop);
        let b = inputs::random(n, 4, 20, 0, false, 2, trop);
        g.bench_with_input(BenchmarkId::new("random-no-eps", n), &n, |bench, _| {
            bench.iter(|| arcweight::algorithms::compose::<_, _, _, VectorFst<_>>(&a, &b).unwrap())
        });
    }
    // a string of 50 labels against a large transducer: the typical lookup pattern
    let s = inputs::string::<TropicalWeight>(50, 20, 3);
    let t = inputs::random(5000, 8, 20, 0, false, 4, trop);
    g.bench_function("string-x-random/5000", |bench| {
        bench.iter(|| arcweight::algorithms::compose::<_, _, _, VectorFst<_>>(&s, &t).unwrap())
    });
    g.finish();
}

fn determinize_minimize(c: &mut Criterion) {
    let mut g = c.benchmark_group("determinize");
    for &(len, width) in &[(10usize, 4usize), (20, 4)] {
        let lat = inputs::lattice(len, width, 3, 5, trop);
        g.bench_with_input(
            BenchmarkId::new("lattice", format!("{len}x{width}")),
            &lat,
            |bench, lat| bench.iter(|| determinize::<_, _, VectorFst<_>>(lat).unwrap()),
        );
    }
    let lex = inputs::lexicon(2000, 8, 26, 6, trop);
    g.bench_function("lexicon/2000", |bench| {
        bench.iter(|| determinize::<_, _, VectorFst<_>>(&lex).unwrap())
    });
    g.finish();

    let mut g = c.benchmark_group("minimize");
    let det: VectorFst<TropicalWeight> = determinize(&lex).unwrap();
    g.bench_function("lexicon/2000", |bench| {
        bench.iter(|| minimize::<_, _, VectorFst<_>>(&det).unwrap())
    });
    g.finish();
}

fn remove_epsilons_group(c: &mut Criterion) {
    let mut g = c.benchmark_group("remove_epsilons");
    for &n in &[200usize, 1000] {
        // 20% of labels are epsilon
        let fst = inputs::random(n, 3, 10, 200, false, 7, trop);
        g.bench_with_input(
            BenchmarkId::new("random-20pct-eps", n),
            &fst,
            |bench, fst| bench.iter(|| remove_epsilons::<_, _, VectorFst<_>>(fst).unwrap()),
        );
    }
    g.finish();
}

fn shortest(c: &mut Criterion) {
    let mut g = c.benchmark_group("shortest_distance");
    let cyclic = inputs::random(5000, 4, 20, 0, true, 8, trop);
    g.bench_function("random-tropical/5000", |bench| {
        bench.iter(|| shortest_distance(&cyclic).unwrap())
    });
    let dag = inputs::lattice(50, 20, 10, 9, log);
    g.bench_function("lattice-log/50x20", |bench| {
        bench.iter(|| shortest_distance(&dag).unwrap())
    });
    g.finish();

    let mut g = c.benchmark_group("shortest_path");
    g.bench_function("random-tropical/5000", |bench| {
        bench.iter(|| {
            shortest_path::<_, _, VectorFst<_>>(&cyclic, ShortestPathConfig::default()).unwrap()
        })
    });
    let config = ShortestPathConfig {
        nshortest: 10,
        unique: false,
        ..ShortestPathConfig::default()
    };
    let lat = inputs::lattice(20, 10, 10, 10, trop);
    g.bench_function("lattice-10best/20x10", |bench| {
        bench.iter(|| shortest_path::<_, _, VectorFst<_>>(&lat, config.clone()).unwrap())
    });
    g.finish();
}

fn rational(c: &mut Criterion) {
    let mut g = c.benchmark_group("rational");
    let a = inputs::random(2000, 4, 20, 0, false, 11, trop);
    let b = inputs::random(2000, 4, 20, 0, false, 12, trop);
    g.bench_function("union/2000", |bench| {
        bench.iter(|| union::<_, _, _, VectorFst<_>>(&a, &b).unwrap())
    });
    g.bench_function("concat/2000", |bench| {
        bench.iter(|| concat::<_, _, _, VectorFst<_>>(&a, &b).unwrap())
    });
    g.bench_function("closure/2000", |bench| {
        bench.iter(|| closure::<_, _, VectorFst<_>>(&a).unwrap())
    });
    g.finish();
}

fn structure(c: &mut Criterion) {
    let mut g = c.benchmark_group("structure");
    let fst = inputs::random(5000, 4, 20, 0, false, 13, trop);
    g.bench_function("arc_sort-ilabel/5000", |bench| {
        bench.iter_batched(
            || fst.clone(),
            |mut f| {
                arc_sort(&mut f, ArcSortType::ByInput).unwrap();
                f
            },
            BatchSize::LargeInput,
        )
    });
    g.bench_function("connect/5000", |bench| {
        bench.iter(|| connect::<_, _, VectorFst<_>>(&fst).unwrap())
    });
    g.bench_function("reverse/5000", |bench| {
        bench.iter(|| reverse::<_, _, VectorFst<_>>(&fst).unwrap())
    });
    g.finish();
}

fn io(c: &mut Criterion) {
    let mut g = c.benchmark_group("io");
    let fst = inputs::random(5000, 4, 20, 0, false, 14, trop);
    let mut bytes = Vec::new();
    write_openfst(&fst, &mut std::io::Cursor::new(&mut bytes)).unwrap();
    g.bench_function("write_openfst/5000", |bench| {
        bench.iter(|| {
            let mut out = Vec::with_capacity(bytes.len());
            write_openfst(&fst, &mut std::io::Cursor::new(&mut out)).unwrap();
            out
        })
    });
    g.bench_function("read_openfst/5000", |bench| {
        bench.iter(|| {
            let f: VectorFst<TropicalWeight> =
                read_openfst(&mut std::io::Cursor::new(black_box(&bytes))).unwrap();
            f
        })
    });
    g.finish();
}

fn generator_check(_: &mut Criterion) {
    inputs::check_generator();
}

criterion_group! {
    name = suite;
    config = Criterion::default().sample_size(20);
    targets = generator_check, compose, determinize_minimize, remove_epsilons_group, shortest, rational, structure, io,
        coverage::construction, coverage::storage, coverage::locality, coverage::hashing,
        coverage::more_structure, coverage::optimization, coverage::parallel, coverage::semirings,
        coverage::semiring_algorithms, coverage::formats,
        plan_evaluation::plan_evaluation, plan_evaluation::channel
}
criterion_main!(suite);
