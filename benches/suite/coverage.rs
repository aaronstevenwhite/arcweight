//! Benchmark groups that carry over the measurements of the 0.3.0 benchmark files.
//!
//! Each group names, in its comment, the 0.3.0 files it replaces. Inputs come from
//! [`crate::inputs`]; every measured closure returns its result, so the work cannot be
//! removed by the optimizer. The 0.3.0 files built linear chains and regular "branching"
//! lattices that were already deterministic and epsilon-free, so their determinization,
//! minimization and epsilon-removal benchmarks timed a copy; the inputs here are
//! non-deterministic and contain epsilons where the algorithm needs them.

use std::collections::HashMap;
use std::hint::black_box;

use arcweight::algorithms::{
    ProjectTape, PruneConfig, StateSortType, difference, intersect, minimize_hopcroft, project,
    prune, push_weights, state_sort, synchronize,
};
use arcweight::fst::{ConstFst, CsrFst};
use arcweight::optimization::cache_optimization::layout_optimization::reorder_for_locality;
use arcweight::optimization::simd_ops::prefetch::prefetch_sequential;
use arcweight::prelude::*;
use criterion::{BatchSize, Criterion};
use rustc_hash::FxHashMap;

use crate::inputs;

fn trop(w: f32) -> TropicalWeight {
    TropicalWeight::new(w)
}

/// Replaces `core/creation.rs`, `core/basic_operations.rs`, `memory/state_management.rs`,
/// `memory/memory_operations.rs`, `memory/memory_usage.rs`: building, editing and
/// clearing a machine of 10 000 states and 40 000 arcs.
pub fn construction(c: &mut Criterion) {
    let mut g = c.benchmark_group("construction");
    let src = inputs::random(10_000, 4, 20, 0, false, 31, trop);
    let arcs: Vec<(u32, Arc<TropicalWeight>)> = src
        .states()
        .flat_map(|s| src.arcs(s).map(move |a| (s, a.clone())))
        .collect();
    g.bench_function("build/10000x4", |b| {
        b.iter(|| {
            let mut f = VectorFst::<TropicalWeight>::new();
            f.reserve_states(10_000);
            for _ in 0..10_000 {
                f.add_state();
            }
            for (s, a) in &arcs {
                f.add_arc(*s, a.clone());
            }
            f
        })
    });
    g.bench_function("delete_arcs/10000x4", |b| {
        b.iter_batched(
            || src.clone(),
            |mut f| {
                for s in 0..f.num_states() as u32 {
                    f.delete_arcs(s);
                }
                f
            },
            BatchSize::LargeInput,
        )
    });
    g.bench_function("clone/10000x4", |b| b.iter(|| src.clone()));
    g.finish();
}

/// Replaces `fst_types/fst_type_comparison.rs`, `memory/arc_storage.rs`,
/// `memory_layout/smallvec_arcs.rs`, `cache/prefetching.rs`: a full traversal (sum of
/// arc weights) of one machine in each storage layout, and with software prefetching.
pub fn storage(c: &mut Criterion) {
    let mut g = c.benchmark_group("storage");
    let vector = inputs::random(20_000, 4, 20, 0, false, 32, trop);
    let constant = ConstFst::from_fst(&vector).unwrap();
    let csr = CsrFst::from_fst(&vector).unwrap();
    fn traverse<F: Fst<TropicalWeight>>(f: &F) -> f32 {
        let mut total = 0.0f32;
        for s in f.states() {
            for a in f.arcs(s) {
                total += *a.weight.value();
            }
        }
        total
    }
    g.bench_function("traverse/vector/20000", |b| {
        b.iter(|| traverse(black_box(&vector)))
    });
    g.bench_function("traverse/const/20000", |b| {
        b.iter(|| traverse(black_box(&constant)))
    });
    g.bench_function("traverse/csr/20000", |b| {
        b.iter(|| traverse(black_box(&csr)))
    });
    g.bench_function("convert/const/20000", |b| {
        b.iter(|| ConstFst::from_fst(&vector).unwrap())
    });
    g.bench_function("convert/csr/20000", |b| {
        b.iter(|| CsrFst::from_fst(&vector).unwrap())
    });
    let weights: Vec<f32> = vector
        .states()
        .flat_map(|s| vector.arcs(s).map(|a| *a.weight.value()))
        .collect();
    g.bench_function("prefetch-sequential-sum/80000", |b| {
        b.iter(|| {
            let mut total = 0.0f32;
            for chunk in (0..weights.len()).step_by(256) {
                prefetch_sequential(&weights, chunk + 256, 256);
                total += weights[chunk..(chunk + 256).min(weights.len())]
                    .iter()
                    .sum::<f32>();
            }
            total
        })
    });
    g.finish();
}

/// Replaces `cache/state_reordering.rs`: reordering states for locality, and a traversal
/// before and after.
pub fn locality(c: &mut Criterion) {
    let mut g = c.benchmark_group("locality");
    let fst = inputs::random(20_000, 4, 20, 0, false, 33, trop);
    g.bench_function("reorder_for_locality/20000", |b| {
        b.iter(|| reorder_for_locality(&fst))
    });
    g.bench_function("state_sort-bfs/20000", |b| {
        b.iter(|| state_sort(&fst, StateSortType::BreadthFirst).unwrap())
    });
    g.finish();
}

/// Replaces `hashing/hashmap_comparison.rs`, which timed only `std::collections::HashMap`:
/// the state-pair table of composition (keys `(q1, q2, filter state)`), with the hasher
/// the library uses (`FxHashMap`) and the standard one, on the pairs a composition of two
/// random machines visits.
pub fn hashing(c: &mut Criterion) {
    let mut g = c.benchmark_group("hashing");
    let mut rng = inputs::SplitMix64::new(34);
    let keys: Vec<(u32, u32, u8)> = (0..100_000)
        .map(|_| {
            (
                rng.below(5000) as u32,
                rng.below(5000) as u32,
                (rng.below(3)) as u8,
            )
        })
        .collect();
    g.bench_function("state-table/fx/100000", |b| {
        b.iter(|| {
            let mut m: FxHashMap<(u32, u32, u8), u32> = FxHashMap::default();
            for (i, k) in keys.iter().enumerate() {
                m.entry(*k).or_insert(i as u32);
            }
            m.len()
        })
    });
    g.bench_function("state-table/std/100000", |b| {
        b.iter(|| {
            let mut m: HashMap<(u32, u32, u8), u32> = HashMap::new();
            for (i, k) in keys.iter().enumerate() {
                m.entry(*k).or_insert(i as u32);
            }
            m.len()
        })
    });
    g.finish();
}

/// The machine with every output label redrawn from `1..=labels`, or epsilon with
/// probability `epsilon_per_mille / 1000`, by a [`inputs::SplitMix64`] seeded with `seed`.
fn with_drawn_outputs(
    mut fst: VectorFst<TropicalWeight>,
    labels: u32,
    epsilon_per_mille: u32,
    seed: u64,
) -> VectorFst<TropicalWeight> {
    let mut rng = inputs::SplitMix64::new(seed);
    for s in 0..fst.num_states() as StateId {
        let arcs: Vec<_> = fst.arcs(s).collect();
        fst.delete_arcs(s);
        for a in arcs {
            let o = rng.label(labels, epsilon_per_mille);
            fst.add_arc(s, Arc::new(a.ilabel, o, a.weight, a.nextstate));
        }
    }
    fst
}

/// Replaces `core/difference.rs`, `core/intersect.rs`, `core/projection.rs`,
/// `core/synchronize.rs`, `core/sorting.rs`, `core/closure_ops.rs`, `core/concat.rs`,
/// `core/union.rs`, `core/reverse.rs` (union, concat, closure, reverse and arc sort are in
/// the `rational` and `structure` groups of `main.rs`).
pub fn more_structure(c: &mut Criterion) {
    let mut g = c.benchmark_group("structure");
    let a = inputs::lexicon(1000, 8, 10, 35, trop);
    let b = inputs::lexicon(1000, 8, 10, 36, |_| TropicalWeight::one());
    let a_det: VectorFst<TropicalWeight> = determinize(&a).unwrap();
    let b_det: VectorFst<TropicalWeight> = determinize(&b).unwrap();
    g.bench_function("intersect/lexicon-1000", |bench| {
        bench.iter(|| intersect::<_, _, _, VectorFst<_>>(&a_det, &b_det).unwrap())
    });
    g.bench_function("difference/lexicon-1000", |bench| {
        bench.iter(|| difference::<_, _, _, VectorFst<_>>(&a_det, &b_det).unwrap())
    });
    let t = inputs::random(5000, 4, 20, 100, false, 37, trop);
    g.bench_function("project_input/5000", |bench| {
        bench.iter(|| project::<_, _, VectorFst<_>>(&t, ProjectTape::Input).unwrap())
    });
    // synchronization is defined for transducers of bounded delay (every cycle reads as many
    // input as output symbols); `t` is cyclic with epsilons on each tape, so its delay is
    // unbounded and synchronize refuses it. This transducer is the lexicon with its output
    // tape redrawn, a quarter of it epsilon: acyclic, so its delay is at most the word
    // length, and every path buffers symbols
    let delayed = with_drawn_outputs(inputs::lexicon(2000, 8, 20, 41, trop), 20, 250, 42);
    g.bench_function("synchronize/delayed-lexicon-2000", |bench| {
        bench.iter(|| synchronize::<_, _, VectorFst<_>>(&delayed).unwrap())
    });
    g.bench_function("state_sort-dfs/5000", |bench| {
        bench.iter(|| state_sort(&t, StateSortType::DepthFirst).unwrap())
    });
    g.finish();
}

/// Replaces `optimization/*.rs`, `algorithms/hopcroft_minimization.rs`,
/// `algorithms/acyclic_shortest_path.rs`: weight pushing, pruning, Hopcroft
/// minimization, the acyclic shortest distance, and the determinize-then-minimize
/// pipeline (`optimization/optimization.rs`). Connect and epsilon removal are in
/// `main.rs`.
pub fn optimization(c: &mut Criterion) {
    let mut g = c.benchmark_group("optimization");
    let lex = inputs::lexicon(2000, 8, 26, 38, trop);
    let det: VectorFst<TropicalWeight> = determinize(&lex).unwrap();
    g.bench_function("push_weights/lexicon-2000", |b| {
        b.iter(|| push_weights::<_, _, VectorFst<_>>(&det).unwrap())
    });
    g.bench_function("minimize_hopcroft/lexicon-2000", |b| {
        b.iter(|| minimize_hopcroft::<_, _, VectorFst<_>>(&det).unwrap())
    });
    g.bench_function("determinize-minimize/lexicon-2000", |b| {
        b.iter(|| {
            let d: VectorFst<TropicalWeight> = determinize(&lex).unwrap();
            minimize::<_, _, VectorFst<_>>(&d).unwrap()
        })
    });
    let lat = inputs::lattice(30, 10, 10, 39, trop);
    let config = PruneConfig {
        weight_threshold: Some(TropicalWeight::new(4.0)),
        ..PruneConfig::default()
    };
    g.bench_function("prune/lattice-30x10", |b| {
        b.iter(|| prune::<_, _, VectorFst<_>>(&lat, config.clone()).unwrap())
    });
    g.bench_function("shortest_distance_acyclic/lattice-30x10", |b| {
        b.iter(|| arcweight::algorithms::shortest_distance_acyclic(&lat).unwrap())
    });
    g.finish();
}

/// Replaces `parallel/*.rs` and `algorithms/parallel_composition.rs`: the parallel
/// algorithm variants on the same inputs as their sequential counterparts in `main.rs`,
/// and the Rayon arc transform.
pub fn parallel(c: &mut Criterion) {
    #[cfg(feature = "parallel")]
    {
        use arcweight::algorithms::ComposeOptions;
        use arcweight::algorithms::compose::SequenceFilter;
        use arcweight::algorithms::parallel::{
            compose_parallel, determinize_parallel, minimize_parallel, shortest_distance_parallel,
        };
        use arcweight::optimization::simd_ops::vectorized_arcs::parallel_transform;

        let mut g = c.benchmark_group("parallel");
        let a = inputs::random(1000, 4, 20, 0, false, 1, trop);
        let b = inputs::random(1000, 4, 20, 0, false, 2, trop);
        g.bench_function("compose/random-no-eps/1000", |bench| {
            bench.iter(|| {
                compose_parallel::<_, _, _, VectorFst<_>, _>(
                    &a,
                    &b,
                    SequenceFilter::default(),
                    &ComposeOptions::default(),
                )
                .unwrap()
            })
        });
        let lex = inputs::lexicon(2000, 8, 26, 6, trop);
        g.bench_function("determinize/lexicon/2000", |bench| {
            bench.iter(|| determinize_parallel::<_, _, VectorFst<_>>(&lex).unwrap())
        });
        let det: VectorFst<TropicalWeight> = determinize(&lex).unwrap();
        g.bench_function("minimize/lexicon/2000", |bench| {
            bench.iter(|| minimize_parallel::<_, _, VectorFst<_>>(&det).unwrap())
        });
        let cyclic = inputs::random(5000, 4, 20, 0, true, 8, trop);
        g.bench_function("shortest_distance/random-tropical/5000", |bench| {
            bench.iter(|| shortest_distance_parallel(&cyclic).unwrap())
        });
        let arcs: Vec<Arc<TropicalWeight>> = cyclic
            .states()
            .flat_map(|s| cyclic.arcs(s).collect::<Vec<_>>())
            .collect();
        g.bench_function("arc-transform/20000", |bench| {
            bench.iter_batched(
                || arcs.clone(),
                |v| {
                    parallel_transform(v, |a| {
                        Arc::new(
                            a.ilabel,
                            a.olabel,
                            a.weight.times(&TropicalWeight::new(1.0)),
                            a.nextstate,
                        )
                    })
                },
                BatchSize::LargeInput,
            )
        });
        g.finish();
    }
    #[cfg(not(feature = "parallel"))]
    let _ = c;
}

/// Replaces `semirings/semiring_operations.rs` and `simd/weight_operations.rs`: plus
/// and times over 4096-element weight vectors, scalar per semiring and with the SIMD
/// kernels (tropical and log).
pub fn semirings(c: &mut Criterion) {
    use arcweight::optimization::SimdOps;
    let mut g = c.benchmark_group("semiring");
    let mut rng = inputs::SplitMix64::new(40);
    let n = 4096;
    let xs: Vec<f32> = (0..n).map(|_| rng.weight()).collect();
    let ys: Vec<f32> = (0..n).map(|_| rng.weight()).collect();
    macro_rules! scalar {
        ($name:literal, $ty:ty, $conv:expr) => {{
            let a: Vec<$ty> = xs.iter().map(|&x| $conv(x)).collect();
            let b: Vec<$ty> = ys.iter().map(|&y| $conv(y)).collect();
            g.bench_function(concat!("plus/", $name, "/4096"), |bench| {
                bench.iter(|| a.iter().zip(&b).map(|(x, y)| x.plus(y)).collect::<Vec<_>>())
            });
            g.bench_function(concat!("times/", $name, "/4096"), |bench| {
                bench.iter(|| {
                    a.iter()
                        .zip(&b)
                        .map(|(x, y)| x.times(y))
                        .collect::<Vec<_>>()
                })
            });
        }};
    }
    scalar!("tropical", TropicalWeight, TropicalWeight::new);
    scalar!("log", LogWeight, |x: f32| LogWeight::new(f64::from(x)));
    scalar!("probability", ProbabilityWeight, |x: f32| {
        ProbabilityWeight::new(f64::from(x) / 4.0)
    });
    scalar!("real", RealWeight, |x: f32| RealWeight::new(f64::from(x)));
    scalar!("boolean", BooleanWeight, |x: f32| BooleanWeight::new(
        x > 2.0
    ));
    scalar!("integer", IntegerWeight, |x: f32| IntegerWeight::new(
        x as i64
    ));
    scalar!("min", MinWeight, MinWeight::new);
    scalar!("max", MaxWeight, MaxWeight::new);
    let ta: Vec<TropicalWeight> = xs.iter().map(|&x| TropicalWeight::new(x)).collect();
    let tb: Vec<TropicalWeight> = ys.iter().map(|&x| TropicalWeight::new(x)).collect();
    g.bench_function("plus/tropical-simd/4096", |bench| {
        bench.iter(|| {
            let mut out = vec![TropicalWeight::zero(); n];
            TropicalWeight::simd_plus(&ta, &tb, &mut out);
            out
        })
    });
    let la: Vec<LogWeight> = xs.iter().map(|&x| LogWeight::new(f64::from(x))).collect();
    let lb: Vec<LogWeight> = ys.iter().map(|&x| LogWeight::new(f64::from(x))).collect();
    g.bench_function("plus/log-simd/4096", |bench| {
        bench.iter(|| {
            let mut out = vec![LogWeight::zero(); n];
            LogWeight::simd_plus(&la, &lb, &mut out);
            out
        })
    });
    g.finish();
}

/// Replaces `semirings/semiring_fst_ops.rs`: one algorithm (shortest distance) on one
/// lattice in each semiring that supports it.
pub fn semiring_algorithms(c: &mut Criterion) {
    let mut g = c.benchmark_group("semiring-shortest_distance");
    macro_rules! sd {
        ($name:literal, $conv:expr) => {{
            let lat = inputs::lattice(30, 10, 10, 41, $conv);
            g.bench_function(concat!($name, "/lattice-30x10"), |b| {
                b.iter(|| shortest_distance(&lat).unwrap())
            });
        }};
    }
    sd!("tropical", TropicalWeight::new);
    sd!("log", |x: f32| LogWeight::new(f64::from(x)));
    sd!("probability", |x: f32| ProbabilityWeight::new(
        f64::from(x) / 64.0
    ));
    sd!("real", |x: f32| RealWeight::new(f64::from(x) / 64.0));
    sd!("boolean", |x: f32| BooleanWeight::new(x < 3.0));
    sd!("min", MinWeight::new);
    sd!("max", MaxWeight::new);
    g.finish();
}

/// Replaces `io/serialization.rs`, `io/deserialization.rs`, `io/binary_format.rs`,
/// `serialization/rkyv_zerocopy.rs` (OpenFst binary is in `main.rs`): ArcWeight's serde
/// binary format, the text format, and rkyv archives (serialize, validated access,
/// deserialize).
pub fn formats(c: &mut Criterion) {
    let mut g = c.benchmark_group("io");
    let fst = inputs::random(5000, 4, 20, 0, false, 14, trop);
    #[cfg(feature = "serde")]
    {
        let mut bin = Vec::new();
        write_binary(&fst, &mut bin).unwrap();
        g.bench_function("write_binary/5000", |b| {
            b.iter(|| {
                let mut out = Vec::with_capacity(bin.len());
                write_binary(&fst, &mut out).unwrap();
                out
            })
        });
        g.bench_function("read_binary/5000", |b| {
            b.iter(|| {
                let f: VectorFst<TropicalWeight> = read_binary(&mut black_box(&bin[..])).unwrap();
                f
            })
        });
    }
    let mut text = Vec::new();
    write_text(&fst, &mut text, None, None).unwrap();
    g.bench_function("write_text/5000", |b| {
        b.iter(|| {
            let mut out = Vec::with_capacity(text.len());
            write_text(&fst, &mut out, None, None).unwrap();
            out
        })
    });
    g.bench_function("read_text/5000", |b| {
        b.iter(|| {
            let f: VectorFst<TropicalWeight> =
                read_text(&mut black_box(&text[..]), None, None).unwrap();
            f
        })
    });
    #[cfg(feature = "zero-copy")]
    {
        use arcweight::io::{
            access_archived_tropical_fst, deserialize_tropical_fst, serialize_tropical_fst,
        };
        let archive = serialize_tropical_fst(&fst).unwrap();
        g.bench_function("rkyv-serialize/5000", |b| {
            b.iter(|| serialize_tropical_fst(&fst).unwrap())
        });
        g.bench_function("rkyv-access/5000", |b| {
            b.iter(|| {
                access_archived_tropical_fst(black_box(&archive))
                    .unwrap()
                    .states
                    .len()
            })
        });
        g.bench_function("rkyv-deserialize/5000", |b| {
            b.iter(|| deserialize_tropical_fst(black_box(&archive)).unwrap())
        });
    }
    g.finish();
}
