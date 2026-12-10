//! Measures, for each parallel entry point, where running it in parallel overtakes
//! running it on one thread, the measurement behind the size thresholds of
//! `arcweight::algorithms::parallel::ParallelFunction`.
//!
//! ```text
//! arcweight-bench-crossover [ROUNDS]
//! ```
//!
//! On inputs of doubling size, three calls are timed in turn (`ROUNDS` rounds, at least 7,
//! default 7, alternating the order): the entry point with its threshold at 0, so that it
//! runs in parallel (`parallel`); the entry point with its threshold at `usize::MAX`, so
//! that it runs the same algorithm on the calling thread, which is what it does below its
//! threshold (`one_thread`); and the library's sequential form of the operation
//! (`sequential`), for reference. Each round is written as one JSON object per line:
//! `function`, `n` (the ladder's parameter), `size` (the size the threshold is compared
//! with, `ParallelFunction::size_measure`), `rep`, `inner` (calls per sample), the three
//! times (seconds per call), `agree` (the parallel and one-thread results are identical)
//! and `agree_sequential` (the sequential form's result is the same machine, distances or
//! arcs, as described by the ladder).
//! A ladder stops once the one-thread call takes longer than `BUDGET` per call, or at the
//! first size whose input a call refuses, written as `{"function", "n", "refused"}` with
//! the error.
//! `compare.py crossover` turns the lines into a table.
//!
//! This is a binary of its own, not a mode of `arcweight-bench-compare`, because the
//! before/after comparison builds that harness against an older ArcWeight, which may lack
//! the thresholds.

use std::fmt::Write as _;
use std::io::Write as _;
use std::rc::Rc;
use std::time::{Duration, Instant};

use arcweight::Semiring as _;
use arcweight::algorithms as aa;
use arcweight::algorithms::parallel::{self as par, ParallelFunction};
use arcweight::prelude as aw;
use arcweight::prelude::Fst as _;
use arcweight::prelude::{One as _, Zero as _};

#[path = "../../../benches/suite/inputs.rs"]
mod inputs;

type AwFst = aw::VectorFst<aw::TropicalWeight>;
type W = aw::TropicalWeight;

/// Longest one-thread call a ladder measures, per call.
const BUDGET: Duration = Duration::from_millis(250);

fn trop(w: f32) -> W {
    aw::TropicalWeight::new(w)
}

fn lexicon(words: usize) -> AwFst {
    inputs::lexicon(words, 8, 26, 6, trop)
}

/// A machine as text, state by state and arc by arc, so that two machines compare equal
/// only when they are identical.
fn dump(f: &AwFst) -> String {
    let mut out = String::new();
    if let Some(s) = f.start() {
        writeln!(out, "start {s}").unwrap();
    }
    for s in f.states() {
        if let Some(w) = f.final_weight(s) {
            writeln!(out, "final {s} {:?}", w.value()).unwrap();
        }
        for a in f.arcs(s) {
            let w = a.weight.value();
            writeln!(
                out,
                "arc {s} {} {} {} {w:?}",
                a.nextstate, a.ilabel, a.olabel
            )
            .unwrap();
        }
    }
    out
}

fn size(f: &AwFst) -> (usize, usize) {
    (f.num_states(), f.num_arcs_total())
}

fn calibrate(call: &mut dyn FnMut() -> Duration) -> u32 {
    let mut k = 1u32;
    loop {
        let total: Duration = (0..k).map(|_| call()).sum();
        if total >= Duration::from_millis(2) || k >= 1 << 20 {
            return k;
        }
        k *= 2;
    }
}

fn clock<R>(call: impl FnOnce() -> R) -> Duration {
    let t0 = Instant::now();
    std::hint::black_box(call());
    t0.elapsed()
}

/// The error of a call, as text, for a ladder that the library refuses to climb.
fn refused<T>(result: arcweight::Result<T>) -> Result<T, String> {
    result.map_err(|e| e.to_string())
}

type Call = Box<dyn FnMut() -> Duration>;

/// One rung of a ladder: the size the threshold is compared with, the three timed calls on
/// one input, and how their results compare.
struct Rung {
    size: usize,
    sequential: Call,
    one_thread: Call,
    parallel: Call,
    agree: bool,
    agree_sequential: bool,
}

/// A ladder: the entry point, its sequential form and input, the ladder's parameters, and
/// how to build a rung (or the library's error when it refuses the input).
struct Ladder {
    function: ParallelFunction,
    against: &'static str,
    sizes: Vec<usize>,
    rung: Box<dyn Fn(usize) -> Result<Rung, String>>,
}

fn doubling(from: usize, to: usize) -> Vec<usize> {
    std::iter::successors(Some(from), |n| Some(n * 2))
        .take_while(|n| *n <= to)
        .collect()
}

/// Calls `f` with the threshold of `function` at `threshold`, then restores the default.
fn with_threshold<R>(function: ParallelFunction, threshold: usize, f: impl FnOnce() -> R) -> R {
    function.set_threshold(threshold);
    let r = f();
    function.reset_threshold();
    r
}

/// The rung of an entry point `entry` against its sequential form `sequential` on `input`:
/// `same` compares the entry point's results exactly, `like` the sequential form's result
/// with the entry point's.
#[allow(clippy::too_many_arguments)]
fn rung<I: 'static, R: 'static, S: 'static>(
    function: ParallelFunction,
    size: usize,
    input: I,
    entry: impl Fn(&I) -> arcweight::Result<R> + 'static,
    sequential: impl Fn(&I) -> arcweight::Result<S> + 'static,
    same: impl Fn(&R, &R) -> bool,
    like: impl Fn(&S, &R) -> bool,
) -> Result<Rung, String> {
    let input = Rc::new(input);
    let entry = Rc::new(entry);
    let one = refused(with_threshold(function, usize::MAX, || entry(&input)))?;
    let many = refused(with_threshold(function, 0, || entry(&input)))?;
    let seq = refused(sequential(&input))?;
    let (agree, agree_sequential) = (same(&one, &many), like(&seq, &many));
    let (i1, e1) = (input.clone(), entry.clone());
    let (i2, e2) = (input.clone(), entry);
    Ok(Rung {
        size,
        sequential: Box::new(move || clock(|| sequential(&input).unwrap())),
        one_thread: Box::new(move || {
            function.set_threshold(usize::MAX);
            let t = clock(|| e1(&i1).unwrap());
            function.reset_threshold();
            t
        }),
        parallel: Box::new(move || {
            function.set_threshold(0);
            let t = clock(|| e2(&i2).unwrap());
            function.reset_threshold();
            t
        }),
        agree,
        agree_sequential,
    })
}

fn same_machine(a: &AwFst, b: &AwFst) -> bool {
    dump(a) == dump(b)
}

fn same_size(a: &AwFst, b: &AwFst) -> bool {
    size(a) == size(b)
}

/// Distances equal, or within 1e-3 where the two sum in different orders.
fn close(a: &[W], b: &[W]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x == y || (*x.value() - *y.value()).abs() <= 1e-3)
}

fn ladders() -> Vec<Ladder> {
    use ParallelFunction as P;
    let twice = |w: &W| w.times(&trop(2.0));
    let arc_sum = |q: u32, f: &AwFst| f.arcs(q).fold(W::zero(), |s, a| s.plus(&a.weight));
    vec![
        Ladder {
            function: P::Compose,
            against: "compose_with with the same filter (SequenceFilter) and options; two random transducers with 20% epsilons, n states each (size 2n)",
            sizes: doubling(8, 1 << 14),
            rung: Box::new(|n| {
                let a = inputs::random(n, 3, 10, 200, false, 21, trop);
                let mut b = inputs::random(n, 3, 10, 200, false, 22, trop);
                refused(aw::arc_sort(&mut b, aw::ArcSortType::ByInput))?;
                let filter = aa::compose::SequenceFilter::default;
                rung(
                    P::Compose,
                    2 * n,
                    (a, b),
                    move |(a, b)| -> arcweight::Result<AwFst> {
                        par::compose_parallel(a, b, filter(), &aa::ComposeOptions::default())
                    },
                    move |(a, b)| -> arcweight::Result<AwFst> {
                        aa::compose_with(a, b, filter(), &aa::ComposeOptions::default())
                    },
                    same_machine,
                    same_machine,
                )
            }),
        },
        Ladder {
            function: P::MapWeights,
            against: "weight_convert with the same map (times 2); a random transducer, n states, 4 arcs each",
            sizes: doubling(64, 1 << 20),
            rung: Box::new(move |n| {
                rung(
                    P::MapWeights,
                    n,
                    inputs::random(n, 4, 20, 0, false, 1, trop),
                    move |f| -> arcweight::Result<AwFst> { par::map_weights_parallel(f, twice) },
                    move |f| -> arcweight::Result<AwFst> { aa::weight_convert(f, twice) },
                    same_machine,
                    same_machine,
                )
            }),
        },
        Ladder {
            function: P::StateMap,
            against: "the same function (the sum of each state's arc weights) in a loop over the states; a random transducer, n states, 4 arcs each",
            sizes: doubling(64, 1 << 20),
            rung: Box::new(move |n| {
                rung(
                    P::StateMap,
                    n,
                    inputs::random(n, 4, 20, 0, false, 1, trop),
                    move |f| Ok(par::parallel_state_map(f, arc_sum)),
                    move |f: &AwFst| Ok(f.states().map(|q| arc_sum(q, f)).collect::<Vec<_>>()),
                    |a, b| a == b,
                    |a, b| a == b,
                )
            }),
        },
        Ladder {
            function: P::CollectArcs,
            against: "collecting every state's arcs in a loop; a random transducer, n states, 4 arcs each",
            sizes: doubling(64, 1 << 20),
            rung: Box::new(|n| {
                rung(
                    P::CollectArcs,
                    n,
                    inputs::random(n, 4, 20, 0, false, 1, trop),
                    |f| Ok(par::collect_arcs_parallel(f)),
                    |f: &AwFst| {
                        Ok(f.states()
                            .map(|s| (s, f.arcs(s).collect::<Vec<_>>()))
                            .collect::<Vec<_>>())
                    },
                    |a, b| a == b,
                    |a, b| a == b,
                )
            }),
        },
        Ladder {
            function: P::RelaxArcs,
            against: "the same relaxation in a loop over the states; the arcs of a random acceptor, n states, 4 arcs each, from the distances of one shortest-distance round",
            sizes: doubling(64, 1 << 20),
            rung: Box::new(|n| {
                let f = inputs::random(n, 4, 20, 0, true, 8, trop);
                let arcs = par::collect_arcs_parallel(&f);
                // the distances after relaxing the start state's arcs once
                let mut d = vec![W::zero(); n];
                d[0] = W::one();
                let d = with_threshold(P::RelaxArcs, usize::MAX, || {
                    par::parallel_relax_arcs(&d, &arcs[..1])
                });
                let relax = |(d, arcs): &(Vec<W>, Vec<(u32, Vec<aw::Arc<W>>)>)| {
                    let mut out = d.clone();
                    for (q, list) in arcs {
                        let dq = &d[*q as usize];
                        if *dq != W::zero() {
                            for a in list {
                                let t = &mut out[a.nextstate as usize];
                                *t = t.plus(&dq.times(&a.weight));
                            }
                        }
                    }
                    Ok(out)
                };
                rung(
                    P::RelaxArcs,
                    n,
                    (d, arcs),
                    |(d, arcs)| Ok(par::parallel_relax_arcs(d, arcs)),
                    relax,
                    |a, b| a == b,
                    |a, b| a == b,
                )
            }),
        },
        Ladder {
            function: P::ShortestDistance,
            against: "shortest_distance; a random cyclic tropical acceptor, n states, 4 arcs each",
            sizes: doubling(64, 1 << 18),
            rung: Box::new(|n| {
                rung(
                    P::ShortestDistance,
                    n,
                    inputs::random(n, 4, 20, 0, true, 8, trop),
                    |f| par::shortest_distance_parallel(f),
                    |f| aa::shortest_distance(f),
                    |a, b| a == b,
                    |a, b| close(a, b),
                )
            }),
        },
        Ladder {
            function: P::DeltaStepping,
            against: "shortest_distance; a random cyclic tropical acceptor, n states, 4 arcs each, bucket width 1",
            sizes: doubling(64, 1 << 18),
            rung: Box::new(|n| {
                rung(
                    P::DeltaStepping,
                    n,
                    inputs::random(n, 4, 20, 0, true, 8, trop),
                    |f| par::delta_stepping_shortest_distance(f, 1.0),
                    |f| aa::shortest_distance(f),
                    |a, b| a == b,
                    |a, b| close(a, b),
                )
            }),
        },
        Ladder {
            function: P::Determinize,
            against: "determinize; a lexicon trie of n words (size: its states)",
            sizes: doubling(16, 1 << 17),
            rung: Box::new(|n| {
                let f = lexicon(n);
                rung(
                    P::Determinize,
                    f.num_states(),
                    f,
                    |f| -> arcweight::Result<AwFst> { par::determinize_parallel(f) },
                    |f| -> arcweight::Result<AwFst> { aa::determinize(f) },
                    same_machine,
                    same_size,
                )
            }),
        },
        Ladder {
            function: P::Minimize,
            against: "minimize_hopcroft; the determinized lexicon trie of n words (size: its states)",
            sizes: doubling(16, 1 << 17),
            rung: Box::new(|n| {
                let f: AwFst = refused(aa::determinize(&lexicon(n)))?;
                rung(
                    P::Minimize,
                    f.num_states(),
                    f,
                    |f| -> arcweight::Result<AwFst> { par::minimize_parallel(f) },
                    |f| -> arcweight::Result<AwFst> { aa::minimize_hopcroft(f) },
                    same_machine,
                    same_size,
                )
            }),
        },
        Ladder {
            function: P::MergeEquivalentStates,
            against: "merge_equivalent_states; the determinized lexicon trie of n words (size: its states)",
            sizes: doubling(16, 1 << 17),
            rung: Box::new(|n| {
                let f: AwFst = refused(aa::determinize(&lexicon(n)))?;
                rung(
                    P::MergeEquivalentStates,
                    f.num_states(),
                    f,
                    |f| -> arcweight::Result<AwFst> { par::merge_equivalent_states_parallel(f) },
                    |f| -> arcweight::Result<AwFst> { aa::merge_equivalent_states(f) },
                    same_machine,
                    same_size,
                )
            }),
        },
    ]
}

fn json_string(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn crossover(rounds: usize) {
    let mut out = std::io::stdout().lock();
    for ladder in ladders() {
        let name = json_string(ladder.function.name());
        writeln!(
            out,
            "{{\"ladder\": {name}, \"sequential_form\": {}, \"size_measure\": {}, \"default_threshold\": {}}}",
            json_string(ladder.against),
            json_string(ladder.function.size_measure()),
            ladder.function.default_threshold()
        )
        .unwrap();
        for n in ladder.sizes {
            let mut rung = match (ladder.rung)(n) {
                Ok(rung) => rung,
                Err(error) => {
                    // the ladder ends where the library refuses its input; the driver
                    // reports the refusal
                    writeln!(
                        out,
                        "{{\"function\": {name}, \"n\": {n}, \"refused\": {}}}",
                        json_string(&error)
                    )
                    .unwrap();
                    break;
                }
            };
            let inner = calibrate(&mut rung.one_thread);
            let mut slowest = Duration::ZERO;
            for rep in 0..rounds {
                let sample = |call: &mut Call| -> Duration {
                    (0..inner).map(|_| call()).sum::<Duration>() / inner
                };
                // rotate the order, so that no call always follows the same one
                let mut times = [Duration::ZERO; 3];
                for k in 0..3 {
                    let which = (rep + k) % 3;
                    times[which] = sample(match which {
                        0 => &mut rung.sequential,
                        1 => &mut rung.one_thread,
                        _ => &mut rung.parallel,
                    });
                }
                let [s, o, p] = times;
                slowest = slowest.max(o);
                writeln!(
                    out,
                    "{{\"function\": {name}, \"n\": {n}, \"size\": {}, \"rep\": {rep}, \"inner\": {inner}, \"sequential\": {}, \"one_thread\": {}, \"parallel\": {}, \"agree\": {}, \"agree_sequential\": {}}}",
                    rung.size,
                    s.as_secs_f64(),
                    o.as_secs_f64(),
                    p.as_secs_f64(),
                    rung.agree,
                    rung.agree_sequential
                )
                .unwrap();
            }
            out.flush().unwrap();
            if slowest > BUDGET {
                break;
            }
        }
    }
}

fn main() {
    inputs::check_generator();
    let args: Vec<String> = std::env::args().collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [_] => crossover(7),
        [_, rounds] => {
            let rounds: usize = rounds.parse().expect("a number of rounds");
            assert!(rounds >= 7, "the crossover needs at least 7 rounds");
            crossover(rounds)
        }
        _ => {
            eprintln!("usage: arcweight-bench-crossover [ROUNDS]");
            std::process::exit(2);
        }
    }
}
