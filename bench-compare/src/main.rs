//! Times ArcWeight and rustfst on the seeded inputs of the benchmark suite, for the
//! interleaved comparison that `compare.py` drives, and measures where each `*_parallel`
//! function overtakes its sequential form.
//!
//! ```text
//! arcweight-bench-compare --worker arcweight|rustfst
//! arcweight-bench-compare --crossover [ROUNDS]
//! ```
//!
//! # Worker
//!
//! A worker prepares the inputs of a task the first time the task is named and then
//! answers commands read one per line from standard input, so that `compare.py` can
//! interleave libraries (one run of each in turn) instead of timing one library's runs
//! back to back. Every answer ends with a line `end`.
//!
//! - `tasks`: one line `task<TAB>name<TAB>check` per task. `check` says what the driver
//!   compares across libraries (see `TASKS`).
//! - `dump TASK`: runs the task once and writes its result: lines `start S`, `final S W`
//!   and `arc S T I O W` for a machine, `dist W` per state for distances. Weights are
//!   tropical costs (`inf` for the zero).
//! - `time TASK K`: runs the task `K` times and writes `seconds T`, the sum of the `K`
//!   timed calls. Only the call is timed: preparing inputs, copying an input that the
//!   library changes in place, and dropping the previous result are not.
//! - `quit`.
//!
//! # Crossover
//!
//! For each `*_parallel` function and its sequential form, on inputs of doubling size, the
//! two are timed alternately (`ROUNDS` rounds, at least 7, default 7), and each round is
//! written as one JSON object per line: `function`, `n`, `rep`, `inner` (calls per sample),
//! `sequential` and `parallel` (seconds per call), `agree` (the two results are the same).
//! A ladder stops once the sequential form takes longer than `BUDGET` per call, or at the
//! first size whose input either form refuses, written as `{"function", "n", "refused"}`
//! with the error.
//! `compare.py crossover` turns the lines into a table.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::io::{BufRead as _, Write as _};
use std::rc::Rc;
use std::time::{Duration, Instant};

use arcweight::Semiring as _;
use arcweight::algorithms::parallel as par;
use arcweight::prelude as aw;
use arcweight::prelude::Fst as _;
use rustfst::Semiring as _;
use rustfst::prelude as rf;
use rustfst::prelude::{CoreFst as _, ExpandedFst as _, MutableFst as _};

#[path = "../../benches/suite/inputs.rs"]
mod inputs;

type AwFst = aw::VectorFst<aw::TropicalWeight>;
type RfFst = rf::VectorFst<rf::TropicalWeight>;

/// The tasks and what the driver checks for each.
///
/// - `machine`: the same number of states and arcs and the same weighted relation;
/// - `relation`: the same weighted relation (the libraries may build machines of
///   different sizes for it);
/// - `best`: the same best cost (which of several equally cheap paths is returned is
///   each library's choice);
/// - `distances`: the same distance for every state.
const TASKS: &[(&str, &str)] = &[
    ("compose/random-no-eps/200", "machine"),
    ("compose/random-no-eps/1000", "machine"),
    ("compose/random-20pct-eps/300", "machine"),
    ("determinize/lexicon/2000", "machine"),
    ("determinize/lexicon/50000", "machine"),
    ("minimize/lexicon/2000", "relation"),
    ("minimize/lexicon/50000", "relation"),
    ("remove_epsilons/random-20pct-eps/2000", "relation"),
    ("shortest_distance/random/5000", "distances"),
    ("shortest_path/random/5000", "best"),
];

/// Longest sequential call a crossover ladder measures, per call.
const BUDGET: Duration = Duration::from_millis(250);

fn trop(w: f32) -> aw::TropicalWeight {
    aw::TropicalWeight::new(w)
}

fn to_rustfst(f: &AwFst) -> RfFst {
    let mut out = RfFst::new();
    for _ in 0..f.num_states() {
        out.add_state();
    }
    if let Some(s) = f.start() {
        out.set_start(s).unwrap();
    }
    for s in f.states() {
        if let Some(w) = f.final_weight(s) {
            out.set_final(s, rf::TropicalWeight::new(*w.value()))
                .unwrap();
        }
        for a in f.arcs(s) {
            let w = rf::TropicalWeight::new(*a.weight.value());
            out.add_tr(s, rf::Tr::new(a.ilabel, a.olabel, w, a.nextstate))
                .unwrap();
        }
    }
    out
}

/// The inputs of a task, built with the benchmark suite's generators.
enum Input {
    One(AwFst),
    Two(AwFst, AwFst),
}

fn lexicon(words: usize) -> AwFst {
    inputs::lexicon(words, 8, 26, 6, trop)
}

fn input(task: &str) -> Input {
    match task {
        "compose/random-no-eps/200" | "compose/random-no-eps/1000" => {
            let n = if task.ends_with("/200") { 200 } else { 1000 };
            let mut a = inputs::random(n, 4, 20, 0, false, 1, trop);
            let mut b = inputs::random(n, 4, 20, 0, false, 2, trop);
            aw::arc_sort(&mut a, aw::ArcSortType::ByOutput).unwrap();
            aw::arc_sort(&mut b, aw::ArcSortType::ByInput).unwrap();
            Input::Two(a, b)
        }
        "compose/random-20pct-eps/300" => {
            let a = inputs::random(300, 3, 10, 200, false, 21, trop);
            let mut b = inputs::random(300, 3, 10, 200, false, 22, trop);
            aw::arc_sort(&mut b, aw::ArcSortType::ByInput).unwrap();
            Input::Two(a, b)
        }
        "determinize/lexicon/2000" => Input::One(lexicon(2000)),
        "determinize/lexicon/50000" => Input::One(lexicon(50_000)),
        // each library minimizes its own determinization of the lexicon (prepared, not timed)
        "minimize/lexicon/2000" => Input::One(lexicon(2000)),
        "minimize/lexicon/50000" => Input::One(lexicon(50_000)),
        "remove_epsilons/random-20pct-eps/2000" => {
            Input::One(inputs::random(2000, 3, 10, 200, true, 31, trop))
        }
        "shortest_distance/random/5000" | "shortest_path/random/5000" => {
            Input::One(inputs::random(5000, 4, 20, 0, true, 8, trop))
        }
        _ => panic!("unknown task {task:?}"),
    }
}

/// A prepared task: `run` times one call and keeps its result, `dump` writes the result.
struct Job {
    run: Box<dyn FnMut() -> Duration>,
    dump: Box<dyn Fn() -> String>,
}

fn weight_text(w: f32) -> String {
    if w.is_infinite() && w > 0.0 {
        "inf".to_string()
    } else {
        format!("{w}")
    }
}

fn dump_aw(f: &AwFst) -> String {
    let mut out = String::new();
    if let Some(s) = f.start() {
        writeln!(out, "start {s}").unwrap();
    }
    for s in f.states() {
        if let Some(w) = f.final_weight(s) {
            writeln!(out, "final {s} {}", weight_text(*w.value())).unwrap();
        }
        for a in f.arcs(s) {
            let w = weight_text(*a.weight.value());
            writeln!(out, "arc {s} {} {} {} {w}", a.nextstate, a.ilabel, a.olabel).unwrap();
        }
    }
    out
}

fn dump_rf(f: &RfFst) -> String {
    let mut out = String::new();
    if let Some(s) = f.start() {
        writeln!(out, "start {s}").unwrap();
    }
    for s in 0..f.num_states() as u32 {
        if let Some(w) = f.final_weight(s).unwrap() {
            writeln!(out, "final {s} {}", weight_text(*w.value())).unwrap();
        }
        for t in f.get_trs(s).unwrap().iter() {
            let w = weight_text(*t.weight.value());
            writeln!(out, "arc {s} {} {} {} {w}", t.nextstate, t.ilabel, t.olabel).unwrap();
        }
    }
    out
}

fn dump_distances(d: impl Iterator<Item = f32>) -> String {
    d.map(|w| format!("dist {}\n", weight_text(w))).collect()
}

/// A job that calls the library on its input and keeps the result.
fn job<I: 'static, R: 'static>(
    input: I,
    call: impl Fn(&I) -> R + 'static,
    dump: impl Fn(&R) -> String + 'static,
) -> Job {
    let slot = Rc::new(RefCell::new(None::<R>));
    let (run_slot, dump_slot) = (slot.clone(), slot);
    Job {
        run: Box::new(move || {
            let t0 = Instant::now();
            let result = std::hint::black_box(call(&input));
            let elapsed = t0.elapsed();
            // the previous result is dropped here, after the clock has stopped
            *run_slot.borrow_mut() = Some(result);
            elapsed
        }),
        dump: Box::new(move || dump(dump_slot.borrow().as_ref().expect("a dump follows a run"))),
    }
}

/// A job whose library changes its input in place: each call gets a copy, made before
/// the clock starts.
fn in_place_job<I: Clone + 'static>(
    input: I,
    call: impl Fn(&mut I) + 'static,
    dump: impl Fn(&I) -> String + 'static,
) -> Job {
    let slot = Rc::new(RefCell::new(None::<I>));
    let (run_slot, dump_slot) = (slot.clone(), slot);
    Job {
        run: Box::new(move || {
            let mut copy = input.clone();
            let t0 = Instant::now();
            call(std::hint::black_box(&mut copy));
            let elapsed = t0.elapsed();
            *run_slot.borrow_mut() = Some(copy);
            elapsed
        }),
        dump: Box::new(move || dump(dump_slot.borrow().as_ref().expect("a dump follows a run"))),
    }
}

fn arcweight_job(task: &str) -> Job {
    use arcweight::algorithms as aa;
    let family = task.split('/').next().unwrap();
    match (family, input(task)) {
        ("compose", Input::Two(a, b)) => job(
            (a, b),
            |(a, b)| -> AwFst { aa::compose(a, b).unwrap() },
            dump_aw,
        ),
        ("determinize", Input::One(f)) => {
            job(f, |f| -> AwFst { aa::determinize(f).unwrap() }, dump_aw)
        }
        ("minimize", Input::One(f)) => {
            let f: AwFst = aa::determinize(&f).unwrap();
            job(f, |f| -> AwFst { aa::minimize(f).unwrap() }, dump_aw)
        }
        ("remove_epsilons", Input::One(f)) => {
            job(f, |f| -> AwFst { aa::remove_epsilons(f).unwrap() }, dump_aw)
        }
        ("shortest_distance", Input::One(f)) => job(
            f,
            |f| aa::shortest_distance(f).unwrap(),
            |d: &Vec<aw::TropicalWeight>| dump_distances(d.iter().map(|w| *w.value())),
        ),
        ("shortest_path", Input::One(f)) => job(
            f,
            |f| -> AwFst { aa::shortest_path_single(f).unwrap() },
            dump_aw,
        ),
        _ => panic!("no ArcWeight form of {task:?}"),
    }
}

fn rustfst_job(task: &str) -> Job {
    use rustfst::algorithms as ra;
    let family = task.split('/').next().unwrap();
    match (family, input(task)) {
        ("compose", Input::Two(a, b)) => job(
            (to_rustfst(&a), to_rustfst(&b)),
            |(a, b)| -> RfFst {
                // without rustfst's default trimming, so that every library returns the
                // untrimmed machine (ArcWeight's `compose`, OpenFst's `connect=False`)
                let config = ra::compose::ComposeConfig {
                    connect: false,
                    ..Default::default()
                };
                ra::compose::compose_with_config::<_, RfFst, RfFst, _, _, RfFst>(a, b, config)
                    .unwrap()
            },
            dump_rf,
        ),
        ("determinize", Input::One(f)) => job(
            to_rustfst(&f),
            |f| -> RfFst { ra::determinize::determinize(f).unwrap() },
            dump_rf,
        ),
        ("minimize", Input::One(f)) => {
            let f: RfFst = ra::determinize::determinize(&to_rustfst(&f)).unwrap();
            in_place_job(f, |f| ra::minimize(f).unwrap(), dump_rf)
        }
        ("remove_epsilons", Input::One(f)) => in_place_job(
            to_rustfst(&f),
            |f| ra::rm_epsilon::rm_epsilon(f).unwrap(),
            dump_rf,
        ),
        ("shortest_distance", Input::One(f)) => job(
            to_rustfst(&f),
            |f| ra::shortest_distance(f, false).unwrap(),
            |d: &Vec<rf::TropicalWeight>| dump_distances(d.iter().map(|w| *w.value())),
        ),
        ("shortest_path", Input::One(f)) => job(
            to_rustfst(&f),
            |f| -> RfFst { ra::shortest_path(f).unwrap() },
            dump_rf,
        ),
        _ => panic!("no rustfst form of {task:?}"),
    }
}

fn worker(library: &str) {
    let make: fn(&str) -> Job = match library {
        "arcweight" => arcweight_job,
        "rustfst" => rustfst_job,
        other => {
            eprintln!("unknown library {other:?}; expected arcweight or rustfst");
            std::process::exit(2);
        }
    };
    let mut jobs: std::collections::HashMap<String, Job> = std::collections::HashMap::new();
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("a command line");
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["tasks"] => {
                for (name, check) in TASKS {
                    writeln!(out, "task\t{name}\t{check}").unwrap();
                }
            }
            ["dump", task] => {
                let job = jobs.entry(task.to_string()).or_insert_with(|| make(task));
                (job.run)();
                out.write_all((job.dump)().as_bytes()).unwrap();
            }
            ["time", task, k] => {
                let k: u32 = k.parse().expect("a number of calls");
                let job = jobs.entry(task.to_string()).or_insert_with(|| make(task));
                let total: Duration = (0..k).map(|_| (job.run)()).sum();
                writeln!(out, "seconds {}", total.as_secs_f64()).unwrap();
            }
            ["quit"] => return,
            _ => panic!("unknown command {line:?}"),
        }
        writeln!(out, "end").unwrap();
        out.flush().unwrap();
    }
}

/// The number of calls that makes one sample last at least 2 ms.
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

type Call = Box<dyn FnMut() -> Duration>;

/// One rung of a crossover ladder: the timed sequential and parallel calls on one input,
/// and whether their results are the same.
struct Rung {
    sequential: Call,
    parallel: Call,
    agree: bool,
}

/// A crossover ladder: the parallel function, its sequential form and input, the input
/// sizes, and how to build a rung (or the library's error when it refuses the input).
struct Ladder {
    function: &'static str,
    against: &'static str,
    sizes: Vec<usize>,
    rung: Box<dyn Fn(usize) -> Result<Rung, String>>,
}

fn size(f: &AwFst) -> (usize, usize) {
    (f.num_states(), f.num_arcs_total())
}

fn doubling(from: usize, to: usize) -> Vec<usize> {
    std::iter::successors(Some(from), |n| Some(n * 2))
        .take_while(|n| *n <= to)
        .collect()
}

/// The error of a call, as text, for a ladder that the library refuses to climb.
fn refused<T>(result: arcweight::Result<T>) -> Result<T, String> {
    result.map_err(|e| e.to_string())
}

fn ladders() -> Vec<Ladder> {
    use arcweight::algorithms as aa;
    let twice = |w: &aw::TropicalWeight| w.times(&trop(2.0));
    vec![
        Ladder {
            function: "compose_parallel",
            against: "compose_with with the same filter (SequenceFilter) and options; two random transducers with 20% epsilons, n states each",
            sizes: doubling(8, 1 << 14),
            rung: Box::new(|n| {
                let a = Rc::new(inputs::random(n, 3, 10, 200, false, 21, trop));
                let mut b = inputs::random(n, 3, 10, 200, false, 22, trop);
                refused(aw::arc_sort(&mut b, aw::ArcSortType::ByInput))?;
                let b = Rc::new(b);
                let seq = |a: &AwFst, b: &AwFst| -> arcweight::Result<AwFst> {
                    aa::compose_with(
                        a,
                        b,
                        aa::compose::SequenceFilter::default(),
                        &aa::ComposeOptions::default(),
                    )
                };
                let parl = |a: &AwFst, b: &AwFst| -> arcweight::Result<AwFst> {
                    par::compose_parallel(
                        a,
                        b,
                        aa::compose::SequenceFilter::default(),
                        &aa::ComposeOptions::default(),
                    )
                };
                let agree = size(&refused(seq(&a, &b))?) == size(&refused(parl(&a, &b))?);
                let (a2, b2) = (a.clone(), b.clone());
                Ok(Rung {
                    sequential: Box::new(move || clock(|| seq(&a, &b).unwrap())),
                    parallel: Box::new(move || clock(|| parl(&a2, &b2).unwrap())),
                    agree,
                })
            }),
        },
        Ladder {
            function: "map_weights_parallel",
            against: "weight_convert with the same map (times 2); a random transducer, n states, 4 arcs each",
            sizes: doubling(64, 1 << 20),
            rung: Box::new(move |n| {
                let f = Rc::new(inputs::random(n, 4, 20, 0, false, 1, trop));
                let seq =
                    move |f: &AwFst| -> arcweight::Result<AwFst> { aa::weight_convert(f, twice) };
                let parl = move |f: &AwFst| -> arcweight::Result<AwFst> {
                    par::map_weights_parallel(f, twice)
                };
                let agree = dump_aw(&refused(seq(&f))?) == dump_aw(&refused(parl(&f))?);
                let f2 = f.clone();
                Ok(Rung {
                    sequential: Box::new(move || clock(|| seq(&f).unwrap())),
                    parallel: Box::new(move || clock(|| parl(&f2).unwrap())),
                    agree,
                })
            }),
        },
        Ladder {
            function: "collect_arcs_parallel",
            against: "collecting every state's arcs in a loop; a random transducer, n states, 4 arcs each",
            sizes: doubling(64, 1 << 20),
            rung: Box::new(|n| {
                let f = Rc::new(inputs::random(n, 4, 20, 0, false, 1, trop));
                let seq = |f: &AwFst| -> Vec<(u32, Vec<aw::Arc<aw::TropicalWeight>>)> {
                    f.states().map(|s| (s, f.arcs(s).collect())).collect()
                };
                let agree = seq(&f) == par::collect_arcs_parallel(&*f);
                let f2 = f.clone();
                Ok(Rung {
                    sequential: Box::new(move || clock(|| seq(&f))),
                    parallel: Box::new(move || clock(|| par::collect_arcs_parallel(&*f2))),
                    agree,
                })
            }),
        },
        Ladder {
            function: "shortest_distance_parallel",
            against: "shortest_distance; a random cyclic tropical acceptor, n states, 4 arcs each",
            sizes: doubling(64, 1 << 18),
            rung: Box::new(|n| {
                let f = Rc::new(inputs::random(n, 4, 20, 0, true, 8, trop));
                let s = refused(aa::shortest_distance(&*f))?;
                let p = refused(par::shortest_distance_parallel(&*f))?;
                let agree = s.len() == p.len()
                    && s.iter()
                        .zip(&p)
                        .all(|(x, y)| x == y || (*x.value() - *y.value()).abs() <= 1e-3);
                let f2 = f.clone();
                Ok(Rung {
                    sequential: Box::new(move || clock(|| aa::shortest_distance(&*f).unwrap())),
                    parallel: Box::new(move || {
                        clock(|| par::shortest_distance_parallel(&*f2).unwrap())
                    }),
                    agree,
                })
            }),
        },
        Ladder {
            function: "determinize_parallel",
            against: "determinize; a lexicon trie of n words",
            sizes: doubling(16, 1 << 17),
            rung: Box::new(|n| {
                let f = Rc::new(lexicon(n));
                let seq = |f: &AwFst| -> arcweight::Result<AwFst> { aa::determinize(f) };
                let parl = |f: &AwFst| -> arcweight::Result<AwFst> { par::determinize_parallel(f) };
                let agree = size(&refused(seq(&f))?) == size(&refused(parl(&f))?);
                let f2 = f.clone();
                Ok(Rung {
                    sequential: Box::new(move || clock(|| seq(&f).unwrap())),
                    parallel: Box::new(move || clock(|| parl(&f2).unwrap())),
                    agree,
                })
            }),
        },
        Ladder {
            function: "minimize_parallel",
            // the parallel form is Moore's refinement without weight pushing, so its
            // sequential form is the partition refinement minimize_hopcroft, which reaches
            // the same coarsest partition; minimize pushes weights first
            against: "minimize_hopcroft; the determinized lexicon trie of n words",
            sizes: doubling(16, 1 << 17),
            rung: Box::new(|n| {
                let f: AwFst = refused(aa::determinize(&lexicon(n)))?;
                let f = Rc::new(f);
                let seq = |f: &AwFst| -> arcweight::Result<AwFst> { aa::minimize_hopcroft(f) };
                let parl = |f: &AwFst| -> arcweight::Result<AwFst> { par::minimize_parallel(f) };
                let agree = size(&refused(seq(&f))?) == size(&refused(parl(&f))?);
                let f2 = f.clone();
                Ok(Rung {
                    sequential: Box::new(move || clock(|| seq(&f).unwrap())),
                    parallel: Box::new(move || clock(|| parl(&f2).unwrap())),
                    agree,
                })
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
        writeln!(
            out,
            "{{\"ladder\": {}, \"sequential_form\": {}}}",
            json_string(ladder.function),
            json_string(ladder.against)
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
                        "{{\"function\": {}, \"n\": {n}, \"refused\": {}}}",
                        json_string(ladder.function),
                        json_string(&error)
                    )
                    .unwrap();
                    break;
                }
            };
            let inner = calibrate(&mut rung.sequential);
            let mut slowest = Duration::ZERO;
            for rep in 0..rounds {
                let sample = |call: &mut Call| -> Duration {
                    (0..inner).map(|_| call()).sum::<Duration>() / inner
                };
                // alternate which form goes first, so that neither always follows the other
                let (s, p) = if rep % 2 == 0 {
                    let s = sample(&mut rung.sequential);
                    (s, sample(&mut rung.parallel))
                } else {
                    let p = sample(&mut rung.parallel);
                    (sample(&mut rung.sequential), p)
                };
                slowest = slowest.max(s);
                writeln!(
                    out,
                    "{{\"function\": {}, \"n\": {n}, \"rep\": {rep}, \"inner\": {inner}, \"sequential\": {}, \"parallel\": {}, \"agree\": {}}}",
                    json_string(ladder.function),
                    s.as_secs_f64(),
                    p.as_secs_f64(),
                    rung.agree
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
        [_, "--worker", library] => worker(library),
        [_, "--crossover"] => crossover(7),
        [_, "--crossover", rounds] => {
            let rounds: usize = rounds.parse().expect("a number of rounds");
            assert!(rounds >= 7, "the crossover needs at least 7 rounds");
            crossover(rounds)
        }
        _ => {
            eprintln!(
                "usage: arcweight-bench-compare --worker arcweight|rustfst | --crossover [ROUNDS]"
            );
            std::process::exit(2);
        }
    }
}
