//! Compares ArcWeight with rustfst on the seeded inputs of the benchmark suite.
//!
//! For each task the program builds the same input in both libraries, checks that the
//! results agree in number of states and arcs (a disagreement is printed, never hidden,
//! because a faster wrong answer is not a result), and reports the median wall-clock time
//! of `REPS` runs. Output is one tab-separated line per task. Run with
//!
//! ```text
//! cd bench-compare && cargo run --release
//! ```
//!
//! OpenFst numbers come from `openfst_bench.py` (pynini), on the same inputs.

use std::time::{Duration, Instant};

use arcweight::Semiring as _;
use arcweight::prelude as aw;
use arcweight::prelude::Fst as _;
use rustfst::Semiring as _;
use rustfst::prelude as rf;
use rustfst::prelude::{CoreFst as _, ExpandedFst as _, MutableFst as _};

#[path = "../../benches/suite/inputs.rs"]
mod inputs;

const REPS: usize = 7;

fn trop(w: f32) -> aw::TropicalWeight {
    aw::TropicalWeight::new(w)
}

fn to_rustfst(f: &aw::VectorFst<aw::TropicalWeight>) -> rf::VectorFst<rf::TropicalWeight> {
    let mut out = rf::VectorFst::<rf::TropicalWeight>::new();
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
            out.add_tr(
                s,
                rf::Tr::new(
                    a.ilabel,
                    a.olabel,
                    rf::TropicalWeight::new(*a.weight.value()),
                    a.nextstate,
                ),
            )
            .unwrap();
        }
    }
    out
}

/// rustfst composition without its default trimming, so that all three libraries
/// return the same untrimmed machine (ArcWeight's `compose` and OpenFst's
/// `compose(..., connect=False)` do not trim).
type Vf = rf::VectorFst<rf::TropicalWeight>;

fn rf_compose(
    a: &rf::VectorFst<rf::TropicalWeight>,
    b: &rf::VectorFst<rf::TropicalWeight>,
) -> rf::VectorFst<rf::TropicalWeight> {
    let config = rustfst::algorithms::compose::ComposeConfig {
        connect: false,
        ..Default::default()
    };
    rustfst::algorithms::compose::compose_with_config::<_, Vf, Vf, _, _, Vf>(a, b, config).unwrap()
}

fn median<T>(mut f: impl FnMut() -> T) -> (Duration, T) {
    let mut times = Vec::with_capacity(REPS);
    let mut last = None;
    for _ in 0..REPS {
        let t0 = Instant::now();
        let r = std::hint::black_box(f());
        times.push(t0.elapsed());
        last = Some(r);
    }
    times.sort();
    (times[REPS / 2], last.unwrap())
}

fn report(
    task: &str,
    aw_t: Duration,
    aw_size: (usize, usize),
    rf_t: Duration,
    rf_size: (usize, usize),
) {
    let agree = if aw_size == rf_size {
        "agree"
    } else {
        "DIFFER"
    };
    println!(
        "{task}\tarcweight {:.3} ms {:?}\trustfst {:.3} ms {:?}\t{agree}",
        aw_t.as_secs_f64() * 1e3,
        aw_size,
        rf_t.as_secs_f64() * 1e3,
        rf_size
    );
}

fn aw_size(f: &aw::VectorFst<aw::TropicalWeight>) -> (usize, usize) {
    (f.num_states(), f.num_arcs_total())
}

fn rf_size(f: &rf::VectorFst<rf::TropicalWeight>) -> (usize, usize) {
    (
        f.num_states(),
        (0..f.num_states() as u32)
            .map(|s| f.num_trs(s).unwrap())
            .sum(),
    )
}

fn main() {
    inputs::check_generator();
    println!("task\tarcweight\trustfst\tresult sizes (states, arcs)");

    // composition of two random transducers without epsilons, both arc-sorted
    for n in [200usize, 1000] {
        let mut a = inputs::random(n, 4, 20, 0, false, 1, trop);
        let b = inputs::random(n, 4, 20, 0, false, 2, trop);
        aw::arc_sort(&mut a, aw::ArcSortType::ByOutput).unwrap();
        let (ta, ra) =
            median(|| arcweight::algorithms::compose::<_, _, _, aw::VectorFst<_>>(&a, &b).unwrap());
        let (mut ra_, rb_) = (to_rustfst(&a), to_rustfst(&b));
        rustfst::algorithms::tr_sort(&mut ra_, rustfst::algorithms::tr_compares::OLabelCompare {});
        let mut rb_sorted = rb_.clone();
        rustfst::algorithms::tr_sort(
            &mut rb_sorted,
            rustfst::algorithms::tr_compares::ILabelCompare {},
        );
        let (tr, rr): (_, rf::VectorFst<_>) = median(|| rf_compose(&ra_, &rb_sorted));
        report(
            &format!("compose/random-no-eps/{n}"),
            ta,
            aw_size(&ra),
            tr,
            rf_size(&rr),
        );
    }

    // composition with 20% epsilons on both tapes (where filters matter)
    let a = inputs::random(300, 3, 10, 200, false, 21, trop);
    let b = inputs::random(300, 3, 10, 200, false, 22, trop);
    let (ta, ra) =
        median(|| arcweight::algorithms::compose::<_, _, _, aw::VectorFst<_>>(&a, &b).unwrap());
    let (ra_, mut rb_) = (to_rustfst(&a), to_rustfst(&b));
    rustfst::algorithms::tr_sort(&mut rb_, rustfst::algorithms::tr_compares::ILabelCompare {});
    let (tr, rr): (_, rf::VectorFst<_>) = median(|| rf_compose(&ra_, &rb_));
    report(
        "compose/random-20pct-eps/300",
        ta,
        aw_size(&ra),
        tr,
        rf_size(&rr),
    );

    // determinization of a lexicon trie
    let lex = inputs::lexicon(2000, 8, 26, 6, trop);
    let (ta, ra) = median(|| aw::determinize::<_, _, aw::VectorFst<_>>(&lex).unwrap());
    let rlex = to_rustfst(&lex);
    let (tr, rr): (_, rf::VectorFst<_>) =
        median(|| rustfst::algorithms::determinize::determinize(&rlex).unwrap());
    report(
        "determinize/lexicon/2000",
        ta,
        aw_size(&ra),
        tr,
        rf_size(&rr),
    );

    // shortest distance on a cyclic tropical machine
    let cyc = inputs::random(5000, 4, 20, 0, true, 8, trop);
    let (ta, da) = median(|| aw::shortest_distance(&cyc).unwrap());
    let rcyc = to_rustfst(&cyc);
    let (tr, dr) = median(|| rustfst::algorithms::shortest_distance(&rcyc, false).unwrap());
    let agree = da.len() == dr.len()
        && da
            .iter()
            .zip(&dr)
            .all(|(x, y)| (*x.value() - *y.value()).abs() < 1e-3 || x.value() == y.value());
    println!(
        "shortest_distance/random/5000\tarcweight {:.3} ms\trustfst {:.3} ms\t{}",
        ta.as_secs_f64() * 1e3,
        tr.as_secs_f64() * 1e3,
        if agree { "agree" } else { "DIFFER" }
    );
}
