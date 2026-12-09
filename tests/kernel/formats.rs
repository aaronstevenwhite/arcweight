//! Round trips through the file formats the crate reads and writes, checked
//! against OpenFst where the format is OpenFst's: the golden files in
//! `tests/golden/openfst/` were written by OpenFst (pynini 2.1.6) with
//! `tests/golden/openfst_files.py`, each with a listing of its contents.

use arcweight::io::{OpenFstWeight, read_openfst_with_symbols, write_openfst_with_symbols};
use arcweight::prelude::*;
use std::path::PathBuf;

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/openfst")
}

/// What OpenFst holds, from the listing.
#[derive(Debug, Default)]
struct Listing {
    arc_type: String,
    start: Option<u32>,
    finals: Vec<(u32, f64)>,
    arcs: Vec<(u32, u32, u32, f64, u32)>,
    isyms: Vec<(u32, String)>,
}

fn parse(text: &str) -> Listing {
    let mut l = Listing::default();
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f[0] {
            "arc_type" => l.arc_type = f[1].to_string(),
            "start" => {
                l.start = f[1]
                    .parse::<i64>()
                    .ok()
                    .filter(|&s| s >= 0)
                    .map(|s| s as u32)
            }
            "final" => l
                .finals
                .push((f[1].parse().unwrap(), f[2].parse().unwrap())),
            "arc" => l.arcs.push((
                f[1].parse().unwrap(),
                f[2].parse().unwrap(),
                f[3].parse().unwrap(),
                f[4].parse().unwrap(),
                f[5].parse().unwrap(),
            )),
            "isym" => l.isyms.push((f[1].parse().unwrap(), f[2].to_string())),
            _ => panic!("unknown listing line {line}"),
        }
    }
    l
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.abs().max(1.0)
}

fn check_case<W: OpenFstWeight>(bytes: &[u8], l: &Listing, value: impl Fn(&W) -> f64) {
    let (f, isyms, osyms): (VectorFst<W>, _, _) =
        read_openfst_with_symbols(&mut &bytes[..]).expect("reads an OpenFst file");
    assert_eq!(f.start(), l.start);
    let finals: Vec<(u32, f64)> = f
        .states()
        .filter_map(|q| f.final_weight(q).map(|w| (q, value(w))))
        .collect();
    assert_eq!(finals.len(), l.finals.len(), "{finals:?} vs {:?}", l.finals);
    for ((q, w), (eq, ew)) in finals.iter().zip(&l.finals) {
        assert!(q == eq && close(*w, *ew), "final {q} {w} vs {eq} {ew}");
    }
    let arcs: Vec<_> = f
        .states()
        .flat_map(|q| f.arcs(q).map(move |a| (q, a)).collect::<Vec<_>>())
        .collect();
    assert_eq!(arcs.len(), l.arcs.len());
    for ((q, a), &(eq, ei, eo, ew, en)) in arcs.iter().zip(&l.arcs) {
        assert_eq!((*q, a.ilabel, a.olabel, a.nextstate), (eq, ei, eo, en));
        assert!(close(value(&a.weight), ew));
    }
    if l.isyms.is_empty() {
        assert!(isyms.is_none() && osyms.is_none());
    } else {
        let t = isyms.as_ref().expect("input symbols");
        let got: Vec<(u32, String)> = t.iter().map(|(k, s)| (k, s.to_string())).collect();
        assert_eq!(got, l.isyms);
        assert_eq!(osyms.as_ref(), Some(t));
    }
    // our writer, then our reader: the same machine and tables
    let mut out = Vec::new();
    write_openfst_with_symbols(&f, isyms.as_ref(), osyms.as_ref(), &mut out).unwrap();
    let (g, i2, o2): (VectorFst<W>, _, _) = read_openfst_with_symbols(&mut &out[..]).unwrap();
    assert_eq!((i2, o2), (isyms, osyms));
    assert_eq!(f.num_states(), g.num_states());
    for q in f.states() {
        assert_eq!(f.final_weight(q), g.final_weight(q));
        assert_eq!(f.arcs(q).collect::<Vec<_>>(), g.arcs(q).collect::<Vec<_>>());
    }
}

#[test]
fn reads_files_written_by_openfst() {
    let dir = golden_dir();
    let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
    let mut seen = 0;
    for name in index.lines() {
        let bytes = std::fs::read(dir.join(format!("{name}.fst"))).unwrap();
        let l = parse(&std::fs::read_to_string(dir.join(format!("{name}.txt"))).unwrap());
        match l.arc_type.as_str() {
            "standard" => check_case::<TropicalWeight>(&bytes, &l, |w| *w.value() as f64),
            "log" | "log64" => check_case::<LogWeight>(&bytes, &l, |w| *w.value()),
            t => panic!("unexpected arc type {t}"),
        }
        // a tropical reader refuses a log file and the other way round
        if l.arc_type == "standard" {
            assert!(
                arcweight::io::read_openfst::<LogWeight, VectorFst<LogWeight>, _>(&mut &bytes[..])
                    .is_err()
            );
        } else {
            assert!(
                arcweight::io::read_openfst::<TropicalWeight, VectorFst<TropicalWeight>, _>(
                    &mut &bytes[..]
                )
                .is_err()
            );
        }
        seen += 1;
    }
    assert_eq!(seen, 40);
}

/// Writes every golden machine back with this crate's writer into
/// `ARCWEIGHT_OPENFST_OUT` when that variable is set, so that
/// `tests/golden/openfst_files.py --check DIR` can have OpenFst read them.
#[test]
fn writes_files_for_openfst_to_read() {
    let Some(out) = std::env::var_os("ARCWEIGHT_OPENFST_OUT") else {
        return;
    };
    let dir = golden_dir();
    let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
    for name in index.lines() {
        let bytes = std::fs::read(dir.join(format!("{name}.fst"))).unwrap();
        let l = parse(&std::fs::read_to_string(dir.join(format!("{name}.txt"))).unwrap());
        let mut buf = Vec::new();
        if l.arc_type == "standard" {
            let (f, i, o): (VectorFst<TropicalWeight>, _, _) =
                read_openfst_with_symbols(&mut &bytes[..]).unwrap();
            write_openfst_with_symbols(&f, i.as_ref(), o.as_ref(), &mut buf).unwrap();
        } else {
            let (f, i, o): (VectorFst<LogWeight>, _, _) =
                read_openfst_with_symbols(&mut &bytes[..]).unwrap();
            write_openfst_with_symbols(&f, i.as_ref(), o.as_ref(), &mut buf).unwrap();
        }
        std::fs::write(PathBuf::from(&out).join(format!("{name}.fst")), buf).unwrap();
    }
}

#[test]
fn kw14_far_round_trip_keeps_machines_without_start_states_and_lists_sorted() {
    use arcweight::io::{FarReader, FarWriter};
    let mut a = VectorFst::<TropicalWeight>::new();
    a.add_state();
    a.add_state();
    a.set_final(1, TropicalWeight::new(2.0));
    a.add_arc(0, Arc::new(1, 2, TropicalWeight::new(0.5), 1)); // no start state
    let mut b = VectorFst::<TropicalWeight>::new();
    b.add_state();
    b.set_start(0);
    b.set_final(0, TropicalWeight::one());
    let mut buf = std::io::Cursor::new(Vec::new());
    let mut w = FarWriter::new(&mut buf);
    for name in ["zeta", "alpha", "mid"] {
        w.add(name, if name == "alpha" { &a } else { &b }).unwrap();
    }
    w.finish().unwrap();
    buf.set_position(0);
    let mut r = FarReader::new(buf).unwrap();
    let names: Vec<String> = r.list().into_iter().cloned().collect();
    assert_eq!(names, vec!["alpha", "mid", "zeta"]);
    let back = r.read("alpha").unwrap().unwrap();
    assert_eq!(back.start(), None);
    assert_eq!(back.num_states(), 2);
    assert_eq!(back.final_weight(1), Some(&TropicalWeight::new(2.0)));
    assert_eq!(r.read("mid").unwrap().unwrap().start(), Some(0));
    assert!(r.read("missing").unwrap().is_none());
}
