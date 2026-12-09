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

/// Writes every golden machine back with this crate's OpenFst writer into
/// `out`, one `case_N.fst` per golden file.
fn write_golden_machines(out: &std::path::Path) {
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
        std::fs::write(out.join(format!("{name}.fst")), buf).unwrap();
    }
}

/// Writes this crate's FAR archives of the golden machines into `out`: per
/// arc type, one `sttable` and one `stlist` archive, keyed by file name.
fn write_golden_archives(out: &std::path::Path) {
    use arcweight::io::{OpenFstFarType, read_openfst, write_openfst_far};
    fn one<W: OpenFstWeight>(arc_type: &str, out: &std::path::Path) {
        let dir = golden_dir();
        let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
        let mut names: Vec<&str> = index
            .lines()
            .filter(|n| {
                parse(&std::fs::read_to_string(dir.join(format!("{n}.txt"))).unwrap()).arc_type
                    == arc_type
            })
            .collect();
        names.sort();
        let machines: Vec<VectorFst<W>> = names
            .iter()
            .map(|n| {
                let bytes = std::fs::read(dir.join(format!("{n}.fst"))).unwrap();
                read_openfst(&mut &bytes[..]).unwrap()
            })
            .collect();
        let entries: Vec<(&str, &VectorFst<W>)> =
            names.iter().copied().zip(machines.iter()).collect();
        for (far_type, tag) in [
            (OpenFstFarType::STTable, "sttable"),
            (OpenFstFarType::STList, "stlist"),
        ] {
            let mut buf = Vec::new();
            write_openfst_far(&entries, far_type, &mut buf).unwrap();
            std::fs::write(out.join(format!("far_{arc_type}_{tag}.far")), buf).unwrap();
        }
    }
    one::<TropicalWeight>("standard", out);
    one::<LogWeight>("log", out);
    one::<LogWeight>("log64", out);
}

/// Writes every golden machine back with this crate's writer into
/// `ARCWEIGHT_OPENFST_OUT` when that variable is set, so that
/// `tests/golden/openfst_files.py --check DIR` can have OpenFst read them.
#[test]
fn writes_files_for_openfst_to_read() {
    let Some(out) = std::env::var_os("ARCWEIGHT_OPENFST_OUT") else {
        return;
    };
    write_golden_machines(std::path::Path::new(&out));
}

/// The Python interpreter that can import OpenFst's bindings (`pywrapfst`,
/// shipped with pynini): `ARCWEIGHT_PYNINI_PYTHON` if set, else `python3`.
/// `None` when that interpreter lacks them, unless `ARCWEIGHT_REQUIRE_OPENFST`
/// is set, which makes their absence a failure.
fn openfst_python() -> Option<std::ffi::OsString> {
    let python = std::env::var_os("ARCWEIGHT_PYNINI_PYTHON").unwrap_or_else(|| "python3".into());
    let ok = std::process::Command::new(&python)
        .args(["-I", "-c", "import pywrapfst"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if ok {
        return Some(python);
    }
    assert!(
        std::env::var_os("ARCWEIGHT_REQUIRE_OPENFST").is_none(),
        "ARCWEIGHT_REQUIRE_OPENFST is set but {python:?} cannot import pywrapfst"
    );
    eprintln!(
        "OpenFst check skipped: {python:?} cannot import pywrapfst \
         (set ARCWEIGHT_PYNINI_PYTHON to an interpreter with pynini)"
    );
    None
}

/// OpenFst itself reads the files and the FAR archives this crate writes:
/// every golden machine written back with [`write_openfst_with_symbols`],
/// and every archive of them in both FAR layouts, read by `pywrapfst` and
/// compared entry by entry with the machine OpenFst wrote
/// (`tests/golden/openfst_files.py --check`, `openfst_far.py --check`).
/// Skips with a printed reason when no interpreter with pynini is found.
#[test]
fn openfst_reads_files_and_archives_this_crate_writes() {
    let Some(python) = openfst_python() else {
        return;
    };
    let out = std::env::temp_dir().join(format!("arcweight-openfst-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    write_golden_machines(&out);
    write_golden_archives(&out);
    let golden = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    for (script, expect) in [
        (
            "openfst_files.py",
            "OpenFst read all 40 files written by arcweight",
        ),
        (
            "openfst_far.py",
            "OpenFst read 6 archives (80 entries, far types stlist sttable) written by arcweight",
        ),
    ] {
        let o = std::process::Command::new(&python)
            .arg("-I")
            .arg(golden.join(script))
            .arg("--check")
            .arg(golden_dir())
            .arg(&out)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&o.stdout);
        assert!(
            o.status.success(),
            "{script} --check failed:\n{stdout}\n{}",
            String::from_utf8_lossy(&o.stderr)
        );
        assert_eq!(stdout.trim(), expect, "{script}");
    }
    // the check is not vacuous: an archive whose entries carry the wrong
    // machines (each name paired with the next machine) fails it
    let mut far = std::fs::read(out.join("far_standard_stlist.far")).unwrap();
    let entries: Vec<(String, VectorFst<TropicalWeight>)> =
        arcweight::io::read_openfst_far(&far).unwrap();
    let rotated: Vec<(&str, &VectorFst<TropicalWeight>)> = (0..entries.len())
        .map(|i| (entries[i].0.as_str(), &entries[(i + 1) % entries.len()].1))
        .collect();
    far.clear();
    arcweight::io::write_openfst_far(&rotated, arcweight::io::OpenFstFarType::STList, &mut far)
        .unwrap();
    std::fs::write(out.join("far_standard_stlist.far"), far).unwrap();
    let o = std::process::Command::new(&python)
        .arg("-I")
        .arg(golden.join("openfst_far.py"))
        .arg("--check")
        .arg(golden_dir())
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        !o.status.success(),
        "a wrong archive passed the OpenFst check"
    );
    std::fs::remove_dir_all(&out).unwrap();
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

// ------------------------------------------------ round trips (item 4)

use crate::machines::{Bridge, GenParams, cyclic_spec};
use proptest::prelude::*;

/// Whether two machines are identical: start, final weights, and every
/// state's arcs in order.
fn identical<W: Semiring, A: Fst<W>, B: Fst<W>>(a: &A, b: &B) -> std::result::Result<(), String> {
    if a.num_states() != b.num_states() || a.start() != b.start() {
        return Err(format!(
            "states {} / {}, start {:?} / {:?}",
            a.num_states(),
            b.num_states(),
            a.start(),
            b.start()
        ));
    }
    for q in 0..a.num_states() as StateId {
        if a.final_weight(q) != b.final_weight(q) {
            return Err(format!(
                "final weight of {q}: {:?} / {:?}",
                a.final_weight(q),
                b.final_weight(q)
            ));
        }
        let x: Vec<_> = a.arcs(q).collect();
        let y: Vec<_> = b.arcs(q).collect();
        if x != y {
            return Err(format!("arcs of {q}: {x:?} / {y:?}"));
        }
    }
    Ok(())
}

fn copy_into<W: Semiring, F: Fst<W>, M: MutableFst<W>>(f: &F, mut out: M) -> M {
    for _ in 0..f.num_states() {
        out.add_state();
    }
    if let Some(s) = f.start() {
        out.set_start(s);
    }
    for q in 0..f.num_states() as StateId {
        if let Some(w) = f.final_weight(q) {
            out.set_final(q, w.clone());
        }
        for a in f.arcs(q) {
            out.add_arc(q, a);
        }
    }
    out
}

fn text_round_trip<W>(f: &VectorFst<W>) -> std::result::Result<(), String>
where
    W: Semiring + std::str::FromStr,
    W::Err: std::error::Error + Send + Sync + 'static,
{
    let mut buf = Vec::new();
    arcweight::io::write_text(f, &mut buf, None, None).map_err(|e| e.to_string())?;
    let back: VectorFst<W> =
        arcweight::io::read_text(&mut buf.as_slice(), None, None).map_err(|e| e.to_string())?;
    identical(f, &back).map_err(|e| format!("text: {e}\n{}", String::from_utf8_lossy(&buf)))
}

#[cfg(feature = "serde")]
fn binary_round_trip<W>(f: &VectorFst<W>) -> std::result::Result<(), String>
where
    W: Semiring + serde::Serialize + serde::de::DeserializeOwned,
{
    let mut buf = Vec::new();
    arcweight::io::write_binary(f, &mut buf).map_err(|e| e.to_string())?;
    let back: VectorFst<W> =
        arcweight::io::read_binary(&mut buf.as_slice()).map_err(|e| e.to_string())?;
    identical(f, &back).map_err(|e| format!("binary: {e}"))
}

fn formats_params() -> GenParams {
    GenParams {
        max_states: 6,
        max_arcs: 12,
        max_label: 300,
        epsilon_percent: 20,
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn text_and_native_binary_round_trips(spec in cyclic_spec(formats_params())) {
        fn both<W>(spec: &crate::machines::Spec) -> std::result::Result<(), String>
        where
            W: Bridge + std::str::FromStr + serde::Serialize + serde::de::DeserializeOwned,
            W::Err: std::error::Error + Send + Sync + 'static,
        {
            let f = crate::machines::build::<W>(spec);
            text_round_trip(&f)?;
            #[cfg(feature = "serde")]
            binary_round_trip(&f)?;
            Ok(())
        }
        both::<TropicalWeight>(&spec).map_err(TestCaseError::fail)?;
        both::<LogWeight>(&spec).map_err(TestCaseError::fail)?;
        both::<ProbabilityWeight>(&spec).map_err(TestCaseError::fail)?;
        both::<RealWeight>(&spec).map_err(TestCaseError::fail)?;
        both::<IntegerWeight>(&spec).map_err(TestCaseError::fail)?;
        both::<BooleanWeight>(&spec).map_err(TestCaseError::fail)?;
    }

    #[test]
    fn lossless_compactors_round_trip(spec in cyclic_spec(formats_params())) {
        use arcweight::fst::{
            BitPackCompactor, CompactFst, ContextCompactor, DefaultCompactor, DeltaCompactor,
            HuffmanCompactor, LZ4Compactor, VarIntCompactor,
        };
        let f = crate::machines::build::<TropicalWeight>(&spec);
        let check = |name: &str, r: std::result::Result<(), String>| {
            r.map_err(|e| TestCaseError::fail(format!("{name}: {e}")))
        };
        check("default", identical(&f, &copy_into(&f, CompactFst::with_compactor(DefaultCompactor::default()))))?;
        check("from_fst", identical(&f, &CompactFst::<_, DefaultCompactor<_>>::from_fst(&f)))?;
        // labels below 2^9 and states below 2^8 fit the widths
        check("bitpack", identical(&f, &copy_into(&f, CompactFst::with_compactor(BitPackCompactor::new(9, 9, 8)))))?;
        check("delta", identical(&f, &copy_into(&f, CompactFst::with_compactor(DeltaCompactor::default()))))?;
        check("varint", identical(&f, &copy_into(&f, CompactFst::with_compactor(VarIntCompactor::default()))))?;
        check("huffman", identical(&f, &copy_into(&f, CompactFst::with_compactor(HuffmanCompactor::new()))))?;
        check("lz4", identical(&f, &copy_into(&f, CompactFst::with_compactor(LZ4Compactor::new(64, 3)))))?;
        check("context", identical(&f, &copy_into(&f, CompactFst::with_compactor(ContextCompactor::new(4, 0.5)))))?;
        // a compact machine is read back as a vector machine unchanged
        let back: VectorFst<TropicalWeight> = copy_into(&CompactFst::<_, DefaultCompactor<_>>::from_fst(&f), VectorFst::new());
        check("to vector", identical(&f, &back))?;
    }
}

#[cfg(feature = "zero-copy")]
proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn rkyv_round_trips(spec in cyclic_spec(formats_params())) {
        use arcweight::io::{
            access_archived_log_fst, access_archived_tropical_fst, deserialize_log_fst,
            deserialize_tropical_fst, serialize_log_fst, serialize_tropical_fst,
        };
        let t = crate::machines::build::<TropicalWeight>(&spec);
        let bytes = serialize_tropical_fst(&t).map_err(|e| TestCaseError::fail(e.to_string()))?;
        let back = deserialize_tropical_fst(&bytes).map_err(|e| TestCaseError::fail(e.to_string()))?;
        identical(&t, &back).map_err(TestCaseError::fail)?;
        let archived = access_archived_tropical_fst(&bytes).map_err(|e| TestCaseError::fail(e.to_string()))?;
        prop_assert_eq!(archived.states.len(), t.num_states());
        let l = crate::machines::build::<LogWeight>(&spec);
        let bytes = serialize_log_fst(&l).map_err(|e| TestCaseError::fail(e.to_string()))?;
        let back = deserialize_log_fst(&bytes).map_err(|e| TestCaseError::fail(e.to_string()))?;
        identical(&l, &back).map_err(TestCaseError::fail)?;
        let archived = access_archived_log_fst(&bytes).map_err(|e| TestCaseError::fail(e.to_string()))?;
        prop_assert_eq!(archived.states.len(), l.num_states());
        // files, through the path API
        let dir = std::env::temp_dir().join(format!("arcweight-rkyv-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.rkyv");
        arcweight::io::write_tropical_rkyv(&t, &p).map_err(|e| TestCaseError::fail(e.to_string()))?;
        identical(&t, &arcweight::io::read_tropical_rkyv(&p).unwrap()).map_err(TestCaseError::fail)?;
        let p = dir.join("l.rkyv");
        arcweight::io::write_log_rkyv(&l, &p).map_err(|e| TestCaseError::fail(e.to_string()))?;
        identical(&l, &arcweight::io::read_log_rkyv(&p).unwrap()).map_err(TestCaseError::fail)?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn quantized_compactor_keeps_weights_within_half_a_step(
        spec in cyclic_spec(formats_params()),
        weights in prop::collection::vec(0.5f32..50.0, 12),
        levels in 3u32..=1024,
    ) {
        use arcweight::fst::{CompactFst, QuantizationMode, QuantizedCompactor, RunLengthCompactor};
        // the run-length compactor stores single arcs: lossless
        let f = crate::machines::build::<TropicalWeight>(&spec);
        identical(&f, &copy_into(&f, CompactFst::with_compactor(RunLengthCompactor::new(0.1))))
            .map_err(|e| TestCaseError::fail(format!("run length: {e}")))?;
        // arc weights drawn from [0.5, 50); final weights are kept exactly
        let mut g = VectorFst::<TropicalWeight>::new();
        for _ in 0..f.num_states() {
            g.add_state();
        }
        if let Some(s) = f.start() {
            g.set_start(s);
        }
        let mut k = 0;
        for q in 0..f.num_states() as StateId {
            if let Some(w) = f.final_weight(q) {
                g.set_final(q, *w);
            }
            for a in f.arcs(q) {
                g.add_arc(q, Arc::new(a.ilabel, a.olabel, TropicalWeight::new(weights[k % 12]), a.nextstate));
                k += 1;
            }
        }
        let (lo, hi) = (0.5f64, 50.0f64);
        for (mode, log) in [
            (QuantizationMode::Linear { min: lo, max: hi }, false),
            (QuantizationMode::Logarithmic { min: lo, max: hi }, true),
        ] {
            let c = copy_into(&g, CompactFst::with_compactor(QuantizedCompactor::new(mode, levels)));
            let steps = f64::from(levels - 2);
            for q in 0..g.num_states() as StateId {
                prop_assert_eq!(g.final_weight(q), c.final_weight(q));
                let x: Vec<_> = g.arcs(q).collect();
                let y: Vec<_> = c.arcs(q).collect();
                prop_assert_eq!(x.len(), y.len());
                for (a, b) in x.iter().zip(&y) {
                    prop_assert_eq!((a.ilabel, a.olabel, a.nextstate), (b.ilabel, b.olabel, b.nextstate));
                    let (w, v) = (f64::from(*a.weight.value()), f64::from(*b.weight.value()));
                    // half a step, plus the f32 rounding of the stored value
                    if log {
                        let bound = (hi / lo).ln() / (2.0 * steps) + 1e-6;
                        prop_assert!((w.ln() - v.ln()).abs() <= bound, "log: {} -> {}", w, v);
                    } else {
                        let bound = (hi - lo) / (2.0 * steps) + 1e-5 * w;
                        prop_assert!((w - v).abs() <= bound, "linear: {} -> {}", w, v);
                    }
                }
            }
        }
    }
}

/// OpenFst's `const` files (`tests/golden/openfst_const.py` converts every
/// golden machine that has a start state) hold the machines of the
/// listings; an aligned header is refused.
#[test]
fn reads_const_files_written_by_openfst() {
    let dir = golden_dir();
    let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
    let mut seen = 0;
    for name in index.lines() {
        let path = dir.join(format!("{}.fst", name.replace("case_", "const_")));
        let Ok(bytes) = std::fs::read(&path) else {
            continue; // pywrapfst cannot convert a machine without a start state
        };
        let l = parse(&std::fs::read_to_string(dir.join(format!("{name}.txt"))).unwrap());
        match l.arc_type.as_str() {
            "standard" => check_case::<TropicalWeight>(&bytes, &l, |w| *w.value() as f64),
            "log" | "log64" => check_case::<LogWeight>(&bytes, &l, |w| *w.value()),
            t => panic!("unexpected arc type {t}"),
        }
        seen += 1;
        // the same file with the aligned flag set is refused
        let mut aligned = bytes.clone();
        let flags_at = 4 + 4 + 5 + 4 + l.arc_type.len() + 4;
        aligned[flags_at] |= 0x4;
        let r = if l.arc_type == "standard" {
            arcweight::io::read_openfst::<TropicalWeight, VectorFst<TropicalWeight>, _>(
                &mut &aligned[..],
            )
            .map(|_| ())
        } else {
            arcweight::io::read_openfst::<LogWeight, VectorFst<LogWeight>, _>(&mut &aligned[..])
                .map(|_| ())
        };
        assert!(
            matches!(r, Err(Error::Serialization(m)) if m.contains("aligned")),
            "{name}"
        );
    }
    assert_eq!(seen, 37);
}

/// OpenFst's FAR archives (`tests/golden/openfst_far.py`: every golden
/// machine of one arc type, in `sttable` and in `stlist` form) hold the
/// machines of the individual files under their names; archives this crate
/// writes read back the same, and are written to `ARCWEIGHT_OPENFST_OUT`
/// for OpenFst to read when that variable is set.
#[test]
fn reads_and_writes_openfst_far_archives() {
    use arcweight::io::{OpenFstFarType, read_openfst, read_openfst_far, write_openfst_far};
    fn check<W: OpenFstWeight>(arc_type: &str) -> usize {
        let dir = golden_dir();
        let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
        let mut names: Vec<String> = index
            .lines()
            .filter(|n| {
                parse(&std::fs::read_to_string(dir.join(format!("{n}.txt"))).unwrap()).arc_type
                    == arc_type
            })
            .map(str::to_string)
            .collect();
        names.sort();
        let want: Vec<(String, VectorFst<W>)> = names
            .iter()
            .map(|n| {
                let bytes = std::fs::read(dir.join(format!("{n}.fst"))).unwrap();
                (n.clone(), read_openfst(&mut &bytes[..]).unwrap())
            })
            .collect();
        for (far_type, tag) in [
            (OpenFstFarType::STTable, "sttable"),
            (OpenFstFarType::STList, "stlist"),
        ] {
            let bytes = std::fs::read(dir.join(format!("far_{arc_type}_{tag}.far"))).unwrap();
            let got: Vec<(String, VectorFst<W>)> = read_openfst_far(&bytes).unwrap();
            assert_eq!(got.len(), want.len(), "{arc_type} {tag}");
            for ((gk, g), (wk, w)) in got.iter().zip(&want) {
                assert_eq!(gk, wk);
                identical(g, w).unwrap_or_else(|e| panic!("{arc_type} {tag} {gk}: {e}"));
            }
            // this crate's archive of the same entries reads back the same
            let entries: Vec<(&str, &VectorFst<W>)> =
                want.iter().map(|(k, m)| (k.as_str(), m)).collect();
            let mut out = Vec::new();
            write_openfst_far(&entries, far_type, &mut out).unwrap();
            let back: Vec<(String, VectorFst<W>)> = read_openfst_far(&out).unwrap();
            assert_eq!(back.len(), want.len());
            for ((bk, b), (wk, w)) in back.iter().zip(&want) {
                assert_eq!(bk, wk);
                identical(b, w).unwrap();
            }
            if let Ok(d) = std::env::var("ARCWEIGHT_OPENFST_OUT") {
                std::fs::write(
                    PathBuf::from(d).join(format!("far_{arc_type}_{tag}.far")),
                    &out,
                )
                .unwrap();
            }
            // corrupted archives are refused
            let mut bad = bytes.clone();
            bad[0] ^= 1;
            assert!(read_openfst_far::<W, VectorFst<W>>(&bad).is_err());
            assert!(read_openfst_far::<W, VectorFst<W>>(&bytes[..bytes.len() - 3]).is_err());
        }
        // sttable keys must increase
        if want.len() >= 2 {
            let rev = [
                (want[1].0.as_str(), &want[1].1),
                (want[0].0.as_str(), &want[0].1),
            ];
            assert!(write_openfst_far(&rev, OpenFstFarType::STTable, &mut Vec::new()).is_err());
            assert!(write_openfst_far(&rev, OpenFstFarType::STList, &mut Vec::new()).is_ok());
        }
        want.len()
    }
    let n = check::<TropicalWeight>("standard")
        + check::<LogWeight>("log")
        + check::<LogWeight>("log64");
    assert_eq!(n, 40);
}
