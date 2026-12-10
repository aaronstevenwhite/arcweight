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

/// The serde bounds the binary round trip needs, present only with the
/// `serde` feature (KW-38: the test target compiles without it).
#[cfg(feature = "serde")]
trait MaybeSerde: serde::Serialize + serde::de::DeserializeOwned {}
#[cfg(feature = "serde")]
impl<T: serde::Serialize + serde::de::DeserializeOwned> MaybeSerde for T {}
#[cfg(not(feature = "serde"))]
trait MaybeSerde {}
#[cfg(not(feature = "serde"))]
impl<T> MaybeSerde for T {}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn text_and_native_binary_round_trips(spec in cyclic_spec(formats_params())) {
        fn both<W>(spec: &crate::machines::Spec) -> std::result::Result<(), String>
        where
            W: Bridge + std::str::FromStr + MaybeSerde,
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
        // the 64-bit tropical weight, with costs f32 cannot hold: every
        // lossless compactor keeps them
        let w = fine64(&spec);
        check("default64", identical(&w, &copy_into(&w, CompactFst::with_compactor(DefaultCompactor::default()))))?;
        check("delta64", identical(&w, &copy_into(&w, CompactFst::with_compactor(DeltaCompactor::default()))))?;
        check("varint64", identical(&w, &copy_into(&w, CompactFst::with_compactor(VarIntCompactor::default()))))?;
        check("huffman64", identical(&w, &copy_into(&w, CompactFst::with_compactor(HuffmanCompactor::new()))))?;
        check("lz4_64", identical(&w, &copy_into(&w, CompactFst::with_compactor(LZ4Compactor::new(64, 3)))))?;
        check("context64", identical(&w, &copy_into(&w, CompactFst::with_compactor(ContextCompactor::new(4, 0.5)))))?;
        // min64 and max64 likewise
        let m: VectorFst<Min64Weight> = map_weights(&w, |c| c);
        check("min64", identical(&m, &copy_into(&m, CompactFst::with_compactor(VarIntCompactor::default()))))?;
        check("min64 delta", identical(&m, &copy_into(&m, CompactFst::with_compactor(DeltaCompactor::default()))))?;
        let x: VectorFst<Max64Weight> = map_weights(&w, |c| -c);
        check("max64", identical(&x, &copy_into(&x, CompactFst::with_compactor(HuffmanCompactor::new()))))?;
        // and the CSR machine
        let csr = arcweight::fst::CsrFst::from_fst(&w).unwrap();
        check("csr64", identical(&w, &csr))?;
    }
}

/// The spec's machine in `Tropical64Weight`, every cost moved by a part
/// below the `f32` resolution (`1e3 + k * 1e-9`), so that a store that
/// passed costs through `f32` would change them.
fn fine64(spec: &crate::machines::Spec) -> VectorFst<Tropical64Weight> {
    let base = crate::machines::build::<Tropical64Weight>(spec);
    let mut k = 0u32;
    let w: VectorFst<Tropical64Weight> = map_weights(&base, |c| {
        k += 1;
        c + 1e3 + f64::from(k) * 1e-9
    });
    assert!(w.states().all(|q| {
        w.arcs(q)
            .all(|a| f64::from(*a.weight.value() as f32) != *a.weight.value())
    }));
    w
}

/// `f` with every weight `c` (final and arc) replaced by `g(c)`.
fn map_weights<W: Semiring<Value = f64>>(
    f: &VectorFst<Tropical64Weight>,
    mut g: impl FnMut(f64) -> f64,
) -> VectorFst<W> {
    let mut out = VectorFst::new();
    for _ in 0..f.num_states() {
        out.add_state();
    }
    if let Some(s) = f.start() {
        out.set_start(s);
    }
    for q in f.states() {
        if let Some(w) = f.final_weight(q) {
            out.set_final(q, W::new(g(*w.value())));
        }
        for a in f.arcs(q) {
            out.add_arc(
                q,
                Arc::new(
                    a.ilabel,
                    a.olabel,
                    W::new(g(*a.weight.value())),
                    a.nextstate,
                ),
            );
        }
    }
    out
}

#[cfg(feature = "zero-copy")]
#[test]
fn rkyv_file_readers_validate_snapshots_and_direct_mappings() {
    use arcweight::io::rkyv_format::{
        MmapLogFst, MmapTropicalFst, write_log_rkyv, write_tropical_rkyv,
    };

    fn machine<W: Semiring>() -> VectorFst<W> {
        let mut fst = VectorFst::new();
        let start = fst.add_state();
        let end = fst.add_state();
        fst.set_start(start);
        fst.set_final(end, W::one());
        fst.add_arc(start, Arc::new(3, 4, W::one(), end));
        fst
    }

    let dir = temp_dir("rkyv-file-readers");
    let tropical_path = dir.join("tropical.rkyv");
    let log_path = dir.join("log.rkyv");
    let tropical = machine::<TropicalWeight>();
    let log = machine::<LogWeight>();
    write_tropical_rkyv(&tropical, &tropical_path).unwrap();
    write_log_rkyv(&log, &log_path).unwrap();

    let tropical_snapshot = MmapTropicalFst::open(&tropical_path).unwrap();
    let log_snapshot = MmapLogFst::open(&log_path).unwrap();
    {
        // SAFETY: both files are private to this test, and the mappings are
        // dropped before either file is written again.
        let tropical_map = unsafe { MmapTropicalFst::open_mapped(&tropical_path) }.unwrap();
        // SAFETY: as above, the log file is unchanged for this scope.
        let log_map = unsafe { MmapLogFst::open_mapped(&log_path) }.unwrap();
        assert_eq!(tropical_map.start(), Some(0));
        assert_eq!(log_map.num_states(), 2);
        identical(&tropical, &tropical_map.to_vector_fst().unwrap()).unwrap();
        identical(&log, &log_map.to_vector_fst().unwrap()).unwrap();
    }

    std::fs::write(&tropical_path, b"invalid archive").unwrap();
    std::fs::write(&log_path, b"invalid archive").unwrap();
    identical(&tropical, &tropical_snapshot.to_vector_fst().unwrap()).unwrap();
    identical(&log, &log_snapshot.to_vector_fst().unwrap()).unwrap();
    assert!(MmapTropicalFst::open(&tropical_path).is_err());
    assert!(MmapLogFst::open(&log_path).is_err());
    // SAFETY: neither file will change during these attempted mappings.
    unsafe {
        assert!(MmapTropicalFst::open_mapped(&tropical_path).is_err());
        assert!(MmapLogFst::open_mapped(&log_path).is_err());
    }

    std::fs::remove_file(tropical_path).unwrap();
    std::fs::remove_file(log_path).unwrap();
    std::fs::remove_dir(dir).unwrap();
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
        // at an odd address (one past an aligned start): materializing
        // copies to an aligned buffer, zero-copy access reads in place and
        // needs one
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len() + 1);
        aligned.extend_from_slice(&[0]);
        aligned.extend_from_slice(&bytes);
        identical(&t, &deserialize_tropical_fst(&aligned[1..]).map_err(|e| TestCaseError::fail(e.to_string()))?).map_err(TestCaseError::fail)?;
        prop_assert!(access_archived_tropical_fst(&aligned[1..]).is_err());
        let mut at_start = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
        at_start.extend_from_slice(&bytes);
        let archived = access_archived_tropical_fst(&at_start).map_err(|e| TestCaseError::fail(e.to_string()))?;
        prop_assert_eq!(archived.states.len(), t.num_states());
        let l = crate::machines::build::<LogWeight>(&spec);
        let bytes = serialize_log_fst(&l).map_err(|e| TestCaseError::fail(e.to_string()))?;
        let back = deserialize_log_fst(&bytes).map_err(|e| TestCaseError::fail(e.to_string()))?;
        identical(&l, &back).map_err(TestCaseError::fail)?;
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len() + 4);
        aligned.extend_from_slice(&[0; 4]);
        aligned.extend_from_slice(&bytes);
        identical(&l, &deserialize_log_fst(&aligned[4..]).map_err(|e| TestCaseError::fail(e.to_string()))?).map_err(TestCaseError::fail)?;
        prop_assert!(access_archived_log_fst(&aligned[4..]).is_err());
        let mut at_start = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
        at_start.extend_from_slice(&bytes);
        let archived = access_archived_log_fst(&at_start).map_err(|e| TestCaseError::fail(e.to_string()))?;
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
        // tropical64: costs f32 cannot hold survive, at any address and
        // through files; the archive is the log one's layout, holding the
        // same f64 costs
        let w = fine64(&spec);
        let bytes = arcweight::io::serialize_tropical64_fst(&w).map_err(|e| TestCaseError::fail(e.to_string()))?;
        identical(&w, &arcweight::io::deserialize_tropical64_fst(&bytes).unwrap()).map_err(TestCaseError::fail)?;
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len() + 4);
        aligned.extend_from_slice(&[0; 4]);
        aligned.extend_from_slice(&bytes);
        identical(&w, &arcweight::io::deserialize_tropical64_fst(&aligned[4..]).unwrap()).map_err(TestCaseError::fail)?;
        prop_assert!(arcweight::io::access_archived_tropical64_fst(&aligned[4..]).is_err());
        let as_log: VectorFst<LogWeight> = arcweight::io::deserialize_log_fst(&bytes).unwrap();
        let converted: VectorFst<LogWeight> = arcweight::algorithms::convert_semiring(&w).unwrap();
        identical(&converted, &as_log).map_err(TestCaseError::fail)?;
        let p = dir.join("w.rkyv");
        arcweight::io::write_tropical64_rkyv(&w, &p).map_err(|e| TestCaseError::fail(e.to_string()))?;
        identical(&w, &arcweight::io::read_tropical64_rkyv(&p).unwrap()).map_err(TestCaseError::fail)?;
        std::fs::remove_dir_all(&dir).ok();
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn quantized_compactor_keeps_weights_within_half_a_step(
        spec in cyclic_spec(formats_params()),
        weights in prop::collection::vec(0.5f32..50.0, 12),
        levels in 4u32..=1024,
    ) {
        use arcweight::fst::{CompactFst, QuantizationMode, QuantizedCompactor};
        let f = crate::machines::build::<TropicalWeight>(&spec);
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
            // three codes are reserved (+inf, -inf, NaN): levels - 4 steps
            let steps = f64::from(levels - 4);
            for q in 0..g.num_states() as StateId {
                prop_assert_eq!(g.final_weight(q), c.final_weight(q));
                let x: Vec<_> = g.arcs(q).collect();
                let y: Vec<_> = c.arcs(q).collect();
                prop_assert_eq!(x.len(), y.len());
                for (a, b) in x.iter().zip(&y) {
                    prop_assert_eq!((a.ilabel, a.olabel, a.nextstate), (b.ilabel, b.olabel, b.nextstate));
                    let (w, v) = (f64::from(*a.weight.value()), f64::from(*b.weight.value()));
                    // half a step, plus the f32 rounding of the stored value
                    if steps == 0.0 {
                        // one code for finite values: the low end
                        prop_assert_eq!(v, lo);
                    } else if log {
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

/// The maximal runs of `arcs` by the definition on `RunLengthCompactor`:
/// from each arc not yet in a run, the longest sequence of two or more arcs
/// with constant label and target steps and the first arc's weight.
fn reference_runs<W: Semiring>(arcs: &[Arc<W>]) -> usize {
    let d = |a: &Arc<W>, b: &Arc<W>| {
        (
            i64::from(b.ilabel) - i64::from(a.ilabel),
            i64::from(b.olabel) - i64::from(a.olabel),
            i64::from(b.nextstate) - i64::from(a.nextstate),
        )
    };
    let mut elements = 0;
    let mut i = 0;
    while i < arcs.len() {
        let mut j = i + 1;
        if j < arcs.len() && arcs[j].weight == arcs[i].weight {
            let step = d(&arcs[i], &arcs[j]);
            while j + 1 < arcs.len()
                && d(&arcs[j], &arcs[j + 1]) == step
                && arcs[j + 1].weight == arcs[i].weight
            {
                j += 1;
            }
            j += 1;
        }
        elements += 1;
        i = j;
    }
    elements
}

/// A machine whose states hold runs: each state gets blocks of arcs, each
/// block an arithmetic progression of labels and targets with one weight,
/// or a single arc.
fn runny_spec() -> impl Strategy<Value = VectorFst<TropicalWeight>> {
    let block = (
        1u32..40,
        0u32..40,
        1usize..8,
        -2i64..=2,
        -2i64..=2,
        -1i64..=1,
        0u8..3,
    );
    (1usize..6, prop::collection::vec((0usize..6, block), 0..14)).prop_map(|(n, blocks)| {
        let mut f = VectorFst::<TropicalWeight>::new();
        for _ in 0..n {
            f.add_state();
        }
        f.set_start(0);
        f.set_final((n - 1) as StateId, TropicalWeight::new(0.25));
        for (q, (il, ol, len, di, d_o, dn, w)) in blocks {
            let q = (q % n) as StateId;
            for k in 0..len as i64 {
                let i = i64::from(il) + di * k;
                let o = i64::from(ol) + d_o * k;
                let t = (q as i64 + dn * k).rem_euclid(n as i64);
                if i < 0 || o < 0 {
                    break;
                }
                f.add_arc(
                    q,
                    Arc::new(
                        i as u32,
                        o as u32,
                        TropicalWeight::new(f32::from(w) * 0.5),
                        t as StateId,
                    ),
                );
            }
        }
        f
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// The run-length compactor stores each maximal run as one element and is
    /// lossless at threshold zero: through `from_fst`, through `add_arc` and
    /// recompression, after deleting arcs, and through `arcs_slice`.
    #[test]
    fn run_length_compactor_forms_runs_losslessly(
        f in prop_oneof![runny_spec(), cyclic_spec(formats_params()).prop_map(|s| crate::machines::build::<TropicalWeight>(&s))],
        deletions in prop::collection::vec((0usize..6, 0usize..40), 0..4),
    ) {
        use arcweight::fst::{CompactFst, DefaultCompactor, RunLengthCompactor};
        let fail = |e: String| TestCaseError::fail(e);
        let runs: usize = (0..f.num_states() as StateId)
            .map(|q| reference_runs(&f.arcs(q).collect::<Vec<_>>()))
            .sum();
        let c = CompactFst::<_, RunLengthCompactor<_>>::from_fst(&f);
        identical(&f, &c).map_err(fail)?;
        prop_assert_eq!(c.num_elements(), runs);
        for q in 0..f.num_states() as StateId {
            prop_assert_eq!(c.arcs_slice(q), &f.arcs(q).collect::<Vec<_>>()[..]);
            prop_assert_eq!(c.num_arcs(q), f.num_arcs(q));
        }
        // built arc by arc, the arcs are single elements until recompression
        let mut m = copy_into(&f, CompactFst::with_compactor(RunLengthCompactor::default()));
        identical(&f, &m).map_err(fail)?;
        prop_assert_eq!(m.num_elements(), f.num_arcs_total());
        m.force_recompress();
        identical(&f, &m).map_err(fail)?;
        prop_assert_eq!(m.num_elements(), runs);
        // deleting an arc inside a run keeps every other arc
        let mut g = f.clone();
        for (q, k) in deletions {
            let q = (q % f.num_states()) as StateId;
            if g.num_arcs(q) > 0 {
                let k = k % g.num_arcs(q);
                g.delete_arc(q, k);
                m.delete_arc(q, k);
                prop_assert_eq!(m.arcs_slice(q), &g.arcs(q).collect::<Vec<_>>()[..]);
            }
        }
        identical(&g, &m).map_err(fail)?;
        // fewer elements than one per arc means less storage than the
        // one-element-per-arc compactor
        let d = CompactFst::<_, DefaultCompactor<_>>::from_fst(&f);
        prop_assert!(c.num_elements() <= d.num_elements());
    }

    /// With a positive threshold the compactor groups weights within the
    /// threshold of a run's first weight; labels and targets stay exact and
    /// each weight moves by less than the threshold.
    #[test]
    fn run_length_threshold_groups_close_weights(
        f in runny_spec(),
        jitter in prop::collection::vec(0.0f32..0.09, 64),
    ) {
        use arcweight::fst::{CompactFst, RunLengthCompactor};
        let mut g = VectorFst::<TropicalWeight>::new();
        for _ in 0..f.num_states() {
            g.add_state();
        }
        g.set_start(0);
        let mut k = 0;
        for q in 0..f.num_states() as StateId {
            if let Some(w) = f.final_weight(q) {
                g.set_final(q, *w);
            }
            for a in f.arcs(q) {
                let w = TropicalWeight::new(*a.weight.value() + jitter[k % 64]);
                g.add_arc(q, Arc::new(a.ilabel, a.olabel, w, a.nextstate));
                k += 1;
            }
        }
        let mut c = CompactFst::with_compactor(RunLengthCompactor::new(0.1));
        let c = {
            c = copy_into(&g, c);
            c.force_recompress();
            c
        };
        let exact = CompactFst::<_, RunLengthCompactor<_>>::from_fst(&g);
        prop_assert!(c.num_elements() <= exact.num_elements());
        prop_assert!(c.num_elements() <= CompactFst::<_, RunLengthCompactor<_>>::from_fst(&f).num_elements());
        for q in 0..g.num_states() as StateId {
            let x: Vec<_> = g.arcs(q).collect();
            let y: Vec<_> = c.arcs(q).collect();
            prop_assert_eq!(x.len(), y.len());
            for (a, b) in x.iter().zip(&y) {
                prop_assert_eq!((a.ilabel, a.olabel, a.nextstate), (b.ilabel, b.olabel, b.nextstate));
                prop_assert!((a.weight.value() - b.weight.value()).abs() < 0.1);
            }
        }
    }
}

/// Sizes of the run-length encoding on machines of known shape.
#[test]
fn run_length_sizes() {
    use arcweight::fst::{CompactFst, DefaultCompactor, RunLengthCompactor, RunLengthElement};
    type Rl = CompactFst<TropicalWeight, RunLengthCompactor<TropicalWeight>>;
    // a character class: 26 arcs, labels 1..=26, one target, one weight
    let mut f = VectorFst::<TropicalWeight>::new();
    let (s, t) = (f.add_state(), f.add_state());
    f.set_start(s);
    f.set_final(t, TropicalWeight::one());
    for l in 1..=26 {
        f.add_arc(s, Arc::new(l, l, TropicalWeight::new(1.0), t));
    }
    let c = Rl::from_fst(&f);
    assert_eq!(c.num_elements(), 1);
    assert!(
        c.compression_ratio()
            < CompactFst::<_, DefaultCompactor<_>>::from_fst(&f).compression_ratio()
    );
    // a chain of 1,000 states reading 7:7 into the next state: one arc per
    // state, so no run forms
    let mut chain = VectorFst::<TropicalWeight>::new();
    for _ in 0..1001 {
        chain.add_state();
    }
    chain.set_start(0);
    chain.set_final(1000, TropicalWeight::one());
    for q in 0..1000 {
        chain.add_arc(q, Arc::new(7, 7, TropicalWeight::one(), q + 1));
    }
    assert_eq!(Rl::from_fst(&chain).num_elements(), 1000);
    // one state with arcs into states 1..=1000 reading labels 1000..1 and
    // writing 5: one run with steps (-1, 0, +1)
    let mut fan = VectorFst::<TropicalWeight>::new();
    for _ in 0..1001 {
        fan.add_state();
    }
    fan.set_start(0);
    for k in 1..=1000 {
        fan.add_arc(0, Arc::new(1001 - k, 5, TropicalWeight::new(2.0), k));
    }
    let c = Rl::from_fst(&fan);
    assert_eq!(c.num_elements(), 1);
    assert!(c.arcs(0).eq(fan.arcs(0)));
    // two runs broken by a weight change, then a lone arc
    let mut two = VectorFst::<TropicalWeight>::new();
    let q = two.add_state();
    for l in 1..=4 {
        two.add_arc(q, Arc::new(l, 0, TropicalWeight::new(1.0), q));
    }
    for l in 5..=8 {
        two.add_arc(q, Arc::new(l, 0, TropicalWeight::new(2.0), q));
    }
    two.add_arc(q, Arc::new(100, 0, TropicalWeight::new(2.0), q));
    let c = Rl::from_fst(&two);
    assert_eq!(c.num_elements(), 3);
    let comp = RunLengthCompactor::<TropicalWeight>::default();
    let mut elements = Vec::new();
    use arcweight::fst::Compactor;
    comp.compact_arcs(&two.arcs(q).collect::<Vec<_>>(), &mut elements);
    assert!(matches!(
        elements[0],
        RunLengthElement::Run {
            count: 4,
            ilabel_step: 1,
            olabel_step: 0,
            nextstate_step: 0,
            ..
        }
    ));
    assert!(matches!(elements[2], RunLengthElement::Single(_)));
    // bad thresholds are refused
    assert!(RunLengthCompactor::<TropicalWeight>::try_new(-0.5).is_err());
    assert!(RunLengthCompactor::<TropicalWeight>::try_new(f32::NAN).is_err());
}

/// Infinities and NaN are stored exactly by the quantizer, and ranges it
/// cannot use are refused.
#[test]
fn quantized_compactor_keeps_infinities_and_checks_its_range() {
    use arcweight::fst::{Compactor, QuantizationMode, QuantizedCompactor};
    for mode in [
        QuantizationMode::Linear {
            min: -3.0,
            max: 9.0,
        },
        QuantizationMode::Logarithmic {
            min: 0.01,
            max: 9.0,
        },
    ] {
        for levels in [4, 5, 256, 65_536] {
            let q = QuantizedCompactor::<LogWeight>::new(mode.clone(), levels);
            for v in [f64::INFINITY, f64::NEG_INFINITY] {
                let back = q.expand(&q.compact(&Arc::new(1, 2, LogWeight::new(v), 3)));
                assert_eq!(*back.weight.value(), v, "{mode:?} {levels}");
                assert_eq!(
                    *q.expand_weight(&q.compact_weight(&LogWeight::new(v)))
                        .value(),
                    v
                );
            }
            let back = q.expand(&q.compact(&Arc::new(1, 2, LogWeight::new(f64::NAN), 3)));
            assert!(back.weight.value().is_nan());
            // the ends of the range come back exactly once there are two codes
            if levels > 4 {
                let (lo, hi) = match mode {
                    QuantizationMode::Linear { min, max }
                    | QuantizationMode::Logarithmic { min, max } => (min, max),
                };
                for v in [lo, hi] {
                    let back = q.expand(&q.compact(&Arc::new(1, 2, LogWeight::new(v), 3)));
                    assert!((back.weight.value() - v).abs() <= 1e-12 * v.abs().max(1.0));
                }
            }
        }
    }
    let lin = |min, max| QuantizationMode::Linear { min, max };
    let log = |min, max| QuantizationMode::Logarithmic { min, max };
    for (mode, levels) in [
        (lin(0.0, 1.0), 3),
        (lin(0.0, 1.0), 65_537),
        (lin(1.0, 1.0), 256),
        (lin(2.0, 1.0), 256),
        (lin(f64::NEG_INFINITY, 1.0), 256),
        (lin(0.0, f64::NAN), 256),
        (log(0.0, 1.0), 256),
        (log(-1.0, 1.0), 256),
    ] {
        assert!(
            QuantizedCompactor::<TropicalWeight>::try_new(mode.clone(), levels).is_err(),
            "{mode:?} {levels}"
        );
    }
}

/// A compact machine is an `ExpandedFst` whose `arcs_slice` holds its arcs,
/// so algorithms reading slices see them: composition of compact machines
/// equals composition of the vector machines they hold (D27: `arcs_slice`
/// returned an empty slice, so composition saw no arcs).
#[test]
fn d27_compact_machines_compose_like_vector_machines() {
    use arcweight::algorithms::compose;
    use arcweight::fst::{CompactFst, DefaultCompactor, RunLengthCompactor};
    let mut a = VectorFst::<TropicalWeight>::new();
    let (s, t) = (a.add_state(), a.add_state());
    a.set_start(s);
    a.set_final(t, TropicalWeight::new(0.5));
    for l in 1..=5 {
        a.add_arc(s, Arc::new(l, l + 10, TropicalWeight::new(1.0), t));
    }
    let mut b = VectorFst::<TropicalWeight>::new();
    let (u, v) = (b.add_state(), b.add_state());
    b.set_start(u);
    b.set_final(v, TropicalWeight::one());
    b.add_arc(u, Arc::new(13, 7, TropicalWeight::new(2.0), v));
    let want: VectorFst<TropicalWeight> = compose(&a, &b).unwrap();
    assert_eq!(want.num_arcs_total(), 1);
    let ca = CompactFst::<_, RunLengthCompactor<_>>::from_fst(&a);
    let cb = CompactFst::<_, DefaultCompactor<_>>::from_fst(&b);
    let got: VectorFst<TropicalWeight> = compose(&ca, &cb).unwrap();
    identical(&want, &got).unwrap();
    // the slices are cached: a second read is a hit; a change drops the entry
    let mut ca = ca;
    ca.clear_arc_cache();
    assert_eq!(ca.arcs_slice(s).len(), 5);
    assert_eq!(ca.arcs_slice(s).len(), 5);
    let st = ca.cache_stats();
    assert_eq!((st.cache_hits, st.cache_misses, st.cache_size), (1, 1, 1));
    assert_eq!(
        st.memory_usage,
        5 * std::mem::size_of::<Arc<TropicalWeight>>()
    );
    ca.add_arc(s, Arc::new(9, 9, TropicalWeight::one(), s));
    assert_eq!(ca.cache_stats().cache_size, 0);
    assert_eq!(ca.arcs_slice(s).len(), 6);
    assert_eq!(
        ca.arcs_slice(s)[5],
        Arc::new(9, 9, TropicalWeight::one(), s)
    );
    // prefetching decodes the targets of a decoded state's arcs
    ca.clear_arc_cache();
    ca.set_prefetching(true);
    let _ = ca.arcs_slice(s);
    assert_eq!(ca.cache_stats().cache_size, 2);
    assert!(ca.arcs_slice(99).is_empty());
}

/// Aligned files written by OpenFst (`tests/golden/openfst_aligned.py`, the
/// library's `--fst_align` flag set): `const` files of version 1 with each
/// section padded to a multiple of 16 bytes of the stream, vector files
/// with the aligned flag, and FAR archives of aligned `const` entries,
/// padded in the position of the archive. Each reads as the machine of its
/// listing (FAR entries: equal to the machine of the plain vector file).
#[test]
fn reads_aligned_files_written_by_openfst() {
    use arcweight::io::{read_openfst, read_openfst_far};
    let dir = golden_dir();
    let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
    let mut seen = 0;
    for name in index.lines() {
        let l = parse(&std::fs::read_to_string(dir.join(format!("{name}.txt"))).unwrap());
        for prefix in ["aligned_", "alignedvec_"] {
            let path = dir.join(format!("{}.fst", name.replace("case_", prefix)));
            let Ok(bytes) = std::fs::read(&path) else {
                continue; // pywrapfst cannot convert a machine without a start state
            };
            match l.arc_type.as_str() {
                "standard" => check_case::<TropicalWeight>(&bytes, &l, |w| *w.value() as f64),
                "log" | "log64" => check_case::<LogWeight>(&bytes, &l, |w| *w.value()),
                t => panic!("unexpected arc type {t}"),
            }
            seen += 1;
            // a truncated aligned file is refused
            let r = if l.arc_type == "standard" {
                read_openfst::<TropicalWeight, VectorFst<TropicalWeight>, _>(
                    &mut &bytes[..bytes.len() - 1],
                )
                .map(|_| ())
            } else {
                read_openfst::<LogWeight, VectorFst<LogWeight>, _>(&mut &bytes[..bytes.len() - 1])
                    .map(|_| ())
            };
            assert!(r.is_err(), "{path:?}");
        }
    }
    assert_eq!(seen, 74);
    fn archives<W: OpenFstWeight>(arc_type: &str) -> usize {
        let dir = golden_dir();
        let mut n = 0;
        for tag in ["sttable", "stlist"] {
            let bytes =
                std::fs::read(dir.join(format!("far_{arc_type}_{tag}_aligned.far"))).unwrap();
            let got: Vec<(String, VectorFst<W>)> = read_openfst_far(&bytes).unwrap();
            assert!(!got.is_empty());
            for (key, m) in &got {
                let want: VectorFst<W> =
                    read_openfst(&mut &std::fs::read(dir.join(format!("{key}.fst"))).unwrap()[..])
                        .unwrap();
                identical(m, &want).unwrap_or_else(|e| panic!("{arc_type} {tag} {key}: {e}"));
                n += 1;
            }
        }
        n
    }
    let n = archives::<TropicalWeight>("standard")
        + archives::<LogWeight>("log")
        + archives::<LogWeight>("log64");
    assert_eq!(n, 74);
}

/// Machines over Gallic weights written by 0.3.0 itself (the generator is
/// `tests/golden/gallic/generate_0_3_0.rs.txt`, built against the 0.3.0
/// sources) read back as the values they were: one-pair weights summing by
/// longest common prefix, under the accurate name `LeftGallic` and under the
/// deprecated 0.3.0 name `UnionGallic`, and write back to the same bytes.
/// The default variant is `LeftGallic`, as in 0.3.0 and OpenFst, so they
/// read back as the default too. Reading them as sets (`SetGallic`) is
/// refused, not misread.
#[cfg(feature = "serde")]
#[test]
#[allow(deprecated)]
fn reads_gallic_files_written_by_0_3_0() {
    use arcweight::io::{read_binary, write_binary};
    use arcweight::semiring::gallic::{
        GallicWeight, LeftGallic, MinGallic, RestrictGallic, RightGallic, SetGallic, UnionGallic,
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/gallic");
    type L = GallicWeight<TropicalWeight, LeftGallic>;
    let t = TropicalWeight::new;
    // the machine the generator builds
    let check = |f: &VectorFst<L>| {
        assert_eq!(f.num_states(), 3);
        assert_eq!(f.start(), Some(0));
        let arcs: Vec<_> = (0..3)
            .flat_map(|s| {
                f.arcs(s)
                    .map(move |a| (s, a.ilabel, a.olabel, a.weight.clone(), a.nextstate))
            })
            .collect();
        assert_eq!(
            arcs,
            vec![
                (0, 1, 2, L::from_labels(&[7, 8], t(0.5)), 1),
                (0, 3, 0, L::from_labels(&[], t(1.25)), 2),
                (1, 0, 4, L::from_labels(&[9], t(2.0)), 2),
                (2, 5, 5, L::from_labels(&[1, 2, 3], t(-1.5)), 1),
            ]
        );
        assert_eq!(f.final_weight(2), Some(&L::from_labels(&[], t(0.75))));
        assert_eq!(
            f.final_weight(1),
            Some(&L::from_labels(&[4_294_967_295], t(3.0)))
        );
        // the generator's final weight ([6], +inf) on state 0 is zero: not final
        assert_eq!(f.final_weight(0), None);
    };
    for name in ["default", "union", "left", "right", "min", "restrict"] {
        let bytes = std::fs::read(dir.join(format!("gallic_{name}_0_3_0.bin"))).unwrap();
        let f: VectorFst<L> = read_binary(&mut bytes.as_slice()).unwrap();
        check(&f);
        let mut out = Vec::new();
        write_binary(&f, &mut out).unwrap();
        assert_eq!(out, bytes, "{name}: written back differently");
        // every one-pair variant reads the same layout; the old name too
        let u: VectorFst<GallicWeight<TropicalWeight, UnionGallic>> =
            read_binary(&mut bytes.as_slice()).unwrap();
        assert_eq!(u.arcs(0).next().unwrap().weight.labels(), &[7, 8]);
        let _: VectorFst<GallicWeight<TropicalWeight, RightGallic>> =
            read_binary(&mut bytes.as_slice()).unwrap();
        let _: VectorFst<GallicWeight<TropicalWeight, MinGallic>> =
            read_binary(&mut bytes.as_slice()).unwrap();
        let _: VectorFst<GallicWeight<TropicalWeight, RestrictGallic>> =
            read_binary(&mut bytes.as_slice()).unwrap();
        // the default is the left variant: the same values, the same bytes
        let d: VectorFst<GallicWeight<TropicalWeight>> =
            read_binary(&mut bytes.as_slice()).unwrap();
        check(&d);
        let mut out = Vec::new();
        write_binary(&d, &mut out).unwrap();
        assert_eq!(out, bytes, "{name}: the default written back differently");
        // a set is not one pair: the one-pair layout is refused as sets
        let r: Result<VectorFst<GallicWeight<TropicalWeight, SetGallic>>> =
            read_binary(&mut bytes.as_slice());
        assert!(r.is_err(), "{name}: a one-pair file read as sets");
    }
    // lifting the 0.3.0 values into sets
    let bytes = std::fs::read(dir.join("gallic_default_0_3_0.bin")).unwrap();
    let f: VectorFst<L> = read_binary(&mut bytes.as_slice()).unwrap();
    let w = f.arcs(0).next().unwrap().weight.clone().into_union();
    assert_eq!(w.pairs(), &[(vec![7, 8], t(0.5))]);
    // sets round trip, and are refused as one-pair weights
    let mut g = VectorFst::<GallicWeight<TropicalWeight, SetGallic>>::new();
    let (s0, s1) = (g.add_state(), g.add_state());
    g.set_start(s0);
    let w = GallicWeight::<TropicalWeight, SetGallic>::from_pairs(vec![
        (vec![1], t(1.0)),
        (vec![2, 3], t(2.0)),
        (vec![], t(0.5)),
    ]);
    g.add_arc(s0, Arc::new(1, 1, w.clone(), s1));
    g.set_final(s1, w.clone());
    let mut out = Vec::new();
    write_binary(&g, &mut out).unwrap();
    let back: VectorFst<GallicWeight<TropicalWeight, SetGallic>> =
        read_binary(&mut out.as_slice()).unwrap();
    assert_eq!(back.arcs(s0).next().unwrap().weight, w);
    assert_eq!(back.final_weight(s1), Some(&w));
    let r: Result<VectorFst<L>> = read_binary(&mut out.as_slice());
    assert!(r.is_err(), "a set file read as one-pair weights");
}

// === LZ4 references and the context compactor (session 7) ===

/// Machines whose states repeat blocks of arcs, so LZ77 references form.
fn repeaty_spec() -> impl Strategy<Value = VectorFst<TropicalWeight>> {
    let block = prop::collection::vec((1u32..4, 1u32..4, 0usize..5, 0u8..2), 1..5);
    (
        1usize..5,
        prop::collection::vec((0usize..5, block, 1usize..5), 0..8),
    )
        .prop_map(|(n, blocks)| {
            let mut f = VectorFst::<TropicalWeight>::new();
            for _ in 0..n {
                f.add_state();
            }
            f.set_start(0);
            f.set_final((n - 1) as StateId, TropicalWeight::new(0.5));
            for (q, block, reps) in blocks {
                let q = (q % n) as StateId;
                for _ in 0..reps {
                    for &(i, o, t, w) in &block {
                        f.add_arc(
                            q,
                            Arc::new(i, o, TropicalWeight::new(f32::from(w)), (t % n) as StateId),
                        );
                    }
                }
            }
            f
        })
}

/// The number of elements a greedy LZ77 parse of `arcs` gives: at each
/// position the longest earlier match within `window` arcs (nearest on
/// ties, overlap allowed) when at least `min` long, else one literal.
fn lz77_elements(arcs: &[Arc<TropicalWeight>], window: usize, min: usize) -> usize {
    let (mut i, mut n) = (0, 0);
    while i < arcs.len() {
        let mut best = 0;
        for j in i.saturating_sub(window)..i {
            let mut l = 0;
            while i + l < arcs.len() && arcs[j + l] == arcs[i + l] {
                l += 1;
            }
            if l >= best {
                best = l;
            }
        }
        i += if best >= min.max(1) { best } else { 1 };
        n += 1;
    }
    n
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    fn lz4_compactor_emits_lz77_references_losslessly(
        f in prop_oneof![repeaty_spec(), cyclic_spec(formats_params()).prop_map(|s| crate::machines::build::<TropicalWeight>(&s))],
        params in prop_oneof![Just((1024usize, 4usize)), Just((3, 2)), Just((16, 1)), Just((2, 3))],
        deletions in prop::collection::vec((0usize..6, 0usize..40), 0..4),
    ) {
        use arcweight::fst::{CompactFst, LZ4Compactor};
        let fail = |e: String| TestCaseError::fail(e);
        let (window, min) = params;
        let expected: usize = (0..f.num_states() as StateId)
            .map(|q| lz77_elements(&f.arcs(q).collect::<Vec<_>>(), window, min))
            .sum();
        let mut m = copy_into(&f, CompactFst::with_compactor(LZ4Compactor::new(window, min)));
        identical(&f, &m).map_err(fail)?;
        m.force_recompress();
        identical(&f, &m).map_err(fail)?;
        prop_assert_eq!(m.num_elements(), expected);
        for q in 0..f.num_states() as StateId {
            prop_assert_eq!(m.arcs_slice(q), &f.arcs(q).collect::<Vec<_>>()[..]);
        }
        let d = CompactFst::<_, LZ4Compactor<_>>::from_fst(&f);
        identical(&f, &d).map_err(fail)?;
        let mut g = f.clone();
        for (q, k) in deletions {
            let q = (q % f.num_states()) as StateId;
            if g.num_arcs(q) > 0 {
                let k = k % g.num_arcs(q);
                g.delete_arc(q, k);
                m.delete_arc(q, k);
                prop_assert_eq!(m.arcs(q).collect::<Vec<_>>(), g.arcs(q).collect::<Vec<_>>());
            }
        }
        identical(&g, &m).map_err(fail)?;
    }

    #[test]
    fn context_compactor_is_lossless(
        f in prop_oneof![runny_spec(), repeaty_spec(), cyclic_spec(formats_params()).prop_map(|s| crate::machines::build::<TropicalWeight>(&s))],
        deletions in prop::collection::vec((0usize..6, 0usize..40), 0..4),
    ) {
        use arcweight::fst::{CompactFst, ContextCompactor};
        let fail = |e: String| TestCaseError::fail(e);
        let c = CompactFst::<_, ContextCompactor<_>>::from_fst(&f);
        identical(&f, &c).map_err(fail)?;
        prop_assert!(c.num_elements() <= f.num_arcs_total());
        for q in 0..f.num_states() as StateId {
            prop_assert_eq!(c.arcs(q).collect::<Vec<_>>(), f.arcs(q).collect::<Vec<_>>());
        }
        let mut m = copy_into(&f, CompactFst::with_compactor(ContextCompactor::new(2, 0.0)));
        m.force_recompress();
        identical(&f, &m).map_err(fail)?;
        let mut g = f.clone();
        for (q, k) in deletions {
            let q = (q % f.num_states()) as StateId;
            if g.num_arcs(q) > 0 {
                let k = k % g.num_arcs(q);
                g.delete_arc(q, k);
                m.delete_arc(q, k);
            }
        }
        identical(&g, &m).map_err(fail)?;
    }
}

#[test]
fn lz4_stores_a_repeated_block_once() {
    use arcweight::fst::{CompactFst, LZ4Compactor, LZ4Element};
    let mut f = VectorFst::<TropicalWeight>::new();
    let q = f.add_state();
    f.set_start(q);
    for _ in 0..16 {
        for k in 0..8u32 {
            f.add_arc(
                q,
                Arc::new(k + 1, 2 * k + 1, TropicalWeight::new(k as f32), q),
            );
        }
    }
    let c = CompactFst::<_, LZ4Compactor<_>>::from_fst(&f);
    // eight literals, then one reference copying 120 arcs from 8 back
    assert_eq!(c.num_elements(), 9);
    match &c.state_elements(q)[8] {
        LZ4Element::Reference { offset, length } => assert_eq!((*offset, *length), (8, 120)),
        e => panic!("expected a reference, found {e:?}"),
    }
    assert_eq!(c.arcs(q).collect::<Vec<_>>(), f.arcs(q).collect::<Vec<_>>());
}

#[test]
fn context_compactor_predicts_a_regular_step() {
    use arcweight::fst::{CompactFst, ContextCompactor, ContextData, VarIntCompactor};
    let mut f = VectorFst::<TropicalWeight>::new();
    for _ in 0..40 {
        f.add_state();
    }
    f.set_start(0);
    // labels 100000, 100002, ...; targets 1, 2, 3, ...; one weight
    for k in 0..30u32 {
        f.add_arc(
            0,
            Arc::new(100_000 + 2 * k, 3, TropicalWeight::new(1.5), 1 + k),
        );
    }
    let c = CompactFst::<_, ContextCompactor<_>>::from_fst(&f);
    let e = c.state_elements(0);
    // packed sizes: the second arc absolute is a header byte, 100002 in 3
    // varint bytes, 3 and 2 in one each, and a 4-byte weight, 10 bytes; as
    // a delta from the first it is a header byte, the distance 1, and the
    // differences (2, 0, 1) in zigzag form (4, 0, 2), one byte each, 5
    // bytes (weight equal, not stored), and 5 <= 0.8 * 10; the step between
    // the two predicts the other 28
    assert_eq!(e.len(), 3);
    assert!(matches!(e[0].data(), ContextData::VarInt { .. }));
    assert!(matches!(
        e[1].data(),
        ContextData::Delta {
            back: 1,
            weight: None,
            ..
        }
    ));
    assert!(matches!(e[2].data(), ContextData::RunLength { count: 28 }));
    assert_eq!(c.arcs(0).collect::<Vec<_>>(), f.arcs(0).collect::<Vec<_>>());
    assert!(c.storage_bytes() < CompactFst::<_, VarIntCompactor<_>>::from_fst(&f).storage_bytes());
    // small labels: the absolute arc is 1 + 1 + 1 + 1 + 4 = 8 bytes and the
    // delta 5, and 5 <= 0.8 * 8, so the second arc is a delta here too
    let mut g = VectorFst::<TropicalWeight>::new();
    for _ in 0..40 {
        g.add_state();
    }
    g.set_start(0);
    for k in 0..30u32 {
        g.add_arc(0, Arc::new(5 + 2 * k, 3, TropicalWeight::new(1.5), 1 + k));
    }
    let c = CompactFst::<_, ContextCompactor<_>>::from_fst(&g);
    let e = c.state_elements(0);
    assert_eq!(e.len(), 3);
    assert!(matches!(
        e[1].data(),
        ContextData::Delta {
            back: 1,
            weight: None,
            ..
        }
    ));
    assert!(matches!(e[2].data(), ContextData::RunLength { count: 28 }));
    assert_eq!(c.arcs(0).collect::<Vec<_>>(), g.arcs(0).collect::<Vec<_>>());
    // equal sizes: (200, 3, 1.5, 1) then (201, 3, 2.5, 2); absolute, the
    // second is 1 + 2 (201 > 127) + 1 + 1 + 4 = 9 bytes; as a delta it
    // stores its new weight, 1 + 1 + 3 + 4 = 9 bytes; 9 > 0.8 * 9, so the
    // default threshold keeps it absolute, and threshold 0 takes the delta
    let mut h = VectorFst::<TropicalWeight>::new();
    for _ in 0..3 {
        h.add_state();
    }
    h.set_start(0);
    h.add_arc(0, Arc::new(200, 3, TropicalWeight::new(1.5), 1));
    h.add_arc(0, Arc::new(201, 3, TropicalWeight::new(2.5), 2));
    let c = CompactFst::<_, ContextCompactor<_>>::from_fst(&h);
    assert!(matches!(
        c.state_elements(0)[1].data(),
        ContextData::VarInt { .. }
    ));
    let mut c0 = CompactFst::<_, _>::with_compactor(ContextCompactor::new(4, 0.0));
    for _ in 0..3 {
        c0.add_state();
    }
    c0.set_start(0);
    for a in h.arcs(0) {
        c0.add_arc(0, a);
    }
    c0.force_recompress();
    assert!(matches!(
        c0.state_elements(0)[1].data(),
        ContextData::Delta {
            back: 1,
            weight: Some(_),
            ..
        }
    ));
    assert_eq!(
        c0.arcs(0).collect::<Vec<_>>(),
        h.arcs(0).collect::<Vec<_>>()
    );
    // the packed bytes are the sizes derived above: 1 + 2 + 1 + 1 for the
    // first arc and 1 + 1 + 3 for the delta, two weights
    assert_eq!(
        c0.storage_bytes(),
        5 + 5 + 2 * 4 + 3 * 16 + 3 * std::mem::size_of::<Option<TropicalWeight>>()
    );
}

// === every machine type is the machine it was built from ===

use arcweight::algorithms::distance::Direction;
use arcweight::algorithms::structure::{coaccessible, condense};
use arcweight::algorithms::{ShortestDistanceOptions, shortest_distance_with};

/// Forward and reverse shortest distances, coaccessibility and
/// condensation through any type: algorithms that read arcs and final
/// weights through the `Fst` trait alone.
fn same_answers<A: Fst<TropicalWeight>>(
    f: &VectorFst<TropicalWeight>,
    a: &A,
) -> std::result::Result<(), String> {
    identical(f, a)?;
    let (d, e) = (shortest_distance(f), shortest_distance(a));
    if d.is_ok() != e.is_ok() || d.as_ref().ok() != e.as_ref().ok() {
        return Err(format!("shortest distances {d:?} / {e:?}"));
    }
    let reverse = ShortestDistanceOptions {
        direction: Direction::Reverse,
        ..Default::default()
    };
    let (d, e) = (
        shortest_distance_with(f, &reverse),
        shortest_distance_with(a, &reverse),
    );
    if d.is_ok() != e.is_ok() || d.as_ref().ok() != e.as_ref().ok() {
        return Err(format!("reverse shortest distances {d:?} / {e:?}"));
    }
    if coaccessible(f) != coaccessible(a) {
        return Err("coaccessible states differ".into());
    }
    let x: VectorFst<TropicalWeight> = condense(f).map_err(|e| e.to_string())?;
    let y: VectorFst<TropicalWeight> = condense(a).map_err(|e| e.to_string())?;
    identical(&x, &y).map_err(|e| format!("condensed: {e}"))
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    /// Every machine type built from a stored machine reads as that machine
    /// (states, start, final weights, arcs in order) and gives the same
    /// answers to an algorithm that reads final weights and one that reads
    /// arcs.
    #[test]
    fn every_machine_type_is_the_machine_it_was_built_from(spec in cyclic_spec(formats_params())) {
        use arcweight::fst::{
            CacheConfig, CacheFst, CompactFst, ConcurrentFst, ConstFst, CsrFst, DefaultCompactor,
            EvictingCacheFst, EvictionPolicy, LazyFstImpl, LazyStreamingConfig, StreamingLazyFst,
        };
        use crate::machines::{Batches, lazy_state};
        let f = crate::machines::build::<TropicalWeight>(&spec);
        let fail = |name: &'static str| move |e: String| TestCaseError::fail(format!("{name}: {e}"));
        same_answers(&f, &ConstFst::from_fst(&f).unwrap()).map_err(fail("const"))?;
        same_answers(&f, &CompactFst::<_, DefaultCompactor<_>>::from_fst(&f)).map_err(fail("compact"))?;
        same_answers(&f, &CsrFst::from_fst(&f).unwrap()).map_err(fail("csr"))?;
        same_answers(&f, &ConcurrentFst::from_fst(&f).unwrap()).map_err(fail("concurrent"))?;
        same_answers(&f, &arcweight::optimization::optimize_for_performance(&f)).map_err(fail("optimized"))?;
        same_answers(&f, &CacheFst::new(f.clone())).map_err(fail("cache"))?;
        // a cache of one state, so states are evicted and computed again
        let small = CacheConfig { max_cached_states: 1, eviction_policy: EvictionPolicy::LRU, ..CacheConfig::default() };
        same_answers(&f, &EvictingCacheFst::new(f.clone(), small.clone())).map_err(fail("evicting cache"))?;
        let g = f.clone();
        let n = f.num_states();
        let lazy = LazyFstImpl::new_with_config(move |q: StateId| ((q as usize) < n).then(|| lazy_state(&g, q)), n, small.clone());
        same_answers(&f, &lazy).map_err(fail("lazy"))?;
        for q in 0..n as StateId {
            let expected = f.final_weight(q).cloned();
            prop_assert_eq!(lazy.final_weight_ref(q).map(|w| *w), expected, "lazy final_weight_ref({})", q);
            prop_assert_eq!(lazy.final_weight_owned(q), expected, "lazy final_weight_owned({})", q);
        }
        same_answers(&f, &StreamingLazyFst::new(Batches(f.clone()), LazyStreamingConfig::default(), small)).map_err(fail("streaming"))?;
    }
}

// === packed storage: varint, delta, Huffman and context compactors ===

/// Machines whose labels and targets range from one to five varint bytes
/// and whose consecutive arcs differ by small and by large steps, so every
/// packed form occurs: one-byte and five-byte integers, deltas within and
/// beyond `i16`, repeated and new weights.
fn wide_spec() -> impl Strategy<Value = VectorFst<TropicalWeight>> {
    let label = prop_oneof![
        4 => 0u32..200,
        2 => 30_000u32..40_000,
        1 => 4_000_000_000u32..=u32::MAX,
    ];
    let arc = (label.clone(), label, 0usize..6, 0u8..3);
    (
        1usize..6,
        prop::collection::vec((0usize..6, prop::collection::vec(arc, 0..12)), 0..6),
    )
        .prop_map(|(n, states)| {
            let mut f = VectorFst::<TropicalWeight>::new();
            for _ in 0..n {
                f.add_state();
            }
            f.set_start(0);
            f.set_final((n - 1) as StateId, TropicalWeight::new(0.25));
            for (q, arcs) in states {
                for (i, o, t, w) in arcs {
                    f.add_arc(
                        (q % n) as StateId,
                        Arc::new(i, o, TropicalWeight::new(f32::from(w)), (t % n) as StateId),
                    );
                }
            }
            f
        })
}

/// Checks a packing compactor's machine against `f` through a sequence of
/// edits applied to both, and the packing law on every state's elements.
fn packed_matches<C>(
    f: &VectorFst<TropicalWeight>,
    mut m: arcweight::fst::CompactFst<TropicalWeight, C>,
    edits: &[(usize, usize, u32)],
) -> std::result::Result<(), String>
where
    C: arcweight::fst::Compactor<TropicalWeight>,
    C::Element: PartialEq,
{
    let law = |m: &arcweight::fst::CompactFst<TropicalWeight, C>,
               c: &C|
     -> std::result::Result<(), String> {
        for q in 0..m.num_states() as StateId {
            let elements = m.state_elements(q);
            let (mut bytes, mut weights) = (Vec::new(), Vec::new());
            for e in elements.iter() {
                c.pack(e, &mut bytes, &mut weights);
            }
            let (mut b, mut w) = (&bytes[..], &weights[..]);
            for e in elements.iter() {
                let (u, nb, nw) = c.unpack(b, w).ok_or("unpack refused a packed element")?;
                if &u != e {
                    return Err("unpack(pack(e)) is not e".into());
                }
                b = &b[nb..];
                w = &w[nw..];
            }
            if !b.is_empty() || !w.is_empty() {
                return Err("unpack did not take every packed byte and weight".into());
            }
        }
        Ok(())
    };
    let mut g = f.clone();
    identical(&g, &m)?;
    law(&m, m.compactor())?;
    for &(q, k, label) in edits {
        let q = (q % g.num_states()) as StateId;
        match k % 3 {
            0 if g.num_arcs(q) > 0 => {
                let k = k % g.num_arcs(q);
                g.delete_arc(q, k);
                m.delete_arc(q, k);
            }
            1 => {
                let a = Arc::new(label, label / 3, TropicalWeight::new(1.0), q);
                g.add_arc(q, a.clone());
                m.add_arc(q, a);
            }
            _ => {
                g.delete_arcs(q);
                m.delete_arcs(q);
            }
        }
        identical(&g, &m)?;
    }
    m.force_recompress();
    identical(&g, &m)?;
    law(&m, m.compactor())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    fn packing_compactors_are_lossless_under_edits(
        f in prop_oneof![wide_spec(), runny_spec(), cyclic_spec(formats_params()).prop_map(|s| crate::machines::build::<TropicalWeight>(&s))],
        edits in prop::collection::vec((0usize..6, 0usize..30, prop_oneof![0u32..300, 4_000_000_000u32..=u32::MAX]), 0..8),
    ) {
        use arcweight::fst::{CompactFst, ContextCompactor, DeltaCompactor, HuffmanCompactor, VarIntCompactor};
        let fail = |name: &'static str| move |e: String| TestCaseError::fail(format!("{name}: {e}"));
        packed_matches(&f, CompactFst::<_, VarIntCompactor<_>>::from_fst(&f), &edits).map_err(fail("varint"))?;
        packed_matches(&f, CompactFst::<_, DeltaCompactor<_>>::from_fst(&f), &edits).map_err(fail("delta"))?;
        packed_matches(&f, CompactFst::<_, ContextCompactor<_>>::from_fst(&f), &edits).map_err(fail("context"))?;
        packed_matches(&f, copy_into(&f, CompactFst::with_compactor(ContextCompactor::new(2, 0.0))), &edits).map_err(fail("context, threshold 0"))?;
        // Huffman codes from the machine, so most labels are coded and the
        // edits add labels without a code
        let mut h = HuffmanCompactor::new();
        h.analyze_fst(&f);
        let mut m = CompactFst::with_compactor(h);
        for _ in 0..f.num_states() {
            m.add_state();
        }
        m.set_start(0);
        for q in 0..f.num_states() as StateId {
            if let Some(w) = f.final_weight(q) {
                m.set_final(q, *w);
            }
            for a in f.arcs(q) {
                m.add_arc(q, a);
            }
        }
        m.force_recompress();
        packed_matches(&f, m, &edits).map_err(fail("huffman"))?;
    }
}

// === streaming construction and external storage (session 7) ===

#[test]
fn stream_construct_follows_a_path_of_plain_arcs() {
    use arcweight::fst::{CompactFst, DefaultCompactor, StreamingConfig};
    // 0 -> 5 -> 2 -> 7: each arc leaves the state the previous one entered
    // (0.3.0 put each arc on state `target - 1`: 4, 1 and 6)
    let path = [(1, 5), (2, 2), (3, 7)];
    let mut c = CompactFst::<TropicalWeight, DefaultCompactor<_>>::new();
    let n = c
        .stream_construct(
            path.iter()
                .map(|&(l, t)| Arc::new(l, l, TropicalWeight::one(), t)),
            StreamingConfig {
                chunk_size: 2,
                ..StreamingConfig::default()
            },
        )
        .unwrap();
    assert_eq!(n, 3);
    assert_eq!(c.start(), Some(0));
    assert_eq!(c.num_states(), 8);
    let arcs = |q| {
        c.arcs(q)
            .map(|a| (a.ilabel, a.nextstate))
            .collect::<Vec<_>>()
    };
    assert_eq!(arcs(0), vec![(1, 5)]);
    assert_eq!(arcs(5), vec![(2, 2)]);
    assert_eq!(arcs(2), vec![(3, 7)]);
    assert_eq!(arcs(4), vec![]);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn stream_construct_builds_the_streamed_arcs(
        spec in cyclic_spec(formats_params()),
        order in prop::collection::vec(0usize..6, 0..80),
        chunk in 1usize..8,
    ) {
        use arcweight::fst::{CompactFst, LZ4Compactor, StreamingConfig};
        let f = crate::machines::build::<TropicalWeight>(&spec);
        // interleave the states' arc lists in a random order, each list in order
        let mut lists: Vec<std::collections::VecDeque<Arc<TropicalWeight>>> =
            (0..f.num_states() as StateId).map(|q| f.arcs(q).collect()).collect();
        let mut items = Vec::new();
        let mut order = order.into_iter();
        while lists.iter().any(|l| !l.is_empty()) {
            let k = order.next().unwrap_or(0) % lists.len();
            let q = (k..k + lists.len()).map(|i| i % lists.len()).find(|&i| !lists[i].is_empty()).unwrap();
            items.push((q as StateId, lists[q].pop_front().unwrap()));
        }
        let mut c = CompactFst::<TropicalWeight, LZ4Compactor<_>>::new();
        let n = c.stream_construct(items, StreamingConfig { chunk_size: chunk, memory_limit: None, ..StreamingConfig::default() }).unwrap();
        prop_assert_eq!(n, f.num_arcs_total());
        prop_assert!(c.num_states() <= f.num_states());
        for q in 0..f.num_states() as StateId {
            let got: Vec<_> = if (q as usize) < c.num_states() { c.arcs(q).collect() } else { vec![] };
            prop_assert_eq!(got, f.arcs(q).collect::<Vec<_>>());
        }
    }
}

#[cfg(any(feature = "serde", feature = "zero-copy"))]
fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("arcweight-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[cfg(feature = "serde")]
fn files_in(d: &std::path::Path) -> usize {
    std::fs::read_dir(d).map(|r| r.count()).unwrap_or(0)
}

#[cfg(feature = "serde")]
proptest! {
    #![proptest_config(ProptestConfig { cases: 48, ..ProptestConfig::default() })]

    #[test]
    fn spilled_states_read_back_and_change_like_vector_machines(
        spec in cyclic_spec(formats_params()),
        edits in prop::collection::vec((0usize..6, 0usize..40, any::<bool>()), 0..6),
    ) {
        use arcweight::fst::{CompactFst, ContextCompactor, DefaultCompactor, LZ4Compactor};
        let f = crate::machines::build::<TropicalWeight>(&spec);
        let dir = temp_dir("spill");
        fn run<C: arcweight::fst::Compactor<TropicalWeight> + Default + Clone>(
            f: &VectorFst<TropicalWeight>,
            dir: &std::path::Path,
            edits: &[(usize, usize, bool)],
        ) -> std::result::Result<(), String> {
            let before = files_in(dir);
            {
                let mut c = CompactFst::<TropicalWeight, C>::from_fst(f);
                c.enable_external_storage(dir).map_err(|e| e.to_string())?;
                if files_in(dir) != before + 1 {
                    return Err("no storage file".into());
                }
                let with_arcs = (0..f.num_states() as StateId).filter(|&q| f.num_arcs(q) > 0).count();
                let n = c.spill_to_external_storage().map_err(|e| e.to_string())?;
                if n != with_arcs || c.num_spilled_states() != with_arcs || c.num_elements() != 0 {
                    return Err(format!("spilled {n} of {with_arcs}, {} elements left", c.num_elements()));
                }
                identical(f, &c)?;
                for q in 0..f.num_states() as StateId {
                    if c.arcs_slice(q) != &f.arcs(q).collect::<Vec<_>>()[..] {
                        return Err(format!("state {q}: slice differs"));
                    }
                }
                let shared = c.clone();
                let mut g = f.clone();
                for &(q, k, add) in edits {
                    let q = (q % f.num_states()) as StateId;
                    if add {
                        let a = Arc::new(7, 9, TropicalWeight::new(0.5), q);
                        g.add_arc(q, a.clone());
                        c.add_arc(q, a);
                    } else if g.num_arcs(q) > 0 {
                        let k = k % g.num_arcs(q);
                        g.delete_arc(q, k);
                        c.delete_arc(q, k);
                    }
                }
                identical(&g, &c)?;
                c.spill_to_external_storage().map_err(|e| e.to_string())?;
                identical(&g, &c)?;
                drop(c);
                identical(f, &shared)?;
            }
            if files_in(dir) != before {
                return Err("storage file left behind".into());
            }
            Ok(())
        }
        run::<DefaultCompactor<_>>(&f, &dir, &edits).map_err(TestCaseError::fail)?;
        run::<LZ4Compactor<_>>(&f, &dir, &edits).map_err(TestCaseError::fail)?;
        run::<ContextCompactor<_>>(&f, &dir, &edits).map_err(TestCaseError::fail)?;
    }
}

#[cfg(feature = "serde")]
#[test]
fn streaming_under_a_memory_limit_spills_or_refuses() {
    use arcweight::fst::{AdaptiveConfig, CompactFst, DefaultCompactor, StreamingConfig};
    let dir = temp_dir("stream");
    let arcs: Vec<(StateId, Arc<TropicalWeight>)> = (0..2000u32)
        .map(|k| {
            (
                k % 50,
                Arc::new(
                    k % 7 + 1,
                    k % 5,
                    TropicalWeight::new((k % 3) as f32),
                    (k * 7) % 50,
                ),
            )
        })
        .collect();
    let mut reference = VectorFst::<TropicalWeight>::new();
    for _ in 0..50 {
        reference.add_state();
    }
    for (q, a) in &arcs {
        reference.add_arc(*q, a.clone());
    }
    let config = StreamingConfig {
        chunk_size: 100,
        memory_limit: Some(4_000),
        ..StreamingConfig::default()
    };
    // without external storage the limit is refused, not exceeded silently
    let mut c = CompactFst::<TropicalWeight, DefaultCompactor<_>>::new();
    let e = c
        .stream_construct(arcs.clone(), config.clone())
        .unwrap_err();
    assert!(e.to_string().contains("enable_external_storage"), "{e}");
    // with it, states move to the file and the machine is the same
    let mut c = CompactFst::<TropicalWeight, DefaultCompactor<_>>::new();
    c.enable_external_storage(&dir).unwrap();
    c.stream_construct(arcs.clone(), config.clone()).unwrap();
    assert!(c.num_spilled_states() > 0);
    for q in 0..50 {
        assert_eq!(
            c.arcs(q).collect::<Vec<_>>(),
            reference.arcs(q).collect::<Vec<_>>()
        );
    }
    // enable_streaming applies the same check to add_arc
    let mut d = CompactFst::<TropicalWeight, DefaultCompactor<_>>::new();
    d.enable_external_storage(&dir).unwrap();
    d.enable_streaming(config.clone());
    for _ in 0..50 {
        d.add_state();
    }
    for (q, a) in &arcs {
        d.add_arc(*q, a.clone());
    }
    assert!(d.num_spilled_states() > 0);
    for q in 0..50 {
        assert_eq!(
            d.arcs(q).collect::<Vec<_>>(),
            reference.arcs(q).collect::<Vec<_>>()
        );
    }
    // adaptive compression with streaming does the same at its window
    let mut a = CompactFst::<TropicalWeight, DefaultCompactor<_>>::new();
    a.enable_external_storage(&dir).unwrap();
    a.enable_adaptive_compression(AdaptiveConfig {
        enable_streaming: true,
        memory_limit: 4_000,
        compression_threshold: 10.0,
        analysis_window: 100,
    });
    for _ in 0..50 {
        a.add_state();
    }
    for (q, x) in &arcs {
        a.add_arc(*q, x.clone());
    }
    assert!(a.num_spilled_states() > 0);
    for q in 0..50 {
        assert_eq!(
            a.arcs(q).collect::<Vec<_>>(),
            reference.arcs(q).collect::<Vec<_>>()
        );
    }
}

#[test]
fn adaptive_compression_recompresses_at_its_window() {
    use arcweight::fst::{AdaptiveConfig, CompactFst, LZ4Compactor};
    let mut f = VectorFst::<TropicalWeight>::new();
    let q = f.add_state();
    f.set_start(q);
    for _ in 0..16 {
        for k in 0..8u32 {
            f.add_arc(q, Arc::new(k + 1, k + 1, TropicalWeight::one(), q));
        }
    }
    // built arc by arc, LZ4 stores literals; a threshold of 0 recompresses at
    // every window, so references form as they would in from_fst
    let mut c = CompactFst::<TropicalWeight, LZ4Compactor<_>>::new();
    c.enable_adaptive_compression(AdaptiveConfig {
        enable_streaming: false,
        memory_limit: usize::MAX,
        compression_threshold: 0.0,
        analysis_window: 128,
    });
    c.add_state();
    c.set_start(q);
    for a in f.arcs(q) {
        c.add_arc(q, a);
    }
    assert_eq!(
        c.num_elements(),
        CompactFst::<_, LZ4Compactor<_>>::from_fst(&f).num_elements()
    );
    assert_eq!(c.arcs(q).collect::<Vec<_>>(), f.arcs(q).collect::<Vec<_>>());
}

/// H1: Huffman codes built from a machine's label frequencies decode every
/// label (0.3.0 gave labels 14 and 270 in frequency order the same code),
/// form a prefix-free code with Kraft sum one, and have the optimal total
/// length: the sum of the merged weights of Huffman's construction, here
/// computed independently with a min-heap of frequencies.
#[test]
fn h1_huffman_codes_are_optimal_prefix_codes_that_decode() {
    use arcweight::fst::{CompactFst, HuffmanCompactor};
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap};
    let mut f = VectorFst::<TropicalWeight>::new();
    for _ in 0..30 {
        f.add_state();
    }
    f.set_start(0);
    let mut x: u64 = 12345;
    for k in 0..3000u32 {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // skewed labels over 600 symbols
        let r = (x >> 33) as u32;
        let label = 1 + (r % 600).min(r % 37 + (k % 3) * 200);
        f.add_arc(
            k % 30,
            Arc::new(label, label % 50, TropicalWeight::one(), (k * 7) % 30),
        );
    }
    let mut h = HuffmanCompactor::<TropicalWeight>::new();
    h.analyze_fst(&f);
    let mut c = CompactFst::with_compactor(h.clone());
    for _ in 0..30 {
        c.add_state();
    }
    c.set_start(0);
    for q in 0..30 {
        for a in f.arcs(q) {
            c.add_arc(q, a);
        }
    }
    for q in 0..30 {
        assert_eq!(
            c.arcs(q).collect::<Vec<_>>(),
            f.arcs(q).collect::<Vec<_>>(),
            "state {q}"
        );
    }
    let mut freq: HashMap<u32, u64> = HashMap::new();
    for q in 0..30 {
        for a in f.arcs(q) {
            *freq.entry(a.ilabel).or_insert(0) += 1;
        }
    }
    let codes: Vec<(u64, u8, u64)> = freq
        .iter()
        .map(|(&l, &n)| {
            let (bits, len) = h.ilabel_code(l).expect("every analysed label has a code");
            (bits, len, n)
        })
        .collect();
    // prefix-free: no code is a prefix of another
    for (i, a) in codes.iter().enumerate() {
        for b in &codes[i + 1..] {
            let m = a.1.min(b.1);
            assert!(
                a.1 == 0 || b.1 == 0 || (a.0 >> (a.1 - m)) != (b.0 >> (b.1 - m)),
                "prefix"
            );
        }
    }
    // Kraft sum one (a complete code) for two or more symbols
    let kraft: f64 = codes.iter().map(|c| 0.5f64.powi(i32::from(c.1))).sum();
    assert!((kraft - 1.0).abs() < 1e-12, "Kraft sum {kraft}");
    // optimal: total length equals the sum of merged weights
    let mut heap: BinaryHeap<Reverse<u64>> = freq.values().map(|&n| Reverse(n)).collect();
    let mut optimal = 0;
    while heap.len() > 1 {
        let (Reverse(a), Reverse(b)) = (heap.pop().unwrap(), heap.pop().unwrap());
        optimal += a + b;
        heap.push(Reverse(a + b));
    }
    let total: u64 = codes.iter().map(|c| u64::from(c.1) * c.2).sum();
    assert_eq!(total, optimal);
}

/// The machines the compression figures in the `CompactFst` documentation
/// are measured on (deterministic; 64-bit targets).
fn named_compression_machines() -> Vec<(&'static str, VectorFst<TropicalWeight>)> {
    let mut x: u64 = 1;
    let mut next = move |n: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % n
    };
    // a trie of 2,000 pseudo-random words of 3 to 8 letters over 26 labels
    let mut trie = VectorFst::<TropicalWeight>::new();
    let root = trie.add_state();
    trie.set_start(root);
    let mut children: std::collections::HashMap<(StateId, u32), StateId> = Default::default();
    for _ in 0..2000 {
        let len = 3 + next(6);
        let mut q = root;
        for _ in 0..len {
            let l = 1 + next(26) as u32;
            q = match children.get(&(q, l)) {
                Some(&r) => r,
                None => {
                    let r = trie.add_state();
                    trie.add_arc(q, Arc::new(l, l, TropicalWeight::one(), r));
                    children.insert((q, l), r);
                    r
                }
            };
        }
        trie.set_final(q, TropicalWeight::one());
    }
    // 1,000 states, 5 arcs each, labels below 1,000, weights 0 to 9
    let mut random = VectorFst::<TropicalWeight>::new();
    for _ in 0..1000 {
        random.add_state();
    }
    random.set_start(0);
    for q in 0..1000 {
        for _ in 0..5 {
            let (i, o, w, t) = (1 + next(999), 1 + next(999), next(10), next(1000));
            random.add_arc(
                q,
                Arc::new(
                    i as u32,
                    o as u32,
                    TropicalWeight::new(w as f32),
                    t as StateId,
                ),
            );
        }
    }
    // a one-state edit transducer over 30 symbols: identity 0, substitution,
    // deletion and insertion 1
    let mut edit = VectorFst::<TropicalWeight>::new();
    let e = edit.add_state();
    edit.set_start(e);
    edit.set_final(e, TropicalWeight::one());
    for a in 1..=30u32 {
        for b in 1..=30u32 {
            edit.add_arc(
                e,
                Arc::new(a, b, TropicalWeight::new(if a == b { 0.0 } else { 1.0 }), e),
            );
        }
        edit.add_arc(e, Arc::new(a, 0, TropicalWeight::new(1.0), e));
        edit.add_arc(e, Arc::new(0, a, TropicalWeight::new(1.0), e));
    }
    vec![("trie", trie), ("random", random), ("edit", edit)]
}

/// Measures `CompactFst::compression_ratio` of every compactor on the named
/// machines; these are the figures the documentation states.
#[test]
fn compression_ratios_of_the_named_machines() {
    use arcweight::fst::{
        BitPackCompactor, CompactFst, ContextCompactor, DefaultCompactor, DeltaCompactor,
        HuffmanCompactor, LZ4Compactor, RunLengthCompactor, VarIntCompactor,
    };
    let mut table = Vec::new();
    for (name, f) in named_compression_machines() {
        // the denominator, derived here from the documented model on 64-bit
        // targets: a 144-byte record per state, and 16 bytes per arc for the
        // states whose arcs do not fit the eight inline; the same on every
        // target and compiler, whatever layout they give the record
        let vector_bytes: usize = (0..f.num_states() as StateId)
            .map(|q| {
                let k = f.num_arcs(q);
                144 + if k > 8 { 16 * k } else { 0 }
            })
            .sum();
        let d = CompactFst::<_, DefaultCompactor<_>>::from_fst(&f);
        assert_eq!(
            d.compression_ratio(),
            d.storage_bytes() as f64 / vector_bytes as f64,
            "{name}: the denominator is not the documented model"
        );
        let mut h = HuffmanCompactor::new();
        h.analyze_fst(&f);
        let huffman = copy_into(&f, CompactFst::with_compactor(h));
        let row = [
            (
                "default",
                CompactFst::<_, DefaultCompactor<_>>::from_fst(&f).compression_ratio(),
            ),
            (
                "bitpack",
                copy_into(
                    &f,
                    CompactFst::with_compactor(BitPackCompactor::new(10, 10, 12)),
                )
                .compression_ratio(),
            ),
            (
                "delta",
                CompactFst::<_, DeltaCompactor<_>>::from_fst(&f).compression_ratio(),
            ),
            (
                "varint",
                CompactFst::<_, VarIntCompactor<_>>::from_fst(&f).compression_ratio(),
            ),
            (
                "runlength",
                CompactFst::<_, RunLengthCompactor<_>>::from_fst(&f).compression_ratio(),
            ),
            ("huffman", huffman.compression_ratio()),
            (
                "lz4",
                CompactFst::<_, LZ4Compactor<_>>::from_fst(&f).compression_ratio(),
            ),
            (
                "context",
                CompactFst::<_, ContextCompactor<_>>::from_fst(&f).compression_ratio(),
            ),
        ];
        println!(
            "{name} ({} states, {} arcs): {:?}",
            f.num_states(),
            f.num_arcs_total(),
            row.iter()
                .map(|(n, r)| format!("{n} {r:.3}"))
                .collect::<Vec<_>>()
        );
        table.push((name, row));
    }
    // the figures stated in the module documentation of `CompactFst`
    let documented: [(&str, [f64; 8]); 3] = [
        (
            "trie",
            [0.303, 0.220, 0.220, 0.220, 0.445, 0.220, 0.303, 0.221],
        ),
        (
            "random",
            [0.861, 0.444, 0.524, 0.501, 1.710, 0.475, 0.861, 0.519],
        ),
        (
            "edit",
            [1.240, 0.497, 0.265, 0.435, 0.367, 0.435, 1.240, 0.080],
        ),
    ];
    for ((name, row), (dname, d)) in table.iter().zip(documented) {
        assert_eq!(*name, dname);
        // the packing compactors (delta, varint, Huffman, context) store
        // every one of these machines in less than a vector machine
        for (c, r) in row {
            if ["delta", "varint", "huffman", "context"].contains(c) {
                assert!(*r < 1.0, "{name} {c}: {r:.4} is not below 1");
            }
        }
        for ((c, r), e) in row.iter().zip(d) {
            assert!(
                (r - e).abs() < 0.0005,
                "{name} {c}: measured {r:.4}, documented {e}"
            );
        }
    }
}

// === OpenFst `tropical64` files ===
//
// `tests/golden/openfst/t64_*` were written by OpenFst through
// `tests/golden/openfst_tropical64.py`, which registers OpenFst's
// `TropicalWeightTpl<double>` arc type (`tropical64-arc.cc`); the listings
// hold every weight exactly (`repr`), and most costs are ones `f32` cannot
// hold, so every comparison here is exact.

/// The `tropical64` golden names, from `t64_index.txt`.
fn tropical64_names() -> Vec<String> {
    std::fs::read_to_string(golden_dir().join("t64_index.txt"))
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect()
}

/// The machine of a listing, built directly.
fn listed<W: Semiring>(l: &Listing, n: usize, make: impl Fn(f64) -> W) -> VectorFst<W> {
    let mut f = VectorFst::new();
    for _ in 0..n {
        f.add_state();
    }
    if let Some(s) = l.start {
        f.set_start(s);
    }
    for &(q, w) in &l.finals {
        f.set_final(q, make(w));
    }
    for &(q, i, o, w, n) in &l.arcs {
        f.add_arc(q, Arc::new(i, o, make(w), n));
    }
    f
}

fn same_machine<W: Semiring>(a: &VectorFst<W>, b: &VectorFst<W>) -> bool {
    a.start() == b.start()
        && a.num_states() == b.num_states()
        && a.states().all(|q| {
            a.final_weight(q) == b.final_weight(q)
                && a.arcs(q).collect::<Vec<_>>() == b.arcs(q).collect::<Vec<_>>()
        })
}

#[test]
fn reads_tropical64_files_written_by_openfst() {
    use arcweight::io::read_openfst;
    let names = tropical64_names();
    assert_eq!(names.len(), 20);
    let mut narrowed = 0;
    let mut consts = 0;
    for name in &names {
        let dir = golden_dir();
        let l = parse(&std::fs::read_to_string(dir.join(format!("{name}.txt"))).unwrap());
        assert_eq!(l.arc_type, "tropical64");
        let bytes = std::fs::read(dir.join(format!("{name}.fst"))).unwrap();
        let f: VectorFst<Tropical64Weight> = read_openfst(&mut &bytes[..]).unwrap();
        let expected = listed(&l, f.num_states(), Tropical64Weight::new);
        assert!(same_machine(&f, &expected), "{name}");
        // the listing's highest state is a lower bound on the state count
        assert!(l.arcs.iter().all(|a| (a.4 as usize) < f.num_states()));
        // the const form OpenFst wrote is the same machine
        let c = dir.join(format!("{}.fst", name.replace("t64_", "t64_const_")));
        if c.exists() {
            let g: VectorFst<Tropical64Weight> =
                read_openfst(&mut &std::fs::read(c).unwrap()[..]).unwrap();
            assert!(same_machine(&f, &g), "{name} const");
            consts += 1;
        }
        // our writer: arc type `tropical64`, 8-byte weights, and the same
        // machine back
        let mut out = Vec::new();
        arcweight::io::write_openfst(&f, &mut out).unwrap();
        assert!(out.windows(10).any(|w| w == b"tropical64"));
        let g: VectorFst<Tropical64Weight> = read_openfst(&mut &out[..]).unwrap();
        assert!(same_machine(&f, &g), "{name} round trip");
        // the 32-bit tropical and the log readers refuse a tropical64 file
        assert!(
            read_openfst::<TropicalWeight, VectorFst<TropicalWeight>, _>(&mut &bytes[..]).is_err()
        );
        assert!(read_openfst::<LogWeight, VectorFst<LogWeight>, _>(&mut &bytes[..]).is_err());
        // the golden costs are ones f32 does not hold
        narrowed += l
            .arcs
            .iter()
            .map(|a| a.3)
            .chain(l.finals.iter().map(|f| f.1))
            .filter(|&w| f64::from(w as f32) != w)
            .count();
    }
    assert_eq!(consts, 10);
    assert!(narrowed >= 40, "{narrowed} costs that f32 rounds");
}

/// `Tropical64Weight` reads the 32-bit `standard` files OpenFst wrote,
/// widening each cost exactly, and refuses the log files.
#[test]
fn tropical64_reads_standard_files_widened() {
    use arcweight::io::read_openfst;
    let dir = golden_dir();
    let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
    let mut seen = 0;
    for name in index.lines() {
        let bytes = std::fs::read(dir.join(format!("{name}.fst"))).unwrap();
        let l = parse(&std::fs::read_to_string(dir.join(format!("{name}.txt"))).unwrap());
        let wide =
            read_openfst::<Tropical64Weight, VectorFst<Tropical64Weight>, _>(&mut &bytes[..]);
        if l.arc_type != "standard" {
            assert!(wide.is_err(), "{name}: {}", l.arc_type);
            continue;
        }
        let wide = wide.unwrap();
        let narrow: VectorFst<TropicalWeight> = read_openfst(&mut &bytes[..]).unwrap();
        let widened: VectorFst<Tropical64Weight> =
            arcweight::algorithms::convert_semiring(&narrow).unwrap();
        assert!(same_machine(&wide, &widened), "{name}");
        seen += 1;
    }
    assert!(seen > 0);
}

/// OpenFst, with the `tropical64` arc type registered, reads the files this
/// crate writes and finds them equal, with delta 0, to the machines it wrote
/// (`openfst_tropical64.py --check`). The extension is built once into the
/// test's target directory. Skips with a printed reason when no interpreter
/// with pynini is found.
#[test]
fn openfst_reads_tropical64_files_this_crate_writes() {
    use arcweight::io::read_openfst;
    let Some(python) = openfst_python() else {
        return;
    };
    let ext = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("openfst-tropical64-ext");
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("openfst-tropical64-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    let script =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/openfst_tropical64.py");
    let run = |out: &std::path::Path| {
        std::process::Command::new(&python)
            .arg("-I")
            .arg(&script)
            .arg(&ext)
            .arg("--check")
            .arg(golden_dir())
            .arg(out)
            .output()
            .unwrap()
    };
    let write_all = |perturb: bool| {
        for name in tropical64_names() {
            let bytes = std::fs::read(golden_dir().join(format!("{name}.fst"))).unwrap();
            let mut f: VectorFst<Tropical64Weight> = read_openfst(&mut &bytes[..]).unwrap();
            if perturb && name == "t64_0" {
                // the first cost of state 0 moved by one ulp: the check must see it
                let arcs: Vec<_> = f.arcs(0).collect();
                f.delete_arcs(0);
                for (k, a) in arcs.into_iter().enumerate() {
                    let v = *a.weight.value();
                    let w = Tropical64Weight::new(if k == 0 {
                        f64::from_bits(v.to_bits() + 1)
                    } else {
                        v
                    });
                    f.add_arc(0, Arc::new(a.ilabel, a.olabel, w, a.nextstate));
                }
            }
            let mut buf = Vec::new();
            arcweight::io::write_openfst(&f, &mut buf).unwrap();
            std::fs::write(out.join(format!("{name}.fst")), buf).unwrap();
        }
    };
    write_all(false);
    let o = run(&out);
    let stdout = String::from_utf8_lossy(&o.stdout);
    assert!(
        o.status.success(),
        "openfst_tropical64.py --check failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert_eq!(
        stdout.trim(),
        "OpenFst read all 20 tropical64 files written by arcweight"
    );
    // the check is exact: a one-ulp change of one cost fails it
    write_all(true);
    assert!(
        !run(&out).status.success(),
        "a perturbed file passed the check"
    );
    std::fs::remove_dir_all(&out).unwrap();
}
