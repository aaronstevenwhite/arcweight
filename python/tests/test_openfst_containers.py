"""OpenFst ``const`` files, aligned files and FAR archives: the golden files OpenFst wrote
(``tests/golden/openfst/``, written by ``tests/golden/openfst_const.py``,
``openfst_aligned.py`` and ``openfst_far.py``) read to the same machines as the ``vector`` files they were made from;
archives written here read back identically and, where pynini is installed, read in
OpenFst to the same machines."""

import os
from pathlib import Path

import pytest

import arcweight as aw

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden" / "openfst"
CONST = sorted(p.stem for p in GOLDEN.glob("const_*.fst")) if GOLDEN.is_dir() else []
FARS = sorted(p.stem for p in GOLDEN.glob("far_*.far")) if GOLDEN.is_dir() else []
needs_golden = pytest.mark.skipif(
    not GOLDEN.is_dir(),
    reason="needs the golden files of the repository checkout, not shipped in the sdist: "
    "https://github.com/aaronstevenwhite/arcweight/tree/main/tests/golden/openfst",
)

try:
    import pywrapfst
except ImportError:  # pynini (OpenFst's Python wrapper) is optional
    pywrapfst = None


def _contents(fst):
    finals = [(q, fst.final_weight(q)) for q in fst.states() if fst.is_final(q)]
    arcs = [(q, a.ilabel, a.olabel, a.weight, a.nextstate) for q in fst.states() for a in fst.arcs(q)]
    return fst.semiring, fst.start, fst.num_states, finals, arcs


def _symbols(fst):
    return [None if t is None else list(zip(t.keys(), t.symbols()))
            for t in (fst.input_symbols, fst.output_symbols)]


@needs_golden
def test_every_golden_machine_with_a_start_state_has_a_const_file():
    # openfst_const.py skips the three machines without a start state (pywrapfst
    # crashes converting them); every other vector file has its const twin
    assert len(CONST) == 37


@needs_golden
@pytest.mark.parametrize("name", CONST)
def test_const_files_read_as_their_vector_files(name):
    case = name.replace("const_", "case_")
    const = aw.read_openfst(GOLDEN / f"{name}.fst")
    vector = aw.read_openfst(GOLDEN / f"{case}.fst")
    assert _contents(const) == _contents(vector)
    assert _symbols(const) == _symbols(vector)


ALIGNED = sorted(p.stem for p in GOLDEN.glob("aligned*_*.fst")) if GOLDEN.is_dir() else []


@needs_golden
@pytest.mark.parametrize("name", ALIGNED)
def test_aligned_files_read_as_their_vector_files(name):
    # OpenFst's --fst_align layout (tests/golden/openfst_aligned.py): aligned const
    # (aligned_N) and aligned vector (alignedvec_N) files
    case = "case_" + name.split("_")[1]
    aligned = aw.read_openfst(GOLDEN / f"{name}.fst")
    vector = aw.read_openfst(GOLDEN / f"{case}.fst")
    assert _contents(aligned) == _contents(vector)
    assert _symbols(aligned) == _symbols(vector)


def _cases_of(arc_type):
    out = {}
    for p in sorted(GOLDEN.glob("case_*.txt")):
        for line in p.read_text().splitlines():
            if line.startswith("arc_type"):
                if line.split()[1] == arc_type:
                    out[p.stem] = aw.read_openfst(GOLDEN / f"{p.stem}.fst")
                break
    return out


@needs_golden
@pytest.mark.parametrize("name", FARS)
def test_far_archives_written_by_openfst(name, tmp_path):
    arc_type = name.split("_")[1]
    expected = _cases_of(arc_type)
    if name.endswith("_aligned"):
        # the aligned archives hold the aligned const machines (aligned_N), which exist
        # only for the machines pywrapfst could convert
        converted = {p.stem.replace("aligned_", "case_") for p in GOLDEN.glob("aligned_*.fst")}
        expected = {k: f for k, f in expected.items() if k in converted}
    got = aw.read_openfst_far(GOLDEN / f"{name}.far")
    assert list(got) == sorted(expected)  # pynini added the keys in sorted order
    for key, fst in got.items():
        assert _contents(fst) == _contents(expected[key]), key
        # each entry carries the tables it was written with: openfst_far.py adds the
        # machines of the case_N.fst files, and pywrapfst 2.1.7's FarReader returns every
        # entry of these archives with input and output tables equal to its case file's
        # (154 entries, no difference), so the tables read here are the case file's
        assert _symbols(fst) == _symbols(expected[key]), key
    # the comparison is not vacuous: some golden machines carry tables
    assert any(f.input_symbols is not None for f in got.values())
    # written here in both layouts, the archive reads back to the same machines
    for far_type in ("sttable", "stlist"):
        out = tmp_path / f"{far_type}.far"
        aw.write_openfst_far(out, got, far_type=far_type)
        back = aw.read_openfst_far(out)
        assert list(back) == list(got)
        assert [_contents(f) for f in back.values()] == [_contents(f) for f in got.values()]


@needs_golden
def test_far_refusals(tmp_path):
    good = (GOLDEN / "far_standard_sttable.far").read_bytes()
    (tmp_path / "magic.far").write_bytes(b"\0\0\0\0" + good[4:])
    with pytest.raises(aw.FormatError, match="magic"):
        aw.read_openfst_far(tmp_path / "magic.far")
    (tmp_path / "short.far").write_bytes(good[:-3])
    with pytest.raises(aw.FormatError):
        aw.read_openfst_far(tmp_path / "short.far")
    fst = aw.Fst("tropical")
    fst.add_state()
    fst.start = 0
    with pytest.raises(aw.InvalidMachineError):
        aw.write_openfst_far(tmp_path / "empty_key.far", {"": fst})
    with pytest.raises(aw.SemiringError):
        aw.write_openfst_far(tmp_path / "real.far", {"a": aw.Fst("real")})
    with pytest.raises(aw.SemiringError):
        aw.write_openfst_far(tmp_path / "mixed.far", {"a": fst, "b": aw.Fst("log")})
    with pytest.raises(ValueError, match="FAR type"):
        aw.write_openfst_far(tmp_path / "x.far", {"a": fst}, far_type="sstable")


def test_sttable_entries_are_written_in_key_order_and_stlist_in_mapping_order(tmp_path):
    machines = {}
    for key, w in (("b", 2.0), ("a", 1.0), ("c", 3.0)):
        f = aw.Fst("log")
        f.add_state()
        f.start = 0
        f.set_final(0, w)
        machines[key] = f
    aw.write_openfst_far(tmp_path / "t.far", machines)
    aw.write_openfst_far(tmp_path / "l.far", machines, far_type="stlist")
    t, lst = aw.read_openfst_far(tmp_path / "t.far"), aw.read_openfst_far(tmp_path / "l.far")
    assert list(t) == ["a", "b", "c"] and list(lst) == ["b", "a", "c"]
    assert [f.final_weight(0) for f in t.values()] == [1.0, 2.0, 3.0]
    assert all(f.semiring == "log" for f in lst.values())


@needs_golden
@pytest.mark.skipif(
    pywrapfst is None and not os.environ.get("ARCWEIGHT_REQUIRE_OPENFST"),
    reason="needs pynini, https://pypi.org/project/pynini/ (set ARCWEIGHT_REQUIRE_OPENFST=1 "
    "to fail instead of skipping)",
)
@pytest.mark.parametrize("far_type", ["sttable", "stlist"])
def test_openfst_reads_archives_written_here(far_type, tmp_path):
    for arc_type in ("standard", "log64"):
        machines = _cases_of("standard" if arc_type == "standard" else "log64")
        path = tmp_path / f"{arc_type}.far"
        aw.write_openfst_far(path, machines, far_type=far_type)
        reader = pywrapfst.FarReader.open(str(path))
        assert reader.far_type() == far_type and reader.arc_type() == arc_type
        seen = []
        while not reader.done():
            key, theirs = reader.get_key(), reader.get_fst()
            ours = machines[key]
            assert theirs.start() == (ours.start if ours.start is not None else -1)
            for q in ours.states():
                arcs = [(a.ilabel, a.olabel, float(a.weight), a.nextstate) for a in theirs.arcs(q)]
                assert [a[:2] + a[3:] for a in arcs] == [
                    (a.ilabel, a.olabel, a.nextstate) for a in ours.arcs(q)
                ]
                assert [a[2] for a in arcs] == pytest.approx([a.weight for a in ours.arcs(q)], rel=1e-6)
            seen.append(key)
            reader.next()
        assert seen == sorted(machines)
