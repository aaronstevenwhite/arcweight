"""Reads the files OpenFst wrote (``tests/golden/openfst/``, written by pynini with
``tests/golden/openfst_files.py``) and compares them with OpenFst's own listing of each
file; then writes each machine back and reads it again."""

from pathlib import Path

import pytest

import arcweight as aw

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden" / "openfst"
CASES = (GOLDEN / "index.txt").read_text().split() if GOLDEN.is_dir() else []


def _listing(name):
    out = {"start": None, "finals": [], "arcs": [], "isyms": []}
    for line in (GOLDEN / f"{name}.txt").read_text().splitlines():
        f = line.split()
        if f[0] == "arc_type":
            out["arc_type"] = f[1]
        elif f[0] == "start":
            out["start"] = int(f[1]) if int(f[1]) >= 0 else None
        elif f[0] == "final":
            out["finals"].append((int(f[1]), float(f[2])))
        elif f[0] == "arc":
            q, i, o, w, n = f[1:6]
            out["arcs"].append((int(q), int(i), int(o), float(w), int(n)))
        elif f[0] == "isym":
            out["isyms"].append((int(f[1]), f[2]))
    return out


def _contents(fst):
    finals = [(q, fst.final_weight(q)) for q in fst.states() if fst.is_final(q)]
    arcs = [(q, a.ilabel, a.olabel, a.weight, a.nextstate) for q in fst.states() for a in fst.arcs(q)]
    return finals, arcs


@pytest.mark.skipif(
    not CASES,
    reason="needs the golden files of the repository checkout, not shipped in the sdist: "
    "https://github.com/aaronstevenwhite/arcweight/tree/main/tests/golden/openfst",
)
@pytest.mark.parametrize("name", CASES)
def test_reads_files_written_by_openfst(name, tmp_path):
    expected = _listing(name)
    fst = aw.read_openfst(GOLDEN / f"{name}.fst")
    assert fst.semiring == ("tropical" if expected["arc_type"] == "standard" else "log")
    assert fst.start == expected["start"]
    finals, arcs = _contents(fst)
    assert [q for q, _ in finals] == [q for q, _ in expected["finals"]]
    assert [w for _, w in finals] == pytest.approx([w for _, w in expected["finals"]], rel=1e-6)
    assert [a[:3] + a[4:] for a in arcs] == [a[:3] + a[4:] for a in expected["arcs"]]
    assert [a[3] for a in arcs] == pytest.approx([a[3] for a in expected["arcs"]], rel=1e-6)
    if expected["isyms"]:
        table = fst.input_symbols
        assert [(k, table.symbol(k)) for k, _ in expected["isyms"]] == expected["isyms"]
    else:
        assert fst.input_symbols is None and fst.output_symbols is None
    # written back with this package's writer, the file reads to the same machine
    aw.write_openfst(fst, tmp_path / "out.fst")
    again = aw.read_openfst(tmp_path / "out.fst")
    assert again.semiring == fst.semiring and again.start == fst.start
    assert _contents(again) == _contents(fst)
