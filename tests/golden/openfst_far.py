"""Writes OpenFst FAR archives with pynini for the format tests, and has
OpenFst read the archives this crate writes.

The golden machines of each arc type (`case_N.fst`, written by
`openfst_files.py`) go into one archive per arc type and FAR type
(`sttable`, `stlist`), keyed `case_N` in sorted order:
`far_<arc type>_<far type>.far`. Run with the pynini virtual environment:

    python tests/golden/openfst_far.py tests/golden/openfst
    python tests/golden/openfst_far.py --check tests/golden/openfst OURS

The second form reads every `far_*.far` archive in OURS with OpenFst's
`FarReader` and compares each entry with the golden machine of its name.
"""

import os
import sys

import pywrapfst


def main(out):
    names = sorted(n[:-4] for n in os.listdir(out) if n.startswith("case_") and n.endswith(".fst"))
    by_type = {}
    for name in names:
        f = pywrapfst.Fst.read(f"{out}/{name}.fst")
        by_type.setdefault(f.arc_type(), []).append((name, f))
    for arc_type, entries in sorted(by_type.items()):
        for far_type in ("sttable", "stlist"):
            path = f"{out}/far_{arc_type}_{far_type}.far"
            w = pywrapfst.FarWriter.create(path, arc_type=arc_type, far_type=far_type)
            for name, f in entries:
                w[name] = f
            del w  # the archive is finished when the writer is destroyed


def close(a, b):
    a, b = float(str(a)), float(str(b))
    if a == b:
        return True
    return abs(a - b) <= 1e-6 * max(abs(a), 1.0)


def same(golden, mine, name):
    assert mine.start() == golden.start(), name
    assert mine.num_states() == golden.num_states(), name
    for q in golden.states():
        assert close(mine.final(q), golden.final(q)), (name, q)
        a = list(golden.arcs(q))
        b = list(mine.arcs(q))
        assert len(a) == len(b), (name, q)
        for x, y in zip(a, b):
            assert (x.ilabel, x.olabel, x.nextstate) == (y.ilabel, y.olabel, y.nextstate), (name, q)
            assert close(x.weight, y.weight), (name, q)


def check(golden, ours):
    archives = sorted(n for n in os.listdir(ours) if n.startswith("far_") and n.endswith(".far"))
    assert archives, f"no far_*.far archives in {ours}"
    total = 0
    far_types = set()
    for archive in archives:
        reader = pywrapfst.FarReader.open(f"{ours}/{archive}")
        far_types.add(reader.far_type())
        n = 0
        while not reader.done():
            name = reader.get_key()
            mine = reader.get_fst()
            same(pywrapfst.Fst.read(f"{golden}/{name}.fst"), mine, f"{archive}:{name}")
            n += 1
            total += 1
            reader.next()
        assert n > 0, archive
    print(f"OpenFst read {len(archives)} archives ({total} entries, far types "
          f"{' '.join(sorted(far_types))}) written by arcweight")


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1])
