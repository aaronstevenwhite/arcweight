"""Writes OpenFst FAR archives with pynini for the format tests.

The golden machines of each arc type (`case_N.fst`, written by
`openfst_files.py`) go into one archive per arc type and FAR type
(`sttable`, `stlist`), keyed `case_N` in sorted order:
`far_<arc type>_<far type>.far`. Run with the pynini virtual environment:

    python tests/golden/openfst_far.py tests/golden/openfst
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


if __name__ == "__main__":
    main(sys.argv[1])
