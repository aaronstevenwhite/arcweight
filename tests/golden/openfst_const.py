"""Writes OpenFst `const` files with pynini for the format tests.

For every vector file `case_N.fst` that `openfst_files.py` wrote, OpenFst
converts the machine to its `const` type and writes `const_N.fst`; the
listing `case_N.txt` describes both. Run with the pynini virtual
environment:

    python tests/golden/openfst_const.py tests/golden/openfst
"""

import os
import subprocess
import sys

import pywrapfst


def convert(src, dst):
    f = pywrapfst.Fst.read(src)
    c = pywrapfst.convert(f, "const")
    assert c.fst_type() == "const", c.fst_type()
    c.write(dst)


def main(out):
    # pywrapfst 2.1.6 crashes converting a machine without a start state, so
    # each conversion runs in its own process and those machines are skipped.
    for name in sorted(os.listdir(out)):
        if name.startswith("case_") and name.endswith(".fst"):
            dst = f"{out}/{name.replace('case_', 'const_')}"
            r = subprocess.run([sys.executable, __file__, "--one", f"{out}/{name}", dst])
            if r.returncode != 0:
                print(f"skipped {name}: conversion failed ({r.returncode})", file=sys.stderr)
                if os.path.exists(dst):
                    os.remove(dst)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        convert(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1])
