"""Writes aligned OpenFst files with pynini for the format tests.

OpenFst aligns a `const` file's sections to 16-byte boundaries of the
stream when its global flag `--fst_align` is set (the file is then of
version 1). pywrapfst has no option for it, so this script sets the flag
`FST_FLAGS_fst_align` in the OpenFst library pynini loads, through ctypes.
For every vector file `case_N.fst` that `openfst_files.py` wrote:

- `aligned_N.fst`: the machine converted to `const`, written aligned;
- `alignedvec_N.fst`: the vector machine written with the flag set (OpenFst
  marks the header aligned and writes the same layout).

Then, per arc type, one `sttable` and one `stlist` archive of the aligned
`const` machines, `far_<arc type>_<far type>_aligned.far`, whose entries are
aligned in the position of the archive. Run with the pynini virtual
environment:

    python tests/golden/openfst_aligned.py tests/golden/openfst
"""

import ctypes
import glob
import os
import subprocess
import sys

import pywrapfst


def set_align(on):
    libdir = os.path.join(os.path.dirname(pywrapfst.__file__), "..", "pynini.libs")
    lib = ctypes.CDLL(glob.glob(os.path.join(libdir, "libfst-*.so*"))[0])
    ctypes.c_bool.in_dll(lib, "FST_FLAGS_fst_align").value = on


def one(src, out, name):
    set_align(True)
    f = pywrapfst.Fst.read(src)
    f.write(f"{out}/{name.replace('case_', 'alignedvec_')}")
    c = pywrapfst.convert(f, "const")
    assert c.fst_type() == "const", c.fst_type()
    c.write(f"{out}/{name.replace('case_', 'aligned_')}")


def archives(out):
    set_align(True)
    names = sorted(n[:-4] for n in os.listdir(out) if n.startswith("aligned_") and n.endswith(".fst"))
    by_type = {}
    for name in names:
        f = pywrapfst.Fst.read(f"{out}/{name}.fst")
        by_type.setdefault(f.arc_type(), []).append((name.replace("aligned_", "case_"), f))
    for arc_type, entries in sorted(by_type.items()):
        for far_type in ("sttable", "stlist"):
            path = f"{out}/far_{arc_type}_{far_type}_aligned.far"
            w = pywrapfst.FarWriter.create(path, arc_type=arc_type, far_type=far_type)
            for key, f in entries:
                w[key] = f
            del w


def main(out):
    # pywrapfst 2.1.6 crashes converting a machine without a start state, so
    # each conversion runs in its own process and those machines are skipped.
    for name in sorted(os.listdir(out)):
        if name.startswith("case_") and name.endswith(".fst"):
            r = subprocess.run([sys.executable, __file__, "--one", f"{out}/{name}", out, name])
            if r.returncode != 0:
                print(f"skipped {name}: conversion failed ({r.returncode})", file=sys.stderr)
                for prefix in ("aligned_", "alignedvec_"):
                    p = f"{out}/{name.replace('case_', prefix)}"
                    if os.path.exists(p):
                        os.remove(p)
    subprocess.run([sys.executable, __file__, "--archives", out], check=True)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "--archives":
        archives(sys.argv[2])
    else:
        main(sys.argv[1])
