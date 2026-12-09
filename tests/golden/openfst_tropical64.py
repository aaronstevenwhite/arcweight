"""Writes and checks OpenFst `tropical64` files (`TropicalWeightTpl<double>`).

The OpenFst library that pynini ships registers the arc types `standard`,
`log` and `log64` only. `tropical64-arc.cc`, next to this script, registers
`tropical64` (vector and const machines, the script-level operations and the
weight class) the way OpenFst loads an arc type it does not know: from a
shared object named `tropical64-arc.dylib` (`.so` on Linux) on the library
search path. This script compiles that object into EXT_DIR with the C++
compiler (`CXX`, else `c++`) against the headers and libraries of the
interpreter's prefix, when it is not there yet, and then runs itself again
with EXT_DIR on the library search path.

    python tests/golden/openfst_tropical64.py EXT_DIR tests/golden/openfst
    python tests/golden/openfst_tropical64.py EXT_DIR --check GOLDEN OURS

The first form writes `t64_N.fst` (20 vector machines, 10 of them also as
`t64_const_N.fst`) and the listing `t64_N.txt`, whose weights are written
with `repr`, so they are exact. The costs are chosen so that `f32` cannot
hold them (`1e3 + k * 1e-9` and the like). The second form has OpenFst read
the files arcweight wrote into OURS and compares them with the golden
machines by `equal` with delta 0, which compares every weight exactly.
"""

import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"
SEARCH = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"


def ensure_extension(ext_dir):
    """Builds the arc-type extension into `ext_dir` unless it is there, and
    re-executes this script with `ext_dir` on the library search path."""
    os.makedirs(ext_dir, exist_ok=True)
    lib = os.path.join(ext_dir, "tropical64-arc" + SUFFIX)
    if not os.path.exists(lib):
        prefix = sys.prefix
        cxx = os.environ.get("CXX", "c++")
        tmp = lib + f".{os.getpid()}.tmp"
        subprocess.run(
            [cxx, "-std=c++17", "-O1", "-shared", "-fPIC",
             f"-I{prefix}/include", f"-L{prefix}/lib", "-lfst", "-lfstscript",
             f"-Wl,-rpath,{prefix}/lib", "-o", tmp,
             os.path.join(HERE, "tropical64-arc.cc")],
            check=True,
        )
        os.replace(tmp, lib)
    paths = os.environ.get(SEARCH, "").split(os.pathsep)
    if ext_dir not in paths:
        env = dict(os.environ)
        env[SEARCH] = os.pathsep.join([ext_dir] + [p for p in paths if p])
        os.execve(sys.executable, [sys.executable, "-I"] + sys.argv, env)


def costs(rng):
    """A cost: a large value plus a part below the `f32` resolution there, a
    negative value likewise, a uniform value, an integer, or a magnitude near
    1e-30 with more digits than `f32` holds."""
    k = rng.randint(1, 9)
    return rng.choice([
        1e3 + k * 1e-9,
        -2.5 + k * 1e-12,
        rng.uniform(0, 4),
        float(rng.randint(-3, 3)),
        rng.uniform(-1, 1) * 1e-30,
    ])


def main(out):
    import pywrapfst as fst

    rng = random.Random(20261210)
    names = []
    for n in range(20):
        f = fst.VectorFst("tropical64")
        assert f.arc_type() == "tropical64" and f.weight_type() == "tropical64"
        ns = rng.randint(1, 6)
        for _ in range(ns):
            f.add_state()
        lines = []
        start = rng.randrange(ns)
        f.set_start(start)
        lines.append(f"start {start}")
        for q in range(ns):
            if rng.random() < 0.5:
                w = costs(rng)
                f.set_final(q, fst.Weight("tropical64", w))
                lines.append(f"final {q} {w!r}")
            for _ in range(rng.randint(0, 3)):
                il, ol, d, w = rng.randint(0, 9), rng.randint(0, 9), rng.randrange(ns), costs(rng)
                f.add_arc(q, fst.Arc(il, ol, fst.Weight("tropical64", w), d))
                lines.append(f"arc {q} {il} {ol} {w!r} {d}")
        name = f"t64_{n}"
        f.write(f"{out}/{name}.fst")
        if n % 2 == 0:
            c = fst.convert(f, "const")
            assert c.fst_type() == "const" and c.arc_type() == "tropical64"
            c.write(f"{out}/t64_const_{n}.fst")
        with open(f"{out}/{name}.txt", "w") as fh:
            fh.write("arc_type tropical64\n" + "\n".join(lines) + "\n")
        names.append(name)
    with open(f"{out}/t64_index.txt", "w") as fh:
        fh.write("\n".join(names) + "\n")


def check(golden, ours):
    import pywrapfst as fst

    names = open(f"{golden}/t64_index.txt").read().split()
    for name in names:
        theirs = fst.Fst.read(f"{golden}/{name}.fst")
        mine = fst.Fst.read(f"{ours}/{name}.fst")
        assert mine.arc_type() == "tropical64", (name, mine.arc_type())
        # `equal` with delta 0 compares every weight exactly
        assert fst.equal(mine, theirs, delta=0.0), name
    print(f"OpenFst read all {len(names)} tropical64 files written by arcweight")


if __name__ == "__main__":
    ensure_extension(os.path.abspath(sys.argv[1]))
    if sys.argv[2] == "--check":
        check(sys.argv[3], sys.argv[4])
    else:
        main(sys.argv[2])
