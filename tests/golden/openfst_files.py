"""Writes OpenFst binary files with pynini for the format round-trip tests.

Each case is a random machine written by OpenFst as `case_N.fst` together
with `case_N.txt`, a plain listing of what OpenFst holds (start state, final
weights, arcs, symbol tables), which the Rust test compares with what it
reads. Run with the pynini virtual environment:

    python tests/golden/openfst_files.py tests/golden/openfst
"""

import random
import struct
import sys

import pynini


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def main(out):
    rng = random.Random(20261209)
    cases = []
    for n in range(40):
        arc_type = ["standard", "log", "log64"][n % 3]
        f = pynini.Fst(arc_type)
        ns = rng.randint(0, 6)
        for _ in range(ns):
            f.add_state()
        lines = []
        if ns and rng.random() < 0.9:
            f.set_start(rng.randrange(ns))
        lines.append(f"start {f.start()}")
        wt = f.weight_type()
        for q in range(ns):
            if rng.random() < 0.5:
                w = f32(rng.uniform(-2, 5)) if arc_type != "log64" else rng.uniform(-2, 5)
                f.set_final(q, pynini.Weight(wt, w))
            for _ in range(rng.randint(0, 3)):
                il, ol = rng.randint(0, 9), rng.randint(0, 9)
                w = rng.uniform(0, 4)
                if arc_type != "log64":
                    w = f32(w)
                d = rng.randrange(ns)
                f.add_arc(q, pynini.Arc(il, ol, pynini.Weight(wt, w), d))
        syms = n % 4 == 0
        if syms:
            st = pynini.SymbolTable()
            st.add_symbol("<eps>", 0)
            for k in (1, 2, 3, 7, 9, 1000):
                st.add_symbol(f"s{k}", k)
            f.set_input_symbols(st)
            f.set_output_symbols(st)
        for q in f.states():
            fw = f.final(q)
            if fw != pynini.Weight.zero(wt):
                lines.append(f"final {q} {float(str(fw))!r}")
            for a in f.arcs(q):
                lines.append(f"arc {q} {a.ilabel} {a.olabel} {float(str(a.weight))!r} {a.nextstate}")
        if syms:
            for k, s in f.input_symbols():
                lines.append(f"isym {k} {s}")
        name = f"case_{n}"
        f.write(f"{out}/{name}.fst")
        with open(f"{out}/{name}.txt", "w") as fh:
            fh.write(f"arc_type {arc_type}\n" + "\n".join(lines) + "\n")
        cases.append(name)
    with open(f"{out}/index.txt", "w") as fh:
        fh.write("\n".join(cases) + "\n")




def close(a, b):
    a, b = float(str(a)), float(str(b))
    if a == b:
        return True
    return abs(a - b) <= 1e-6 * max(abs(a), 1.0)


def check(golden, ours):
    """Has OpenFst read the files this crate wrote and compares them with the
    listings: python tests/golden/openfst_files.py --check GOLDEN OURS."""
    names = open(f"{golden}/index.txt").read().split()
    for name in names:
        theirs = pynini.Fst.read(f"{golden}/{name}.fst")
        mine = pynini.Fst.read(f"{ours}/{name}.fst")
        # this crate writes log machines as log64 (its log weights are 64-bit)
        expected_type = "log64" if theirs.arc_type() == "log" else theirs.arc_type()
        assert mine.arc_type() == expected_type, name
        assert mine.start() == theirs.start(), name
        assert mine.num_states() == theirs.num_states(), name
        for q in theirs.states():
            assert close(mine.final(q), theirs.final(q)), (name, q)
            a = list(theirs.arcs(q))
            b = list(mine.arcs(q))
            assert len(a) == len(b), (name, q)
            for x, y in zip(a, b):
                assert (x.ilabel, x.olabel, x.nextstate) == (y.ilabel, y.olabel, y.nextstate), (name, q)
                assert close(x.weight, y.weight), (name, q)
        ti, mi = theirs.input_symbols(), mine.input_symbols()
        assert (ti is None) == (mi is None), name
        if ti is not None:
            assert list(ti) == list(mi), name
            assert list(theirs.output_symbols()) == list(mine.output_symbols()), name
    print(f"OpenFst read all {len(names)} files written by arcweight")


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1])
