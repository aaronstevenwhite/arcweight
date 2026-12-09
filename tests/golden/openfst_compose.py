"""Generates tests/golden/openfst_compose.txt from OpenFst through pynini.

Run with a Python that has pynini installed:

    python tests/golden/openfst_compose.py > tests/golden/openfst_compose.txt

Machines are drawn from a fixed-seed generator (a 64-bit linear congruential
generator, so the cases do not depend on Python's random module), in the log
semiring with weights -ln(k/2) for k in 1..3. For every case and for each of
the sequence, alt_sequence, and match filters, the file records the numbers
of states and arcs of OpenFst's composition with connect=False (the
accessible product) and connect=True (trimmed), and for the sequence filter
the trimmed result itself. The Rust test (tests/kernel/golden.rs) reads the
file without needing OpenFst.

Format, one record per line, whitespace separated:
    case <id>
    machine <left|right> <num_states> <start>
    final <state> <code>
    arc <src> <ilabel> <olabel> <code> <dst>
    counts <filter> <connect> <num_states> <num_arcs>
    result <num_states> <start>
    rfinal <state> <weight>
    rarc <src> <ilabel> <olabel> <weight> <dst>
    end
"""

import math
import sys

import pynini

SEED = 0x5EED_A2C3
CASES = 300


class Lcg:
    def __init__(self, seed):
        self.state = seed & ((1 << 64) - 1)

    def next(self):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return self.state >> 33

    def below(self, n):
        return self.next() % n


def gen_machine(rng, max_states=6, max_arcs=10, max_label=3, eps_percent=35):
    n = 1 + rng.below(max_states)
    finals = []
    for s in range(n):
        if rng.below(2) == 0:
            finals.append((s, 1 + rng.below(3)))
    arcs = []
    for _ in range(rng.below(max_arcs + 1)):
        src = rng.below(n)
        dst = rng.below(n)

        def label():
            return 0 if rng.below(100) < eps_percent else 1 + rng.below(max_label)

        arcs.append((src, label(), label(), 1 + rng.below(3), dst))
    return n, finals, arcs


def weight(code):
    return -math.log(code / 2.0)


def to_fst(machine):
    n, finals, arcs = machine
    f = pynini.Fst(arc_type="log")
    for _ in range(n):
        f.add_state()
    f.set_start(0)
    for s, c in finals:
        f.set_final(s, pynini.Weight("log", weight(c)))
    for src, i, o, c, dst in arcs:
        f.add_arc(src, pynini.Arc(i, o, pynini.Weight("log", weight(c)), dst))
    return f


def emit_machine(name, machine):
    n, finals, arcs = machine
    print(f"machine {name} {n} 0")
    for s, c in finals:
        print(f"final {s} {c}")
    for a in arcs:
        print("arc " + " ".join(str(x) for x in a))


def count_arcs(f):
    return sum(f.num_arcs(s) for s in f.states())


def main():
    rng = Lcg(SEED)
    out = sys.stdout
    for case in range(CASES):
        left = gen_machine(rng)
        right = gen_machine(rng)
        print(f"case {case}")
        emit_machine("left", left)
        emit_machine("right", right)
        f1 = to_fst(left)
        f2 = to_fst(right).arcsort("ilabel")
        for filt in ("sequence", "alt_sequence", "match"):
            for connect in (False, True):
                c = pynini.compose(f1, f2, compose_filter=filt, connect=connect)
                print(f"counts {filt} {int(connect)} {c.num_states()} {count_arcs(c)}")
        c = pynini.compose(f1, f2, compose_filter="sequence", connect=True)
        start = c.start() if c.num_states() > 0 else -1
        print(f"result {c.num_states()} {start}")
        zero = pynini.Weight.zero("log")
        for s in c.states():
            w = c.final(s)
            if w != zero:
                print(f"rfinal {s} {float(w.to_string())!r}")
            for a in c.arcs(s):
                print(f"rarc {s} {a.ilabel} {a.olabel} {float(a.weight.to_string())!r} {a.nextstate}")
        print("end")
    out.flush()


if __name__ == "__main__":
    main()
