"""Generates tests/golden/openfst_minimize.txt from OpenFst through pynini.

    python tests/golden/openfst_minimize.py > tests/golden/openfst_minimize.txt

Machines come from a fixed-seed generator (a 64-bit linear congruential
generator, so they do not depend on Python's random module): acyclic
tropical acceptors of up to 9 states, without epsilons, whose arc and
final weights are the integers 0 to 3, so that every sum is exact in
floating point and OpenFst's weight quantization never decides a merge.
For each machine the file records OpenFst's minimal deterministic machine
(`determinize`, then `minimize`, then `connect`). The Rust test
(tests/kernel/parallel.rs) reads the file without needing OpenFst.

Format, one record per line, whitespace separated:
    case <id>
    machine <num_states> <start>
    final <state> <weight>
    arc <src> <label> <weight> <dst>
    result <num_states> <start>
    rfinal <state> <weight>
    rarc <src> <ilabel> <olabel> <weight> <dst>
    end
"""

import sys

import pynini

SEED = 0x5EED_313E
CASES = 300


class Lcg:
    def __init__(self, seed):
        self.state = seed & ((1 << 64) - 1)

    def next(self):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return self.state >> 33

    def below(self, n):
        return self.next() % n


def gen(rng):
    n = 2 + rng.below(8)
    finals = [(s, rng.below(4)) for s in range(n) if rng.below(3) == 0]
    finals.append((n - 1, rng.below(4)))
    arcs = []
    for _ in range(rng.below(3 * n)):
        src = rng.below(n - 1)
        dst = src + 1 + rng.below(n - 1 - src)
        arcs.append((src, 1 + rng.below(3), rng.below(4), dst))
    return n, finals, arcs


def main():
    rng = Lcg(SEED)
    for case in range(CASES):
        n, finals, arcs = gen(rng)
        print(f"case {case}")
        print(f"machine {n} 0")
        f = pynini.Fst(arc_type="standard")
        for _ in range(n):
            f.add_state()
        f.set_start(0)
        for s, w in dict(finals).items():
            print(f"final {s} {w}")
            f.set_final(s, pynini.Weight("tropical", w))
        for s, label, w, d in arcs:
            print(f"arc {s} {label} {w} {d}")
            f.add_arc(s, pynini.Arc(label, label, pynini.Weight("tropical", w), d))
        m = pynini.determinize(f).minimize().connect()
        start = m.start() if m.num_states() > 0 else -1
        print(f"result {m.num_states()} {start}")
        zero = pynini.Weight.zero("tropical")
        for s in m.states():
            w = m.final(s)
            if w != zero:
                print(f"rfinal {s} {float(w.to_string())!r}")
            for a in m.arcs(s):
                print(f"rarc {s} {a.ilabel} {a.olabel} {float(a.weight.to_string())!r} {a.nextstate}")
        print("end")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
