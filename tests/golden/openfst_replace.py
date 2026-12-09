"""Generates tests/golden/openfst_replace.txt from OpenFst through pynini.

Run with a Python that has pynini installed:

    python tests/golden/openfst_replace.py > tests/golden/openfst_replace.txt

Grammars are drawn from a fixed-seed generator (a 64-bit linear congruential
generator) in the log semiring with weights -ln(k/2) for k in 1..3: a root
(non-terminal 100) and rules 10 and 11, each an acyclic machine over the
terminals 1..3 with epsilons; the root may call 10 and 11, rule 10 may call
11, rule 11 calls nothing (OpenFst cannot expand cyclic dependencies
eagerly). A call arc carries its non-terminal on both tapes (OpenFst
replaces arcs whose output label is a non-terminal; this crate looks at the
input label). For each grammar the file records OpenFst's expansion with
epsilon call and return arcs (epsilon_on_replace=True, compared with
ReturnArcType::Epsilon) and with the non-terminal on both tapes of call arcs
(call_arc_labeling="both", compared with ReturnArcType::Explicit). The Rust
test (tests/kernel/golden.rs) reads the file without needing OpenFst.

Format, one record per line, whitespace separated:
    case <id>
    rule <non-terminal> <num_states>
    final <state> <code>
    arc <src> <ilabel> <olabel> <code> <dst>
    result <epsilon|explicit> <num_states> <start>
    rfinal <state> <weight>
    rarc <src> <ilabel> <olabel> <weight> <dst>
    end
"""

import math
import sys

import pynini
import pywrapfst

SEED = 0x5EED_4E91
CASES = 200


class Lcg:
    def __init__(self, seed):
        self.state = seed & ((1 << 64) - 1)

    def next(self):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return self.state >> 33

    def below(self, n):
        return self.next() % n


def gen_rule(rng, calls, max_states=5, max_arcs=7):
    n = 2 + rng.below(max_states - 1)
    finals = []
    for s in range(n):
        if rng.below(2) == 0 or s == n - 1:
            finals.append((s, 1 + rng.below(3)))
    arcs = []
    for _ in range(1 + rng.below(max_arcs)):
        src = rng.below(n - 1)
        dst = src + 1 + rng.below(n - 1 - src)
        if calls and rng.below(3) == 0:
            nt = calls[rng.below(len(calls))]
            arcs.append((src, nt, nt, 1 + rng.below(3), dst))
        else:

            def label():
                return 0 if rng.below(100) < 30 else 1 + rng.below(3)

            arcs.append((src, label(), label(), 1 + rng.below(3), dst))
    return n, finals, arcs


def weight(code):
    return -math.log(code / 2.0)


def to_fst(rule):
    n, finals, arcs = rule
    f = pynini.Fst(arc_type="log")
    for _ in range(n):
        f.add_state()
    f.set_start(0)
    for s, c in finals:
        f.set_final(s, pynini.Weight("log", weight(c)))
    for src, i, o, c, dst in arcs:
        f.add_arc(src, pynini.Arc(i, o, pynini.Weight("log", weight(c)), dst))
    return f


def emit_result(mode, f):
    zero = pynini.Weight.zero("log")
    start = f.start() if f.num_states() > 0 else -1
    print(f"result {mode} {f.num_states()} {start}")
    for s in f.states():
        w = f.final(s)
        if w != zero:
            print(f"rfinal {s} {float(w.to_string())!r}")
        for a in f.arcs(s):
            print(f"rarc {s} {a.ilabel} {a.olabel} {float(a.weight.to_string())!r} {a.nextstate}")


def main():
    rng = Lcg(SEED)
    for case in range(CASES):
        rules = {100: gen_rule(rng, [10, 11]), 10: gen_rule(rng, [11]), 11: gen_rule(rng, [])}
        print(f"case {case}")
        for nt in (100, 10, 11):
            n, finals, arcs = rules[nt]
            print(f"rule {nt} {n}")
            for s, c in finals:
                print(f"final {s} {c}")
            for a in arcs:
                print("arc " + " ".join(str(x) for x in a))
        pairs = [(nt, to_fst(rules[nt])) for nt in (100, 10, 11)]
        emit_result("epsilon", pywrapfst.replace(pairs, epsilon_on_replace=True))
        emit_result("explicit", pywrapfst.replace(pairs, call_arc_labeling="both"))
        print("end")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
