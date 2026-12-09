"""Times OpenFst (through pynini's pywrapfst) on the inputs of ``src/main.rs``.

The generators below reproduce ``benches/suite/inputs.rs`` bit for bit (SplitMix64 with
rejection sampling), so both programs time the same machines. Each line reports the
median of ``REPS`` runs and the result size (states, arcs), which ``src/main.rs`` prints
for ArcWeight and rustfst. Run with ``python -I bench-compare/openfst_bench.py``.
"""

import statistics
import time

import pywrapfst as fst

REPS = 7
MASK = (1 << 64) - 1


class SplitMix64:
    """The generator of ``benches/suite/inputs.rs``."""

    def __init__(self, seed):
        self.state = seed

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def below(self, bound):
        zone = MASK - MASK % bound
        while True:
            x = self.next_u64()
            if x < zone:
                return x % bound

    def weight(self):
        return self.below(64) / 16.0

    def label(self, labels, epsilon_per_mille):
        if epsilon_per_mille > 0 and self.below(1000) < epsilon_per_mille:
            return 0
        return 1 + self.below(labels)


def _new():
    return fst.VectorFst("standard")


def random(n, d, labels, epsilon_per_mille, acceptor, seed):
    rng = SplitMix64(seed)
    f = _new()
    f.add_states(n)
    f.set_start(0)
    for s in range(n):
        for _ in range(d):
            i = rng.label(labels, epsilon_per_mille)
            o = i if acceptor else rng.label(labels, epsilon_per_mille)
            t = rng.below(n)
            w = rng.weight()
            f.add_arc(s, fst.Arc(i, o, fst.Weight(f.weight_type(), w), t))
        if s == n - 1 or rng.below(10) == 0:
            f.set_final(s, fst.Weight(f.weight_type(), rng.weight()))
    return f


def lexicon(words, max_len, labels, seed):
    rng = SplitMix64(seed)
    f = _new()
    start = f.add_state()
    fin = f.add_state()
    f.set_start(start)
    f.set_final(fin, fst.Weight.one(f.weight_type()))
    for _ in range(words):
        length = 1 + rng.below(max_len)
        q = start
        for k in range(length):
            label = rng.label(labels, 0)
            w = rng.weight()
            nxt = fin if k + 1 == length else f.add_state()
            f.add_arc(q, fst.Arc(label, label, fst.Weight(f.weight_type(), w), nxt))
            q = nxt
    return f


def median(fn):
    times = []
    result = None
    for _ in range(REPS):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result


def size(f):
    return (f.num_states(), sum(f.num_arcs(s) for s in f.states()))


def report(task, seconds, result):
    print(f"{task}\topenfst {seconds * 1e3:.3f} ms {size(result)}")


def main():
    print("task\topenfst\tresult size (states, arcs)")
    for n in (200, 1000):
        a = random(n, 4, 20, 0, False, 1).arcsort("olabel")
        b = random(n, 4, 20, 0, False, 2).arcsort("ilabel")
        t, r = median(lambda: fst.compose(a, b, connect=False))
        report(f"compose/random-no-eps/{n}", t, r)
    a = random(300, 3, 10, 200, False, 21)
    b = random(300, 3, 10, 200, False, 22).arcsort("ilabel")
    t, r = median(lambda: fst.compose(a, b, connect=False))
    report("compose/random-20pct-eps/300", t, r)
    lex = lexicon(2000, 8, 26, 6)
    t, r = median(lambda: fst.determinize(lex))
    report("determinize/lexicon/2000", t, r)
    cyc = random(5000, 4, 20, 0, True, 8)
    t, d = median(lambda: fst.shortestdistance(cyc))
    print(f"shortest_distance/random/5000\topenfst {t * 1e3:.3f} ms\t{len(d)} distances")


if __name__ == "__main__":
    main()
