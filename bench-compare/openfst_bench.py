"""The OpenFst worker of the comparison (through pynini's pywrapfst).

It answers the commands of the Rust worker (``src/main.rs``, "Worker") with OpenFst, so
that ``compare.py`` interleaves the three libraries:

    python -I bench-compare/openfst_bench.py --worker

The generators below reproduce ``benches/suite/inputs.rs`` bit for bit (SplitMix64 with
rejection sampling), so every library runs on the same machines. Only the call is timed:
preparing inputs and copying an input that OpenFst changes in place are not. The time
includes the cost of one call from Python into OpenFst.
"""

import math
import sys
import time

import pywrapfst as fst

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


def check_generator():
    """Refuses to run unless the generator reproduces the reference outputs for seed 0."""
    g = SplitMix64(0)
    if (g.next_u64(), g.next_u64()) != (0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4):
        raise SystemExit("the SplitMix64 generator does not match benches/suite/inputs.rs")


def _new():
    return fst.VectorFst("standard")


def _weight(f, w):
    return fst.Weight(f.weight_type(), w)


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
            f.add_arc(s, fst.Arc(i, o, _weight(f, w), t))
        if s == n - 1 or rng.below(10) == 0:
            f.set_final(s, _weight(f, rng.weight()))
    return f


def lexicon(words, max_len=8, labels=26, seed=6):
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
            f.add_arc(q, fst.Arc(label, label, _weight(f, w), nxt))
            q = nxt
    return f


def _in_place(method):
    """A call on a copy of the input, which OpenFst changes in place; the copy is made
    before the clock starts."""

    def run(f):
        copy = f.copy()
        t0 = time.perf_counter()
        getattr(copy, method)()
        return time.perf_counter() - t0, copy

    return run


def _call(function):
    def run(*args):
        t0 = time.perf_counter()
        result = function(*args)
        return time.perf_counter() - t0, result

    return run


def prepare(task):
    """Returns ``(inputs, run)``: ``run(*inputs)`` returns ``(seconds, result)``."""
    family = task.split("/")[0]
    if task in ("compose/random-no-eps/200", "compose/random-no-eps/1000"):
        n = 200 if task.endswith("/200") else 1000
        a = random(n, 4, 20, 0, False, 1).arcsort("olabel")
        b = random(n, 4, 20, 0, False, 2).arcsort("ilabel")
        return (a, b), _call(lambda a, b: fst.compose(a, b, connect=False))
    if task == "compose/random-20pct-eps/300":
        a = random(300, 3, 10, 200, False, 21)
        b = random(300, 3, 10, 200, False, 22).arcsort("ilabel")
        return (a, b), _call(lambda a, b: fst.compose(a, b, connect=False))
    if family == "determinize":
        return (lexicon(int(task.split("/")[2])),), _call(fst.determinize)
    if family == "minimize":
        # each library minimizes its own determinization of the lexicon
        return (fst.determinize(lexicon(int(task.split("/")[2]))),), _in_place("minimize")
    if task == "remove_epsilons/random-20pct-eps/2000":
        return (random(2000, 3, 10, 200, True, 31),), _in_place("rmepsilon")
    if task == "shortest_distance/random/5000":
        return (random(5000, 4, 20, 0, True, 8),), _call(fst.shortestdistance)
    if task == "shortest_path/random/5000":
        return (random(5000, 4, 20, 0, True, 8),), _call(fst.shortestpath)
    raise SystemExit(f"unknown task {task!r}")


def weight_text(w):
    x = float(w.to_string())
    return "inf" if math.isinf(x) and x > 0 else repr(x)


def dump(result, out):
    if isinstance(result, list):
        for w in result:
            out.write(f"dist {weight_text(w)}\n")
        return
    if result.start() != fst.NO_STATE_ID:
        out.write(f"start {result.start()}\n")
    for s in result.states():
        w = weight_text(result.final(s))
        if w != "inf":
            out.write(f"final {s} {w}\n")
        for a in result.arcs(s):
            out.write(f"arc {s} {a.nextstate} {a.ilabel} {a.olabel} {weight_text(a.weight)}\n")


def job(jobs, task):
    """The prepared task, prepared on first use."""
    if task not in jobs:
        jobs[task] = prepare(task)
    return jobs[task]


def worker():
    jobs = {}
    out = sys.stdout
    for line in sys.stdin:
        words = line.split()
        if words == ["tasks"]:
            pass  # the task list comes from the Rust worker
        elif len(words) == 2 and words[0] == "dump":
            inputs, run = job(jobs, words[1])
            dump(run(*inputs)[1], out)
        elif len(words) == 3 and words[0] == "time":
            inputs, run = job(jobs, words[1])
            total = sum(run(*inputs)[0] for _ in range(int(words[2])))
            out.write(f"seconds {total!r}\n")
        elif words == ["quit"]:
            return
        else:
            raise SystemExit(f"unknown command {line!r}")
        out.write("end\n")
        out.flush()


def main():
    check_generator()
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("usage: python -I bench-compare/openfst_bench.py --worker")
    worker()


if __name__ == "__main__":
    main()
