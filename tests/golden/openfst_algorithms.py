"""Generates tests/golden/openfst_algorithms.txt from OpenFst through pynini.

    python tests/golden/openfst_algorithms.py BUILD_DIR > tests/golden/openfst_algorithms.txt

For each algorithm that ArcWeight shares with OpenFst and that no other
golden file covers, the file records random inputs and OpenFst's result.
The machines come from a fixed-seed generator (a 64-bit linear congruential
generator, so they do not depend on Python's random module). Tropical
machines (OpenFst's `standard` arcs, 32-bit) have integer weights 0 to 3, so
every sum and minimum is exact and no tolerance decides a result. Log
machines use OpenFst's `log64` arcs (64-bit, as ArcWeight's `LogWeight`) with
weights that are multiples of 1/4, whose log sums are rounded. Weights are
read from OpenFst's binary output and printed with `repr`, so they are
exact. pywrapfst returns shortest distances as weight strings of nine
significant digits, so `openfst_algorithms.cc`, next to this script, prints
them instead: the script compiles it into BUILD_DIR with the C++ compiler
(`CXX`, else `c++`) against the headers and libraries of the interpreter's
prefix (an environment with pynini installed has them), and runs it on each
machine written there.

Format, one record per line, whitespace separated:
    case <algorithm> <id> <semiring> [<parameter> ...]
    machine <role> <num_states> <start>
    final <state> <weight>
    arc <src> <ilabel> <olabel> <weight> <dst>
    code <label> <ilabel> <olabel> <weight>
    flag <name> <0|1>
    end
A case lists its input machines (roles `in`, `in2`) and then OpenFst's
results (role `out`, or `out_<variant>`), each machine followed by its finals
and arcs in OpenFst's order. A start of -1 is no start state. Shortest
distances are written as the final weights of a machine of role `dist`
(forward) or `rdist` (reverse) with one state per input state and no arcs. The `code` records of an encoding
case are the entries of OpenFst's encoding table: label `k` stands for the
triple `(ilabel, olabel, weight)`, and `-1` (`kNoLabel`) on both tapes is a
final weight moved to an arc. The Rust test
(tests/kernel/openfst_algorithms.rs) reads the file without needing OpenFst.
"""

import os
import struct
import subprocess
import sys

import pynini
import pywrapfst as fst

SEED = 0x0A16_2026_1210
CASES = 60
DELTA = 1.0 / 1024.0


class Lcg:
    def __init__(self, seed):
        self.state = seed & ((1 << 64) - 1)

    def next(self):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & (
            (1 << 64) - 1
        )
        return self.state >> 33

    def below(self, n):
        return self.next() % n


ARC_TYPE = {"tropical": "standard", "log": "log64"}


def weight(rng, semiring):
    if semiring == "tropical":
        return float(rng.below(4))
    return rng.below(9) / 4.0


def random_machine(
    rng,
    semiring,
    *,
    max_states=6,
    acyclic=True,
    epsilons=0,
    acceptor=False,
    labels=3,
    max_arcs=None,
    finals=2,
):
    """A random machine: `epsilons` is the percentage of epsilon labels,
    `finals` one in how many states is final (the last state always is)."""
    n = 1 + rng.below(max_states)
    f = pynini.Fst(arc_type=ARC_TYPE[semiring])
    for _ in range(n):
        f.add_state()
    f.set_start(0)
    wt = f.weight_type()
    for s in range(n):
        if s == n - 1 or rng.below(finals) == 0:
            f.set_final(s, fst.Weight(wt, weight(rng, semiring)))
    budget = max_arcs if max_arcs is not None else 2 * n + 1
    for _ in range(rng.below(budget + 1)):
        if acyclic:
            if n < 2:
                break
            src = rng.below(n - 1)
            dst = src + 1 + rng.below(n - 1 - src)
        else:
            src, dst = rng.below(n), rng.below(n)

        def label():
            return 0 if rng.below(100) < epsilons else 1 + rng.below(labels)

        i = label()
        o = i if acceptor else label()
        f.add_arc(src, fst.Arc(i, o, fst.Weight(wt, weight(rng, semiring)), dst))
    return f


def read_binary(m):
    """The start, final weights and arcs of a vector FST, from its binary
    form (exact weights)."""
    b = m.write_to_string()
    pos = 0

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, b, pos)
        pos += struct.calcsize("<" + fmt)
        return v[0]

    def string():
        nonlocal pos
        n = take("i")
        s = b[pos : pos + n].decode()
        pos += n
        return s

    assert take("i") == 2125659606
    assert string() == "vector"
    arc_type = string()
    take("i")  # version
    flags = take("i")
    assert flags & 3 == 0, "symbol tables are not written"
    take("Q")  # properties
    start = take("q")
    ns = take("q")
    take("q")  # number of arcs
    wfmt = "d" if arc_type == "log64" else "f"
    finals, arcs = [], []
    for s in range(ns):
        w = take(wfmt)
        if w != float("inf"):
            finals.append((s, w))
        for _ in range(take("q")):
            i, o = take("i"), take("i")
            w = take(wfmt)
            arcs.append((s, i, o, w, take("i")))
    return start, ns, finals, arcs


def emit(role, m):
    start, ns, finals, arcs = read_binary(m)
    print(f"machine {role} {ns} {start}")
    for s, w in finals:
        print(f"final {s} {w!r}")
    for s, i, o, w, d in arcs:
        print(f"arc {s} {i} {o} {w!r} {d}")


HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = ""
BUILD_DIR = ""


def build_helper(build_dir: str) -> None:
    """Compiles openfst_algorithms.cc into `build_dir`."""
    global HELPER, BUILD_DIR
    os.makedirs(build_dir, exist_ok=True)
    BUILD_DIR = build_dir
    HELPER = os.path.join(build_dir, "openfst_algorithms")
    prefix = sys.prefix
    cxx = os.environ.get("CXX", "c++")
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O1",
            f"-I{prefix}/include",
            f"-L{prefix}/lib",
            "-lfst",
            f"-Wl,-rpath,{prefix}/lib",
            "-o",
            HELPER,
            os.path.join(HERE, "openfst_algorithms.cc"),
        ],
        check=True,
    )


def distances(m):
    """OpenFst's forward and reverse shortest distances of `m`, exactly."""
    path = os.path.join(BUILD_DIR, "distances.fst")
    m.write(path)
    delta = "1e-6" if m.arc_type() == "log64" else repr(DELTA)
    r = subprocess.run(
        [HELPER, m.arc_type(), delta, path], capture_output=True, text=True, check=True
    )
    lines = dict(line.split(" ", 1) for line in r.stdout.strip().split("\n"))
    return (
        [float(x) for x in lines["dist"].split()],
        [float(x) for x in lines["rdist"].split()],
    )


def emit_distances(m, reverse, role):
    d = distances(m)[1 if reverse else 0]
    print(f"machine {role} {m.num_states()} -1")
    for s, w in enumerate(d):
        if w != float("inf"):
            print(f"final {s} {w!r}")


def case(name, cid, semiring, *params):
    print(" ".join(["case", name, str(cid), semiring, *map(str, params)]))


def end():
    print("end")


def determinize_cases(rng):
    for semiring in ("tropical", "log"):
        for cid in range(CASES):
            f = random_machine(rng, semiring, acceptor=True, epsilons=0)
            case("determinize", cid, semiring)
            emit("in", f)
            emit("out", fst.determinize(f, delta=1e-6))
            end()


def minimize_cases(rng):
    for weighted in (0, 1):
        for cid in range(CASES):
            f = random_machine(rng, "tropical", acceptor=True, epsilons=0)
            if not weighted:
                for s in f.states():
                    if f.final(s) != fst.Weight.zero("tropical"):
                        f.set_final(s, fst.Weight.one("tropical"))
                    maio = f.mutable_arcs(s)
                    while not maio.done():
                        a = maio.value()
                        maio.set_value(
                            fst.Arc(
                                a.ilabel,
                                a.olabel,
                                fst.Weight.one("tropical"),
                                a.nextstate,
                            )
                        )
                        maio.next()
            det = fst.determinize(f).connect()
            case("minimize", cid, "tropical", weighted)
            emit("in", det)
            emit("out", det.copy().minimize())
            end()


def push_cases(rng):
    for semiring in ("tropical", "log"):
        for cid in range(CASES):
            f = random_machine(rng, semiring, epsilons=20)
            case("push_weights", cid, semiring)
            emit("in", f)
            delta = DELTA if semiring == "tropical" else 1e-6
            emit(
                "out_initial",
                fst.push(f, delta=delta, push_weights=True, reweight_type="to_initial"),
            )
            emit(
                "out_final",
                fst.push(f, delta=delta, push_weights=True, reweight_type="to_final"),
            )
            end()
    for cid in range(CASES):
        f = random_machine(rng, "tropical", epsilons=25)
        case("push_labels", cid, "tropical")
        emit("in", f)
        emit("out_initial", fst.push(f, push_labels=True, reweight_type="to_initial"))
        emit("out_final", fst.push(f, push_labels=True, reweight_type="to_final"))
        end()


def push_labels_cases(rng):
    """More label pushing in both directions, ids after the first block,
    half of them on machines with cycles. The last third has two labels, few
    epsilons and few final states, so that more states share a first or last
    output label (an epsilon path to a final state leaves a state no common
    prefix)."""
    for cid in range(CASES, 4 * CASES):
        sparse = cid >= 3 * CASES
        f = random_machine(
            rng,
            "tropical",
            epsilons=10 if sparse else 25,
            acyclic=cid % 2 == 0,
            labels=2 if sparse else 3,
            finals=8 if sparse else 2,
        )
        case("push_labels", cid, "tropical")
        emit("in", f)
        emit("out_initial", fst.push(f, push_labels=True, reweight_type="to_initial"))
        emit("out_final", fst.push(f, push_labels=True, reweight_type="to_final"))
        end()


def rmepsilon_cases(rng):
    for semiring, acyclic in (("tropical", True), ("tropical", False), ("log", True)):
        for cid in range(CASES):
            f = random_machine(rng, semiring, epsilons=40, acyclic=acyclic)
            case("rmepsilon", cid, semiring, int(acyclic))
            emit("in", f)
            emit("out", f.copy().rmepsilon(delta=1e-6))
            end()


def prune_cases(rng):
    for acyclic in (True, False):
        for cid in range(2 * CASES):
            f = random_machine(
                rng, "tropical", acyclic=acyclic, epsilons=10, max_states=8, labels=4
            )
            threshold = rng.below(6)  # 4 and 5: no weight threshold
            nstate = rng.below(f.num_states() + 3) if rng.below(2) else -1
            case(
                "prune", cid, "tropical", threshold if threshold < 4 else "none", nstate
            )
            emit("in", f)
            g = f.copy()
            if threshold < 4:
                g.prune(delta=DELTA, nstate=nstate, weight=float(threshold))
            else:
                g.prune(delta=DELTA, nstate=nstate)
            emit("out", g)
            end()


def connect_cases(rng):
    for cid in range(CASES):
        f = random_machine(rng, "tropical", acyclic=False, finals=4)
        case("connect", cid, "tropical")
        emit("in", f)
        emit("out", f.copy().connect())
        end()


def topsort_cases(rng):
    for cid in range(CASES):
        f = random_machine(rng, "tropical", epsilons=10)
        # renumber the states at random so that the order is not already topological
        n = f.num_states()
        perm = list(range(n))
        for i in range(n - 1, 0, -1):
            j = rng.below(i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        g = pynini.Fst(arc_type="standard")
        for _ in range(n):
            g.add_state()
        g.set_start(perm[f.start()])
        for s in f.states():
            g.set_final(perm[s], f.final(s))
            for a in f.arcs(s):
                g.add_arc(
                    perm[s], fst.Arc(a.ilabel, a.olabel, a.weight, perm[a.nextstate])
                )
        case("topsort", cid, "tropical")
        emit("in", g)
        emit("out", g.copy().topsort())
        end()


def rational_cases(rng):
    for cid in range(CASES):
        f = random_machine(rng, "tropical", epsilons=15, acyclic=rng.below(2) == 0)
        g = random_machine(rng, "tropical", epsilons=15)
        case("rational", cid, "tropical")
        emit("in", f)
        emit("in2", g)
        emit("out_reverse", fst.reverse(f))
        emit("out_invert", f.copy().invert())
        emit("out_project_input", f.copy().project("input"))
        emit("out_project_output", f.copy().project("output"))
        emit("out_union", f.copy().union(g))
        emit("out_concat", f.copy().concat(g))
        emit("out_closure", f.copy().closure())
        emit("out_closure_plus", f.copy().closure(1))
        end()


def arcsort_cases(rng):
    for cid in range(CASES):
        f = random_machine(rng, "tropical", acyclic=False, labels=3, max_arcs=14)
        case("arcsort", cid, "tropical")
        emit("in", f)
        emit("out_ilabel", f.copy().arcsort("ilabel"))
        emit("out_olabel", f.copy().arcsort("olabel"))
        emit("out_arc_sum", fst.statemap(f, "arc_sum"))
        emit("out_arc_unique", fst.statemap(f, "arc_unique"))
        end()


def distance_cases(rng):
    for semiring, acyclic in (("tropical", False), ("log", True)):
        for cid in range(CASES):
            f = random_machine(rng, semiring, acyclic=acyclic, epsilons=20)
            case("shortest_distance", cid, semiring)
            emit("in", f)
            emit_distances(f, reverse=False, role="dist")
            emit_distances(f, reverse=True, role="rdist")
            end()


def synchronize_cases(rng):
    for cid in range(CASES):
        f = random_machine(rng, "tropical", epsilons=30)
        case("synchronize", cid, "tropical")
        emit("in", f)
        emit("out", fst.synchronize(f))
        end()


def intersect_cases(rng):
    for cid in range(CASES):
        f = random_machine(rng, "tropical", acceptor=True, epsilons=15).arcsort(
            "olabel"
        )
        g = random_machine(rng, "tropical", acceptor=True, epsilons=15).arcsort(
            "ilabel"
        )
        case("intersect", cid, "tropical")
        emit("in", f)
        emit("in2", g)
        emit("out", fst.intersect(f, g, connect=True))
        end()


def difference_cases(rng):
    for cid in range(CASES):
        f = random_machine(rng, "tropical", acceptor=True, epsilons=15).arcsort(
            "olabel"
        )
        g = random_machine(rng, "tropical", acceptor=True, epsilons=0)
        # an unweighted deterministic machine, as difference requires
        g = fst.determinize(g)
        for s in g.states():
            if g.final(s) != fst.Weight.zero("tropical"):
                g.set_final(s, fst.Weight.one("tropical"))
            maio = g.mutable_arcs(s)
            while not maio.done():
                a = maio.value()
                maio.set_value(
                    fst.Arc(a.ilabel, a.olabel, fst.Weight.one("tropical"), a.nextstate)
                )
                maio.next()
        g.arcsort("ilabel")
        case("difference", cid, "tropical")
        emit("in", f)
        emit("in2", g)
        emit("out", fst.difference(f, g, connect=True))
        end()


def reweight_cases(rng):
    for cid in range(CASES):
        f = random_machine(rng, "tropical", epsilons=20)
        potentials = fst.shortestdistance(f, reverse=True)
        case("reweight", cid, "tropical")
        emit("in", f)
        emit_distances(f, reverse=True, role="rdist")
        emit("out_initial", f.copy().reweight(potentials, "to_initial"))
        emit("out_final", f.copy().reweight(potentials, "to_final"))
        end()


def encode_cases(rng):
    for cid in range(CASES):
        f = random_machine(rng, "tropical", epsilons=20)
        case("encode", cid, "tropical")
        emit("in", f)
        both = fst.EncodeMapper("standard", encode_labels=True, encode_weights=True)
        emit("out_labels_weights", f.copy().encode(both))
        for k, (i, o, w) in enumerate(encode_table(both), start=1):
            print(f"code {k} {i} {o} {w!r}")
        end()


def encode_table(mapper):
    """The triples of a tropical encoding table, in label order, from its
    binary form."""
    b = mapper.write_to_string()
    pos = 0

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, b, pos)
        pos += struct.calcsize("<" + fmt)
        return v[0]

    assert take("i") == 2128178506
    n = take("i")
    assert b[pos : pos + n].decode() == "standard"
    pos += n
    take("B")  # flags
    size = take("q")
    return [(take("i"), take("i"), take("f")) for _ in range(size)]


def isomorphic_cases(rng):
    for cid in range(CASES):
        f = random_machine(rng, "tropical", epsilons=20, acyclic=rng.below(2) == 0)
        n = f.num_states()
        perm = list(range(n))
        for i in range(n - 1, 0, -1):
            j = rng.below(i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        g = pynini.Fst(arc_type="standard")
        for _ in range(n):
            g.add_state()
        g.set_start(perm[f.start()])
        changed = rng.below(3) == 0
        for s in f.states():
            g.set_final(perm[s], f.final(s))
            arcs = list(f.arcs(s))
            arcs.reverse()
            for k, a in enumerate(arcs):
                w = a.weight
                if changed and k == 0:
                    w = fst.Weight("tropical", float(w.to_string()) + 1.0)
                g.add_arc(perm[s], fst.Arc(a.ilabel, a.olabel, w, perm[a.nextstate]))
        case("isomorphic", cid, "tropical")
        emit("in", f)
        emit("in2", g)
        try:
            result = int(fst.isomorphic(f, g))
        except fst.FstOpError:
            result = -1
        print(f"flag isomorphic {result}")
        end()


def spread_weights(rng, f):
    """`f` with arc and final weights redrawn from the multiples of 1/16
    from 1/16 to 4: exact in 32 bits, no cycle of weight zero, and few
    equal path weights."""
    g = pynini.Fst(arc_type="standard")
    for _ in range(f.num_states()):
        g.add_state()
    g.set_start(f.start())

    def w():
        return fst.Weight("tropical", (1 + rng.below(64)) / 16.0)

    for s in range(f.num_states()):
        if float(f.final(s)) != float("inf"):
            g.set_final(s, w())
        for a in f.arcs(s):
            g.add_arc(s, fst.Arc(a.ilabel, a.olabel, w(), a.nextstate))
    return g


def tree_paths(t, item):
    """The paths of OpenFst's shortest-path tree `t`: their weights, and
    the `item` (label of an arc, or None for OpenFst's own epsilons) of
    each arc along them."""
    out = []

    def go(s, items, w):
        fw = float(t.final(s))
        if fw != float("inf"):
            out.append((w + fw, tuple(items)))
        for a in t.arcs(s):
            x = item(a)
            go(a.nextstate, items + ([] if x is None else [x]), w + float(a.weight))

    if t.start() != -1:
        go(t.start(), [], 0.0)
    return sorted(out)


def arc_index(a):
    """The input arc a relabelled arc stands for, or None for OpenFst's own
    epsilons."""
    return a.ilabel - 1 if a.ilabel else None


def arc_label(a):
    """The label of an arc, or None for an epsilon."""
    return a.ilabel or None


def tied_at(paths, n):
    """Whether the n-th and (n+1)-th best of `paths` (sorted) tie, so that
    which of them is kept is OpenFst's heap order."""
    return len(paths) > n and paths[n - 1][0] == paths[n][0]


def nshortest_cases(rng):
    """The n best paths, cycles included (OpenFst's `ShortestPath` with
    `unique=false`). Each arc of the input is relabelled with its index
    (from 1, in state order) before the search, which leaves the weights,
    and so the ranking, unchanged, and makes every path OpenFst returns
    name the arcs it takes. Machines whose n-th and (n+1)-th best paths
    tie are drawn again. Records `path <weight> <end> <arc index> ...`
    (indices from 0), and as role `out` the input restricted to the arcs of
    those paths and the final weights at which they end (prune's `npath`)."""
    for acyclic in (True, False):
        cid = 0
        while cid < CASES:
            f = spread_weights(
                rng,
                random_machine(
                    rng,
                    "tropical",
                    acyclic=acyclic,
                    epsilons=10,
                    max_states=7 if acyclic else 5,
                    labels=3,
                    max_arcs=14 if acyclic else 10,
                    finals=3,
                ),
            )
            n = 1 + rng.below(6)
            arcs = [(s, a) for s in range(f.num_states()) for a in f.arcs(s)]
            r = pynini.Fst(arc_type="standard")
            for _ in range(f.num_states()):
                r.add_state()
            r.set_start(0)
            for s in range(f.num_states()):
                r.set_final(s, f.final(s))
            for k, (s, a) in enumerate(arcs):
                r.add_arc(s, fst.Arc(k + 1, k + 1, a.weight, a.nextstate))
            if tied_at(tree_paths(fst.shortestpath(r, nshortest=n + 1), arc_index), n):
                continue
            paths = tree_paths(fst.shortestpath(r, nshortest=n), arc_index)
            case("nshortest", cid, "tropical", n, int(acyclic))
            emit("in", f)
            kept_arcs = sorted({k for _, ks in paths for k in ks})
            ends = {}
            for w, ks in paths:
                ends[arcs[ks[-1]][1].nextstate if ks else 0] = True
                print(f"path {w!r} {arcs[ks[-1]][1].nextstate if ks else 0}", *ks)
            kept_states = (
                sorted(
                    {0}
                    | {arcs[k][0] for k in kept_arcs}
                    | {arcs[k][1].nextstate for k in kept_arcs}
                )
                if paths
                else []
            )
            number = {q: i for i, q in enumerate(kept_states)}
            out = pynini.Fst(arc_type="standard")
            for _ in kept_states:
                out.add_state()
            if paths:
                out.set_start(0)
            for q in kept_states:
                if q in ends:
                    out.set_final(number[q], f.final(q))
            for k in kept_arcs:
                s, a = arcs[k]
                out.add_arc(
                    number[s],
                    fst.Arc(a.ilabel, a.olabel, a.weight, number[a.nextstate]),
                )
            emit("out", out)
            end()
            cid += 1


def nshortest_unique_cases(rng):
    """The n best paths with distinct strings (OpenFst's `ShortestPath`
    with `unique=true`), on acceptors without epsilons: OpenFst determinizes
    for uniqueness, which takes acceptors only, and reads an epsilon as a
    symbol. Records `path <weight> -1 <label> ...`, one per string; machines
    whose n-th and (n+1)-th best strings tie are drawn again."""
    for acyclic in (True, False):
        cid = 0
        while cid < CASES:
            f = spread_weights(
                rng,
                random_machine(
                    rng,
                    "tropical",
                    acyclic=acyclic,
                    acceptor=True,
                    max_states=6 if acyclic else 4,
                    labels=2,
                    max_arcs=12 if acyclic else 8,
                    finals=3,
                ),
            )
            n = 1 + rng.below(6)
            more = tree_paths(
                fst.shortestpath(f, nshortest=n + 1, unique=True), arc_label
            )
            if tied_at(more, n):
                continue
            case("nshortest_unique", cid, "tropical", n, int(acyclic))
            emit("in", f)
            for w, labels in tree_paths(
                fst.shortestpath(f, nshortest=n, unique=True), arc_label
            ):
                print(f"path {w!r} -1", *labels)
            end()
            cid += 1


def main(build_dir):
    build_helper(build_dir)
    rng = Lcg(SEED)
    determinize_cases(rng)
    minimize_cases(rng)
    push_cases(rng)
    rmepsilon_cases(rng)
    prune_cases(rng)
    connect_cases(rng)
    topsort_cases(rng)
    rational_cases(rng)
    arcsort_cases(rng)
    distance_cases(rng)
    synchronize_cases(rng)
    intersect_cases(rng)
    difference_cases(rng)
    reweight_cases(rng)
    encode_cases(rng)
    isomorphic_cases(rng)
    nshortest_cases(rng)
    nshortest_unique_cases(rng)
    push_labels_cases(rng)
    sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1])
