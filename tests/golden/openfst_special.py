"""Generates tests/golden/openfst_special.txt from OpenFst's special matchers.

    python tests/golden/openfst_special.py BUILD_DIR > tests/golden/openfst_special.txt

The cases come from a fixed-seed generator (a 64-bit linear congruential
generator, so they do not depend on Python's random module). Each pairs a
random acyclic machine with a machine that carries special arcs on the
shared tape (the right machine's input or the left machine's output):
sigma, rho, or phi arcs with label 4, or phi arcs with label 0 (the
machine's epsilon arcs on that tape), going forward or back to their own
state. Phi arcs are deterministic (one per state), and a phi self-loop
appears only with `phi_loop`, since OpenFst loops forever on a cycle of
failure arcs. The rewrite mode cycles through auto, always, and never, and
a quarter of the matched machines are acceptors. Weights are -ln(k/2) for
k in 1..3, in the log semiring.

`openfst_special.cc`, next to this script, reads the cases on standard
input and composes them with `SigmaMatcher`, `RhoMatcher`, or `PhiMatcher`
over a `SortedMatcher` under the sequence filter. The script compiles it
into BUILD_DIR with the C++ compiler (`CXX`, else `c++`) against the
headers and libraries of the interpreter's prefix (an environment with
pynini installed has them), runs it, and prints its output. The Rust test
(tests/kernel/special.rs) reads the file without needing OpenFst.

Format, one record per line, whitespace separated:
    case <id> <sigma|rho|phi> <label> <left|right> <auto|always|never> <phi_loop>
    machine <left|right> <num_states> <start>
    final <state> <weight>
    arc <src> <ilabel> <olabel> <weight> <dst>
    result <num_states> <start> <error>
    rfinal <state> <weight>
    rarc <src> <ilabel> <olabel> <weight> <dst>
    end
"""

import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0x5EED_5BEC
CASES = 1000
SPECIAL = 4
KINDS = [
    ("sigma", SPECIAL, 1),
    ("rho", SPECIAL, 1),
    ("phi", SPECIAL, 1),
    ("phi", SPECIAL, 0),
    ("phi", 0, 1),
]
REWRITES = ["auto", "always", "never"]


class Lcg:
    def __init__(self, seed):
        self.state = seed & ((1 << 64) - 1)

    def next(self):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return self.state >> 33

    def below(self, n):
        return self.next() % n


def acyclic(rng, eps_percent):
    """A machine whose arcs go from lower to higher states."""
    n = 2 + rng.below(5)
    finals = [(s, 1 + rng.below(3)) for s in range(n) if rng.below(2) == 0]
    arcs = []

    def label():
        return 0 if rng.below(100) < eps_percent else 1 + rng.below(3)

    for _ in range(rng.below(8)):
        src = rng.below(n - 1)
        dst = src + 1 + rng.below(n - 1 - src)
        arcs.append((src, label(), label(), 1 + rng.below(3), dst))
    return n, finals, arcs


def matched(rng, kind, label, loops):
    """An acyclic machine plus special arcs on its input."""
    n, finals, arcs = acyclic(rng, 25)
    phi = kind == "phi"
    has = [False] * n
    if phi and label == 0:
        kept = []
        for a in arcs:
            if a[1] == 0:
                if has[a[0]]:
                    continue
                has[a[0]] = True
            kept.append(a)
        arcs = kept
    for _ in range(1 + rng.below(6)):
        q = rng.below(n)
        self_loop = rng.below(3) == 0 or q == n - 1
        o = rng.below(5)
        code = 1 + rng.below(3)
        if self_loop and not loops:
            continue
        dst = q if self_loop else q + 1 + rng.below(n - 1 - q)
        if phi:
            if has[q]:
                continue
            has[q] = True
        arcs.append((q, label, label if o == 4 else o, code, dst))
    if rng.below(4) == 0:
        arcs = [(s, i, i, c, d) for (s, i, _o, c, d) in arcs]
    return n, finals, arcs


def swap(machine):
    n, finals, arcs = machine
    return n, finals, [(s, o, i, c, d) for (s, i, o, c, d) in arcs]


def weight(code):
    return -math.log(code / 2.0)


def emit(name, machine, out):
    n, finals, arcs = machine
    out.append(f"machine {name} {n} 0")
    for s, c in finals:
        out.append(f"final {s} {weight(c)!r}")
    for s, i, o, c, d in arcs:
        out.append(f"arc {s} {i} {o} {weight(c)!r} {d}")


def build(build_dir):
    os.makedirs(build_dir, exist_ok=True)
    exe = os.path.join(build_dir, "openfst_special")
    prefix = sys.prefix
    cxx = os.environ.get("CXX", "c++")
    subprocess.run(
        [cxx, "-std=c++17", "-O1", f"-I{prefix}/include", f"-L{prefix}/lib",
         "-lfst", f"-Wl,-rpath,{prefix}/lib", "-o", exe,
         os.path.join(HERE, "openfst_special.cc")],
        check=True,
    )
    return exe


def main(build_dir):
    exe = build(build_dir)
    rng = Lcg(SEED)
    lines = []
    for case in range(CASES):
        kind, label, loops = KINDS[case % len(KINDS)]
        side = "right" if (case // len(KINDS)) % 2 == 0 else "left"
        rewrite = REWRITES[(case // (2 * len(KINDS))) % len(REWRITES)]
        other = acyclic(rng, 30)
        m = matched(rng, kind, label, loops)
        left, right = (other, m) if side == "right" else (swap(m), swap(other))
        lines.append(f"case {case} {kind} {label} {side} {rewrite} {loops}")
        emit("left", left, lines)
        emit("right", right, lines)
        lines.append("end")
    r = subprocess.run([exe], input="\n".join(lines) + "\n", capture_output=True,
                       text=True, check=True)
    sys.stdout.write(r.stdout)


if __name__ == "__main__":
    main(sys.argv[1])
