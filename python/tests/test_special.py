"""Sigma, rho and phi (failure) matching in composition (``SpecialMatcher``).

Random cases are checked against an expansion oracle written here, independently of the
library: the special arcs of the matched machine are expanded into plain arcs over the
alphabet of the other machine, and the expanded machine is composed by enumeration. Each
case also checks the provenance laws, final arcs included, of the eager and on-demand
constructions, and that the parallel construction gives the same machine. The hand cases
and the refusals follow the core crate's ``tests/kernel/special.rs``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Literal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arcweight as aw
from laws import check_factors
from oracle import SEMIRINGS as OPS
from oracle import Relation, assert_same_relation, close, compose_relations, relation

#: the special label of the random cases (phi also uses 0)
SPECIAL = 4
#: the labels the other machine writes on the shared tape
ALPHABET = (1, 2, 3)

ArcSpec = tuple[int, int, int, int, int]
Side = Literal["right", "left"]
Rewrite = Literal["auto", "always", "never"]
SIDES: list[Side] = ["right", "left"]
REWRITES: list[Rewrite] = ["auto", "always", "never"]


@dataclass
class Spec:
    """A machine as data: states ``0..n-1``, start 0, arcs ``(src, ilabel, olabel, weight,
    dst)`` with small positive integer weights, and an optional final weight per state."""

    n: int
    finals: list[int | None]
    arcs: list[ArcSpec] = field(default_factory=list)

    def swapped(self) -> Spec:
        """The machine with input and output labels exchanged."""
        return Spec(self.n, list(self.finals), [(q, o, i, c, d) for q, i, o, c, d in self.arcs])

    def build(self, semiring: str) -> aw.Fst:
        """The machine as an :class:`arcweight.Fst` over ``semiring``."""
        fst = aw.Fst(semiring)
        fst.add_states(self.n)
        fst.start = 0
        for q, i, o, c, d in self.arcs:
            fst.add_arc(q, i, o, weight(semiring, c), d)
        for q, f in enumerate(self.finals):
            if f is not None:
                fst.set_final(q, weight(semiring, f))
        return fst


def weight(semiring: str, c: int) -> float:
    """The weight of a spec's integer ``c`` in ``semiring``."""
    return c if semiring == "integer" else float(c)


@dataclass(frozen=True)
class Case:
    """A random case: the other machine, the matched machine (shared tape on its input)
    and the matcher's settings."""

    other: Spec
    matched: Spec
    kind: str
    label: int
    self_loops: bool
    side: Side
    rewrite: Rewrite

    def matcher(self) -> aw.SpecialMatcher:
        """The matcher of the case."""
        if self.kind == "sigma":
            m = aw.SpecialMatcher.sigma(self.label)
        elif self.kind == "rho":
            m = aw.SpecialMatcher.rho(self.label)
        else:
            m = aw.SpecialMatcher.phi(self.label, self_loops=self.self_loops)
        return m.on(self.side).with_rewrite(self.rewrite)

    def operands(self) -> tuple[Spec, Spec]:
        """The case as (left, right) operands."""
        if self.side == "right":
            return self.other, self.matched
        return self.matched.swapped(), self.other.swapped()


def acyclic(rng: random.Random, epsilon_percent: int) -> Spec:
    """A random acyclic machine: 2 to 5 states, up to 7 arcs from a lower to a higher
    state, labels 1 to 3 or epsilon, and a final weight on about half the states."""
    n = rng.randint(2, 5)
    spec = Spec(n, [rng.randint(1, 3) if rng.random() < 0.5 else None for _ in range(n)])
    for _ in range(rng.randint(0, 7)):
        q = rng.randrange(n - 1)
        d = rng.randint(q + 1, n - 1)

        def label() -> int:
            return 0 if rng.randrange(100) < epsilon_percent else rng.randint(1, 3)

        spec.arcs.append((q, label(), label(), rng.randint(1, 3), d))
    return spec


def matched_spec(rng: random.Random, kind: str, label: int, self_loops: bool) -> Spec:
    """A random acyclic machine plus special arcs forward or to their own state, at most
    one per state for phi (epsilon arcs too when the phi label is 0), optionally an
    acceptor."""
    spec = acyclic(rng, 25)
    n = spec.n
    phi = kind == "phi"
    loops = not (phi and not self_loops)
    has = [False] * n
    if phi and label == 0:
        kept = []
        for a in spec.arcs:
            if a[1] != 0:
                kept.append(a)
            elif not has[a[0]]:
                has[a[0]] = True
                kept.append(a)
        spec.arcs = kept
    for _ in range(rng.randint(1, 6)):
        q, o, c = rng.randrange(5) % n, rng.randint(0, 4), rng.randint(1, 3)
        self_loop, d = rng.random() < 0.5, rng.randrange(5)
        if (self_loop and loops) or q + 1 >= n:
            if not loops:
                continue
            dst = q
        else:
            dst = q + 1 + d % (n - q - 1)
        if phi:
            if has[q]:
                continue
            has[q] = True
        spec.arcs.append((q, label, label if o == 4 else o, c, dst))
    if rng.random() < 0.25:
        spec.arcs = [(q, i, i, c, d) for q, i, _, c, d in spec.arcs]
    return spec


KINDS = [("sigma", SPECIAL, True), ("rho", SPECIAL, True), ("phi", SPECIAL, True), ("phi", SPECIAL, False), ("phi", 0, True)]


def random_case(rng: random.Random) -> Case:
    """A random case over every kind, side and rewrite mode."""
    kind, label, self_loops = rng.choice(KINDS)
    side = rng.choice(SIDES)
    rewrite = rng.choice(REWRITES)
    other = acyclic(rng, 30)
    matched = matched_spec(rng, kind, label, self_loops)
    return Case(other, matched, kind, label, self_loops, side, rewrite)


def reachable(spec: Spec) -> list[bool]:
    """Which states are reachable from the start state."""
    seen = [False] * spec.n
    seen[0] = True
    stack = [0]
    while stack:
        q = stack.pop()
        for src, _, _, _, dst in spec.arcs:
            if src == q and not seen[dst]:
                seen[dst] = True
                stack.append(dst)
    return seen


def expand(case: Case, semiring: str) -> tuple[aw.Fst, int]:
    """The matched machine with its special arcs expanded into plain arcs over the
    alphabet, as an :class:`arcweight.Fst` with its shared tape where the case puts it, and
    its number of states."""
    ops = OPS[semiring]
    one = ops.one
    assert isinstance(one, (int, float))
    m = case.matched
    seen = reachable(m)
    if case.rewrite == "always":
        rewrite_both = True
    elif case.rewrite == "never":
        rewrite_both = False
    else:
        rewrite_both = all(i == o for q, i, o, _, _ in m.arcs if seen[q])

    def rw(o: int, lab: int) -> int:
        return lab if rewrite_both and o == case.label else o

    def at(q: int) -> list[ArcSpec]:
        return [a for a in m.arcs if a[0] == q]

    def explicit(q: int, lab: int) -> list[ArcSpec]:
        return [a for a in at(q) if a[1] == lab]

    def failure(q: int) -> ArcSpec | None:
        return next((a for a in at(q) if a[1] == case.label), None)

    def w(c: int) -> float:
        return weight(semiring, c)

    def times(a: float, b: float) -> float:
        product = ops.times(a, b)
        assert isinstance(product, (int, float))
        return product

    arcs: list[tuple[int, int, int, float, int]] = [
        (q, i, o, w(c), d) for q, i, o, c, d in m.arcs if i != case.label
    ]
    finals: list[float | None] = [None if f is None else w(f) for f in m.finals]
    for q in range(m.n):
        for lab in ALPHABET:
            read = bool(explicit(q, lab))
            if case.kind == "sigma" or (case.kind == "rho" and not read):
                for a in at(q):
                    if a[1] == case.label:
                        arcs.append((q, lab, rw(a[2], lab), w(a[3]), a[4]))
            elif case.kind == "phi" and not read:
                t, acc = q, one
                while (a := failure(t)) is not None:
                    if a[4] == t:
                        assert case.self_loops, "generated a failure self-loop"
                        arcs.append((q, lab, rw(a[2], lab), times(acc, w(a[3])), t))
                        break
                    acc, t = times(acc, w(a[3])), a[4]
                    if explicit(t, lab):
                        for e in explicit(t, lab):
                            arcs.append((q, lab, e[2], times(acc, w(e[3])), e[4]))
                        break
    if case.kind == "phi":
        for q in range(m.n):
            if m.finals[q] is not None:
                continue
            t, acc = q, one
            while (a := failure(t)) is not None and a[4] != t:
                acc, t = times(acc, w(a[3])), a[4]
                if m.finals[t] is not None:
                    finals[q] = times(acc, w(m.finals[t]))
                    break
    fst = aw.Fst(semiring)
    fst.add_states(m.n)
    fst.start = 0
    left = case.side == "left"
    for q, i, o, x, d in arcs:
        fst.add_arc(q, *((o, i) if left else (i, o)), x, d)
    for q, f in enumerate(finals):
        if f is not None:
            fst.set_final(q, f)
    return fst, m.n


def expected(case: Case, semiring: str) -> Relation:
    """The relation of the case's composition, by expansion.

    The expanded machine's only cycles are self-loops that read a label of the shared tape,
    so a path whose shared string has at most ``bound`` labels has at most ``n - 1 +
    bound`` arcs, where ``bound`` is the longest string the other (acyclic) machine has on
    that tape; enumeration to that depth is exact for every string the other machine can
    match.
    """
    expanded, n = expand(case, semiring)
    if case.side == "right":
        r1 = relation(case.other.build(semiring), case.other.n)
        bound = max((len(y) for _, y in r1), default=0)
        return compose_relations(semiring, r1, relation(expanded, n - 1 + bound))
    r2 = relation(case.other.swapped().build(semiring), case.other.n)
    bound = max((len(x) for x, _ in r2), default=0)
    return compose_relations(semiring, relation(expanded, n - 1 + bound), r2)


def special_arcs(fst: aw.Fst, side: str, label: int) -> set[int]:
    """The global indices of the arcs with the special label on the shared tape."""
    labels = fst.to_arrays().arc_labels[0 if side == "right" else 1]
    return {int(k) for k, x in enumerate(labels) if x == label}


def check(case: Case, semiring: str) -> tuple[bool, bool]:
    """Checks one case in one semiring; returns whether a composed arc came through a
    special arc and whether a final weight came through a failure arc."""
    left, right = case.operands()
    a, b = left.build(semiring), right.build(semiring)
    sp = case.matcher()
    out, prov = aw.compose_with_provenance(a, b, special=sp)
    assert_same_relation(semiring, relation(out, max(out.num_states, 1)), expected(case, semiring))
    check_factors(out, prov, [a, b])
    lazy, lazy_prov = aw.LazyComposition(a, b, special=sp).expand_with_provenance()
    check_factors(lazy, lazy_prov, [a, b])
    assert (lazy.num_states, lazy.num_arcs) == (out.num_states, out.num_arcs)
    assert aw.compose(a, b, special=sp) == out
    parallel = aw.compose(a, b, method="parallel", special=sp)
    assert (parallel.num_states, parallel.num_arcs) == (out.num_states, out.num_arcs)
    n, leaf = prov.num_leaves, 1 if case.side == "right" else 0
    matched = special_arcs(b if case.side == "right" else a, case.side, case.label)
    offs, kinds, idx = prov.arc_source_offsets, prov.arc_source_kinds, prov.arc_source_indices
    reached = any(
        kinds[k] == 0 and int(idx[k]) in matched
        for arc in range(prov.num_arcs)
        for k in range(offs[arc * n + leaf], offs[arc * n + leaf + 1])
    )
    return reached, len(prov.final_arc_indices) > 0


@settings(max_examples=300)
@given(st.randoms(use_true_random=False), st.sampled_from(["integer", "log", "tropical"]))
def test_special_labels_match_the_expansion_oracle(rng, semiring):
    check(random_case(rng), semiring)


def test_random_cases_reach_special_arcs():
    """The random cases exercise what they are for: over 300 fixed-seed cases (111 and 12
    with this seed), at least 75 have a composed arc that followed a special arc and at
    least 8 take a final weight through a failure arc."""
    rng = random.Random(20261209)
    reached = finals = 0
    for _ in range(300):
        r, f = check(random_case(rng), "integer")
        reached += r
        finals += f
    assert reached >= 75, f"only {reached} of 300 cases reach a special arc"
    assert finals >= 8, f"only {finals} of 300 cases follow a failure arc to a final weight"


# --- hand cases -----------------------------------------------------------------------


def backoff() -> aw.Fst:
    """A backoff model: state 1 reads 1 and falls back to state 0 (weight 0.5), which reads
    1 and 2 and is final. State 1 is not final, so its final weight comes through the
    failure arc."""
    lm = aw.Fst()
    lm.add_states(2)
    lm.start = 0
    lm.set_final(0, 0.25)
    lm.add_arc(0, 1, 1, 1.0, 1)
    lm.add_arc(0, 2, 2, 2.0, 0)
    lm.add_arc(1, 1, 1, 3.0, 1)
    lm.add_arc(1, SPECIAL, 0, 0.5, 0)
    return lm


def word(labels: list[int]) -> aw.Fst:
    """The acceptor of one string."""
    w = aw.Fst()
    states = w.add_states(len(labels) + 1)
    w.start = states[0]
    for k, lab in enumerate(labels):
        w.add_arc(states[k], lab, lab, 0.0, states[k + 1])
    w.set_final(states[-1])
    return w


@pytest.mark.parametrize(
    "labels, cost",
    [([1], 1.0 + 0.5 + 0.25), ([1, 1], 1.0 + 3.0 + 0.5 + 0.25), ([1, 2], 1.0 + 0.5 + 2.0 + 0.25),
     ([2, 1, 2], 2.0 + 1.0 + 0.5 + 2.0 + 0.25)],
)
def test_phi_backoff_weights(labels, cost):
    w, lm = word(labels), backoff()
    out, prov = aw.compose_with_provenance(w, lm, special=aw.SpecialMatcher.phi(SPECIAL))
    rel = relation(out, out.num_states)
    assert list(rel) == [(tuple(labels), tuple(labels))]
    assert close("tropical", rel[tuple(labels), tuple(labels)], cost)
    check_factors(out, prov, [w, lm])


def test_phi_final_weight_lists_the_failure_arc():
    w, lm = word([1]), backoff()
    out, prov = aw.compose_with_provenance(w, lm, special=aw.SpecialMatcher.phi(SPECIAL))
    (end,) = [q for q in range(out.num_states) if out.is_final(q)]
    # model state 1's final weight: 0.5 (its failure arc) times 0.25 (state 0's)
    assert out.final_weight(end) == 0.75
    n = prov.num_leaves
    row = end * n + 1
    # the failure arc is arc 1 of state 1, global index 2 + 1
    fa = prov.final_arc_indices[prov.final_arc_offsets[row] : prov.final_arc_offsets[row + 1]]
    fs = prov.final_states[prov.final_offsets[row] : prov.final_offsets[row + 1]]
    assert fa.tolist() == [3] and fs.tolist() == [0]
    # the word contributes its own final state and no arc
    row = end * n
    assert prov.final_arc_offsets[row] == prov.final_arc_offsets[row + 1]


def test_phi_self_loop_matches_like_rho():
    m = aw.Fst()
    m.add_states(2)
    m.start = 1
    m.set_final(0)
    m.add_arc(1, SPECIAL, 0, 0.5, 0)
    m.add_arc(0, 1, 1, 1.0, 0)
    m.add_arc(0, SPECIAL, SPECIAL, 2.0, 0)
    sp = aw.SpecialMatcher.phi(SPECIAL).with_rewrite("always")
    out = aw.compose(word([3]), m, special=sp)
    (arc,) = start_arcs(out)
    # rewritten on both labels; weight 0.5 (failure arc) + 2.0 (loop)
    assert (arc.ilabel, arc.olabel, arc.weight) == (3, 3, 2.5)
    # without self-loops the loop is a cycle of failure arcs
    with pytest.raises(aw.InvalidMachineError):
        aw.compose(word([3]), m, special=aw.SpecialMatcher.phi(SPECIAL, self_loops=False))


def test_phi_on_epsilon_makes_epsilon_arcs_failure_arcs():
    m = aw.Fst()
    m.add_states(2)
    m.start = 1
    m.set_final(0)
    m.add_arc(1, 0, 0, 0.5, 0)
    m.add_arc(1, 1, 1, 1.0, 0)
    m.add_arc(0, 1, 1, 7.0, 0)
    m.add_arc(0, 2, 2, 2.0, 0)
    sp = aw.SpecialMatcher.phi(0)
    # 1 is read at state 1, so the epsilon arc is not taken: one path of weight 1.0
    assert relation(aw.compose(word([1]), m, special=sp)) == {((1,), (1,)): 1.0}
    assert relation(aw.compose(word([2]), m, special=sp)) == {((2,), (2,)): 2.5}


@pytest.mark.parametrize(
    "kind, label, arcs",
    [("sigma", 1, 2), ("sigma", 2, 1), ("rho", 1, 1), ("rho", 2, 1)],
)
def test_sigma_adds_to_explicit_arcs_and_rho_replaces_them(kind, label, arcs):
    m = aw.Fst()
    m.add_states(2)
    m.start = 0
    m.set_final(1)
    m.add_arc(0, 1, 1, 1.0, 1)
    m.add_arc(0, SPECIAL, SPECIAL, 2.0, 1)
    sp = getattr(aw.SpecialMatcher, kind)(SPECIAL)
    out = aw.compose(word([label]), m, special=sp)
    got = start_arcs(out)
    assert len(got) == arcs
    # m is an acceptor, so the automatic mode rewrites both labels of a matched special arc
    assert all(a.olabel == label for a in got)


def test_rewrite_never_keeps_the_special_output_label():
    m = aw.Fst()
    m.add_states(2)
    m.start = 0
    m.set_final(1)
    m.add_arc(0, 1, 1, 1.0, 1)
    m.add_arc(0, SPECIAL, SPECIAL, 2.0, 1)
    out = aw.compose(word([2]), m, special=aw.SpecialMatcher.rho(SPECIAL).with_rewrite("never"))
    assert start_arcs(out)[0].olabel == SPECIAL


def test_special_arcs_on_the_left_operand():
    lm = aw.invert(backoff())
    sp = aw.SpecialMatcher.phi(SPECIAL).on("left")
    rel = relation(aw.compose(lm, word([1, 2]), special=sp))
    assert list(rel) == [((1, 2), (1, 2))]
    assert close("tropical", rel[(1, 2), (1, 2)], 3.75)


def test_special_labels_reach_the_leaves_of_a_chain():
    # the phi matcher applies at both nodes; the outer node's right operand has no special
    # arcs, so the chain is the backoff composition followed by an identity
    ident = aw.Fst()
    ident.add_states(1)
    ident.start = 0
    ident.set_final(0)
    for lab in (1, 2):
        ident.add_arc(0, lab, lab, 0.0, 0)
    # the word ends in model state 1, whose final weight comes through the failure arc
    w, lm = word([2, 1]), backoff()
    sp = aw.SpecialMatcher.phi(SPECIAL)
    out, prov = aw.compose_chain([w, lm, ident], special=sp)
    pair = aw.compose(w, lm, special=sp)
    assert relation(out) == relation(aw.compose(pair, ident, special=sp))
    check_factors(out, prov, [w, lm, ident])
    assert prov.final_arc_indices.tolist() == [3]


def start_arcs(fst: aw.Fst) -> list[aw.Arc]:
    """The arcs of the start state."""
    assert fst.start is not None
    return fst.arcs(fst.start)


def refused(call) -> None:
    with pytest.raises(aw.InvalidMachineError):
        call()


def test_special_labels_refuse_what_they_cannot_compose():
    """Each refusal of the core crate's ``special_labels_refuse_what_they_cannot_compose``,
    and the push-weights filter, which the core crate refuses for the same reason."""
    lm = backoff()
    phi = aw.SpecialMatcher.phi(SPECIAL)
    # filters that look ahead by label
    lookahead: list[Literal["lookahead", "push_weights", "push_labels"]] = ["lookahead", "push_weights", "push_labels"]
    for method in lookahead:
        with pytest.raises(aw.InvalidMachineError):
            aw.compose(word([1]), lm, method=method, special=phi)
        with pytest.raises(aw.InvalidMachineError):
            aw.compose_with_provenance(word([1]), lm, method=method, special=phi)
    # the filters that read no label ahead are admitted
    plain: list[Literal["alt_sequence", "match"]] = ["alt_sequence", "match"]
    for method in plain:
        assert relation(aw.compose(word([1]), lm, method=method, special=phi)) == relation(
            aw.compose(word([1]), lm, special=phi)
        )
    # sigma and rho on epsilon, also when a lazy composition is built
    for sp in (aw.SpecialMatcher.sigma(0), aw.SpecialMatcher.rho(0)):
        refused(lambda sp=sp: aw.compose(word([1]), lm, special=sp))
        refused(lambda sp=sp: aw.LazyComposition(word([1]), lm, special=sp))
    # the other machine writing the special label
    refused(lambda: aw.compose(word([SPECIAL]), lm, special=phi))
    # two failure arcs at a state
    two = lm.copy()
    two.add_arc(1, SPECIAL, 0, 0.0, 0)
    refused(lambda: aw.compose(word([1, 3]), two, special=phi))
    # a cycle of failure arcs
    cycle = lm.copy()
    cycle.add_arc(0, SPECIAL, 0, 0.0, 1)
    refused(lambda: aw.compose(word([3]), cycle, special=phi))
    refused(lambda: aw.compose(word([3]), cycle, method="parallel", special=phi))
    refused(lambda: aw.LazyComposition(word([3]), cycle, special=phi).expand())
    # an unsorted state under the sorted matcher
    unsorted = aw.Fst()
    unsorted.add_states(1)
    unsorted.start = 0
    unsorted.add_arc(0, 2, 2, 0.0, 0)
    unsorted.add_arc(0, 1, 1, 0.0, 0)
    refused(lambda: aw.compose(word([1]), unsorted, special=phi, matcher="sorted"))
    aw.compose(word([1]), unsorted, special=phi)


# --- the matcher ----------------------------------------------------------------------


def test_matcher_settings_and_equality():
    sp = aw.SpecialMatcher.phi(7, self_loops=False).on("left").with_rewrite("never")
    assert (sp.kind, sp.label, sp.self_loops, sp.side, sp.rewrite) == ("phi", 7, False, "left", "never")
    assert repr(sp) == 'SpecialMatcher.phi(7, self_loops=False).on("left").with_rewrite("never")'
    assert aw.SpecialMatcher.sigma(3).self_loops is None
    default = aw.SpecialMatcher.rho(3)
    assert (default.side, default.rewrite) == ("right", "auto")
    assert default == aw.SpecialMatcher.rho(3).on("right").with_rewrite("auto")
    assert default != aw.SpecialMatcher.sigma(3)
    assert aw.SpecialMatcher.phi(3).self_loops is True


def test_matcher_refuses_unknown_settings():
    sp = aw.SpecialMatcher.sigma(3)
    with pytest.raises(ValueError, match="unknown side"):
        sp.on("middle")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="unknown rewrite mode"):
        sp.with_rewrite("sometimes")  # pyright: ignore[reportArgumentType]
    with pytest.raises(OverflowError):
        aw.SpecialMatcher.sigma(-1)


def rho_grammar(transducer: bool) -> aw.LazyReplace:
    """The infinite grammar S -> 1 S 2 | ρ:ρ (and 6:7 when ``transducer``), the core crate's
    ``rho_grammar``, on demand with a budget no full expansion fits in."""
    s = aw.Fst()
    q = s.add_states(4)
    s.start = q[0]
    s.set_final(q[3])
    s.add_arc(q[0], 1, 1, 0.0, q[1])
    s.add_arc(q[1], 100, 100, 0.0, q[2])
    s.add_arc(q[2], 2, 2, 0.0, q[3])
    s.add_arc(q[0], SPECIAL, SPECIAL, 0.0, q[3])
    if transducer:
        s.add_arc(q[0], 6, 7, 0.0, q[3])
    return aw.LazyReplace(100, {100: s}, max_states=1000)


def rho_pairs(labels: list[int], grammar: aw.LazyReplace, rewrite: Rewrite) -> set[tuple[tuple[int, ...], tuple[int, ...]]]:
    """The pairs of ``word(labels)`` composed on demand with ``grammar`` under a rho
    matcher in mode ``rewrite``."""
    rho = aw.SpecialMatcher.rho(SPECIAL).with_rewrite(rewrite)
    out = aw.LazyComposition(word(labels), grammar, special=rho).expand(max_states=1000)
    return set(relation(out, 24))


def test_automatic_rewrite_keeps_an_infinite_operand_on_demand():
    """The core crate's ``automatic_rewrite_keeps_an_infinite_operand_on_demand``: the
    grammar's machine is infinite, so composition succeeds only if ``"auto"`` expands
    nothing ahead of it. An acceptor grammar is known to be one, and both labels are
    rewritten. A transducer grammar's acceptance is unknown: composition refuses where a
    rho arc with the special label on both tapes is matched, and only there."""
    w = [1, 1, 5, 2, 2]
    t = tuple(w)
    assert rho_pairs(w, rho_grammar(False), "auto") == {(t, t)}
    assert rho_pairs([1, 6, 2], rho_grammar(True), "auto") == {((1, 6, 2), (1, 7, 2))}
    with pytest.raises(aw.InvalidMachineError, match="not known without expanding"):
        rho_pairs(w, rho_grammar(True), "auto")
    # the same composition with the choice stated
    assert rho_pairs(w, rho_grammar(True), "always") == {(t, t)}
    assert rho_pairs(w, rho_grammar(True), "never") == {(t, (1, 1, SPECIAL, 2, 2))}


def test_automatic_rewrite_decides_on_a_stored_transducer():
    """A stored machine knows its acceptance (every arc, OpenFst's definition), so
    ``"auto"`` never refuses there: a transducer operand rewrites the shared tape only,
    as ``"never"`` does, and an acceptor operand rewrites both, as ``"always"`` does."""
    acceptor = aw.Fst()
    q = acceptor.add_states(2)
    acceptor.start = q[0]
    acceptor.set_final(q[1])
    acceptor.add_arc(q[0], SPECIAL, SPECIAL, 0.0, q[1])
    # the transducer arc is not reachable: acceptance counts every arc
    transducer = acceptor.copy()
    island = transducer.add_state()
    transducer.add_arc(island, 6, 7, 0.0, q[1])
    rho = aw.SpecialMatcher.rho(SPECIAL)
    for operand, written in ((acceptor, 5), (transducer, SPECIAL)):
        for lazy in (False, True):
            out = (aw.LazyComposition(word([5]), operand, special=rho).expand(max_states=10)
                   if lazy else aw.compose(word([5]), operand, special=rho))
            assert set(relation(out)) == {((5,), (written,))}
