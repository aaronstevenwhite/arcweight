"""Algorithms compared with the enumeration oracle (``oracle.py``) and with hand-derived
results.

Every property test draws acyclic machines, so the oracle's enumeration is exact. Case
counts are pinned per test. A test that fails because the Rust algorithm is wrong is
marked ``xfail(strict=True)`` with a reference to the reproducer under "For the kernel
worker" in the tooling progress log (KW-n), and is never weakened.
"""

from __future__ import annotations

import math
from typing import Literal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arcweight as aw
from oracle import SEMIRINGS as OPS
from oracle import Relation, assert_same_relation, close, compose_relations, relation, total_weight
from strategies import SEMIRINGS, machines

ALL = st.sampled_from(SEMIRINGS)


def pairs(**kw):
    return ALL.flatmap(lambda s: st.tuples(machines(s, **kw), machines(s, **kw)))


def union_relations(semiring, a, b):
    ops = OPS[semiring]
    out = dict(a)
    for k, w in b.items():
        out[k] = ops.plus(out[k], w) if k in out else w
    return {k: v for k, v in out.items() if v != ops.zero}


def concat_relations(semiring, a, b):
    ops = OPS[semiring]
    out = {}
    for (x1, y1), w1 in a.items():
        for (x2, y2), w2 in b.items():
            k = (x1 + x2, y1 + y2)
            w = ops.times(w1, w2)
            out[k] = ops.plus(out[k], w) if k in out else w
    return {k: v for k, v in out.items() if v != ops.zero}


# --- rational operations -------------------------------------------------------------


@settings(max_examples=150)
@given(pairs())
def test_union_is_the_sum_of_relations(pair):
    a, b = pair
    s = a.semiring
    assert_same_relation(s, relation(aw.union(a, b), 24), union_relations(s, relation(a), relation(b)))


@settings(max_examples=150)
@given(pairs())
def test_concat_is_the_product_of_relations(pair):
    a, b = pair
    s = a.semiring
    assert_same_relation(s, relation(aw.concat(a, b), 30), concat_relations(s, relation(a), relation(b)))


@settings(max_examples=200)
@given(pairs(epsilons=False))
def test_compose_without_epsilons_matches_the_definition(pair):
    a, b = pair
    s = a.semiring
    assert_same_relation(s, relation(aw.compose(a, b), 24), compose_relations(s, relation(a), relation(b)))


def epsilon_composition_case():
    """KW-7 reproducer: a = (1:0)(0:2) and b = (0:3)(2:4), tropical, all weights 1.

    By definition a maps "1" to "2" with weight 2 and b maps "2" to "3 4" with weight 2,
    so compose(a, b) maps "1" to "3 4" with weight 4, through exactly one path. A
    composition without an epsilon filter creates several interleavings of the epsilon
    moves; in the log or probability semiring their weights add up.
    """
    a = aw.Fst("probability")
    a.add_states(3)
    a.start = 0
    a.add_arc(0, 1, 0, 0.5, 1)
    a.add_arc(1, 0, 2, 0.5, 2)
    a.set_final(2)
    b = aw.Fst("probability")
    b.add_states(3)
    b.start = 0
    b.add_arc(0, 0, 3, 0.5, 1)
    b.add_arc(1, 2, 4, 0.5, 2)
    b.set_final(2)
    return a, b


def test_compose_with_epsilons_on_both_sides_counts_each_path_once():
    a, b = epsilon_composition_case()
    # one path of weight 0.5^4
    expected: Relation = {((1,), (3, 4)): 0.0625}
    assert_same_relation("probability", relation(aw.compose(a, b), 24), expected)


@settings(max_examples=200)
@given(pairs())
def test_compose_with_epsilons_matches_the_definition(pair):
    a, b = pair
    s = a.semiring
    assert_same_relation(s, relation(aw.compose(a, b), 24), compose_relations(s, relation(a), relation(b)))


@settings(max_examples=100)
@given(pairs(acceptor=True, epsilons=False))
def test_intersect_is_the_product_on_shared_strings(pair):
    a, b = pair
    s = a.semiring
    ra, rb = relation(a), relation(b)
    ops = OPS[s]
    expected = {k: ops.times(ra[k], rb[k]) for k in ra.keys() & rb.keys()}
    expected = {k: v for k, v in expected.items() if v != ops.zero}
    assert_same_relation(s, relation(aw.intersect(a, b), 24), expected)


# --- structural operations ------------------------------------------------------------


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_project_keeps_one_tape(fst):
    s = fst.semiring
    ops = OPS[s]
    tapes: tuple[tuple[Literal["input", "output"], int], ...] = (("input", 0), ("output", 1))
    for tape, pick in tapes:
        expected = {}
        for k, w in relation(fst).items():
            key = (k[pick], k[pick])
            expected[key] = ops.plus(expected[key], w) if key in expected else w
        expected = {k: v for k, v in expected.items() if v != ops.zero}
        assert_same_relation(s, relation(aw.project(fst, tape)), expected)


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_reverse_reverses_both_strings(fst):
    # every selectable semiring has commutative times, so reversal keeps path weights
    s = fst.semiring
    expected = {(x[::-1], y[::-1]): w for (x, y), w in relation(fst).items()}
    assert_same_relation(s, relation(aw.reverse(fst), 24), expected)


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_connect_preserves_the_relation_and_trims(fst):
    result = aw.connect(fst)
    assert_same_relation(fst.semiring, relation(result), relation(fst))
    assert result.num_states <= fst.num_states


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_arc_sort_sorts_and_preserves_the_relation(fst):
    keys: tuple[tuple[Literal["ilabel", "olabel"], int], ...] = (("ilabel", 0), ("olabel", 1))
    for key, field in keys:
        result = aw.arc_sort(fst, key)
        assert_same_relation(fst.semiring, relation(result), relation(fst))
        for q in result.states():
            labels = [a[field] for a in result.arcs(q)]
            assert labels == sorted(labels)


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_topsort_orders_states_and_preserves_the_relation(fst):
    result = aw.topsort(fst)
    assert_same_relation(fst.semiring, relation(result), relation(fst))
    for q in result.states():
        assert all(a.nextstate > q for a in result.arcs(q))


def test_topsort_refuses_a_cyclic_machine():
    fst = aw.Fst()
    fst.add_states(1)
    fst.start = 0
    fst.add_arc(0, 1, 1, 1.0, 0)
    with pytest.raises(aw.InvalidMachineError, match="cyclic"):
        aw.topsort(fst)


def test_synchronize_keeps_parallel_epsilon_arcs():
    # two epsilon arcs 0 -> 1, state 1 final with weight 0: the relation is {"": 0}
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 0, 0, 0.0, 1)
    fst.add_arc(0, 0, 0, 0.0, 1)
    fst.set_final(1)
    assert relation(aw.synchronize(fst)) == {((), ()): 0.0}



@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_synchronize_preserves_the_relation(fst):
    assert_same_relation(fst.semiring, relation(aw.synchronize(fst), 30), relation(fst))


# --- path sums and search -------------------------------------------------------------


@settings(max_examples=200)
@given(ALL.flatmap(machines))
def test_shortest_distance_is_the_path_sum(fst):
    s = fst.semiring
    ops = OPS[s]
    d = aw.shortest_distance(fst)
    assert d.shape == (fst.num_states,)
    total = ops.zero
    for q in fst.states():
        total = ops.plus(total, ops.times(d[q].item(), fst.final_weight(q)))
    assert close(s, total, total_weight(fst))


SHORTEST_PATH_SEMIRINGS = [
    "tropical",
    "min",
    "boolean",
    "max",
]


@pytest.mark.parametrize("semiring", SHORTEST_PATH_SEMIRINGS)
@settings(max_examples=100)
@given(data=st.data())
def test_shortest_path_has_the_best_weight(semiring, data):
    fst = data.draw(machines(semiring))
    s = fst.semiring
    best = total_weight(fst)
    path = aw.shortest_path(fst)
    if best == OPS[s].zero:
        assert relation(path) == {}
    else:
        r = relation(path, 24)
        assert len(r) == 1
        assert close(s, next(iter(r.values())), best)


def test_shortest_path_n_best_on_a_hand_built_machine():
    # three strings with costs 1, 2, 3
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    for label, cost in ((1, 3.0), (2, 1.0), (3, 2.0)):
        fst.add_arc(0, label, label, cost, 1)
    fst.set_final(1)
    r = relation(aw.shortest_path(fst, 2), 24)
    assert r == {((2,), (2,)): 1.0, ((3,), (3,)): 2.0}


def test_shortest_path_ranks_all_paths_or_the_simple_ones():
    # 1 to a final state and 2 back: all paths go round the cycle (costs 1, 3, 5), and
    # the only simple path does not
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    fst.set_final(1)
    fst.add_arc(0, 1, 1, 1.0, 1)
    fst.add_arc(1, 2, 2, 1.0, 0)
    assert relation(aw.shortest_path(fst, 3), 24) == {
        ((1,), (1,)): 1.0,
        ((1, 2, 1), (1, 2, 1)): 3.0,
        ((1, 2, 1, 2, 1), (1, 2, 1, 2, 1)): 5.0,
    }
    assert relation(aw.shortest_path(fst, 3, paths="simple"), 24) == {((1,), (1,)): 1.0}
    with pytest.raises(ValueError, match="paths"):
        aw.shortest_path(fst, 3, paths="loopless")  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("semiring", ["log", "probability", "integer", "real"])
def test_shortest_path_refuses_semirings_without_a_natural_order(semiring):
    with pytest.raises(aw.SemiringError, match="naturally ordered"):
        aw.shortest_path(aw.Fst(semiring))



def strings_by_enumeration(fst, tape):
    """The weight of every string of one tape of an acyclic machine: the plus-sum over
    its paths, read from every path."""
    ops = OPS[fst.semiring]
    out = {}
    for (i, o), w in relation(fst).items():
        key = i if tape == "input" else o
        out[key] = ops.plus(out[key], w) if key in out else w
    return {k: v for k, v in out.items() if v != ops.zero}


def strictly_better(semiring, a, b):
    """Whether weight ``a`` ranks before ``b`` by more than the semiring's tolerance."""
    if close(semiring, a, b):
        return False
    return a > b if semiring == "probability" else a < b


@settings(max_examples=150)
@given(
    data=st.data(),
    semiring=st.sampled_from(["tropical", "log", "probability"]),
    n=st.integers(1, 6),
    tape=st.sampled_from(["input", "output"]),
)
def test_n_best_strings_are_the_best_strings_by_enumeration(data, semiring, n, tape):
    fst = data.draw(machines(semiring))
    strings = strings_by_enumeration(fst, tape)
    best = aw.n_best_strings(fst, n, tape=tape)
    got = [tuple(x) for x, _ in best]
    assert len(got) == min(n, len(strings))
    assert len(set(got)) == len(got)
    for x, w in zip(got, (w for _, w in best)):
        assert x in strings and close(semiring, w, strings[x]), (x, w, strings.get(x))
    for (_, a), (_, b) in zip(best, best[1:]):
        assert not strictly_better(semiring, b, a), (a, b)
    if got:
        last = best[-1][1]
        for x, w in strings.items():
            assert x in got or not strictly_better(semiring, w, last), (x, w, last)


def test_n_best_strings_counts_strings_not_paths():
    # the string 1 is read by two paths (costs 1 and 2); 2 by one path of cost 1.5
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    fst.set_final(1)
    for label, cost in ((1, 1.0), (1, 2.0), (2, 1.5)):
        fst.add_arc(0, label, label, cost, 1)
    assert aw.n_best_strings(fst, 2) == [([1], 1.0), ([2], 1.5)]
    log = aw.Fst("log")
    log.add_states(2)
    log.start = 0
    log.set_final(1)
    for label, cost in ((1, 1.0), (1, 1.0), (2, 0.5)):
        log.add_arc(0, label, label, cost, 1)
    (first, w1), (second, w2) = aw.n_best_strings(log, 2)
    assert (first, second) == ([1], [2])
    assert math.isclose(w1, 1.0 - math.log(2.0)) and w2 == 0.5


@pytest.mark.parametrize("semiring", ["real", "integer", "boolean", "min", "max"])
def test_n_best_strings_refuses_semirings_without_a_ranking(semiring):
    with pytest.raises(aw.SemiringError, match="ranked"):
        aw.n_best_strings(aw.Fst(semiring))


def test_n_best_strings_refuses_unknown_options_and_honours_its_budget():
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    fst.set_final(1)
    fst.add_arc(0, 1, 1, 1.0, 1)
    fst.add_arc(1, 2, 2, 1.0, 1)
    with pytest.raises(ValueError, match="tape"):
        aw.n_best_strings(fst, tape="both")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="closure"):
        aw.n_best_strings(fst, closure="none")  # pyright: ignore[reportArgumentType]
    assert len(aw.n_best_strings(fst, 5)) == 5
    with pytest.raises(aw.WorkBudgetExceededError):
        aw.n_best_strings(fst, 5, max_work=2)


# --- optimization ---------------------------------------------------------------------


DETERMINIZE_SEMIRINGS = [
    "tropical",
    "log",
    # not strict: only some drawn machines expose the defect, so a run may pass
    "real",
]


def test_determinize_real_epsilon_paths():
    # eps/0.5 -> 2 (final -1); eps arcs into the non-final state 1, which has
    # four 1:1/-1 self-loops; the only accepting path is the first: "" with weight -0.5
    fst = aw.Fst("real")
    fst.add_states(3)
    fst.start = 0
    fst.add_arc(0, 0, 0, 0.5, 2)
    fst.add_arc(0, 0, 0, -1.0, 1)
    fst.add_arc(0, 0, 0, 0.5, 1)
    fst.add_arc(0, 0, 0, 0.5, 1)
    for _ in range(4):
        fst.add_arc(0, 1, 1, -1.0, 1)
    fst.set_final(2, -1.0)
    assert relation(aw.determinize(fst), 24) == {((), ()): -0.5}


@pytest.mark.parametrize("semiring", DETERMINIZE_SEMIRINGS)
@settings(max_examples=150)
@given(data=st.data())
def test_determinize_preserves_the_relation_of_acceptors(semiring, data):
    fst = data.draw(machines(semiring, acceptor=True))
    result = aw.determinize(fst)
    assert_same_relation(fst.semiring, relation(result, 24), relation(fst))
    for q in result.states():
        labels = [a.ilabel for a in result.arcs(q)]
        assert len(labels) == len(set(labels)), "result is not deterministic"


@settings(max_examples=150)
@given(st.sampled_from(["tropical", "log", "real"]).flatmap(lambda s: machines(s, acceptor=True, epsilons=False)))
def test_minimize_preserves_the_relation(fst):
    result = aw.minimize(aw.determinize(fst))
    assert_same_relation(fst.semiring, relation(result, 24), relation(fst))


def test_minimize_does_not_grow_a_single_final_state():
    # one final state, no arcs: already minimal
    fst = aw.Fst()
    fst.add_state()
    fst.start = 0
    fst.set_final(0)
    assert aw.minimize(fst).num_states == 1


RMEPS_SEMIRINGS = [
    "tropical",
    "boolean",
    "probability",
]


def test_remove_epsilons_on_an_epsilon_path_in_the_probability_semiring():
    # 0 -eps/0.25-> 1, state 1 final with 0.25: the empty string has weight 0.0625
    fst = aw.Fst("probability")
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 0, 0, 0.25, 1)
    fst.set_final(1, 0.25)
    assert relation(aw.remove_epsilons(fst)) == {((), ()): 0.0625}


@pytest.mark.parametrize("semiring", RMEPS_SEMIRINGS)
@settings(max_examples=150)
@given(data=st.data())
def test_remove_epsilons_preserves_the_relation(semiring, data):
    fst = data.draw(machines(semiring))
    result = aw.remove_epsilons(fst)
    assert_same_relation(fst.semiring, relation(result, 24), relation(fst))
    for q in result.states():
        assert all(a.ilabel or a.olabel for a in result.arcs(q))


PUSH_SEMIRINGS = [
    "tropical",
    "log",
    "real",
]


@pytest.mark.parametrize("semiring", PUSH_SEMIRINGS)
@settings(max_examples=100)
@given(data=st.data())
def test_push_weights_preserves_the_relation(semiring, data):
    fst = data.draw(machines(semiring))
    try:
        pushed = aw.push_weights(fst)
    except aw.InvalidMachineError:
        # Pushing divides by the potential (the weight from a state to the final states);
        # over signed reals a potential can cancel to zero, where the library refuses.
        assert semiring == "real"
        assert any(_cancels_from(fst, q) for q in fst.states())
        return
    assert_same_relation(fst.semiring, relation(pushed, 24), relation(fst))


def _reaches(fst, sources):
    seen, stack = set(sources), list(sources)
    while stack:
        p = stack.pop()
        for a in fst.arcs(p):
            if a.nextstate not in seen:
                seen.add(a.nextstate)
                stack.append(a.nextstate)
    return seen


def _cancels_from(fst, q):
    """Whether ``q`` lies on an accepting path and the paths from ``q`` to the final
    states sum to zero (the oracle's sum)."""
    if fst.start is None or q not in _reaches(fst, [fst.start]):
        return False
    if not any(fst.is_final(r) for r in _reaches(fst, [q])):
        return False
    from_q = fst.copy()
    from_q.start = q
    weights = list(relation(from_q, 24).values())
    # real weights are floats
    assert all(isinstance(w, float) for w in weights)
    return abs(sum(w for w in weights if isinstance(w, float))) < 1e-9


def test_push_weights_refuses_a_cancelling_potential():
    # 0 -1/1-> 1, 0 -2/-1-> 1, 1 final: the potential of state 0 is 1 + (-1) = 0.
    fst = aw.Fst("real")
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, 1.0, 1)
    fst.add_arc(0, 2, 2, -1.0, 1)
    fst.set_final(1, 1.0)
    with pytest.raises(aw.InvalidMachineError):
        aw.push_weights(fst)


# the threshold is a weight of the semiring, multiplied by the best path weight: its zero
# (+inf in the tropical and min semirings, -inf in the max semiring) or no threshold
# prunes nothing; +inf in the max semiring is its one, which keeps only the best paths
NO_PRUNING = {"tropical": math.inf, "min": math.inf, "max": -math.inf}


@settings(max_examples=100)
@given(st.sampled_from(["tropical", "min", "max"]).flatmap(machines))
def test_prune_with_infinite_threshold_preserves_the_relation(fst):
    expected = relation(fst)
    assert_same_relation(fst.semiring, relation(aw.prune(fst, NO_PRUNING[fst.semiring]), 24), expected)
    assert_same_relation(fst.semiring, relation(aw.prune(fst), 24), expected)


def test_prune_removes_paths_worse_than_the_threshold():
    # costs 1 and 5 to the final state; threshold 2 keeps only the cost-1 path
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, 1.0, 1)
    fst.add_arc(0, 2, 2, 5.0, 1)
    fst.set_final(1)
    assert relation(aw.prune(fst, 2.0)) == {((1,), (1,)): 1.0}


def test_prune_counts_states_when_reached():
    # OpenFst's state threshold: s0 reaches s1 (best path 2) and s2 (best path 10),
    # which makes three, so the final state s3 is never reached; a weight threshold
    # removes the arc to s2 first, and the three states are those of the best path
    fst = aw.Fst()
    fst.add_states(4)
    fst.start = 0
    fst.add_arc(0, 1, 1, 1.0, 1)
    fst.add_arc(1, 2, 2, 1.0, 3)
    fst.add_arc(0, 3, 3, 5.0, 2)
    fst.add_arc(2, 4, 4, 5.0, 3)
    fst.set_final(3)
    by_states = aw.prune(fst, nstate=3)
    assert by_states.num_states == 3
    assert [a.nextstate for a in by_states.arcs(0)] == [1, 2]
    assert relation(by_states) == {}
    both = aw.prune(fst, 1.0, nstate=3)
    assert relation(both) == {((1, 2), (1, 2)): 2.0}
    assert aw.prune(fst, nstate=0).num_states == 0
    assert aw.prune(fst).num_states == 4
    # the four best states by best path through them are s0, s1, s3 (cost 2) and s2 (10)
    best = aw.prune(fst, nstate=3, state_order="best")
    assert relation(best) == {((1, 2), (1, 2)): 2.0}


def test_prune_prefixes_and_ceilings():
    # a best path s0 -> s1 -> s2 of cost 2, s1 also final with weight 100, and a dead end
    # s0 -> s3 of cost 5
    fst = aw.Fst()
    fst.add_states(4)
    fst.start = 0
    fst.add_arc(0, 1, 1, 1.0, 1)
    fst.add_arc(1, 2, 2, 1.0, 2)
    fst.add_arc(0, 3, 3, 5.0, 3)
    fst.set_final(1, 100.0)
    fst.set_final(2)
    # prefix ceilings: 6 keeps the dead end and the final weight 100; 4 removes s3
    kept = aw.prune(fst, 6.0, measure="prefixes", reference="absolute")
    assert kept.num_states == 4
    assert float(kept.final_weight(1)) == 100.0
    assert aw.prune(fst, 4.0, measure="prefixes", reference="absolute").num_states == 3
    # under the default measure the dead end lies on no path
    assert aw.prune(fst, 1000.0).num_states == 3
    # a path ceiling of 50 removes the final weight 100 (cost 101), which a beam of 50
    # above the best (limit 52) also does, while a ceiling of 1 keeps nothing
    ceiling = aw.prune(fst, 50.0, reference="absolute")
    assert relation(ceiling) == {((1, 2), (1, 2)): 2.0}
    assert aw.prune(fst, 1.0, reference="absolute").num_states == 0
    with pytest.raises(ValueError, match="unknown prune measure"):
        aw.prune(fst, measure="suffixes")  # pyright: ignore[reportArgumentType]


def test_closure_plus_keeps_the_empty_string():
    # a = {"": 1}; a+ = {"": min(1, 2, ...)} = {"": 1}
    fst = aw.Fst()
    fst.add_state()
    fst.start = 0
    fst.set_final(0, 1.0)
    assert relation(aw.closure(fst, plus=True), 8) == {((), ()): 1.0}


@settings(max_examples=50)
@given(st.sampled_from(["tropical", "boolean"]).flatmap(lambda s: machines(s, max_states=3, max_arcs=3)))
def test_closure_contains_the_empty_string_and_the_machine(fst):
    # idempotent semirings with non-negative tropical weights: truncating the enumeration
    # at 8 arcs drops only paths that cannot improve a weight, so the checks are exact
    s = fst.semiring
    ops = OPS[s]
    star = relation(aw.closure(fst), 8)
    plus = relation(aw.closure(fst, plus=True), 8)
    # the empty pair has weight one in a*, plus whatever a itself gives it
    assert ((), ()) in star
    # every pair of a appears in a+ and a*
    for key in relation(fst):
        assert key in plus and key in star
    # a* = one + a+ on the empty pair
    if ((), ()) in plus:
        assert close(s, star[((), ())], ops.plus(ops.one, plus[((), ())]))


# --- isomorphism ------------------------------------------------------------------------


def test_isomorphic_up_to_state_renumbering():
    a = aw.Fst()
    a.add_states(2)
    a.start = 0
    a.add_arc(0, 1, 1, 1.0, 1)
    a.set_final(1)
    b = aw.Fst()
    b.add_states(2)
    b.start = 1
    b.add_arc(1, 1, 1, 1.0, 0)
    b.set_final(0)
    assert aw.isomorphic(a, b)
    b.add_arc(0, 2, 2, 1.0, 0)
    assert not aw.isomorphic(a, b)


def test_isomorphic_compares_the_parts_reached_from_the_start():
    a = aw.Fst()
    a.add_states(3)
    a.start = 0
    a.add_arc(0, 1, 1, 1.0, 1)
    a.set_final(1)
    a.add_arc(2, 2, 2, 1.0, 2)  # state 2 is not reached
    assert aw.isomorphic(a, a)
    b = aw.Fst()
    b.add_states(2)
    b.start = 0
    b.add_arc(0, 1, 1, 1.0, 1)
    b.set_final(1)
    assert aw.isomorphic(a, b)


def test_isomorphic_reports_an_exhausted_budget_rather_than_an_answer():
    # three arcs with one label and weight to three alike states: the search pairs them
    a = aw.Fst()
    a.add_states(4)
    a.start = 0
    for t in (1, 2, 3):
        a.add_arc(0, 1, 1, 1.0, t)
        a.set_final(t)
    with pytest.raises(aw.WorkBudgetExceededError):
        aw.isomorphic(a, a, max_work=1)
    assert aw.isomorphic(a, a, max_work=None)


def test_operands_must_share_a_semiring():
    with pytest.raises(aw.SemiringError, match="one semiring"):
        aw.compose(aw.Fst("log"), aw.Fst("tropical"))


@pytest.mark.parametrize("semiring", ["probability", "boolean", "integer", "min", "max"])
def test_determinize_refuses_unsupported_semirings(semiring):
    with pytest.raises(aw.SemiringError, match=semiring):
        aw.determinize(aw.Fst(semiring))


def test_single_shortest_path_with_negative_weights_on_a_cycle():
    # 0 -1/2-> 1 (final 0), 1 -2/-1-> 0: the cycle weighs 1 (not improving), so the best
    # path is the single arc, weight 2
    fst = aw.Fst("tropical")
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, 2.0, 1)
    fst.add_arc(1, 2, 2, -1.0, 0)
    fst.set_final(1, 0.0)
    assert relation(aw.shortest_path(fst)) == {((1,), (1,)): 2.0}


def test_single_shortest_path_refuses_an_improving_cycle():
    # a loop of weight -1 on an accepting path: no shortest path exists
    fst = aw.Fst("tropical")
    fst.add_state()
    fst.start = 0
    fst.add_arc(0, 1, 1, -1.0, 0)
    fst.set_final(0, 0.0)
    with pytest.raises(aw.InvalidMachineError):
        aw.shortest_path(fst)
