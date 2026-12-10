"""Tests of the 0.3.0 capabilities that are options or classes of the 0.4.0 API.

Each test checks a result against the enumeration oracle (``oracle.py``) or against a
value derived by hand in the test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arcweight as aw
from laws import check_factors
from oracle import SEMIRINGS as OPS
from oracle import assert_same_relation, close, compose_relations, relation, total_weight
from strategies import SEMIRINGS, machines

ALL = st.sampled_from(SEMIRINGS)


def chain(semiring="tropical", labels=(1, 2), weights=(0.5, 1.5), final=0.0):
    fst = aw.Fst(semiring)
    fst.add_states(len(labels) + 1)
    fst.start = 0
    for i, (label, w) in enumerate(zip(labels, weights)):
        fst.add_arc(i, label, label, w, i + 1)
    fst.set_final(len(labels), final)
    return fst


# --- composition variants -------------------------------------------------------------


#: the filters that compose every pair exactly, with the semirings each takes
EXACT_FILTERS = {
    "alt_sequence": SEMIRINGS,
    "match": SEMIRINGS,
    "lookahead": SEMIRINGS,
    "push_labels": SEMIRINGS,
    "push_weights": ["tropical", "log", "probability", "real"],
}


@pytest.mark.parametrize("method", ["lookahead", "parallel", "alt_sequence", "match", "trivial", "null", "push_labels"])
@settings(max_examples=100)
@given(data=st.data())
def test_compose_methods_match_the_definition(method, data):
    s = data.draw(ALL)
    a = data.draw(machines(s, epsilons=False))
    b = data.draw(machines(s, epsilons=False))
    expected = compose_relations(s, relation(a), relation(b))
    assert_same_relation(s, relation(aw.compose(a, b, method=method), 24), expected)


@pytest.mark.parametrize("method", sorted(EXACT_FILTERS))
@settings(max_examples=100)
@given(data=st.data())
def test_exact_filters_compose_with_epsilons(method, data):
    s = data.draw(st.sampled_from(EXACT_FILTERS[method]))
    a = data.draw(machines(s))
    b = data.draw(machines(s))
    expected = compose_relations(s, relation(a), relation(b))
    out, prov = aw.compose_with_provenance(a, b, method=method)
    assert_same_relation(s, relation(out, 24), expected)
    assert_same_relation(s, relation(aw.compose(a, b, method=method), 24), expected)
    if method != "push_weights":
        assert not prov.reweighted
    check_factors(out, prov, [a, b])


def _pair(out_label: int, in_label: int) -> tuple[aw.Fst, aw.Fst]:
    """``a`` maps 1 to ``out_label`` and ``b`` maps ``in_label`` to 2, one arc each."""
    a, b = aw.Fst(), aw.Fst()
    for m, (i, o) in ((a, (1, out_label)), (b, (in_label, 2))):
        m.add_states(2)
        m.start = 0
        m.add_arc(0, i, o, 1.0, 1)
        m.set_final(1)
    return a, b


def test_trivial_filter_refuses_epsilons_on_both_sides():
    a, b = _pair(0, 0)
    with pytest.raises(aw.InvalidMachineError):
        aw.compose(a, b, method="trivial")
    # exact with epsilons on one side only
    a, b = _pair(0, 3)
    assert relation(aw.compose(a, b, method="trivial")) == relation(aw.compose(a, b)) == {}
    a.add_arc(1, 0, 3, 0.0, 1)
    assert relation(aw.compose(a, b, method="trivial")) == relation(aw.compose(a, b))


def test_null_filter_reads_epsilon_as_a_letter():
    # a: 1:eps then 2:3; b: 3:4. The relations compose to 1 2 -> 4, but the null filter
    # pairs a's output epsilon only with an input epsilon of b, which has none.
    a, b = aw.Fst(), aw.Fst()
    a.add_states(3)
    a.start = 0
    a.add_arc(0, 1, 0, 0.0, 1)
    a.add_arc(1, 2, 3, 0.0, 2)
    a.set_final(2)
    b.add_states(2)
    b.start = 0
    b.add_arc(0, 3, 4, 0.0, 1)
    b.set_final(1)
    assert relation(aw.compose(a, b)) == {((1, 2), (4,)): 0.0}
    assert relation(aw.compose(a, b, method="null")) == {}


def test_push_weights_moves_weight_and_says_so():
    a, b = _pair(2, 2)
    out, prov = aw.compose_with_provenance(a, b, method="push_weights")
    assert relation(out) == relation(aw.compose(a, b))
    assert prov.reweighted
    with pytest.raises(aw.SemiringError, match="weakly divisible"):
        aw.compose(aw.Fst("integer"), aw.Fst("integer"), method="push_weights")


def test_unknown_method_and_matcher_are_refused():
    a, b = _pair(2, 2)
    with pytest.raises(ValueError, match="push_labels"):
        aw.compose(a, b, method="nearest")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="parallel"):
        aw.compose(a, b, method="nearest")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="unknown matcher"):
        aw.compose(a, b, matcher="hashed")  # pyright: ignore[reportArgumentType]


def _unsorted() -> aw.Fst:
    """A one-state acceptor of 1 and 2 whose arcs are not sorted by input label."""
    m = aw.Fst()
    m.add_states(1)
    m.start = 0
    m.set_final(0)
    m.add_arc(0, 2, 2, 1.0, 0)
    m.add_arc(0, 1, 1, 2.0, 0)
    return m


def test_sorted_matcher_needs_sorted_arcs():
    w = aw.Fst()
    w.add_states(3)
    w.start = 0
    w.add_arc(0, 1, 1, 0.0, 1)
    w.add_arc(1, 2, 2, 0.0, 2)
    w.set_final(2)
    m = _unsorted()
    expected = relation(aw.compose(w, m))
    assert relation(aw.compose(w, aw.arc_sort(m), matcher="sorted")) == expected
    assert relation(aw.compose_chain([w, aw.arc_sort(m)], matcher="sorted")[0]) == expected
    refusals = [
        lambda: aw.compose(w, m, matcher="sorted"),
        lambda: aw.compose(w, m, method="parallel", matcher="sorted"),
        lambda: aw.compose_with_provenance(w, m, matcher="sorted"),
        lambda: aw.compose_with_provenance_stats(w, m, matcher="sorted"),
        lambda: aw.compose_chain([w, m], matcher="sorted"),
        lambda: aw.LazyComposition(w, m, matcher="sorted").expand(),
        lambda: aw.LazyComposition(w, m, matcher="sorted").expand_with_provenance(),
    ]
    for call in refusals:
        with pytest.raises(aw.InvalidMachineError):
            call()


@settings(max_examples=100)
@given(ALL.flatmap(lambda s: st.tuples(machines(s, epsilons=False), machines(s, epsilons=False))))
def test_bounded_compose_matches_the_definition_within_budget(pair):
    a, b = pair
    s = a.semiring
    expected = compose_relations(s, relation(a), relation(b))
    assert_same_relation(s, relation(aw.compose(a, b, max_states=10_000), 24), expected)


def test_bounded_compose_refuses_past_the_budget():
    a = chain(labels=(1, 1, 1, 1))
    with pytest.raises(aw.ArcWeightError):
        aw.compose(a, a.copy(), max_states=2)


def test_compose_option_errors():
    a = chain()
    with pytest.raises(aw.BudgetExceededError):
        aw.compose(a, a, method="parallel", max_states=1)
    with pytest.raises(ValueError, match="unknown"):
        aw.compose(a, a, method="fastest")  # pyright: ignore[reportArgumentType]


# --- determinization and minimization variants -------------------------------------------


@settings(max_examples=100)
@given(st.sampled_from(["tropical", "log"]).flatmap(lambda s: machines(s, acceptor=True)))
def test_parallel_determinize_preserves_the_relation(fst):
    result = aw.determinize(fst, parallel=True)
    assert_same_relation(fst.semiring, relation(result, 24), relation(fst))


@pytest.mark.parametrize("kwargs", [
    {"parallel": True},
    {"method": "hopcroft"},
    {"method": "hopcroft", "parallel": True},
    {"method": "merge"},
    {"method": "merge", "parallel": True},
])
@settings(max_examples=100)
@given(data=st.data())
def test_minimize_variants_preserve_the_relation(kwargs, data):
    fst = data.draw(st.sampled_from(["tropical", "log"]).flatmap(
        lambda s: machines(s, acceptor=True, epsilons=False)))
    det = aw.determinize(fst)
    assert_same_relation(fst.semiring, relation(aw.minimize(det, **kwargs), 24), relation(fst))


@settings(max_examples=100)
@given(data=st.data())
def test_parallel_minimization_is_hopcrofts_refinement(data):
    # the parallel form reaches the partition minimize_hopcroft reaches, state for state
    fst = data.draw(st.sampled_from(["tropical", "log"]).flatmap(
        lambda s: machines(s, acceptor=True, epsilons=False)))
    det = aw.determinize(fst)
    for method in ("hopcroft", "merge"):
        sequential = aw.minimize(det, method=method)
        parallel = aw.minimize(det, method=method, parallel=True)
        assert parallel.num_states == sequential.num_states
        assert parallel.num_arcs == sequential.num_arcs


@settings(max_examples=100)
@given(data=st.data())
def test_hopcroft_minimization_is_minimal(data):
    # pushing before the refinement gives as many states as Brzozowski's construction,
    # and refining the weights as they stand never gives fewer
    fst = data.draw(st.sampled_from(["tropical", "log"]).flatmap(
        lambda s: machines(s, acceptor=True, epsilons=False)))
    det = aw.determinize(fst)
    hopcroft = aw.minimize(det, method="hopcroft")
    assert hopcroft.num_states == aw.minimize(det).num_states
    assert aw.minimize(det, method="merge").num_states >= hopcroft.num_states


def _minimized(fst: aw.Fst, parallel: bool) -> aw.Fst | str:
    """Returns the default minimization of ``fst``, or the refusal's type and message."""
    try:
        return aw.minimize(fst, parallel=parallel)
    except aw.ArcWeightError as e:
        return f"{type(e).__name__}: {e}"


@settings(max_examples=200)
@given(data=st.data())
def test_parallel_default_minimization_is_the_sequential_machine(data):
    # both determinizations run in parallel, and the result is the sequential machine
    # state for state, arc for arc, weight for weight (or the same refusal)
    semiring = data.draw(st.sampled_from(["tropical", "log", "real"]))
    fst = data.draw(machines(semiring, max_states=7, max_arcs=14))
    sequential = _minimized(fst, parallel=False)
    parallel = _minimized(fst, parallel=True)
    assert parallel == sequential
    if isinstance(sequential, aw.Fst):
        assert_same_relation(semiring, relation(sequential, 24), relation(fst))


def test_parallel_default_minimization_of_a_lexicon():
    # a 300-word weighted trie gives breadth-first levels wide enough to split across
    # threads; minimization merges its shared suffixes
    rng = np.random.default_rng(20261210)
    fst = aw.Fst("tropical")
    root = fst.add_state()
    fst.start = root
    for _ in range(300):
        state = root
        for label in rng.integers(1, 6, size=int(rng.integers(2, 8))):
            nxt = fst.add_state()
            fst.add_arc(state, int(label), int(label), float(rng.integers(0, 4)), nxt)
            state = nxt
        fst.set_final(state, float(rng.integers(0, 4)))
    sequential = aw.minimize(fst)
    parallel = aw.minimize(fst, parallel=True)
    assert parallel == sequential
    assert parallel.num_states < fst.num_states
    assert_same_relation("tropical", relation(parallel, 400), relation(fst, 400))


def test_minimize_hopcroft_merges_equivalent_states():
    # 0 -a-> 1 -c-> 3, 0 -b-> 2 -c-> 3 with equal weights: states 1 and 2 are equivalent
    fst = aw.Fst("boolean")
    fst.add_states(4)
    fst.start = 0
    fst.add_arc(0, 1, 1, True, 1)
    fst.add_arc(0, 2, 2, True, 2)
    fst.add_arc(1, 3, 3, True, 3)
    fst.add_arc(2, 3, 3, True, 3)
    fst.set_final(3)
    assert aw.minimize(fst, method="hopcroft").num_states == 3


def test_semirings_without_division_minimize_by_merging():
    # integer weights have no division to push with: hopcroft refuses and names merge,
    # which refines the weights as they stand
    fst = aw.Fst("integer")
    fst.add_states(4)
    fst.start = 0
    fst.add_arc(0, 1, 1, 2, 1)
    fst.add_arc(0, 2, 2, 2, 2)
    fst.add_arc(1, 3, 3, 5, 3)
    fst.add_arc(2, 3, 3, 5, 3)
    fst.set_final(3)
    with pytest.raises(aw.SemiringError, match="merge"):
        aw.minimize(fst, method="hopcroft")
    for parallel in (False, True):
        merged = aw.minimize(fst, method="merge", parallel=parallel)
        assert merged.num_states == 3
        assert_same_relation("integer", relation(merged), relation(fst))


# --- shortest distance variants --------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "semirings"),
    [
        ("acyclic", SEMIRINGS),
        ("auto", SEMIRINGS),
        # the idempotent semirings; KW-19 covers the others
        ("parallel", ["tropical", "boolean", "min", "max"]),
    ],
)
@settings(max_examples=100)
@given(data=st.data())
def test_shortest_distance_methods_give_the_path_sum(method, semirings, data):
    fst = data.draw(st.sampled_from(semirings).flatmap(machines))
    s = fst.semiring
    ops = OPS[s]
    d = aw.shortest_distance(fst, method=method)
    total = ops.zero
    for q in fst.states():
        total = ops.plus(total, ops.times(d[q].item(), fst.final_weight(q)))
    assert close(s, total, total_weight(fst))


def test_parallel_shortest_distance_in_the_log_semiring():
    # one path 0 -0-> 1: the distance of state 1 is 0
    fst = aw.Fst("log")
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, 0.0, 1)
    assert aw.shortest_distance(fst, method="parallel").tolist() == [0.0, 0.0]


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_reverse_distance_of_the_start_state_is_the_total_weight(fst):
    d = aw.shortest_distance(fst, method="acyclic", reverse=True)
    assert close(fst.semiring, d[fst.start].item(), total_weight(fst))


def test_acyclic_method_refuses_cycles():
    fst = chain()
    fst.add_arc(1, 3, 3, 1.0, 0)
    with pytest.raises(aw.ArcWeightError):
        aw.shortest_distance(fst, method="acyclic")
    with pytest.raises(ValueError, match="reverse"):
        aw.shortest_distance(fst, method="auto", reverse=True)


@settings(max_examples=100)
@given(st.sampled_from(["tropical", "min", "boolean"]).flatmap(machines))
def test_single_shortest_path_has_the_best_weight(fst):
    best = total_weight(fst)
    r = relation(aw.shortest_path(fst, method="single"), 24)
    if best == OPS[fst.semiring].zero:
        assert r == {}
    else:
        assert len(r) == 1 and close(fst.semiring, next(iter(r.values())), best)


def _has_cycle(fst):
    color = {}

    def visit(q):
        color[q] = 1
        for a in fst.arcs(q):
            c = color.get(a.nextstate, 0)
            if c == 1 or (c == 0 and visit(a.nextstate)):
                return True
        color[q] = 2
        return False

    return any(color.get(q, 0) == 0 and visit(q) for q in fst.states())


@settings(max_examples=100)
@given(ALL.flatmap(lambda s: machines(s, acyclic=False)))
def test_is_acyclic_agrees_with_a_depth_first_search(fst):
    assert aw.is_acyclic(fst) == (not _has_cycle(fst))


# --- structure ----------------------------------------------------------------------------


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_push_labels_and_state_sort_preserve_the_relation(fst):
    assert_same_relation(fst.semiring, relation(aw.push_labels(fst), 24), relation(fst))
    assert_same_relation(
        fst.semiring, relation(aw.push_labels_to_final(fst), 24), relation(fst)
    )
    for order in ("bfs", "dfs", "topological"):
        result = aw.state_sort(fst, order)
        assert_same_relation(fst.semiring, relation(result), relation(fst))


def test_breadth_and_depth_first_sorts_number_the_start_state_first():
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    for order in ("bfs", "dfs"):
        assert aw.state_sort(fst, order).start == 0


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_arc_sum_merges_parallel_arcs_and_preserves_the_relation(fst):
    result = aw.arc_sum(fst)
    assert_same_relation(fst.semiring, relation(result), relation(fst))
    for q in result.states():
        keys = [(a.ilabel, a.olabel, a.nextstate) for a in result.arcs(q)]
        assert len(keys) == len(set(keys))


def test_arc_unique_removes_exact_duplicates_only():
    fst = chain()
    fst.add_arc(0, 1, 1, 0.5, 1)  # duplicate of the first arc
    fst.add_arc(0, 1, 1, 0.7, 1)  # same labels, different weight: kept
    result = aw.arc_unique(fst)
    assert sorted(a.weight for a in result.arcs(0)) == pytest.approx([0.5, 0.7])


def test_reweight_to_initial_on_a_hand_built_chain():
    # chain 0 -1/0.5-> 1 -2/1.5-> 2 (final 0); potentials V = (2, 1.5, 0) are the
    # distances to the final state; reweighting toward the initial state moves all weight
    # to the start: arc weights become V(q)^-1 * w * V(r) = -V(q) + w + V(r) = 0, and, as
    # in OpenFst's Reweight, the start potential V(0) = 2 is put back on the start state's
    # arcs so that the relation is unchanged.
    result = aw.reweight(chain(), [2.0, 1.5, 0.0], "initial")
    assert [a.weight for q in result.states() for a in result.arcs(q)] == [2.0, 0.0]
    assert relation(result) == relation(chain())


def _sccs(fst):
    index, low, stack, on, out, counter = {}, {}, [], set(), [], [0]

    def strong(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for a in fst.arcs(v):
            w = a.nextstate
            if w not in index:
                strong(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = set()
            while True:
                w = stack.pop()
                on.discard(w)
                comp.add(w)
                if w == v:
                    break
            out.append(comp)

    for v in fst.states():
        if v not in index:
            strong(v)
    return out


@settings(max_examples=100)
@given(machines("tropical", acyclic=False))
def test_condense_has_one_state_per_strongly_connected_component(fst):
    assert aw.condense(fst).num_states == len(_sccs(fst))


def test_partition_groups_equivalent_states():
    # states 1 and 2 have the same future (arc 3 to the final state 3)
    fst = aw.Fst("integer")
    fst.add_states(4)
    fst.start = 0
    fst.add_arc(0, 1, 1, 1, 1)
    fst.add_arc(0, 2, 2, 1, 2)
    fst.add_arc(1, 3, 3, 1, 3)
    fst.add_arc(2, 3, 3, 1, 3)
    fst.set_final(3)
    classes = aw.partition(fst)
    assert classes.dtype == np.uint32 and classes.shape == (4,)
    assert classes[1] == classes[2]
    assert len({classes[0], classes[1], classes[3]}) == 3


def test_replace_expands_a_nonterminal():
    # root (label 100): 0 -1-> 1 -200-> 2; rule 200: 0 -2-> 1 -3-> 2. Expansion: "1 2 3"
    root = chain("tropical", (1, 200), (0.0, 0.0))
    rule = chain("tropical", (2, 3), (1.0, 2.0))
    result = aw.replace(100, {100: root, 200: rule})
    r = relation(result, 24)
    assert r == {((1, 2, 3), (1, 2, 3)): 3.0}


# --- encoding, paths, properties -----------------------------------------------------------


def test_encode_keeps_final_weights():
    fst = aw.Fst("real")
    fst.add_state()
    fst.start = 0
    fst.set_final(0, 2.0)
    coded, table = aw.encode(fst)
    assert aw.decode(coded, table).final_weight(0) == 2.0


# not strict: machines whose final weights are all one pass
@settings(max_examples=100)
@given(st.sampled_from(["tropical", "log", "real", "boolean", "integer", "min", "max"]).flatmap(machines))
def test_encode_then_decode_restores_the_relation(fst):
    coded, table = aw.encode(fst)
    assert coded.semiring == "tropical"
    assert all(a.ilabel == a.olabel for q in coded.states() for a in coded.arcs(q))
    assert_same_relation(fst.semiring, relation(aw.decode(coded, table)), relation(fst))


def test_encode_refuses_probability_weights():
    with pytest.raises(aw.SemiringError, match="KW-18"):
        aw.encode(aw.Fst("probability"))


def test_decode_linear_fst():
    path = aw.decode_linear_fst(chain(labels=(4, 0, 5), weights=(1.0, 2.0, 3.0), final=0.5))
    assert path.input_labels() == [4, 0, 5]
    assert path.io_pairs() == [(4, 4), (0, 0), (5, 5)]
    assert path.states() == [0, 1, 2, 3]
    assert path.weight == pytest.approx(6.5)
    assert aw.decode_linear_fst_input(chain(labels=(7, 8))) == [7, 8]
    assert aw.decode_linear_fst_output(chain(labels=(7, 8))) == [7, 8]


def test_paths_continue_past_a_final_state():
    # 0 (final 1.0) -eps/0-> 1 (final 0): two accepting paths, weights 1.0 and 0.0
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    fst.set_final(0, 1.0)
    fst.add_arc(0, 0, 0, 0.0, 1)
    fst.set_final(1, 0.0)
    assert sorted(p.weight for p in fst.paths()) == [0.0, 1.0]


# not strict: machines without a final state followed by more arcs pass
@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_paths_enumerate_the_relation(fst):
    ops = OPS[fst.semiring]
    out = {}
    for p in fst.paths(max_paths=10_000):
        # the path lists every arc's labels; the relation omits epsilons
        key = (tuple(x for x in p.input_labels() if x), tuple(y for y in p.output_labels() if y))
        out[key] = ops.plus(out[key], p.weight) if key in out else p.weight
    out = {k: v for k, v in out.items() if v != ops.zero}
    assert_same_relation(fst.semiring, out, relation(fst))


def test_properties_on_hand_built_machines():
    acceptor = chain()
    props = acceptor.properties()
    assert props.has_property("acceptor") and props.has_property("acyclic")
    assert not props.has_property("cyclic")
    transducer = chain()
    transducer.add_arc(0, 1, 9, 0.0, 0)
    props = transducer.properties()
    assert not props.has_property("acceptor") and props.has_property("cyclic")
    with pytest.raises(ValueError, match="unknown property"):
        props.has_property("shiny")


# --- other machine types ------------------------------------------------------------------


@settings(max_examples=60)
@given(ALL.flatmap(lambda s: machines(s, acyclic=False)))
def test_const_fst_round_trip(fst):
    frozen = fst.to_const()
    assert frozen.num_states == fst.num_states and frozen.num_arcs == fst.num_arcs
    assert all(frozen.arcs(q) == fst.arcs(q) for q in fst.states())
    assert frozen.to_fst() == fst


def test_failure_fst_keeps_failure_transitions():
    failure = aw.FailureFst(chain())
    failure.set_failure(2, 0)
    assert failure.failure_state(2) == 0
    assert failure.failure_state(1) is None
    with pytest.raises(aw.StateError):
        failure.set_failure(2, 9)


def test_draw_fst_lists_every_arc():
    table = aw.SymbolTable(["a", "b"])
    fst = chain(labels=(1, 2))
    dot = aw.draw_fst(fst, aw.DrawingConfig(horizontal=False), input_symbols=table, output_symbols=table)
    assert dot.startswith("digraph")
    assert '"a' in dot or "a:" in dot or "a/" in dot
    assert dot.count("->") >= 2


# --- weights, files, conversion -----------------------------------------------------------

WEIGHT_CLASSES = [
    ("tropical", aw.TropicalWeight, 1.0, 3.0),
    ("log", aw.LogWeight, 1.0, 3.0),
    ("probability", aw.ProbabilityWeight, 0.25, 0.5),
    ("real", aw.RealWeight, -1.0, 2.0),
    ("boolean", aw.BooleanWeight, False, True),
    ("integer", aw.IntegerWeight, 2, 3),
    ("min", aw.MinWeight, 1.0, 3.0),
    ("max", aw.MaxWeight, 1.0, 3.0),
]


@pytest.mark.parametrize(("semiring", "cls", "a", "b"), WEIGHT_CLASSES)
def test_weight_classes_follow_the_semiring(semiring, cls, a, b):
    ops = OPS[semiring]
    assert close(semiring, cls(a).plus(cls(b)).value, ops.plus(a, b))
    assert close(semiring, cls(a).times(cls(b)).value, ops.times(a, b))
    assert cls.zero().value == ops.zero
    assert cls.one().value == ops.one


def test_weight_objects_are_accepted_as_weights():
    fst = aw.Fst("integer")
    fst.add_states(2)
    fst.add_arc(0, 1, 1, aw.IntegerWeight(4), 1)
    fst2 = aw.Fst()
    fst2.add_state()
    fst2.set_final(0, aw.TropicalWeight(2.5))
    assert fst.arcs(0)[0].weight == 4 and fst2.final_weight(0) == 2.5


def test_string_weight():
    w = aw.StringWeight("ab")
    assert w.times(aw.StringWeight("c")).to_string() == "abc"
    assert aw.StringWeight.from_bytes(b"xy").as_bytes() == b"xy"
    assert aw.StringWeight.one() == aw.StringWeight.empty()


def test_far_reader_and_writer(tmp_path):
    path = tmp_path / "x.far"
    writer = aw.create_far(path)
    writer.add("b", chain(labels=(2,), weights=(1.0,)))
    writer.add("a", chain())
    writer.finish()
    with pytest.raises(ValueError, match="finished"):
        writer.add("c", chain())
    reader = aw.open_far(path)
    assert reader.list() == ["a", "b"] and len(reader) == 2
    assert reader.read("a") == chain()
    assert reader.read("missing") is None


@pytest.mark.parametrize("semiring", ["tropical", "log"])
def test_rkyv_bytes_round_trip(semiring):
    fst = chain(semiring)
    data = aw.serialize_rkyv(fst)
    assert isinstance(data, bytes)
    assert aw.deserialize_rkyv(data, semiring) == fst


def test_weight_convert_between_conventions():
    fst = chain("probability", weights=(0.5, 0.25), final=1.0)
    log = aw.weight_convert(fst, lambda p: -math.log(p), "log")
    assert log.semiring == "log"
    assert [a.weight for q in log.states() for a in log.arcs(q)] == pytest.approx([math.log(2), math.log(4)])
    # the path sum is preserved under the change of convention
    log_total, total = total_weight(log), total_weight(fst)
    assert isinstance(log_total, float) and isinstance(total, float)
    assert math.exp(-log_total) == pytest.approx(total)
    doubled = aw.weight_convert(chain(), lambda w: 2 * w)
    assert [a.weight for q in doubled.states() for a in doubled.arcs(q)] == [1.0, 3.0]


def test_symbol_table_keys_and_clear():
    table = aw.SymbolTable(["a", "b"])
    assert table.keys() == [0, 1, 2] and table.has_label(2) and not table.has_label(3)
    table.clear()
    assert table.symbols() == ["<eps>"]


def test_arc_helpers():
    arc = aw.Arc.epsilon(0.5, 2)
    assert arc.is_epsilon() and arc.is_epsilon_input() and arc.is_epsilon_output()
    assert not aw.Arc(1, 0, 0.0, 0).is_epsilon()


def test_difference_of_machines_without_arcs():
    # a = {"": 1}, b = {} (no final state): a - b = a
    a = aw.Fst()
    a.add_state()
    a.start = 0
    a.set_final(0, 1.0)
    b = aw.Fst()
    b.add_state()
    b.start = 0
    assert relation(aw.difference(a, b)) == {((), ()): 1.0}


# not strict: drawn machines with arcs pass
@settings(max_examples=100)
@given(data=st.data())
def test_difference_removes_the_strings_of_the_second_acceptor(data):
    a = data.draw(machines("tropical", acceptor=True, epsilons=False))
    b_raw = data.draw(machines("tropical", acceptor=True, epsilons=False))
    # the library requires an unweighted, deterministic second operand
    b = aw.determinize(aw.weight_convert(b_raw, lambda w: 0.0))
    ra, rb = relation(a), relation(b)
    expected = {k: w for k, w in ra.items() if k not in rb}
    assert_same_relation("tropical", relation(aw.difference(a, b), 24), expected)


def test_randgen_on_a_machine_without_final_states():
    # no final state: no accepting path to sample
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, 1.0, 1)
    assert relation(aw.randgen(fst, 5, seed=7)) == {}


def _accepting_strings(fst, max_arcs):
    """The string pairs of accepting paths of at most ``max_arcs`` arcs, whatever their
    weights (paths whose weights cancel in the relation are still paths)."""
    zero = OPS[fst.semiring].zero
    out: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    stack: list[tuple[int, tuple[int, ...], tuple[int, ...], int]] = (
        [(fst.start, (), (), 0)] if fst.start is not None else []
    )
    while stack:
        q, i, o, d = stack.pop()
        if fst.final_weight(q) != zero:
            out.add((i, o))
        if d < max_arcs:
            for a in fst.arcs(q):
                stack.append((a.nextstate, i + ((a.ilabel,) if a.ilabel else ()),
                              o + ((a.olabel,) if a.olabel else ()), d + 1))
    return out


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_randgen_samples_accepting_paths(fst):
    # uniform sampling (the default) picks paths, not strings: over signed semirings a
    # sampled path's string may have weights that cancel in the relation
    support = _accepting_strings(fst, 20)
    sample = aw.randgen(fst, 5, seed=7, max_length=20)
    for key in _accepting_strings(sample, 24):
        assert key in support


def test_most_probable_path_over_reals_by_hand():
    # two paths with probabilities 0.25 and 0.75: the most probable is the second, and the
    # two best are both, with their own weights
    fst = aw.Fst("real")
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, 0.25, 1)
    fst.add_arc(0, 2, 2, 0.75, 1)
    fst.set_final(1, 1.0)
    assert relation(aw.most_probable_path(fst)) == {((2,), (2,)): 0.75}
    assert relation(aw.most_probable_path(fst, 2)) == {((1,), (1,)): 0.25, ((2,), (2,)): 0.75}


def test_most_probable_path_refuses_a_negative_weight():
    fst = aw.Fst("real")
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, -0.5, 1)
    fst.set_final(1, 1.0)
    with pytest.raises(aw.InvalidMachineError, match="not a probability"):
        aw.most_probable_path(fst)


def _recursive_grammar():
    # S -> 1 S | 2, with S = 100: the language is 1^n 2
    s = aw.Fst()
    s.add_states(3)
    s.start = 0
    s.add_arc(0, 1, 1, 0.0, 1)
    s.add_arc(1, 100, 100, 0.0, 2)
    s.add_arc(0, 2, 2, 0.0, 2)
    s.set_final(2, 0.0)
    return {100: s}


def test_replace_expands_a_right_linear_grammar_without_a_depth():
    # S -> 1 S | 2 is right-linear (the recursive call is the last thing S does), so it
    # has a finite-state expansion: the language 1^n 2 for every n
    # (the expansion may use epsilon return arcs, so paths of up to 40 arcs are enumerated
    # and the strings with at most five 1s compared)
    result = relation(aw.replace(100, _recursive_grammar()), 40)
    assert all(k[0] == k[1] and k[0][-1] == 2 and set(k[0][:-1]) <= {1} for k in result)
    short = {k: w for k, w in result.items() if len(k[0]) <= 6}
    assert short == {((1,) * n + (2,), (1,) * n + (2,)): 0.0 for n in range(6)}


def test_replace_refuses_a_non_tail_recursive_grammar_without_a_depth():
    # S -> 1 S 3 | 2 (the language 1^n 2 3^n is not regular)
    s = aw.Fst()
    s.add_states(4)
    s.start = 0
    s.add_arc(0, 1, 1, 0.0, 1)
    s.add_arc(1, 100, 100, 0.0, 2)
    s.add_arc(2, 3, 3, 0.0, 3)
    s.add_arc(0, 2, 2, 0.0, 3)
    s.set_final(3, 0.0)
    with pytest.raises(aw.InvalidMachineError, match="cycle"):
        aw.replace(100, {100: s})


@pytest.mark.parametrize("depth", [0, 1, 3])
def test_replace_with_a_depth_expands_a_recursive_grammar(depth):
    # nesting depth d keeps the strings 1^n 2 with n <= d
    expected = {((1,) * n + (2,), (1,) * n + (2,)): 0.0 for n in range(depth + 1)}
    assert relation(aw.replace(100, _recursive_grammar(), max_depth=depth), 30) == expected


def test_compose_bounded_truncates():
    # t: 0 -1:1-> 1 (final); t o t has two states: a budget of one truncates, ten does not
    t = aw.Fst("log")
    t.add_states(2)
    t.start = 0
    t.add_arc(0, 1, 1, 0.0, 1)
    t.set_final(1, 0.0)
    c, complete, stats = aw.compose_bounded(t, t, 1)
    assert (c.num_states, complete) == (1, False)
    c, complete, stats = aw.compose_bounded(t, t, 10)
    assert (c.num_states, complete) == (2, True)
    assert (stats.visited_states, stats.examined_arcs) == (2, 1)
    with pytest.raises(aw.WorkBudgetExceededError):
        aw.compose_bounded(t, t, 10, max_work=0)
