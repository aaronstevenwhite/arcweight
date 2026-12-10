"""Provenance, structure passes, n-way and lazy composition, and multi-tape machines.

The provenance checks rebuild every output weight from the factors the provenance lists
(leaf arc weights and leaf final weights, and for a final weight the leaf arcs listed
before them, read from the leaves' own arrays) and compare it with the output machine; the
relation checks use the enumeration oracle.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arcweight as aw
from laws import check_factors
from oracle import SEMIRINGS as OPS
from oracle import assert_same_relation, compose_relations, relation
from strategies import SEMIRINGS, machines

ALL = st.sampled_from(SEMIRINGS)


# --- composition --------------------------------------------------------------------------


@settings(max_examples=150)
@given(ALL.flatmap(lambda s: st.tuples(machines(s), machines(s))))
def test_compose_with_provenance(pair):
    a, b = pair
    out, prov = aw.compose_with_provenance(a, b)
    assert_same_relation(a.semiring, relation(out, 24), compose_relations(a.semiring, relation(a), relation(b)))
    assert prov.state_leaves.shape == (out.num_states, 2)
    if out.start is not None:
        assert prov.state_leaves[out.start].tolist() == [a.start, b.start]
    check_factors(out, prov, [a, b])


def test_compose_provenance_on_a_hand_built_pair():
    a, b = aw.Fst(), aw.Fst()
    for m, (i, o, w) in ((a, (1, 2, 0.5)), (b, (2, 3, 0.25))):
        s, t = m.add_states(2)
        m.start = s
        m.add_arc(s, i, o, w, t)
        m.set_final(t)
    out, prov = aw.compose_with_provenance(a, b)
    # one output arc: arc 0 of a (row 0) and arc 0 of b (row 1)
    assert prov.arc_source_offsets.tolist() == [0, 1, 2]
    assert prov.arc_source_indices.tolist() == [0, 0]
    assert prov.final_states.tolist() == [1, 1]
    # no phi matcher, so no final weight lists a leaf arc
    assert prov.final_arc_offsets.tolist() == [0, 0, 0, 0, 0]
    assert prov.final_arc_indices.tolist() == []


@settings(max_examples=100)
@given(ALL.flatmap(lambda s: st.tuples(machines(s, max_states=4), machines(s, max_states=4), machines(s, max_states=4))))
def test_compose_chain_matches_nested_composition(triple):
    a, b, c = triple
    s = a.semiring
    out, prov = aw.compose_chain([a, b, c])
    expected = compose_relations(s, compose_relations(s, relation(a), relation(b)), relation(c))
    assert_same_relation(s, relation(out, 30), expected)
    assert prov.num_leaves == 3
    check_factors(out, prov, [a, b, c])


def _provenance_rows(prov: aw.ProvenanceArrays) -> list[list[int]]:
    """Every index array of ``prov``, as lists."""
    return [
        prov.state_leaves.tolist(), prov.state_filters.tolist(),
        prov.arc_source_offsets.tolist(), prov.arc_source_kinds.tolist(),
        prov.arc_source_indices.tolist(),
        prov.final_offsets.tolist(), prov.final_states.tolist(),
        prov.final_arc_offsets.tolist(), prov.final_arc_indices.tolist(),
    ]


@settings(max_examples=150)
@given(ALL.flatmap(lambda s: st.tuples(machines(s, max_states=4), machines(s, max_states=4), machines(s, max_states=4))))
def test_compose_three_is_the_nested_composition(triple):
    # under the default filter at both nodes, three-way composition returns compose_chain's
    # machine state for state with the same weights and provenance; under the other exact
    # filters, the same relation, and its provenance law holds
    a, b, c = triple
    chain, chain_prov = aw.compose_chain([a, b, c])
    three, prov = aw.compose_three(a, b, c)
    assert three == chain
    assert _provenance_rows(prov) == _provenance_rows(chain_prov)
    methods: list[Literal["default", "alt_sequence", "match"]] = ["default", "alt_sequence", "match"]
    expected = relation(chain, 30)
    for inner in methods:
        for outer in methods:
            out, p = aw.compose_three(a, b, c, method=inner, outer_method=outer)
            assert_same_relation(a.semiring, relation(out, 30), expected)
            check_factors(out, p, [a, b, c])


def test_compose_three_refuses_what_it_cannot_compose():
    a = aw.Fst()
    with pytest.raises(ValueError, match="unknown compose_three method"):
        aw.compose_three(a, a, a, method="lookahead")  # pyright: ignore[reportArgumentType]
    with pytest.raises(aw.SemiringError):
        aw.compose_three(a, aw.Fst("log"), a)
    line = aw.Fst()
    line.add_states(2)
    line.start = 0
    line.set_final(1)
    line.add_arc(0, 1, 1, 1.0, 1)
    with pytest.raises(aw.BudgetExceededError):
        aw.compose_three(line, line, line, max_states=1)


@pytest.mark.parametrize("semiring", ["log", "probability", "real"])
def test_composed_weights_multiply_in_the_canonical_order(semiring):
    # products whose grouping shows in the last bit: composition folds the factors from
    # the left, leaf by leaf, as the provenance law reads them, and not from the right
    ops = OPS[semiring]
    arc_weights, final_weights = (0.1, 0.2, 0.7), (0.7, 0.2, 0.1)
    leaves = []
    for w, f in zip(arc_weights, final_weights):
        leaf = aw.Fst(semiring)
        leaf.add_states(2)
        leaf.start = 0
        leaf.add_arc(0, 1, 1, w, 1)
        leaf.set_final(1, f)
        leaves.append(leaf)

    def fold(ws: tuple[float, ...]) -> object:
        acc = ops.one
        for w in ws:
            acc = ops.times(acc, w)
        return acc

    def right_fold(ws: tuple[float, ...]) -> object:
        return ops.times(ws[0], ops.times(ws[1], ws[2]))

    assert fold(arc_weights) != right_fold(arc_weights)
    assert fold(final_weights) != right_fold(final_weights)
    out, prov = aw.compose_chain(leaves)
    assert out.start is not None
    (arc,) = out.arcs(out.start)
    assert arc.weight == fold(arc_weights)
    assert out.final_weight(arc.nextstate) == fold(final_weights)
    check_factors(out, prov, leaves)


def test_compose_chain_budget_and_empty_list():
    a = aw.Fst()
    a.add_states(4)
    a.start = 0
    for q in range(3):
        a.add_arc(q, 1, 1, 0.0, q + 1)
    a.set_final(3)
    with pytest.raises(aw.BudgetExceededError):
        aw.compose_chain([a, a.copy(), a.copy()], max_states=2)
    with pytest.raises(ValueError):
        aw.compose_chain([])


@settings(max_examples=100)
@given(ALL.flatmap(lambda s: st.tuples(machines(s), machines(s))))
def test_lazy_expansion_with_provenance(pair):
    a, b = pair
    out, prov = aw.LazyComposition(a, b).expand_with_provenance()
    assert_same_relation(a.semiring, relation(out, 24), compose_relations(a.semiring, relation(a), relation(b)))
    check_factors(out, prov, [a, b])


# --- rational operations and structure passes -------------------------------------------------


@settings(max_examples=100)
@given(ALL.flatmap(lambda s: st.tuples(machines(s), machines(s))))
def test_binary_operations_with_provenance(pair):
    a, b = pair
    for op, plain in ((aw.union_with_provenance, aw.union), (aw.concat_with_provenance, aw.concat)):
        out, prov = op(a, b)
        assert_same_relation(a.semiring, relation(out, 30), relation(plain(a, b), 30))
        check_factors(out, prov, [a, b])


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_unary_operations_with_provenance(fst):
    s = fst.semiring
    out, prov = aw.reverse_with_provenance(fst)
    assert_same_relation(s, relation(out, 24), {(x[::-1], y[::-1]): w for (x, y), w in relation(fst).items()})
    check_factors(out, prov, [fst])
    out, prov = aw.invert_with_provenance(fst)
    assert_same_relation(s, relation(out), {(y, x): w for (x, y), w in relation(fst).items()})
    check_factors(out, prov, [fst])
    for tape in ("input", "output"):
        out, prov = aw.project_with_provenance(fst, tape)
        assert_same_relation(s, relation(out), relation(aw.project(fst, tape)))
        check_factors(out, prov, [fst])
    out, prov = aw.topsort_with_provenance(fst)
    assert_same_relation(s, relation(out), relation(fst))
    check_factors(out, prov, [fst])


@settings(max_examples=50)
@given(st.sampled_from(["tropical", "boolean"]).flatmap(lambda s: machines(s, max_states=3, max_arcs=3)))
def test_closure_with_provenance(fst):
    out, prov = aw.closure_with_provenance(fst)
    assert_same_relation(fst.semiring, relation(out, 8), relation(aw.closure(fst), 8))
    check_factors(out, prov, [fst])


def _reachable(fst, forward=True):
    if forward:
        seen, todo = set(), [fst.start] if fst.start is not None else []
        while todo:
            q = todo.pop()
            if q not in seen:
                seen.add(q)
                todo.extend(a.nextstate for a in fst.arcs(q))
        return seen
    preds = {q: set() for q in fst.states()}
    for q in fst.states():
        for a in fst.arcs(q):
            preds[a.nextstate].add(q)
    seen, todo = set(), [q for q in fst.states() if fst.is_final(q)]
    while todo:
        q = todo.pop()
        if q not in seen:
            seen.add(q)
            todo.extend(preds[q])
    return seen


@settings(max_examples=150)
@given(ALL.flatmap(lambda s: machines(s, acyclic=False)))
def test_connect_with_provenance_and_state_map(fst):
    out, prov, states = aw.connect_with_provenance(fst)
    kept = _reachable(fst) & _reachable(fst, forward=False)
    old_to_new, new_to_old = states.old_to_new.tolist(), states.new_to_old.tolist()
    assert sorted(new_to_old) == sorted(kept)
    for q in fst.states():
        assert (old_to_new[q] >= 0) == (q in kept)
        if q in kept:
            assert new_to_old[old_to_new[q]] == q
    # cyclic input: compare paths of up to 5 arcs (trimming keeps path lengths)
    assert_same_relation(fst.semiring, relation(out, 5), relation(fst, 5))
    check_factors(out, prov, [fst])


def _tarjan(fst, keep=lambda a: True):
    index, low, stack, on, comp_of, counter, ncomp = {}, {}, [], set(), {}, [0], [0]

    def strong(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for a in fst.arcs(v):
            if not keep(a):
                continue
            w = a.nextstate
            if w not in index:
                strong(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            while True:
                w = stack.pop()
                on.discard(w)
                comp_of[w] = ncomp[0]
                if w == v:
                    break
            ncomp[0] += 1

    for v in fst.states():
        if v not in index:
            strong(v)
    return comp_of


def _same_partition(a, b, states):
    return all((a[p] == a[q]) == (b[p] == b[q]) for p in states for q in states)


@settings(max_examples=150)
@given(machines("tropical", acyclic=False))
def test_components_partition_and_order(fst):
    c = aw.components(fst)
    comp = c.component.tolist()
    assert _same_partition(comp, _tarjan(fst), list(fst.states()))
    for q in fst.states():
        for a in fst.arcs(q):
            assert comp[a.nextstate] >= comp[q]
    expected = sorted({(comp[q], comp[a.nextstate]) for q in fst.states() for a in fst.arcs(q) if comp[q] != comp[a.nextstate]})
    assert [tuple(e) for e in c.condensation.tolist()] == expected


@settings(max_examples=100)
@given(machines("tropical", acyclic=False))
def test_epsilon_components(fst):
    cases: tuple[tuple[Literal["input", "output", "both"], Callable[[aw.Arc], bool]], ...] = (
        ("input", lambda a: a.ilabel == 0),
        ("output", lambda a: a.olabel == 0),
        ("both", lambda a: a.ilabel == 0 and a.olabel == 0),
    )
    for tapes, keep in cases:
        c, loops = aw.epsilon_components(fst, tapes)
        assert _same_partition(c.component.tolist(), _tarjan(fst, keep), list(fst.states()))
        assert loops.dtype == np.bool_ and loops.shape == (c.num_components,)


@settings(max_examples=100)
@given(ALL.flatmap(machines))
def test_topological_order(fst):
    order = aw.topological_order(fst).tolist()
    assert sorted(order) == list(fst.states())
    position = {q: i for i, q in enumerate(order)}
    for q in fst.states():
        for a in fst.arcs(q):
            assert position[a.nextstate] > position[q]


def test_topological_order_refuses_cycles():
    fst = aw.Fst()
    fst.add_state()
    fst.add_arc(0, 1, 1, 0.0, 0)
    with pytest.raises(aw.InvalidMachineError):
        aw.topological_order(fst)


# --- multi-tape machines ---------------------------------------------------------------


@settings(max_examples=100)
@given(ALL.flatmap(lambda s: machines(s, acyclic=False)))
def test_multitape_round_trips(fst):
    m = aw.MultiTapeFst.from_fst(fst)
    assert m.num_tapes == 2 and m.semiring == fst.semiring
    assert m.to_fst() == fst
    assert aw.MultiTapeFst.from_arrays(m.to_arrays()).to_fst() == fst
    swapped = m.select_tapes([1, 0]).to_fst()
    # cyclic input: compare paths of up to 5 arcs (tape selection keeps path lengths)
    assert_same_relation(fst.semiring, relation(swapped, 5), relation(aw.invert(fst), 5))


@settings(max_examples=100)
@given(ALL.flatmap(lambda s: st.tuples(machines(s), machines(s))))
def test_join_on_one_tape_is_composition_keeping_the_middle_tape(pair):
    a, b = pair
    s = a.semiring
    joined, prov = aw.join(aw.MultiTapeFst.from_fst(a), 1, aw.MultiTapeFst.from_fst(b), 0)
    assert joined.num_tapes == 3
    composed = joined.select_tapes([0, 2]).to_fst()
    assert_same_relation(s, relation(composed, 24), compose_relations(s, relation(a), relation(b)))
    assert prov.num_leaves == 2


def test_auto_intersect_and_join_on_hand_built():
    # tapes (x, y): a single path reading 1 on both tapes, then 2 on tape 0 and 3 on tape 1
    m = aw.MultiTapeFst(2)
    s, t, u = m.add_state(), m.add_state(), m.add_state()
    m.start = s
    m.add_arc(s, [1, 1], 0.5, t)
    m.add_arc(t, [2, 3], 0.5, u)
    m.set_final(u)
    # tape 0 reads "1 2" and tape 1 reads "1 3": they differ, so no tuple survives
    assert relation(aw.auto_intersect(m, 0, 1, 2).to_fst()) == {}
    same = aw.MultiTapeFst(2)
    p, q = same.add_state(), same.add_state()
    same.start = p
    same.add_arc(p, [4, 4], 1.0, q)
    same.set_final(q)
    r = relation(aw.auto_intersect(same, 0, 1, 1).to_fst())
    assert r == {((4,), (4,)): 1.0}
    with pytest.raises(aw.InvalidMachineError):
        aw.auto_intersect(same, 0, 0, 1)
    joined = aw.join_on(same, same, [(0, 0), (1, 1)], 1)
    assert joined.num_tapes == 2
    assert relation(joined.to_fst()) == {((4,), (4,)): 2.0}


def test_multitape_errors():
    m = aw.MultiTapeFst(3)
    m.add_state()
    with pytest.raises(aw.InvalidMachineError):
        m.add_arc(0, [1, 2], 0.0, 0)
    with pytest.raises(aw.StateError):
        m.add_arc(0, [1, 2, 3], 0.0, 5)
    with pytest.raises(aw.InvalidMachineError):
        m.to_fst()
    with pytest.raises(ValueError):
        aw.MultiTapeFst(2, symbols=[None])


def test_unit_weight_is_the_boolean_semiring():
    assert aw.Fst("unit").semiring == "boolean"
    assert aw.Semiring.UNIT is aw.Semiring.BOOLEAN
