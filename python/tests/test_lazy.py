"""Lazy composition."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arcweight as aw
from oracle import assert_same_relation, compose_relations, relation
from strategies import SEMIRINGS, machines


@pytest.mark.xfail(strict=True, reason="KW-15: LazyComposeFst::final_weight always returns None")
@settings(max_examples=100)
@given(st.sampled_from(SEMIRINGS).flatmap(lambda s: st.tuples(machines(s, epsilons=False), machines(s, epsilons=False))))
def test_expansion_matches_the_definition(pair):
    a, b = pair
    s = a.semiring
    expanded = aw.LazyComposition(a, b).expand()
    assert_same_relation(s, relation(expanded, 24), compose_relations(s, relation(a), relation(b)))
    assert aw.Fst.from_arrays(aw.LazyComposition(a, b).to_arrays()) == expanded


def test_budget_is_enforced():
    # a chain of 10 states composed with a one-state loop reaches 10 states
    a = aw.Fst()
    a.add_states(10)
    a.start = 0
    for q in range(9):
        a.add_arc(q, 1, 1, 0.0, q + 1)
    a.set_final(9)
    b = aw.Fst()
    b.add_state()
    b.start = 0
    b.add_arc(0, 1, 1, 0.0, 0)
    b.set_final(0)
    lazy = aw.LazyComposition(a, b)
    with pytest.raises(aw.BudgetExceededError, match="more than 9"):
        lazy.expand(max_states=9)


def test_final_states_are_refused_while_final_weights_are_unavailable():
    # KW-15: the binding raises instead of returning a machine without final states
    a = aw.Fst()
    a.add_state()
    a.start = 0
    a.set_final(0, 1.5)
    with pytest.raises(aw.AlgorithmError, match="KW-15"):
        aw.LazyComposition(a, a.copy()).expand()


def test_operands_are_copied():
    a = aw.Fst()
    a.add_state()
    a.start = 0
    lazy = aw.LazyComposition(a, a)
    a.add_arc(0, 1, 1, 0.0, 0)
    assert lazy.expand().num_arcs == 0
