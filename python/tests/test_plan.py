"""Structural plans (``compile_plan``), work budgets and composition statistics, against
hand-derived values and against the oracle's enumeration of a small cyclic example."""

import pytest

import arcweight as aw
from oracle import assert_same_relation, compose_relations, relation

R = aw.Recipe


def _arc(semiring, i, o, w, final=1.0):
    fst = aw.Fst(semiring)
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, i, o, w, 1)
    fst.set_final(1, final)
    return fst


def _loop(semiring, i, o, w):
    fst = aw.Fst(semiring)
    fst.add_state()
    fst.start = 0
    fst.add_arc(0, i, o, w, 0)
    fst.set_final(0, 1.0)
    return fst


def test_plan_of_a_composition_by_hand():
    # a: 0 -1:2/0.5-> 1, b: 0 -2:3/0.4-> 1; the composition is 0 -1:3/0.2-> 1
    a, b = _arc("probability", 1, 2, 0.5), _arc("probability", 2, 3, 0.4)
    plan = aw.compile_plan([a, b], R.compose([R.leaf(0), R.leaf(1)]))
    fst = plan.machine.to_fst()
    assert (fst.num_states, fst.num_arcs) == (2, 1)
    (arc,) = fst.arcs(fst.start)
    assert (arc.ilabel, arc.olabel) == (1, 3)
    assert arc.weight == pytest.approx(0.2)
    assert plan.leaf_inputs.tolist() == [0, 1]
    assert plan.acceptors == ()
    prov = plan.provenance
    assert prov.num_leaves == 2
    # one output arc, two leaves: row 0 is leaf 0's factors (its arc 0), row 1 leaf 1's
    assert prov.arc_source_offsets.tolist() == [0, 1, 2]
    assert prov.arc_source_kinds.tolist() == [0, 0]
    assert prov.arc_source_indices.tolist() == [0, 0]
    # two states, no cycle: two components, in topological order along the arc
    assert plan.num_components == 2
    assert plan.components[fst.start] < plan.components[arc.nextstate]
    assert plan.component_cyclic.tolist() == [False, False]


def test_a_reused_input_is_two_leaves():
    # a: 0 -1:1/0.5-> 1 composed with itself: one arc 1:1 with weight 0.25, and the two
    # occurrences of input 0 are two provenance leaves
    a = _arc("probability", 1, 1, 0.5)
    plan = aw.compile_plan([a], R.compose([R.leaf(0), R.leaf(0)]))
    assert plan.leaf_inputs.tolist() == [0, 0]
    (arc,) = plan.machine.to_fst().arcs(0)
    assert arc.weight == pytest.approx(0.25)
    assert plan.provenance.num_leaves == 2


def test_condition_adds_an_acceptor():
    # condition the input tape of a two-arc transducer on the word [1]: only 1:2 remains
    fst = aw.Fst("probability")
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 2, 0.25, 1)
    fst.add_arc(0, 3, 4, 0.75, 1)
    fst.set_final(1, 1.0)
    plan = aw.compile_plan([fst], R.condition(R.leaf(0), 0, [1]))
    assert relation(plan.machine.to_fst()) == pytest.approx({((1,), (2,)): 0.25})
    assert plan.acceptors == ((0, (1,)),)
    assert plan.leaf_inputs.tolist() == [0, 1]


def test_cyclic_plan_matches_the_enumeration():
    # a loops on 1:1/0.5, b loops on 1:2/0.5; the composition maps 1^n to 2^n with weight
    # 0.25^n: one state, one cyclic component
    a, b = _loop("probability", 1, 1, 0.5), _loop("probability", 1, 2, 0.5)
    plan = aw.compile_plan([a, b], R.trim(R.compose([R.leaf(0), R.leaf(1)])))
    fst = plan.machine.to_fst()
    expected = compose_relations("probability", relation(a, 6), relation(b, 6))
    expected = {k: v for k, v in expected.items() if len(k[0]) <= 6}
    assert_same_relation("probability", relation(fst, 6), expected)
    assert expected[((1, 1), (2, 2))] == pytest.approx(0.0625)
    assert (plan.num_components, plan.component_cyclic.tolist()) == (1, [True])


def test_work_budget_is_its_own_exception():
    a, b = _arc("tropical", 1, 2, 1.0, 0.0), _arc("tropical", 2, 3, 1.0, 0.0)
    with pytest.raises(aw.WorkBudgetExceededError, match="work budget"):
        aw.compose(a, b, max_work=0)
    with pytest.raises(aw.BudgetExceededError):
        aw.compile_plan([a, b], R.compose([R.leaf(0), R.leaf(1)]), max_work=0)
    assert issubclass(aw.WorkBudgetExceededError, aw.BudgetExceededError)
    # one matching pair is one move: a budget of one suffices
    assert aw.compose(a, b, max_work=1).num_arcs == 1


def test_compose_stats_by_hand():
    # states (0,0) and (1,1) are created; the single move is the pair of arcs 2 = 2
    a, b = _arc("tropical", 1, 2, 1.0, 0.0), _arc("tropical", 2, 3, 1.0, 0.0)
    fst, prov, stats = aw.compose_with_provenance_stats(a, b)
    assert (stats.visited_states, stats.examined_arcs) == (2, 1)
    assert fst.num_arcs == 1 and prov.num_arcs == 1
    plan = aw.compile_plan([a, b], R.compose([R.leaf(0), R.leaf(1)]))
    assert plan.stats == stats
