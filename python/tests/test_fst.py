"""Construction and inspection of machines."""

from __future__ import annotations

import pytest

import arcweight as aw


def test_states_are_numbered_in_creation_order():
    fst = aw.Fst()
    assert fst.num_states == 0
    assert [fst.add_state() for _ in range(3)] == [0, 1, 2]
    assert fst.add_states(2) == range(3, 5)
    assert fst.states() == range(5)


def test_start_state_is_none_until_set():
    fst = aw.Fst()
    fst.add_state()
    assert fst.start is None
    fst.start = 0
    assert fst.start == 0


def test_arcs_are_returned_in_insertion_order_as_named_tuples():
    fst = aw.Fst("integer")
    fst.add_states(2)
    fst.add_arc(0, 5, 6, 7, 1)
    fst.add_arc(0, 1, 2, 3, 0)
    assert fst.arcs(0) == [aw.Arc(5, 6, 7, 1), aw.Arc(1, 2, 3, 0)]
    assert fst.arcs(0)[0].nextstate == 1
    assert fst.num_arcs == 2
    assert fst.num_arcs_of(0) == 2
    assert fst.num_arcs_of(1) == 0


@pytest.mark.parametrize(
    "call",
    [
        lambda f: f.add_arc(0, 1, 1, 0.0, 9),
        lambda f: f.add_arc(9, 1, 1, 0.0, 0),
        lambda f: f.set_final(9),
        lambda f: f.final_weight(9),
        lambda f: f.is_final(9),
        lambda f: f.arcs(9),
        lambda f: setattr(f, "start", 9),
    ],
)
def test_missing_states_raise_state_error(call):
    fst = aw.Fst()
    fst.add_state()
    with pytest.raises(aw.StateError):
        call(fst)
    # StateError is also an IndexError
    with pytest.raises(IndexError):
        call(fst)
    # the machine is unchanged
    assert fst.num_states == 1
    assert fst.num_arcs == 0


def test_negative_labels_are_refused():
    fst = aw.Fst()
    fst.add_state()
    with pytest.raises(OverflowError):
        fst.add_arc(0, -1, 1, 0.0, 0)


def test_copy_is_independent_and_shares_symbol_tables():
    table = aw.SymbolTable(["a"])
    fst = aw.Fst(input_symbols=table)
    fst.add_state()
    clone = fst.copy()
    clone.add_state()
    assert (fst.num_states, clone.num_states) == (1, 2)
    assert clone.input_symbols is table


def test_structural_equality():
    a, b = aw.Fst(), aw.Fst()
    for f in (a, b):
        f.add_states(2)
        f.start = 0
        f.add_arc(0, 1, 2, 0.5, 1)
        f.set_final(1, 1.5)
    assert a == b
    b.add_arc(1, 1, 1, 0.0, 1)
    assert a != b
    assert aw.Fst("log") != aw.Fst("tropical")


def test_remove_final():
    fst = aw.Fst()
    s = fst.add_state()
    fst.set_final(s, 2.0)
    assert fst.is_final(s)
    fst.remove_final(s)
    assert not fst.is_final(s)
    assert fst.final_weight(s) == float("inf")


def test_exception_hierarchy():
    assert issubclass(aw.StateError, aw.ArcWeightError)
    assert issubclass(aw.SemiringError, TypeError)
    assert issubclass(aw.InvalidMachineError, ValueError)
    assert issubclass(aw.BudgetExceededError, aw.AlgorithmError)
    assert issubclass(aw.AlgorithmError, RuntimeError)
    assert issubclass(aw.FormatError, ValueError)


def test_fst_editing():
    fst = aw.Fst("integer")
    fst.add_states(2)
    fst.reserve_states(10)
    fst.reserve_arcs(0, 4)
    for label in (1, 2, 3):
        fst.add_arc(0, label, label, label, 1)
    # deleting arc 1 keeps the others in order
    fst.delete_arc(0, 1)
    assert [a.ilabel for a in fst.arcs(0)] == [1, 3]
    with pytest.raises(IndexError):
        fst.delete_arc(0, 5)
    fst.delete_arcs(0)
    assert fst.arcs(0) == [] and fst.num_states == 2
    assert not fst.is_empty() and aw.Fst().is_empty()
