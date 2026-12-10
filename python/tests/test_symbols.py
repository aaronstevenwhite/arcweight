"""Symbol tables and their propagation through algorithms."""

from __future__ import annotations

import pytest

import arcweight as aw


def test_epsilon_is_label_zero_and_labels_are_dense():
    table = aw.SymbolTable(["a", "b", "a"])
    assert table.symbols() == ["<eps>", "a", "b"]
    assert (table.id("<eps>"), table.id("a"), table.id("b")) == (0, 1, 2)
    assert table.add("c") == 3
    assert "c" in table and "z" not in table
    with pytest.raises(KeyError):
        table.id("z")
    with pytest.raises(IndexError):
        table.symbol(99)


def test_a_single_string_is_not_an_iterable_of_symbols():
    with pytest.raises(TypeError):
        aw.SymbolTable("abc")


def test_equality_compares_bindings():
    assert aw.SymbolTable(["a"]) == aw.SymbolTable(["a"])
    assert aw.SymbolTable(["a"]) != aw.SymbolTable(["b"])
    copy = aw.SymbolTable(["a"]).copy()
    copy.add("b")
    assert copy.symbols() == ["<eps>", "a", "b"]


def machine(isyms=None, osyms=None):
    fst = aw.Fst(input_symbols=isyms, output_symbols=osyms)
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, 0.0, 1)
    fst.set_final(1)
    return fst


def test_compose_takes_input_symbols_from_the_left_and_output_symbols_from_the_right():
    x, y, z = aw.SymbolTable(["x"]), aw.SymbolTable(["y"]), aw.SymbolTable(["z"])
    result = aw.compose(machine(x, y), machine(y, z))
    assert result.input_symbols is x
    assert result.output_symbols is z


def test_compose_refuses_different_tables_on_the_identified_tapes():
    with pytest.raises(aw.SymbolTableError):
        aw.compose(machine(None, aw.SymbolTable(["y"])), machine(aw.SymbolTable(["q"]), None))


def test_equal_but_distinct_tables_are_compatible():
    result = aw.compose(machine(None, aw.SymbolTable(["y"])), machine(aw.SymbolTable(["y"]), None))
    assert result.num_states >= 1


def test_unary_algorithms_keep_the_tables():
    x, y = aw.SymbolTable(["x"]), aw.SymbolTable(["y"])
    for op in (aw.connect, aw.reverse, aw.topsort, aw.determinize, aw.remove_epsilons):
        result = op(machine(x, y))
        assert result.input_symbols is x and result.output_symbols is y


def test_project_copies_the_kept_table_to_both_tapes():
    x, y = aw.SymbolTable(["x"]), aw.SymbolTable(["y"])
    out = aw.project(machine(x, y), "output")
    assert out.input_symbols is y and out.output_symbols is y
    with pytest.raises(ValueError):
        aw.project(machine(x, y), "middle")
