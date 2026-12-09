"""Cases of the 0.3.0 Python suite that no other test covers, ported with checks against
hand-derived values (the 0.3.0 versions asserted only that a call returned)."""

from __future__ import annotations

import math

import pytest

import arcweight as aw
from oracle import relation


def test_reprs_name_the_class_and_its_size():
    fst = aw.Fst("log")
    fst.add_states(2)
    assert repr(fst) == 'Fst(semiring="log", num_states=2, num_arcs=0, start=None)'
    assert repr(aw.SymbolTable(["a"])) == 'SymbolTable(["a"])'
    assert repr(fst.to_const()).startswith("ConstFst(")
    assert repr(fst.to_arrays()).startswith("MachineArrays(encoding=\"negative_log\"")
    assert repr(aw.TropicalWeight(1.5)) == "TropicalWeight(1.5)"
    assert repr(aw.BooleanWeight(True)) == "BooleanWeight(True)"
    assert repr(aw.StringWeight("ab")) == "StringWeight(\"ab\")"
    assert repr(aw.Arc(1, 2, 0.5, 3)) == "Arc(ilabel=1, olabel=2, weight=0.5, nextstate=3)"


def _startless():
    fst = aw.Fst()
    fst.add_states(2)
    fst.add_arc(0, 1, 1, 1.0, 1)
    fst.set_final(1)
    return fst


def test_empty_and_startless_machines():
    empty = aw.Fst()
    assert aw.compose(empty, empty).num_states == 0
    assert relation(aw.union(empty, empty)) == {}
    assert aw.connect(_startless()).num_states == 0


@pytest.mark.xfail(strict=True, reason="KW-28: shortest_distance refuses a machine without a start state")
def test_shortest_distance_without_a_start_state():
    # without a start state no state is reachable: every distance is the zero (+inf)
    assert aw.shortest_distance(_startless()).tolist() == [math.inf, math.inf]


def test_no_final_states_means_an_empty_relation():
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, 1.0, 1)
    assert relation(fst) == {}
    assert relation(aw.determinize(fst)) == {}


def test_self_loop_does_not_change_the_tropical_distance():
    # 0 -a/1-> 1 (final) with a loop of cost 2 on 1: distance to 1 stays 1
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, 1.0, 1)
    fst.add_arc(1, 2, 2, 2.0, 1)
    fst.set_final(1)
    assert aw.shortest_distance(fst).tolist() == [0.0, 1.0]


def test_many_states_and_arcs():
    fst = aw.Fst()
    fst.add_states(10_000)
    fst.start = 0
    for q in range(9_999):
        fst.add_arc(q, 1 + q % 7, 1 + q % 7, 1.0, q + 1)
    fst.set_final(9_999)
    arrays = fst.to_arrays()
    assert (arrays.num_states, arrays.num_arcs) == (10_000, 9_999)
    # a chain of 9999 arcs of cost 1
    assert aw.shortest_distance(fst)[9_999] == 9_999.0


# values exactly representable in float32, the tropical storage type
@pytest.mark.parametrize("weight", [0.0, 2.0**100, -5.25])
def test_arc_weights_keep_their_value(weight):
    fst = aw.Fst()
    fst.add_states(2)
    fst.add_arc(0, 1, 1, weight, 1)
    assert fst.arcs(0)[0].weight == weight


def test_file_errors(tmp_path):
    with pytest.raises(OSError):
        aw.write_binary(aw.Fst(), tmp_path / "missing-dir" / "x.bin")
    with pytest.raises(FileNotFoundError):
        aw.open_far(tmp_path / "missing.far")
    with pytest.raises(FileNotFoundError):
        aw.read_text(tmp_path / "missing.txt")


def test_shortest_path_result_decodes_to_the_best_string():
    fst = aw.Fst()
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 5, 5, 3.0, 1)
    fst.add_arc(0, 6, 6, 1.0, 1)
    fst.set_final(1)
    path = aw.decode_linear_fst(aw.shortest_path(fst))
    assert path.input_labels() == [6] and path.weight == 1.0
