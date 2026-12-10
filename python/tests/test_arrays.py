"""NumPy import and export through the core crate's interchange schema (version 2)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arcweight as aw
from strategies import SEMIRINGS, machines

ENCODING = {
    "tropical": "tropical", "log": "negative_log", "probability": "probability",
    "real": "real", "boolean": "boolean", "integer": "integer", "min": "min", "max": "max",
}


def arrays_for(encoding: str = "tropical", **overrides: object) -> aw.MachineArrays:
    """Arrays of a two-state machine with one arc, with ``overrides`` in place of its
    fields; the refusal tests override fields with values of the wrong type."""
    fields: dict[str, object] = dict(
        start=0,
        final_weights=np.array([math.inf, 0.0]),
        arc_offsets=np.array([0, 1, 1], dtype=np.int64),
        arc_targets=np.array([1], dtype=np.int64),
        arc_labels=np.array([[3], [4]], dtype=np.int64),
        arc_weights=np.array([0.5]),
    )
    fields.update(overrides)
    return aw.MachineArrays.from_numpy(encoding, **fields)  # pyright: ignore[reportArgumentType]


@settings(max_examples=60)
@given(st.sampled_from(SEMIRINGS).flatmap(lambda s: machines(s, acyclic=False)))
def test_round_trip_is_exact(fst):
    arrays = fst.to_arrays()
    assert arrays.encoding == ENCODING[fst.semiring]
    assert arrays.semiring == fst.semiring
    assert (arrays.num_states, arrays.num_arcs, arrays.num_tapes) == (fst.num_states, fst.num_arcs, 2)
    assert aw.Fst.from_arrays(arrays) == fst


@pytest.mark.parametrize("semiring", SEMIRINGS)
def test_export_dtypes(semiring):
    fst = aw.Fst(semiring)
    fst.add_states(3)
    fst.start = 1
    a = fst.to_arrays()
    assert a.final_weights.dtype == np.float64 and a.arc_weights.dtype == np.float64
    for name in ("arc_offsets", "arc_targets", "arc_labels"):
        assert getattr(a, name).dtype == np.int64
    assert a.arc_labels.shape == (2, 0)
    assert a.arc_offsets.tolist() == [0, 0, 0, 0]
    assert a.start == 1
    assert aw.MachineArrays.schema_version == aw.ARRAY_SCHEMA_VERSION == 2


def test_the_current_schema_version_is_read():
    stored = arrays_for(schema_version=aw.ARRAY_SCHEMA_VERSION)
    assert aw.Fst.from_arrays(stored) == aw.Fst.from_arrays(arrays_for())


@pytest.mark.parametrize("version", [0, 1, 3])
def test_another_schema_version_is_refused_by_name(version):
    with pytest.raises(aw.InvalidMachineError, match=rf"schema version {version} \(this library reads 2\)"):
        arrays_for(schema_version=version)


def test_export_layout_matches_the_schema():
    # state 0 has arcs (1:2/5 -> 1) and (3:4/6 -> 2); state 1 none; state 2 (7:8/9 -> 0)
    fst = aw.Fst("integer")
    fst.add_states(3)
    fst.start = 0
    fst.add_arc(0, 1, 2, 5, 1)
    fst.add_arc(0, 3, 4, 6, 2)
    fst.add_arc(2, 7, 8, 9, 0)
    fst.set_final(1, 11)
    a = fst.to_arrays()
    assert a.arc_offsets.tolist() == [0, 2, 2, 3]
    assert a.arc_labels.tolist() == [[1, 3, 7], [2, 4, 8]]
    assert a.arc_weights.tolist() == [5.0, 6.0, 9.0]
    assert a.arc_targets.tolist() == [1, 2, 0]
    # integer zero (0) marks the non-final states
    assert a.final_weights.tolist() == [0.0, 11.0, 0.0]


def test_log_weights_are_negative_logs():
    fst = aw.Fst("log")
    s, t = fst.add_states(2)
    fst.start = s
    fst.add_arc(s, 1, 1, -math.log(0.25), t)
    fst.set_final(t)
    a = fst.to_arrays()
    assert a.encoding == "negative_log"
    assert math.exp(-a.arc_weights[0]) == pytest.approx(0.25)


def test_exported_arrays_do_not_alias_the_machine():
    fst = aw.Fst()
    fst.add_states(2)
    fst.add_arc(0, 1, 1, 1.0, 1)
    a = fst.to_arrays()
    a.arc_weights[0] = 5.0
    assert fst.arcs(0)[0].weight == 1.0


def test_from_numpy_keeps_the_given_arrays_and_import_reads_them_in_place():
    targets = np.array([1], dtype=np.int64)
    arrays = arrays_for(arc_targets=targets)
    assert arrays.arc_targets is targets
    # import borrows the buffers (no copy) and validates them again as they are then
    targets[0] = 0
    assert aw.Fst.from_arrays(arrays).arcs(0)[0].nextstate == 0
    targets[0] = 7
    with pytest.raises(aw.InvalidMachineError, match="out of range"):
        aw.Fst.from_arrays(arrays)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("arc_targets", np.array([1], dtype=np.int32)),
        ("arc_weights", np.array([1], dtype=np.int64)),
        ("arc_labels", np.array([3, 4], dtype=np.int64)),
        ("final_weights", [math.inf, 0.0]),
    ],
)
def test_wrong_dtype_or_shape_is_refused_without_conversion(field, value):
    with pytest.raises(TypeError):
        arrays_for(**{field: value})


@pytest.mark.parametrize(
    "overrides",
    [
        {"arc_offsets": np.array([0, 1], dtype=np.int64)},
        {"arc_offsets": np.array([1, 1, 1], dtype=np.int64)},
        {"arc_offsets": np.array([0, 2, 1], dtype=np.int64)},
        {"arc_targets": np.array([2], dtype=np.int64)},
        {"start": 2},
        {"arc_labels": np.array([[3, 3], [4, 4]], dtype=np.int64)},
    ],
)
def test_inconsistent_arrays_are_refused(overrides):
    with pytest.raises(aw.InvalidMachineError):
        arrays_for(**overrides)


@pytest.mark.parametrize(
    ("encoding", "weights"),
    [
        ("tropical", [math.nan]),
        ("probability", [-0.5]),
        ("integer", [0.5]),
        ("boolean", [2.0]),
    ],
)
def test_import_refuses_values_the_semiring_cannot_hold(encoding, weights):
    arrays = arrays_for(encoding, final_weights=np.array([0.0, 0.0]), arc_weights=np.array(weights))
    with pytest.raises(aw.InvalidMachineError):
        aw.Fst.from_arrays(arrays)


def test_three_tapes_are_refused_by_a_two_tape_machine():
    arrays = arrays_for(arc_labels=np.array([[1], [2], [3]], dtype=np.int64), symbols=[None, None, None])
    with pytest.raises(aw.InvalidMachineError):
        aw.Fst.from_arrays(arrays)
    assert aw.MultiTapeFst.from_arrays(arrays).arcs(0) == [((1, 2, 3), 0.5, 1)]


def test_symbol_tables_travel_with_the_arrays():
    x, y = aw.SymbolTable(["x"]), aw.SymbolTable(["y"])
    fst = aw.Fst(input_symbols=x, output_symbols=y)
    fst.add_state()
    arrays = fst.to_arrays()
    assert arrays.symbols == (x, y)
    back = aw.Fst.from_arrays(arrays)
    assert back.input_symbols is x and back.output_symbols is y
