"""NumPy import and export of machines."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arcweight as aw
from strategies import SEMIRINGS, machines

DTYPE = dict(aw._arcweight.SEMIRINGS)


def arrays_for(semiring="tropical", **overrides):
    w = np.dtype(DTYPE[semiring])
    fields = dict(
        start=0,
        final_weights=np.array([np.inf, 0.0], dtype=w) if semiring == "tropical" else np.zeros(2, w),
        arc_offsets=np.array([0, 1, 1], dtype=np.int64),
        ilabels=np.array([3], dtype=np.uint32),
        olabels=np.array([4], dtype=np.uint32),
        weights=np.ones(1, dtype=w),
        nextstates=np.array([1], dtype=np.uint32),
    )
    fields.update(overrides)
    return aw.MachineArrays.from_numpy(semiring, **fields)


@settings(max_examples=60)
@given(st.sampled_from(SEMIRINGS).flatmap(lambda s: machines(s, acyclic=False)))
def test_round_trip_is_exact(fst):
    arrays = fst.to_arrays()
    assert arrays.semiring == fst.semiring
    assert arrays.num_states == fst.num_states
    assert arrays.num_arcs == fst.num_arcs
    assert aw.Fst.from_arrays(arrays) == fst


@pytest.mark.parametrize("semiring", SEMIRINGS)
def test_export_dtypes_and_layout(semiring):
    fst = aw.Fst(semiring)
    fst.add_states(3)
    fst.start = 1
    arrays = fst.to_arrays()
    assert arrays.final_weights.dtype == np.dtype(DTYPE[semiring])
    assert arrays.weights.dtype == np.dtype(DTYPE[semiring])
    assert arrays.arc_offsets.dtype == np.int64
    assert arrays.arc_offsets.tolist() == [0, 0, 0, 0]
    for name in ("ilabels", "olabels", "nextstates"):
        assert getattr(arrays, name).dtype == np.uint32
    assert arrays.start == 1
    assert aw.MachineArrays.schema == aw.ARRAY_SCHEMA == "arcweight.machine/0-draft"


def test_export_layout_matches_the_schema():
    # state 0 has arcs a, b; state 1 has none; state 2 has arc c
    fst = aw.Fst("integer")
    fst.add_states(3)
    fst.start = 0
    fst.add_arc(0, 1, 2, 5, 1)
    fst.add_arc(0, 3, 4, 6, 2)
    fst.add_arc(2, 7, 8, 9, 0)
    fst.set_final(1, 11)
    a = fst.to_arrays()
    assert a.arc_offsets.tolist() == [0, 2, 2, 3]
    assert a.ilabels.tolist() == [1, 3, 7]
    assert a.olabels.tolist() == [2, 4, 8]
    assert a.weights.tolist() == [5, 6, 9]
    assert a.nextstates.tolist() == [1, 2, 0]
    # integer zero (0) marks the non-final states
    assert a.final_weights.tolist() == [0, 11, 0]


def test_exported_arrays_own_their_memory():
    fst = aw.Fst()
    fst.add_states(2)
    fst.add_arc(0, 1, 1, 1.0, 1)
    a = fst.to_arrays()
    a.weights[0] = 5.0
    # writing to the export does not change the machine
    assert fst.arcs(0)[0].weight == 1.0
    assert a.weights.flags.owndata or a.weights.base is not None


def test_from_numpy_keeps_the_given_arrays():
    ilabels = np.array([3], dtype=np.uint32)
    arrays = arrays_for(ilabels=ilabels)
    assert arrays.ilabels is ilabels


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ilabels", np.array([3], dtype=np.int64)),
        ("weights", np.ones(1, dtype=np.float64)),
        ("arc_offsets", np.array([0, 1, 1], dtype=np.int32)),
        ("ilabels", [3]),
        ("ilabels", np.array([[3]], dtype=np.uint32)),
        ("olabels", np.array([3, 0, 4, 0], dtype=np.uint32)[::2]),
    ],
)
def test_wrong_dtype_shape_or_layout_is_refused_without_conversion(field, value):
    with pytest.raises(TypeError):
        arrays_for(**{field: value})


@pytest.mark.parametrize(
    "overrides",
    [
        {"arc_offsets": np.array([0, 1], dtype=np.int64)},
        {"arc_offsets": np.array([1, 1, 1], dtype=np.int64)},
        {"arc_offsets": np.array([0, 2, 1], dtype=np.int64)},
        {"nextstates": np.array([2], dtype=np.uint32)},
        {"start": 2},
        {"start": -2},
        {"olabels": np.array([4, 4], dtype=np.uint32)},
    ],
)
def test_inconsistent_arrays_are_refused(overrides):
    with pytest.raises(aw.InvalidMachineError):
        arrays_for(**overrides)


def test_arrays_modified_after_validation_are_refused():
    nextstates = np.array([1], dtype=np.uint32)
    arrays = arrays_for(nextstates=nextstates)
    nextstates[0] = 7
    with pytest.raises(aw.InvalidMachineError, match="modified"):
        aw.Fst.from_arrays(arrays)


def test_import_refuses_values_outside_the_semiring():
    w = np.array([np.nan], dtype=np.float32)
    arrays = arrays_for(weights=w)
    with pytest.raises(aw.InvalidMachineError, match="NaN"):
        aw.Fst.from_arrays(arrays)


def test_import_attaches_symbol_tables():
    table = aw.SymbolTable(["x"])
    fst = aw.Fst.from_arrays(arrays_for(), input_symbols=table)
    assert fst.input_symbols is table
    assert fst.output_symbols is None
