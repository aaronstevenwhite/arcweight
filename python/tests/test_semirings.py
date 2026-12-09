"""The value conventions of every semiring, checked through path sums.

Each test builds a machine whose path sum is derived by hand in the test and compares it
with ``shortest_distance``. The expectations do not come from the library.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import arcweight as aw

DTYPES = {
    "tropical": np.float32, "log": np.float64, "probability": np.float64,
    "real": np.float64, "boolean": np.bool_, "integer": np.int64,
    "min": np.float32, "max": np.float32,
}


def two_paths(semiring, w1, w2, w3):
    """0 -(w1)-> 1 and 0 -(w2)-> 1, then 1 -(w3)-> 2; distance to 2 is (w1 + w2) * w3."""
    fst = aw.Fst(semiring)
    fst.add_states(3)
    fst.start = 0
    fst.add_arc(0, 1, 1, w1, 1)
    fst.add_arc(0, 2, 2, w2, 1)
    fst.add_arc(1, 3, 3, w3, 2)
    fst.set_final(2)
    return fst


@pytest.mark.parametrize(
    ("semiring", "w1", "w2", "w3", "expected"),
    [
        # tropical: min(1, 3) + 2
        ("tropical", 1.0, 3.0, 2.0, 3.0),
        # log: -log(e^-1 + e^-3) + 2
        ("log", 1.0, 3.0, 2.0, -math.log(math.exp(-1) + math.exp(-3)) + 2.0),
        # probability: (0.25 + 0.5) * 0.5
        ("probability", 0.25, 0.5, 0.5, 0.375),
        # real: (-1 + 3) * 2
        ("real", -1.0, 3.0, 2.0, 4.0),
        # boolean: (False or True) and True
        ("boolean", False, True, True, True),
        # integer: (2 + 3) * 4
        ("integer", 2, 3, 4, 20),
        # min: min(max-products): times is max, plus is min: min(1, 3) then max(., 2)
        ("min", 1.0, 3.0, 2.0, 2.0),
        # max: plus is max, times is min: min(max(1, 3), 2)
        ("max", 1.0, 3.0, 2.0, 2.0),
    ],
)
def test_path_sum_follows_the_semiring(semiring, w1, w2, w3, expected):
    d = aw.shortest_distance(two_paths(semiring, w1, w2, w3))
    assert d.dtype == DTYPES[semiring]
    assert d.shape == (3,)
    assert d[2] == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    ("semiring", "zero", "one"),
    [
        ("tropical", math.inf, 0.0),
        ("log", math.inf, 0.0),
        ("probability", 0.0, 1.0),
        ("real", 0.0, 1.0),
        ("boolean", False, True),
        ("integer", 0, 1),
        ("min", math.inf, -math.inf),
        ("max", -math.inf, math.inf),
    ],
)
def test_zero_and_one(semiring, zero, one):
    fst = aw.Fst(semiring)
    s, t = fst.add_states(2)
    # a non-final state reports the semiring's zero
    assert fst.final_weight(s) == zero
    # set_final without a weight uses the semiring's one
    fst.set_final(s)
    assert fst.final_weight(s) == one
    # the start state has distance one, an unreachable state has distance zero
    fst.start = s
    d = aw.shortest_distance(fst)
    assert d[0] == one
    assert d[1] == zero


def test_semiring_enum_and_strings_are_interchangeable():
    assert aw.Fst(aw.Semiring.LOG).semiring == "log"
    assert aw.Fst("log").semiring == aw.Semiring.LOG
    assert [m.value for m in aw.Semiring] == [name for name, _ in aw._arcweight.SEMIRINGS]


def test_unknown_semiring_is_refused():
    with pytest.raises(ValueError, match="unknown semiring"):
        aw.Fst("lexicographic")


@pytest.mark.parametrize("value", [math.nan])
@pytest.mark.parametrize("semiring", ["tropical", "log", "real", "min", "max", "probability"])
def test_nan_weights_are_refused(semiring, value):
    fst = aw.Fst(semiring)
    s = fst.add_state()
    with pytest.raises(ValueError, match="NaN"):
        fst.set_final(s, value)


def test_negative_probability_is_refused():
    fst = aw.Fst("probability")
    s = fst.add_state()
    with pytest.raises(ValueError, match="probability"):
        fst.add_arc(s, 1, 1, -0.5, s)
