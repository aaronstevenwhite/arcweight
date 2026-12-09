"""An enumeration oracle for weighted machines, independent of the library.

The oracle reads a machine only through ``start``, ``final_weight``, ``arcs`` and
``num_states`` and computes its weighted relation by enumerating accepting paths. The
semiring operations are defined here from their mathematical definitions, not taken from
the library. Epsilon (label 0) is removed from the label sequences, so the relation maps
``(input string, output string)`` to the plus-sum of the weights of all accepting paths
with those strings.

Enumeration is exact for acyclic machines. For a cyclic machine it covers paths of at most
``max_arcs`` arcs, which is a lower bound in the natural order of the idempotent
semirings and a truncation otherwise; tests that use it on cyclic input say so.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

INF = math.inf


def _log_plus(a: float, b: float) -> float:
    if a == INF:
        return b
    if b == INF:
        return a
    m = min(a, b)
    return m - math.log1p(math.exp(-abs(a - b)))


@dataclass(frozen=True)
class SemiringOps:
    """The operations of a semiring on Python scalars."""

    name: str
    plus: Callable[[object, object], object]
    times: Callable[[object, object], object]
    zero: object
    one: object
    #: absolute tolerance used when comparing two weights of this semiring
    tolerance: float


SEMIRINGS: dict[str, SemiringOps] = {
    "tropical": SemiringOps("tropical", min, lambda a, b: a + b, INF, 0.0, 1e-4),
    "log": SemiringOps("log", _log_plus, lambda a, b: a + b, INF, 0.0, 1e-9),
    "probability": SemiringOps("probability", lambda a, b: a + b, lambda a, b: a * b, 0.0, 1.0, 1e-9),
    "real": SemiringOps("real", lambda a, b: a + b, lambda a, b: a * b, 0.0, 1.0, 1e-9),
    "boolean": SemiringOps("boolean", lambda a, b: a or b, lambda a, b: a and b, False, True, 0.0),
    "integer": SemiringOps("integer", lambda a, b: a + b, lambda a, b: a * b, 0, 1, 0.0),
    "min": SemiringOps("min", min, max, INF, -INF, 0.0),
    "max": SemiringOps("max", max, min, -INF, INF, 0.0),
}

Relation = dict[tuple[tuple[int, ...], tuple[int, ...]], object]


def relation(fst, max_arcs: int = 12) -> Relation:
    """Returns the weighted relation of ``fst`` restricted to paths of at most ``max_arcs``
    arcs, without zero-weight entries."""
    ops = SEMIRINGS[fst.semiring]
    out: Relation = {}
    if fst.start is None:
        return out
    # depth-first enumeration of (state, input, output, weight, depth)
    stack = [(fst.start, (), (), ops.one, 0)]
    while stack:
        state, inp, outp, weight, depth = stack.pop()
        final = fst.final_weight(state)
        if final != ops.zero:
            key = (inp, outp)
            w = ops.times(weight, final)
            out[key] = ops.plus(out[key], w) if key in out else w
        if depth == max_arcs:
            continue
        for arc in fst.arcs(state):
            stack.append(
                (
                    arc.nextstate,
                    inp + ((arc.ilabel,) if arc.ilabel else ()),
                    outp + ((arc.olabel,) if arc.olabel else ()),
                    ops.times(weight, arc.weight),
                    depth + 1,
                )
            )
    return {k: v for k, v in out.items() if v != ops.zero}


def total_weight(fst, max_arcs: int = 12) -> object:
    """Returns the plus-sum of the weights of all accepting paths (up to ``max_arcs``)."""
    ops = SEMIRINGS[fst.semiring]
    total = ops.zero
    for w in relation(fst, max_arcs).values():
        total = ops.plus(total, w)
    return total


def close(semiring: str, a: object, b: object) -> bool:
    """Returns whether two weights are equal up to the semiring's pinned tolerance."""
    tol = SEMIRINGS[semiring].tolerance
    if isinstance(a, bool) or isinstance(b, bool) or tol == 0.0:
        return a == b
    a, b = float(a), float(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def assert_same_relation(semiring: str, actual: Relation, expected: Relation) -> None:
    """Asserts that two relations have the same support and equal weights."""
    assert set(actual) == set(expected), (
        f"support differs: missing {sorted(set(expected) - set(actual))}, "
        f"extra {sorted(set(actual) - set(expected))}"
    )
    for key, w in expected.items():
        assert close(semiring, actual[key], w), f"{key}: got {actual[key]}, expected {w}"


def compose_relations(semiring: str, a: Relation, b: Relation) -> Relation:
    """Composes two relations by definition: (x, z) -> plus over y of a(x, y) * b(y, z)."""
    ops = SEMIRINGS[semiring]
    out: Relation = {}
    for (x, y), wa in a.items():
        for (y2, z), wb in b.items():
            if y == y2:
                w = ops.times(wa, wb)
                out[(x, z)] = ops.plus(out[(x, z)], w) if (x, z) in out else w
    return {k: v for k, v in out.items() if v != ops.zero}


def as_numpy_weight(semiring: str, value: object) -> object:
    """Returns a weight converted to the semiring's NumPy scalar type."""
    dtype = {"tropical": np.float32, "min": np.float32, "max": np.float32,
             "log": np.float64, "probability": np.float64, "real": np.float64,
             "boolean": np.bool_, "integer": np.int64}[semiring]
    return dtype(value)
