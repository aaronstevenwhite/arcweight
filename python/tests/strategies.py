"""Hypothesis strategies for random machines.

Weights are drawn from small sets on which every semiring's operations are exact in its
dtype (small integers, and powers of two for the multiplicative semirings), so the oracle
can compare results exactly or with the pinned tolerance of the semiring.
"""

from __future__ import annotations

from hypothesis import strategies as st

import arcweight as aw

WEIGHTS = {
    "tropical": [0.0, 1.0, 2.0, 3.0],
    "log": [0.0, 1.0, 2.0, 3.0],
    "probability": [0.25, 0.5, 1.0, 2.0],
    "real": [-1.0, 0.5, 1.0, 2.0],
    "boolean": [True],
    "integer": [-1, 1, 2, 3],
    "min": [0.0, 1.0, 2.0, 3.0],
    "max": [0.0, 1.0, 2.0, 3.0],
}

SEMIRINGS = list(WEIGHTS)


@st.composite
def machines(
    draw,
    semiring: str,
    *,
    max_states: int = 5,
    max_arcs: int = 8,
    labels: int = 3,
    epsilons: bool = True,
    acyclic: bool = True,
    acceptor: bool = False,
):
    """Draws a machine over ``semiring``.

    States are ``0..n-1`` with start state 0. When ``acyclic`` is true every arc goes from
    a lower to a strictly higher state, so the machine has finitely many paths.
    """
    n = draw(st.integers(1, max_states))
    fst = aw.Fst(semiring)
    fst.add_states(n)
    fst.start = 0
    low = 0 if epsilons else 1
    weight = st.sampled_from(WEIGHTS[semiring])
    for _ in range(draw(st.integers(0, max_arcs))):
        src = draw(st.integers(0, n - 1))
        if acyclic:
            if src == n - 1:
                continue
            dst = draw(st.integers(src + 1, n - 1))
        else:
            dst = draw(st.integers(0, n - 1))
        ilabel = draw(st.integers(low, labels))
        olabel = ilabel if acceptor else draw(st.integers(low, labels))
        fst.add_arc(src, ilabel, olabel, draw(weight), dst)
    for s in range(n):
        if draw(st.booleans()):
            fst.set_final(s, draw(weight))
    return fst
