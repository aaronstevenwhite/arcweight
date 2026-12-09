"""Conversion of a machine's weights to another semiring or another value."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ._arcweight import SEMIRINGS, Fst, MachineArrays
from ._types import Semiring, Weight

_DTYPES = dict(SEMIRINGS)


def _zero(semiring: str) -> Weight:
    # the final weight of a non-final state is the semiring's zero
    probe = Fst(semiring)
    probe.add_state()
    return probe.final_weight(0)


def weight_convert(
    fst: Fst,
    func: Callable[[Weight], Weight],
    semiring: Semiring | str | None = None,
) -> Fst:
    """Returns a copy of ``fst`` with every weight mapped by ``func``.

    ``func`` receives each arc weight and each final weight of a final state as a Python
    scalar of ``fst``'s semiring and returns a weight of the target semiring. Non-final
    states stay non-final: their final weight is the target semiring's zero. The structure
    (states, labels, arc order) and the symbol tables are kept.

    Parameters
    ----------
    fst : Fst
    func : callable
        The weight map. Use it for conversions between value conventions, for example
        ``lambda p: -math.log(p)`` from probabilities to log weights.
    semiring : Semiring or str, optional
        The semiring of the result; ``fst``'s semiring when omitted.

    Returns
    -------
    Fst

    Raises
    ------
    ValueError
        If ``func`` returns a value outside the target semiring (NaN, a negative
        probability).

    Notes
    -----
    The map runs in Python, once per arc and final state, through the NumPy array
    export (:meth:`Fst.to_arrays`). It corresponds to the Rust
    ``arcweight::algorithms::weight_convert`` with a closure converter.

    Examples
    --------
    >>> import math
    >>> from arcweight import Fst, weight_convert
    >>> fst = Fst("probability")
    >>> s, t = fst.add_states(2)
    >>> fst.start = s
    >>> fst.add_arc(s, 1, 1, 0.5, t)
    >>> fst.set_final(t)
    >>> log = weight_convert(fst, lambda p: -math.log(p), "log")
    >>> log.semiring, round(log.arcs(0)[0].weight, 6), log.final_weight(t)
    ('log', 0.693147, 0.0)
    """
    target = str(Semiring(semiring if semiring is not None else fst.semiring))
    source = fst.to_arrays()
    dtype = np.dtype(_DTYPES[target])
    finals_in = source.final_weights
    source_zero = _zero(fst.semiring)
    target_zero = _zero(target)
    finals = np.array(
        [target_zero if w == source_zero else func(w.item()) for w in finals_in], dtype=dtype
    )
    weights = np.array([func(w.item()) for w in source.weights], dtype=dtype)
    arrays = MachineArrays.from_numpy(
        target,
        start=source.start,
        final_weights=finals,
        arc_offsets=source.arc_offsets,
        ilabels=source.ilabels,
        olabels=source.olabels,
        weights=weights,
        nextstates=source.nextstates,
    )
    return Fst.from_arrays(
        arrays, input_symbols=fst.input_symbols, output_symbols=fst.output_symbols
    )
