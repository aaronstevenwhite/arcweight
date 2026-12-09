"""Plain data types of the Python API."""

from __future__ import annotations

import enum
from typing import NamedTuple

__all__ = ["Arc", "Semiring", "Weight"]

#: A weight as a Python scalar: ``float`` for the tropical, log, probability, real, min and
#: max semirings, ``bool`` for boolean, ``int`` for integer.
Weight = float | bool | int


class Arc(NamedTuple):
    """An arc as returned by :meth:`arcweight.Fst.arcs`.

    Attributes
    ----------
    ilabel : int
        Input label; 0 is epsilon.
    olabel : int
        Output label; 0 is epsilon.
    weight : float, bool or int
        Arc weight in the machine's semiring.
    nextstate : int
        The state the arc enters.
    """

    ilabel: int
    olabel: int
    weight: Weight
    nextstate: int


class Semiring(enum.StrEnum):
    """The semirings a machine can be built over, and their value conventions.

    A member compares equal to its name, so ``Fst("log")`` and ``Fst(Semiring.LOG)`` are
    the same. Each semiring is the Rust type of the same name in ``arcweight::semiring``.

    - ``TROPICAL``: ``float32`` costs (``-log p`` in the OpenFst tradition); plus is
      ``min``, times is ``+``, zero is ``+inf``, one is ``0``.
    - ``LOG``: ``float64`` negated logarithms ``-log p``; plus is
      ``-log(exp(-a) + exp(-b))``, times is ``+``, zero is ``+inf``, one is ``0``.
    - ``PROBABILITY``: ``float64`` probabilities ``p >= 0``; plus is ``+``, times is
      ``*``, zero is ``0``, one is ``1``.
    - ``REAL``: ``float64`` reals; plus is ``+``, times is ``*``, zero is ``0``, one is
      ``1``.
    - ``BOOLEAN``: ``bool``; plus is ``or``, times is ``and``, zero is ``False``, one is
      ``True``.
    - ``INTEGER``: ``int64``; plus is ``+``, times is ``*``, zero is ``0``, one is ``1``.
    - ``MIN``: ``float32``; plus is ``min``, times is ``max``.
    - ``MAX``: ``float32``; plus is ``max``, times is ``min``.

    The zero and one of each semiring are those of the Rust type; the test suite checks
    them (``tests/test_semirings.py``).

    A tropical or log weight is a negated logarithm. Converting a probability ``p`` to
    such a weight is ``-math.log(p)``; the conversion is not applied by the library, and
    passing a probability where a negated logarithm is expected is not detected.

    Examples
    --------
    >>> from arcweight import Semiring
    >>> Semiring("log") is Semiring.LOG
    True
    >>> Semiring.TROPICAL == "tropical"
    True
    """

    TROPICAL = "tropical"
    LOG = "log"
    PROBABILITY = "probability"
    REAL = "real"
    BOOLEAN = "boolean"
    INTEGER = "integer"
    MIN = "min"
    MAX = "max"
