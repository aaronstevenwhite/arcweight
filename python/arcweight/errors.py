"""Exceptions raised by ArcWeight.

Every exception derives from :class:`ArcWeightError` and from the built-in exception a
caller would catch for the same condition, so ``except IndexError`` also catches
:class:`StateError`. Errors from the file system are the built-in :class:`OSError`
subclasses (``FileNotFoundError``, ``PermissionError``, ...).
"""

from __future__ import annotations

__all__ = [
    "AlgorithmError",
    "ArcWeightError",
    "BudgetExceededError",
    "DivergenceError",
    "FormatError",
    "IncompatibleSymbolsError",
    "InvalidMachineError",
    "SemiringError",
    "StateError",
    "SymbolTableError",
    "WorkBudgetExceededError",
]


class ArcWeightError(Exception):
    """Base class of the exceptions ArcWeight raises."""


class StateError(ArcWeightError, IndexError):
    """A state number does not name a state of the machine."""


class SemiringError(ArcWeightError, TypeError):
    """An operation is not defined for a semiring, or operands have different semirings."""


class InvalidMachineError(ArcWeightError, ValueError):
    """A machine or its array form violates a structural requirement."""


class AlgorithmError(ArcWeightError, RuntimeError):
    """An algorithm refused its input (for example a cyclic machine for ``topsort``)."""


class BudgetExceededError(AlgorithmError):
    """An expansion reached its state budget (``max_states``)."""


class WorkBudgetExceededError(BudgetExceededError):
    """An expansion reached its work budget (``max_work``): the number of moves it may
    examine."""


class DivergenceError(AlgorithmError):
    """A path sum does not exist: a cycle's closure diverges (real cycle weight of absolute
    value at least one, log cycle mass at least one), or its iterative closure did not
    converge within the iteration limit."""


class FormatError(ArcWeightError, ValueError):
    """A file or byte string is not in the expected format."""


class SymbolTableError(ArcWeightError, ValueError):
    """Symbol tables of tapes that an operation identifies are different."""


class IncompatibleSymbolsError(SymbolTableError):
    """Two symbol tables that an operation identifies are both present and map some label
    to different symbols. Composition takes ``check_symbols=False`` to compose anyway."""
