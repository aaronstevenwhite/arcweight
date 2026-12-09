"""Weighted finite-state machines: construction, composition, optimization and search.

The package wraps the Rust crate ``arcweight``. A machine (:class:`Fst`) has states,
arcs labelled with an input and an output label, and weights in a semiring chosen at
construction (:class:`Semiring`). Algorithms are functions that take machines and return
new machines; the GIL is released while they run. Machines convert to and from NumPy
arrays (:class:`MachineArrays`).

Examples
--------
>>> import arcweight as aw
>>> fst = aw.Fst("tropical")
>>> s, t = fst.add_states(2)
>>> fst.start = s
>>> fst.add_arc(s, 1, 1, 2.0, t)
>>> fst.add_arc(s, 2, 2, 3.0, t)
>>> fst.set_final(t)
>>> aw.shortest_distance(fst).tolist()
[0.0, 2.0]
"""

from __future__ import annotations

from . import errors
from ._arcweight import (
    ARRAY_SCHEMA,
    Fst,
    LazyComposition,
    MachineArrays,
    SymbolTable,
    __version__,
    arc_sort,
    closure,
    compose,
    concat,
    connect,
    determinize,
    difference,
    intersect,
    isomorphic,
    minimize,
    project,
    prune,
    push_weights,
    randgen,
    read_binary,
    read_far,
    read_openfst,
    read_rkyv,
    read_text,
    remove_epsilons,
    reverse,
    shortest_distance,
    shortest_path,
    synchronize,
    topsort,
    union,
    write_binary,
    write_far,
    write_openfst,
    write_rkyv,
    write_text,
)
from .errors import (
    AlgorithmError,
    ArcWeightError,
    BudgetExceededError,
    FormatError,
    InvalidMachineError,
    SemiringError,
    StateError,
    SymbolTableError,
)
from ._types import Arc, Semiring, Weight

__all__ = [
    "ARRAY_SCHEMA",
    "AlgorithmError",
    "Arc",
    "ArcWeightError",
    "BudgetExceededError",
    "FormatError",
    "Fst",
    "InvalidMachineError",
    "LazyComposition",
    "MachineArrays",
    "Semiring",
    "SemiringError",
    "StateError",
    "SymbolTable",
    "SymbolTableError",
    "Weight",
    "__version__",
    "arc_sort",
    "closure",
    "compose",
    "concat",
    "connect",
    "determinize",
    "difference",
    "errors",
    "intersect",
    "isomorphic",
    "minimize",
    "project",
    "prune",
    "push_weights",
    "randgen",
    "read_binary",
    "read_far",
    "read_openfst",
    "read_rkyv",
    "read_text",
    "remove_epsilons",
    "reverse",
    "shortest_distance",
    "shortest_path",
    "synchronize",
    "topsort",
    "union",
    "write_binary",
    "write_far",
    "write_openfst",
    "write_rkyv",
    "write_text",
]
