# ArcWeight for Python

`arcweight` is the Python interface to the Rust crate
[ArcWeight](https://docs.rs/arcweight): weighted finite-state machines over a semiring
chosen at construction, the algorithms that combine and optimize them, file readers and
writers, and conversion to and from NumPy arrays.

Wheels are published for CPython 3.11 and later (one stable-ABI wheel per platform) on
Linux (manylinux 2.28 and musllinux 1.2, x86_64 and aarch64), macOS (arm64 and x86_64)
and Windows (x86_64). The only run-time dependency is NumPy.

```bash
pip install arcweight
```

## Model

A machine ([`Fst`](#machines)) has states numbered `0, 1, ...`, an optional start state, a
final weight per state, and arcs. An arc leaves a state, reads an input label, writes an
output label, carries a weight and enters a next state. Label 0 is epsilon. The weight of
a path is the semiring product of its arc weights and the final weight of its last state;
the weight a machine assigns to a pair of strings is the semiring sum of the weights of
all accepting paths that read the first string and write the second.

## Semirings

The semiring is fixed when a machine is built and is named by a string or a member of
`arcweight.Semiring`. Each semiring stores weights in one NumPy dtype.

| semiring | dtype | plus | times | zero | one |
|---|---|---|---|---|---|
| `tropical` | `float32` | min | + | +inf | 0 |
| `log` | `float64` | -log(e^-a + e^-b) | + | +inf | 0 |
| `probability` | `float64` | + | * | 0 | 1 |
| `real` | `float64` | + | * | 0 | 1 |
| `boolean` | `bool` | or | and | False | True |
| `integer` | `int64` | + | * | 0 | 1 |
| `min` | `float32` | min | max | +inf | -inf |
| `max` | `float32` | max | min | -inf | +inf |

Tropical and log weights are negated logarithms, in the OpenFst tradition: a probability
`p` is stored as `-log(p)`. The library does not convert between conventions.

```python
>>> import math
>>> import arcweight as aw
>>> fst = aw.Fst("log")
>>> s, t = fst.add_states(2)
>>> fst.start = s
>>> fst.add_arc(s, 1, 1, -math.log(0.25), t)
>>> fst.add_arc(s, 2, 2, -math.log(0.5), t)
>>> fst.set_final(t)
>>> # the path sum is -log(0.25 + 0.5)
>>> round(math.exp(-float(aw.shortest_distance(fst)[t])), 6)
0.75

```

An algorithm that is not defined for a semiring raises `SemiringError` (a `TypeError`)
naming what it requires.

## Machines

```python
>>> fst = aw.Fst()                      # tropical by default
>>> fst.add_states(3)
range(0, 3)
>>> fst.start = 0
>>> fst.add_arc(0, 1, 1, 0.5, 1)
>>> fst.add_arc(1, 2, 2, 1.5, 2)
>>> fst.set_final(2)
>>> fst.arcs(0)
[Arc(ilabel=1, olabel=1, weight=0.5, nextstate=1)]
>>> fst.add_arc(0, 1, 1, 0.0, 7)
Traceback (most recent call last):
...
arcweight.errors.StateError: state 7 does not exist (the machine has 3 states)

```

## Symbol tables

Each tape may carry a `SymbolTable`, a bijection between labels and strings in which
label 0 is `<eps>`. Algorithms pass the tables to their results; `compose` refuses
operands whose identified tapes carry different tables.

```python
>>> letters = aw.SymbolTable(["a", "b"])
>>> fst = aw.Fst(input_symbols=letters, output_symbols=letters)
>>> fst.input_symbols.id("b")
2

```

## NumPy arrays

`Fst.to_arrays` and `Fst.from_arrays` convert a machine to and from flat arrays in
compressed sparse row form, in the core crate's interchange schema (version 1, documented
on `MachineArrays`): `int64` offsets, targets and labels (one row per tape), `float64`
weights in the encoding the arrays name (`"negative_log"` for the log semiring), and one
symbol table per tape. Export moves the core crate's buffers into NumPy without a copy.
`MachineArrays.from_numpy` refuses an array of the wrong dtype or shape instead of
converting it, and validates a copy of the arrays; building the machine copies again.
Provenance (`compose_with_provenance`, `compose_chain`, the `*_with_provenance` functions)
and index maps (`connect_with_provenance`, `components`, `topological_order`) are NumPy
arrays too.

```python
>>> fst = aw.Fst("probability")
>>> s, t = fst.add_states(2)
>>> fst.start = s
>>> fst.add_arc(s, 1, 2, 0.5, t)
>>> fst.set_final(t)
>>> arrays = fst.to_arrays()
>>> arrays.arc_offsets.tolist(), arrays.arc_labels.tolist(), arrays.arc_weights.tolist()
([0, 1, 1], [[1], [2]], [0.5])
>>> aw.Fst.from_arrays(arrays) == fst
True

```

## Algorithms and files

| task | functions |
|---|---|
| rational operations | `union`, `concat`, `closure`, `compose`, `intersect`, `difference` |
| optimization | `determinize`, `minimize`, `remove_epsilons`, `push_weights`, `connect`, `prune` |
| structure | `reverse`, `project`, `arc_sort`, `topsort`, `synchronize`, `isomorphic` |
| search | `shortest_distance`, `shortest_path`, `randgen` |
| lazy evaluation | `LazyComposition` |
| files | `read_text`/`write_text`, `read_openfst`/`write_openfst`, `read_binary`/`write_binary`, `read_rkyv`/`write_rkyv`, `read_far`/`write_far` |

Each function's docstring names the Rust function it calls; the definitions, preconditions
and complexity are documented there. The GIL is released while an algorithm runs and while
a file is read or written.

Defects of the wrapped library that the test suite exposes are listed, with reproducers, as
strict expected failures in `tests/` (references `KW-n`).

## Errors

All exceptions derive from `arcweight.ArcWeightError` and from the built-in exception for
the same condition: `StateError` (`IndexError`), `SemiringError` (`TypeError`),
`InvalidMachineError`, `FormatError` and `SymbolTableError` (`ValueError`),
`AlgorithmError` and `BudgetExceededError` (`RuntimeError`). File system errors are the
built-in `OSError` subclasses.

## Development

```bash
uv venv -p 3.14 && . .venv/bin/activate
uv pip install maturin --group test
maturin develop --uv
python -P -m pytest
```
