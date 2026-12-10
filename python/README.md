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
label 0 is `<eps>`. Algorithms pass the tables to their results by OpenFst's rules, and
operations that identify two tapes (`compose`, `intersect`, `union`, `join`, ...) refuse
operands whose tables on those tapes differ.

A machine keeps a table as it was when attached, as in OpenFst: changing the table
afterwards does not change the machine's table, and attaching it again does. Reading a
machine's table returns the attached object while it is unchanged.

```python
>>> letters = aw.SymbolTable(["a", "b"])
>>> fst = aw.Fst(input_symbols=letters, output_symbols=letters)
>>> fst.input_symbols.id("b"), fst.input_symbols is letters
(2, True)
>>> letters.add("c")
3
>>> len(fst.input_symbols), fst.input_symbols is letters
(3, False)
>>> fst.input_symbols = letters
>>> len(fst.input_symbols)
4

```

## NumPy arrays

`Fst.to_arrays` and `Fst.from_arrays` convert a machine to and from flat arrays in
compressed sparse row form, in the core crate's interchange schema (version 2, documented
on `MachineArrays`): `int64` offsets, targets and labels (one row per tape), `float64`
weights in the encoding the arrays name (`"negative_log"` for the log semiring), and one
symbol table per tape. Export moves the core crate's buffers into NumPy without a copy.
`MachineArrays.from_numpy` refuses an array of the wrong dtype or shape instead of
converting it and validates the arrays in place; `Fst.from_arrays` and
`MultiTapeFst.from_arrays` read the NumPy buffers without copying them (a non-contiguous
array is copied once), validate them again, and copy the data once into the machine, holding the GIL so that no
other thread writes to the buffers meanwhile.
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

## Provenance and the path distribution

A composition can report, for every output arc, the leaf arcs whose weights it multiplies.
Row `a * n + l` of the CSR arrays lists the factors leaf `l` contributes to output arc `a`
(kind 0 is a leaf arc, by its global index in `arc_offsets` order):

```python
>>> a = aw.Fst("probability"); _ = a.add_states(2); a.start = 0
>>> a.add_arc(0, 1, 2, 0.5, 1); a.set_final(1, 1.0)
>>> b = aw.Fst("probability"); _ = b.add_states(2); b.start = 0
>>> b.add_arc(0, 2, 3, 0.4, 1); b.set_final(1, 1.0)
>>> c, prov = aw.compose_with_provenance(a, b)
>>> prov.arc_source_offsets.tolist(), prov.arc_source_indices.tolist()
([0, 1, 2], [0, 0])
>>> c.arcs(c.start)[0].weight
0.2

```

A composition can also match sigma, rho or phi (failure) arcs of one operand
(`special=aw.SpecialMatcher.sigma(label)`, `.rho(label)` or `.phi(label)`). A final weight
reached through failure arcs lists them per leaf in `final_arc_offsets` and
`final_arc_indices`, and is their product followed by the listed leaf final weights. Below,
model state 1 is not final and falls back to state 0 with weight 0.5:

```python
>>> lm = aw.Fst(); _ = lm.add_states(2); lm.start = 1; lm.set_final(0, 0.25)
>>> lm.add_arc(1, 1, 1, 1.0, 1); lm.add_arc(1, 9, 0, 0.5, 0)
>>> w = aw.Fst(); _ = w.add_states(2); w.start = 0; w.set_final(1)
>>> w.add_arc(0, 1, 1, 0.0, 1)
>>> c, prov = aw.compose_with_provenance(w, lm, special=aw.SpecialMatcher.phi(9))
>>> c.final_weight(1), prov.final_arc_indices.tolist(), prov.final_states.tolist()
(0.75, [1], [1, 0])

```

Over the probability semiring, the path distribution of a machine has a total weight, arc
posteriors (one per arc, in `arc_offsets` order), an entropy in nats, and the expectation
and variance of a quantity that adds one value per arc:

```python
>>> import numpy as np
>>> p = aw.Fst("probability"); _ = p.add_states(2); p.start = 0
>>> p.add_arc(0, 1, 1, 0.25, 1); p.add_arc(0, 2, 2, 0.75, 1); p.set_final(1, 1.0)
>>> aw.total_weight(p), aw.arc_posteriors(p).tolist()
(1.0, [0.25, 0.75])
>>> values = np.array([1.0, 3.0])
>>> aw.expectation(p, values), aw.variance(p, values)
(2.5, 0.75)

```

## Plans and their evaluation

A plan is a recipe over input machines (composition, intersection, join, union,
concatenation, closure, projection, inversion, conditioning on a word) compiled into one
trimmed machine whose provenance names the input arcs behind every arc. An evaluator built
once from the plan returns the path sum and its gradient with respect to the inputs' weights,
for weights given per call: as one flat vector (`evaluate`) or as one `(arcs, finals)` pair
per input machine (`evaluate_inputs`), with the gradient in the same layout. The pair below
is a one-arc machine reading `1:1` with weight `a` into a state of final weight `f`, so
`Z = a f`, `d ln Z / d a = 1 / a` and `d ln Z / d f = 1 / f`:

```python
>>> m = aw.MultiTapeFst(2, "real"); s, t = m.add_state(), m.add_state(); m.start = s
>>> m.set_final(t, 1.0); m.add_arc(s, [1, 1], 1.0, t)
>>> plan = aw.compile_plan([m], aw.Recipe.leaf(0))
>>> ev = plan.evaluator(semiring="real")
>>> r = ev.evaluate_inputs([(np.array([0.5]), np.array([0.0, 2.0]))])
>>> r.total, r.gradient[0][0].tolist(), r.gradient[0][1].tolist()
(1.0, [2.0], [0.0, 0.5])

```

`ObservedEvaluator` evaluates a recipe with every tape observed without building a plan per
observation; `evaluate_many`, `evaluate_inputs_many` and `evaluate_batch` evaluate batches
with the GIL released once.

## Algorithms and files

| task | functions |
|---|---|
| rational operations | `union`, `concat`, `closure`, `compose`, `intersect`, `difference` |
| composition options | `method=` of `compose` and `compose_with_provenance` (the filters `"default"`, `"alt_sequence"`, `"match"`, `"trivial"`, `"null"`, `"lookahead"`, `"push_weights"`, `"push_labels"`; `"parallel"` for `compose`); `matcher="auto"` or `"sorted"` and `special=` (`SpecialMatcher`: sigma, rho and phi arcs) of `compose`, `compose_with_provenance`, `compose_with_provenance_stats`, `compose_chain` and `LazyComposition` |
| optimization | `determinize`, `minimize`, `remove_epsilons`, `push_weights`, `connect`, `prune` |
| structure | `reverse`, `project`, `arc_sort`, `topsort`, `synchronize`, `isomorphic` |
| search | `shortest_distance` (generic, acyclic, auto, parallel; forward or reverse), `shortest_distance_f64`, `shortest_path`, `most_probable_path`, `randgen` |
| provenance | `compose_with_provenance`, `compose_chain`, `union_with_provenance`, `concat_with_provenance`, `closure_with_provenance`, `project_with_provenance`, `invert_with_provenance`, `connect_with_provenance` (with `StateMap`) |
| graph structure | `components`, `epsilon_components`, `topological_order` |
| path distribution | `total_weight`, `arc_posteriors`, `entropy`, `expectation`, `variance` |
| multi-tape machines | `MultiTapeFst`, `join`, `join_on`, `auto_intersect` |
| lazy evaluation | `LazyComposition`, `LazyReplace` (a grammar expanded on demand, an operand of `LazyComposition`) |
| grammars | `replace` |
| plans | `compile_plan`, `compile_plan_batch`, `Recipe`, `Plan`, `PlanEvaluator`, `ObservedEvaluator`, `evaluate_batch` |
| conversion | `weight_convert` (any callable), `convert_semiring` (same value, refusing what the target cannot hold) |
| files | `read_text`/`write_text`, `read_openfst`/`write_openfst`, `read_binary`/`write_binary`, `read_rkyv`/`write_rkyv`, `read_far`/`write_far`, OpenFst FAR archives `read_openfst_far`/`write_openfst_far` |

Each function's docstring names the Rust function it calls; the definitions, preconditions
and complexity are documented there. The GIL is released while an algorithm runs and while
a file is read or written.

Defects of the wrapped library that the test suite exposes are listed, with reproducers, as
strict expected failures in `tests/` (references `KW-n`).

## Threads

Long computations release the GIL, so threads that compose, evaluate or read files run in
parallel. On the free-threaded build of CPython (`python3.14t`, a `cp314t` wheel) the module
declares that it does not need the GIL. Every NumPy array passed in is copied before the
computation uses it, but the copy itself reads the array without a lock, as NumPy's own
functions do: an array must not be written by another thread while a call that receives it
runs. Evaluators (`PlanEvaluator`, `ObservedEvaluator`) can be shared by threads; their
reusable workspaces are locked per call. Mutating one `Fst` or `MultiTapeFst` from two
threads at once raises `RuntimeError` ("Already borrowed") in one of them instead of
corrupting it. A `SymbolTable` is locked per call, so threads may add to one table while
others attach it; each machine keeps the table as it was at its attachment.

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
