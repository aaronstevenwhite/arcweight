# ArcWeight

[![Crates.io](https://img.shields.io/crates/v/arcweight.svg)](https://crates.io/crates/arcweight)
[![Documentation](https://docs.rs/arcweight/badge.svg)](https://docs.rs/arcweight)
[![Build Status](https://github.com/aaronstevenwhite/arcweight/workflows/CI/badge.svg)](https://github.com/aaronstevenwhite/arcweight/actions)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17371992.svg)](https://doi.org/10.5281/zenodo.17371992)

A Rust library for weighted finite-state transducers over a choice of semirings, with Python bindings.

ArcWeight constructs, combines, optimizes and searches weighted finite-state transducers (WFSTs), as used in natural language processing, speech recognition, and computational linguistics. Performance figures are measured by the benchmark suite; see [docs/benchmarks.md](docs/benchmarks.md).

## Features

- **Core FST Operations**: Composition, determinization, minimization, closure, union, concatenation
- **Advanced Algorithms**: Shortest path, weight pushing, epsilon removal, pruning, synchronization
- **Minimization**: Hopcroft's O(n log n) algorithm and Brzozowski's algorithm
- **Semirings**: Tropical, log, probability, boolean, integer, product, and Gallic weights
- **Multiple FST Implementations**: Vector-based, constant, compact, lazy evaluation, CSR format, and cached
- **Type-Safe Design**: Zero-cost abstractions with trait-based polymorphism
- **OpenFst Compatible**: Read and write OpenFst format files
- **Python Bindings**: the Python package `arcweight` (PyO3), with every semiring selectable, NumPy array interchange, provenance, and type stubs
- **Pure Rust**: Memory-safe implementation with no C++ dependencies
- **Parallel Processing**: Rayon-based parallelization with work-stealing for large FSTs
- **SIMD Optimizations**: AVX2/AVX-512 vectorized weight operations (where available)
- **Custom Allocators**: Optional mimalloc support via `fast-alloc` feature

## Installation

```toml
[dependencies]
arcweight = "0.4"
```

The section below is the crate-level documentation of `src/lib.rs`, copied by
[cargo-rdme](https://github.com/orium/cargo-rdme); CI fails when the two differ
(`cargo rdme --check`). Edit `src/lib.rs`, then run `cargo rdme`.

<!-- cargo-rdme start -->

## ArcWeight

Weighted finite-state machines over semirings: construction, rational
operations, exact composition with provenance, optimization, search,
sampling, and file and array interchange.

### The model

A *machine* has a finite set of *states* numbered from 0, at most one
*start state*, and a *final weight* for each final state. An *arc* goes
from one state to another and carries a *label* on each *tape* and a
*weight*. A two-tape machine is a *transducer* (input and output tapes);
an *acceptor* has equal labels on both tapes; a
[*multi-tape machine*](https://docs.rs/arcweight/latest/arcweight/multitape/struct.MultiTapeFst.html) has any number of tapes.
Label 0 is *epsilon*, the empty string. Weights come from a
[*semiring*](https://docs.rs/arcweight/latest/arcweight/semiring/traits/trait.Semiring.html) `(K, ⊕, ⊗, 0, 1)`. A *path* is a
sequence of arcs; its *path weight* is the product of its arc weights,
and an *accepting path* runs from the start state to a final state, its
weight multiplied by that state's final weight. The weighted relation of
a machine maps each tuple of label strings to the *path sum*, the sum of
the weights of the accepting paths that read it; the path sum to each
state is its *shortest distance*. *Provenance* records which input arcs
and final weights a derived machine's weights are products of. A
*symbol table* names the labels of a tape.

OpenFst calls arcs *transitions* in places and uses *FST* for any
machine; this crate uses the terms above.

### Modules

| Module | Contents |
| --- | --- |
| [`mod@fst`](https://docs.rs/arcweight/latest/arcweight/fst/) | the [`Fst`](https://docs.rs/arcweight/latest/arcweight/fst/traits/trait.Fst.html) traits and machine types: [`fst::VectorFst`](https://docs.rs/arcweight/latest/arcweight/fst/vector_fst/struct.VectorFst.html), [`fst::ConstFst`](https://docs.rs/arcweight/latest/arcweight/fst/const_fst/struct.ConstFst.html), [`fst::CompactFst`](https://docs.rs/arcweight/latest/arcweight/fst/compact_fst/struct.CompactFst.html), [`fst::CsrFst`](https://docs.rs/arcweight/latest/arcweight/fst/csr_fst/struct.CsrFst.html), cached and lazy machines, [`fst::ConcurrentFst`](https://docs.rs/arcweight/latest/arcweight/fst/concurrent_fst/struct.ConcurrentFst.html) |
| [`semiring`](https://docs.rs/arcweight/latest/arcweight/semiring/) | tropical, log, probability, real, Boolean, integer, min, max, string, product, Gallic, and expectation semirings |
| [`algorithms`](https://docs.rs/arcweight/latest/arcweight/algorithms/) | composition and its filters, rational operations, structure passes, shortest distance and path, determinization, minimization, pushing, epsilon removal, sampling, and the rest |
| [`multitape`](https://docs.rs/arcweight/latest/arcweight/multitape/) | multi-tape machines, join, auto-intersection |
| [`plan`](https://docs.rs/arcweight/latest/arcweight/plan/) | compiling a recipe of operations into one trimmed machine with provenance |
| [`interchange`](https://docs.rs/arcweight/latest/arcweight/interchange/) | flat arrays of machines and provenance, versioned ([`interchange::SCHEMA_VERSION`](https://docs.rs/arcweight/latest/arcweight/interchange/const.SCHEMA_VERSION.html)) |
| [`io`](https://docs.rs/arcweight/latest/arcweight/io/) | text, native binary, OpenFst binary, FST archive, and zero-copy (`rkyv`) formats |
| [`properties`](https://docs.rs/arcweight/latest/arcweight/properties/) | machine properties (determinism, cycles, sorting, epsilons) |
| [`optimization`](https://docs.rs/arcweight/latest/arcweight/optimization/) | SIMD weight operations and cache-friendly layouts |
| [`utils`](https://docs.rs/arcweight/latest/arcweight/utils/) | symbol tables, path iteration, encoding |
| [`prelude`](https://docs.rs/arcweight/latest/arcweight/prelude/) | the common items in one import |

### Feature flags

| Flag | Default | Enables |
| --- | --- | --- |
| `parallel` | yes | rayon-based parallel algorithms in [`algorithms::parallel`](https://docs.rs/arcweight/latest/arcweight/algorithms/parallel/) |
| `serde` | yes | serde for weights and the native binary format |
| `fast-alloc` | no | the mimalloc global allocator |
| `zero-copy` | no | the `rkyv` format and memory-mapped loading |
| `gpu` | no | wgpu compute kernels in the `gpu` module |

### Example

The acceptor of `a b+` with costs, its best path, and its minimal form.

```rust
use arcweight::prelude::*;

let mut fst = VectorFst::<TropicalWeight>::new();
let s0 = fst.add_state();
let s1 = fst.add_state();
let s2 = fst.add_state();
fst.set_start(s0);
fst.set_final(s2, TropicalWeight::one());
fst.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::new(1.0), s1));
fst.add_arc(s1, Arc::new('b' as u32, 'b' as u32, TropicalWeight::new(0.5), s2));
fst.add_arc(s2, Arc::new('b' as u32, 'b' as u32, TropicalWeight::new(0.5), s2));

// the best accepting path reads "ab" with cost 1.5
let best: VectorFst<TropicalWeight> = shortest_path(&fst, ShortestPathConfig::default())?;
assert_eq!(best.num_arcs_total(), 2);
// the path sum from the start state is the same cost
let d = arcweight::algorithms::distance::shortest_distance_with(
    &fst,
    &arcweight::algorithms::distance::ShortestDistanceOptions {
        direction: arcweight::algorithms::distance::Direction::Reverse,
        ..Default::default()
    },
)?;
assert_eq!(d[0], TropicalWeight::new(1.5));

let minimal: VectorFst<TropicalWeight> = minimize(&fst)?;
assert_eq!(minimal.num_states(), 3);
```

Composition of two transducers is [`algorithms::compose`](https://docs.rs/arcweight/latest/arcweight/algorithms/compose/fn.compose.html);
it is exact in every commutative semiring, epsilons included.

### Properties and algorithm choice

[`properties`](https://docs.rs/arcweight/latest/arcweight/properties/) computes structural properties in $`O(V + E)`$. Some
algorithms choose their method from the machine: shortest distance closes
small cyclic components exactly and larger ones iteratively, and acyclic
machines take one pass in topological order.

### References

- Mehryar Mohri. 1997. Finite-state transducers in language and speech
  processing. *Computational Linguistics* 23, 2 (June 1997), 269–311.
- Mehryar Mohri, Fernando Pereira, and Michael Riley. 2002. Weighted
  finite-state transducers in speech recognition. *Computer Speech &
  Language* 16, 1 (2002), 69–88. <https://doi.org/10.1006/csla.2001.0184>
- Cyril Allauzen, Michael Riley, Johan Schalkwyk, Wojciech Skut, and
  Mehryar Mohri. 2007. OpenFst: A general and efficient weighted
  finite-state transducer library. In *Implementation and Application of
  Automata (CIAA 2007)*, LNCS 4783. Springer, 11–23.
  <https://doi.org/10.1007/978-3-540-76336-9_3>

<!-- cargo-rdme end -->

## Python Bindings

The Python package wraps the library; wheels are published for CPython 3.11 and later on Linux, macOS and Windows:

```bash
pip install arcweight
```

```python
import arcweight

# a machine over the tropical semiring (any semiring can be chosen: "log", "probability", ...)
fst = arcweight.Fst("tropical")
s0, s1 = fst.add_states(2)
fst.start = s0
# an arc from s0 to s1 reading 1, writing 1, with weight 1.0
fst.add_arc(s0, 1, 1, 1.0, s1)
fst.set_final(s1, 0.5)

minimized = arcweight.minimize(arcweight.determinize(fst))
composed = arcweight.compose(fst, fst)
arrays = fst.to_arrays()  # NumPy arrays in the interchange schema
```

The Python API exposes the algorithms, machine types and file formats of the crate. See the [Python package documentation](python/README.md).

## Examples

ArcWeight includes example programs that apply it to common tasks:

```bash
# String edit distance
cargo run --example edit_distance

# Spell checking and correction
cargo run --example spell_checking

# Morphological analysis
cargo run --example morphological_analyzer

# Phonological rules
cargo run --example phonological_rules

# Text normalization
cargo run --example number_date_normalizer
```

See the [`examples/`](examples/) directory for complete implementations with detailed explanations.

## Documentation

- [API Documentation](https://docs.rs/arcweight) - Complete API reference with examples
- [Examples](examples/) - Real-world applications and usage patterns

## Minimum Supported Rust Version (MSRV)

ArcWeight requires Rust 1.87.0 or later (the oldest Rust that builds the `gpu` feature's wgpu 31).

The MSRV is tested in CI (`cargo hack check --rust-version`). It is raised only in a minor release, and never above the stable release before the previous one.

## Performance

ArcWeight uses the following techniques; the benchmark suite measures their effect ([docs/benchmarks.md](docs/benchmarks.md)):

- Zero-copy arc iteration minimizes allocations
- Cache-friendly data structures optimize memory access (CSR format, SmallVec inline storage)
- Optional parallel algorithms leverage multi-core processors with work-stealing
- Automatic algorithm selection based on FST properties
- SIMD-accelerated weight operations (AVX2/AVX-512)
- Custom allocator support (mimalloc via `fast-alloc` feature)
- FxHashMap for faster hash operations in composition and determinization
- LTO and single-codegen-unit builds for ArcWeight's own release artifacts (the Python wheels)

Run the benchmark suite on your system:

```bash
cargo bench --bench suite --all-features
```

### Performance Features

Enable additional optimizations:

```toml
[dependencies]
arcweight = { version = "0.4", features = ["fast-alloc", "parallel"] }
```

and, in the binary that should use mimalloc:

```rust,ignore
#[global_allocator]
static ALLOCATOR: arcweight::FastAlloc = arcweight::FastAlloc;
```

Available performance features:
- `fast-alloc` - Makes `arcweight::FastAlloc` (mimalloc) available; the library never installs a global allocator itself
- `parallel` - Enable Rayon-based parallel algorithms (enabled by default)
- `gpu` - Shortest distance, reductions and elementwise semiring operations on the GPU through wgpu; `cargo run --release --features gpu --example gpu_report` times them against the CPU on your machine

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): `just ci` runs the checks CI runs. Security reports: [SECURITY.md](SECURITY.md).

## Getting Help

- [Documentation](https://docs.rs/arcweight) - API reference and guides
- [Issues](https://github.com/aaronstevenwhite/arcweight/issues) - Bug reports and feature requests
- [Discussions](https://github.com/aaronstevenwhite/arcweight/discussions) - Questions and community support

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

## Citation

If you use ArcWeight in your research, please cite:

```bibtex
@software{arcweight,
  author = {White, Aaron Steven},
  title = {ArcWeight: A Rust Library for Weighted Finite-State Transducers},
  url = {https://github.com/aaronstevenwhite/arcweight},
  doi = {10.5281/zenodo.17371992},
  year = {2025}
}
```

## References

ArcWeight implements algorithms based on:

- Mehryar Mohri. 1997. [Finite-State Transducers in Language and Speech Processing](https://aclanthology.org/J97-2003/). *Computational Linguistics* 23(2):269-311.
- Mehryar Mohri. 2002. [Semiring Frameworks and Algorithms for Shortest-Distance Problems](https://doi.org/10.25596/jalc-2002-321). *Journal of Automata, Languages and Combinatorics* 7(3):321-350.
- Mehryar Mohri. 2009. [Weighted Automata Algorithms](https://doi.org/10.1007/978-3-642-01492-5_6). In *Handbook of Weighted Automata*, pages 213-254. Springer.

# Acknowledgments

This library was architected and implemented with the help of Claude Code.
