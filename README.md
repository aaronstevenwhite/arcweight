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

## ArcWeight - Weighted Finite State Transducers for Rust

A high-performance, type-safe library for constructing, combining, optimizing,
and searching weighted finite state transducers (WFSTs) and automata.

### Overview

ArcWeight provides a toolkit for working with finite state machines,
from simple acceptors to complex weighted transducers. Built with performance and
correctness in mind, it leverages Rust's type system to ensure compile-time safety
while maintaining the flexibility needed for FST operations.

The library implements the theoretical framework of weighted finite-state transducers
as formalized by Mohri, providing efficient algorithms for composition, determinization,
minimization, and shortest-path computation over arbitrary semirings.

### Key Features

#### FST Support
- **Multiple implementations:** [`fst::VectorFst`](https://docs.rs/arcweight/latest/arcweight/fst/vector_fst/struct.VectorFst.html) for construction, [`fst::ConstFst`](https://docs.rs/arcweight/latest/arcweight/fst/const_fst/struct.ConstFst.html) for deployment
- **Lazy evaluation:** On-demand computation with [`fst::LazyFstImpl`](https://docs.rs/arcweight/latest/arcweight/fst/lazy_fst/struct.LazyFstImpl.html)
- **Memory efficiency:** Compact representations and caching strategies

#### Extensible Semiring Library
- **Wide variety of semirings**, including:
  - [`semiring::TropicalWeight`](https://docs.rs/arcweight/latest/arcweight/semiring/tropical/struct.TropicalWeight.html)
  - [`semiring::ProbabilityWeight`](https://docs.rs/arcweight/latest/arcweight/semiring/probability/struct.ProbabilityWeight.html)
  - [`semiring::BooleanWeight`](https://docs.rs/arcweight/latest/arcweight/semiring/boolean/struct.BooleanWeight.html)
  - [`semiring::LogWeight`](https://docs.rs/arcweight/latest/arcweight/semiring/log/struct.LogWeight.html)
  - [`semiring::ProductWeight`](https://docs.rs/arcweight/latest/arcweight/semiring/product/struct.ProductWeight.html)
  - [`semiring::StringWeight`](https://docs.rs/arcweight/latest/arcweight/semiring/string/struct.StringWeight.html)
- **Extensible framework:** Implement custom semirings via traits

#### Extensive Algorithm Library
- **Core operations:** [`algorithms::compose`](https://docs.rs/arcweight/latest/arcweight/algorithms/compose/fn.compose.html), [`algorithms::concat`](https://docs.rs/arcweight/latest/arcweight/algorithms/rational/fn.concat.html), [`algorithms::union`](https://docs.rs/arcweight/latest/arcweight/algorithms/rational/fn.union.html), [`algorithms::closure`](https://docs.rs/arcweight/latest/arcweight/algorithms/rational/fn.closure.html)
- **Optimizations:** [`algorithms::minimize`](https://docs.rs/arcweight/latest/arcweight/algorithms/minimize/fn.minimize.html), [`algorithms::determinize`](https://docs.rs/arcweight/latest/arcweight/algorithms/determinize/fn.determinize.html), [`algorithms::remove_epsilons`](https://docs.rs/arcweight/latest/arcweight/algorithms/rmepsilon/fn.remove_epsilons.html)
- **Path algorithms:** [`algorithms::shortest_path`](https://docs.rs/arcweight/latest/arcweight/algorithms/shortest_path/fn.shortest_path.html), [`algorithms::randgen`](https://docs.rs/arcweight/latest/arcweight/algorithms/randgen/fn.randgen.html)
- **Additional transforms:** [`algorithms::synchronize`](https://docs.rs/arcweight/latest/arcweight/algorithms/synchronize/fn.synchronize.html), [`algorithms::push_weights`](https://docs.rs/arcweight/latest/arcweight/algorithms/push/fn.push_weights.html)

#### Property Analysis
- **Automatic property tracking:** Detect determinism, cyclicity, connectivity
- **Optimization guidance:** Algorithm selection based on FST properties
- **Efficient computation:** $`O(|V| + |E|)`$ property analysis

### Quick Start

```rust
use arcweight::prelude::*;

// Build a simple acceptor for the pattern "ab+"
let mut fst = VectorFst::<TropicalWeight>::new();
let s0 = fst.add_state();
let s1 = fst.add_state();
let s2 = fst.add_state();

fst.set_start(s0);
fst.set_final(s2, TropicalWeight::one());

// Add transitions: 'a' -> 'b' -> 'b'*
fst.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::new(1.0), s1));
fst.add_arc(s1, Arc::new('b' as u32, 'b' as u32, TropicalWeight::new(0.5), s2));
fst.add_arc(s2, Arc::new('b' as u32, 'b' as u32, TropicalWeight::new(0.5), s2));

// Find shortest accepting path
let shortest: VectorFst<TropicalWeight> = shortest_path(&fst, ShortestPathConfig::default())?;

// Minimize the FST
let minimal: VectorFst<TropicalWeight> = minimize(&fst)?;
```

### Common Use Cases

#### Building a Transducer

```rust
use arcweight::prelude::*;

// Create a transducer that uppercases ASCII letters
let mut fst = VectorFst::<TropicalWeight>::new();
let state = fst.add_state();
fst.set_start(state);
fst.set_final(state, TropicalWeight::one());

// Add lowercase->uppercase mappings
for c in b'a'..=b'z' {
    let lower = c as u32;
    let upper = (c - 32) as u32;  // ASCII uppercase
    fst.add_arc(state, Arc::new(lower, upper, TropicalWeight::one(), state));
}
```

#### Composing FSTs

```rust
use arcweight::prelude::*;

// Compose two transducers to create a pipeline
fn create_pipeline() -> Result<VectorFst<TropicalWeight>> {
    let fst1 = VectorFst::<TropicalWeight>::new();  // First transducer
    let fst2 = VectorFst::<TropicalWeight>::new();  // Second transducer

    // Compose: output of fst1 feeds into input of fst2
    compose(&fst1, &fst2)
}
```

### Module Organization

The library is organized into focused modules, each handling a specific aspect
of FST functionality:

#### Core Modules

- [`arc`](https://docs.rs/arcweight/latest/arcweight/arc/) - Arc types representing FST transitions
- [`mod@fst`](https://docs.rs/arcweight/latest/arcweight/fst/) - FST implementations and traits
- [`semiring`](https://docs.rs/arcweight/latest/arcweight/semiring/) - Weight types and algebraic operations

#### Algorithm Modules

- [`algorithms`](https://docs.rs/arcweight/latest/arcweight/algorithms/) - FST algorithms and transformations
- [`properties`](https://docs.rs/arcweight/latest/arcweight/properties/) - Property computation and analysis

#### Support Modules

- [`io`](https://docs.rs/arcweight/latest/arcweight/io/) - Serialization and file format support
- [`utils`](https://docs.rs/arcweight/latest/arcweight/utils/) - Symbol tables and utility types
- [`prelude`](https://docs.rs/arcweight/latest/arcweight/prelude/) - Convenient re-exports of common types

### Performance Guidelines

1. **Choose the right FST type:** Use [`fst::VectorFst`](https://docs.rs/arcweight/latest/arcweight/fst/vector_fst/struct.VectorFst.html) for construction, [`fst::ConstFst`](https://docs.rs/arcweight/latest/arcweight/fst/const_fst/struct.ConstFst.html) for deployment
2. **Leverage properties:** Let the library detect and optimize based on FST properties
3. **Batch operations:** Combine multiple operations when possible
4. **Use lazy evaluation:** For large FSTs, consider lazy implementations

### Additional Topics

- **Custom Semirings:** Implement the [`Semiring`](https://docs.rs/arcweight/latest/arcweight/semiring/traits/trait.Semiring.html) trait for domain-specific weights
- **Lazy Computation:** Use [`fst::LazyFstImpl`](https://docs.rs/arcweight/latest/arcweight/fst/lazy_fst/struct.LazyFstImpl.html) for on-demand arc generation
- **Memory Optimization:** Employ [`fst::CompactFst`](https://docs.rs/arcweight/latest/arcweight/fst/compact_fst/struct.CompactFst.html) for memory-constrained environments
- **Parallel Algorithms:** Some algorithms support parallel execution (feature-gated)

### References

The algorithms and data structures in this library are based on foundational
work in weighted finite-state transducer theory:

- Mehryar Mohri. 1997. Finite-state transducers in language and speech processing.
  *Computational Linguistics* 23, 2 (June 1997), 269-311.

- Mehryar Mohri, Fernando Pereira, and Michael Riley. 2002. Weighted finite-state
  transducers in speech recognition. *Computer Speech & Language* 16, 1 (2002), 69-88.

- Cyril Allauzen, Michael Riley, Johan Schalkwyk, Wojciech Skut, and Mehryar Mohri.
  2007. OpenFst: A general and efficient weighted finite-state transducer library.
  In *Proceedings of the 12th International Conference on Implementation and
  Application of Automata (CIAA'07)*. Springer-Verlag, Berlin, Heidelberg, 11-23.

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

ArcWeight requires Rust 1.85.0 or later (the floor of edition 2024).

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
- `gpu` - GPU kernels for semiring vector reductions via wgpu (tested on a software Vulkan adapter in CI)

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
