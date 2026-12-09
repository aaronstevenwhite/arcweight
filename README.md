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

## Quick Start

Add ArcWeight to your `Cargo.toml`:

```toml
[dependencies]
arcweight = "0.4"
```

### Basic Example

```rust
use arcweight::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a simple FST
    let mut fst = VectorFst::<TropicalWeight>::new();

    // Add states
    let s0 = fst.add_state();
    let s1 = fst.add_state();
    let s2 = fst.add_state();

    // Set start and final states
    fst.set_start(s0);
    fst.set_final(s2, TropicalWeight::one());

    // Add arcs
    fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
    fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));

    // Perform operations
    let minimized = minimize(&fst)?;

    println!("Original states: {}", fst.num_states());
    println!("Minimized states: {}", minimized.num_states());

    Ok(())
}
```

### Python Bindings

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