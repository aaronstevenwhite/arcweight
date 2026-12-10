# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `SemiringProperties::zero_sum_free`, declared by every semiring and checked against a
  search over sample weights, and `DivideType`.
- `PushLabelsFilter`: a composition filter that reads the right machine's arc for a label
  the left machine must output next as early as the left epsilon move before it
  (OpenFst's label pushing), with the composed relation unchanged under every inner filter.
- Sigma, rho and phi (failure) matching in composition, on either operand:
  `ComposeOptions::special` takes a `SpecialMatcher` (`sigma`, `rho`, `phi`, `on`,
  `with_rewrite`) with `SpecialKind` (`Sigma`, `Rho`, `Phi { self_loops }`), `MatchSide`
  and `RewriteMode` (`Auto`, `Always`, `Never`), following OpenFst's `SigmaMatcher`,
  `RhoMatcher` and `PhiMatcher`. It works in eager, on-demand, parallel and chained
  composition, and its provenance lists the failure arcs a composed arc or final weight
  followed. A phi label of 0 makes epsilon arcs failure arcs. Unlike OpenFst's sequence
  filter, which can lose paths there, composition keeps every path. Refused with
  `Error::Precondition`: a cycle of failure arcs, two failure arcs at one state, the other
  operand writing the special label, sigma or rho on label 0, a filter that cannot follow
  special matching (`ComposeFilter::admits_special_matching`, false for the lookahead,
  push-weights and push-labels filters), and an unsorted state under the sorted matcher.
- `Provenance::final_arc_sources` and `ArcSource::final_arc_leaves`: the leaf arcs whose
  weights multiply into an output final weight. Composition follows these arcs when a phi
  chain leads to a final state. `ArcSource::leaf_arc_weight` and
  `ArcSource::leaf_final_weight` return the weight of a leaf factor.
- `ArcSource::known_acceptor`: whether a source is an acceptor, when that is known without
  expanding on-demand states. A `Leaf` answers from its machine's properties, a
  `LazyCompose` when both operands are acceptors, and a `LazyReplace` when every rule is.
  `RewriteMode::Auto` decides from it, as OpenFst's matchers decide from
  `Properties(kAcceptor)`. It reads nothing of an on-demand operand, so an infinite one
  stays on demand. Where acceptance is unknown, composition refuses with
  `Error::Precondition` at the first matched special arc whose other label is also the
  special label (an acceptor reads such an arc as x:x, a transducer as x:special) and
  composes everywhere else. `RewriteMode::Always` or `Never` states the choice.
- `MinimizeOptions` and `minimize_with`. With `parallel`, the two determinizations of
  Brzozowski's minimization run as `determinize_parallel`. The result is the machine
  `minimize` returns for any number of threads.
- `ThreeWayCompose` and `compose_three`: the 3-way composition of Allauzen and Mohri
  (CIAA 2008). It matches the outer machines' arcs together against the middle one, so it
  forms no arc or state of the left pair's composition that the right machine cannot read.
  The result is the nested composition under the same two filters, with the same states,
  arcs, weights to the last bit, and provenance. Operands may be compositions, and any
  epsilon filter can serve at either node. Sigma, rho, and phi labels are matched at either
  node and on either side (`ComposeOptions::special` for both nodes,
  `ThreeWayCompose::with_specials` for each), with the nested composition's results and
  refusals. A special label on the middle machine's output is matched laterally: the composed
  arcs of the left and middle machines are formed by the labels the right machine reads, and
  a right machine state whose special and failure arcs read finitely many labels is matched
  on those alone.
- `EpsilonFilter`, `EpsilonSummary` and `MoveKind`: the decisions of `SequenceFilter`,
  `AltSequenceFilter` and `MatchFilter`, read from whether each operand state offers
  shared epsilons. Their `ComposeFilter` implementations call these, with unchanged results.
- `n_best_strings` and `NBestOptions`: the n best distinct strings of either tape, cyclic
  machines and epsilons included, each with the ⊕ of its paths, so by best path in the
  tropical semiring and by total mass in the log and probability semirings. The machine is
  determinized on demand under a best-first search bounded by distances to the final
  states (Mohri and Riley, ICSLP 2002); `max_work` bounds the search.
- `RankedSemiring`: a total order in which a sum is at least as good as its summands,
  implemented by the tropical, log and probability weights.
- `merge_equivalent_states` and `parallel::merge_equivalent_states_parallel`: the
  coarsest partition refinement of a machine with its weights as they stand, for every
  semiring with `Eq + Hash`. The result is minimal on deterministic machines whose weights
  are already pushed.
- `Semiring::quantize`, rounding real-valued weights to a grid as OpenFst's `Quantize`
  does (tropical, log, probability, real and product weights; the default returns the
  weight unchanged).
- `BooleanWeight` implements `DivisibleSemiring`: `a / true = a`, and division by `false`
  is undefined.
- `isomorphic_with` and `IsomorphicOptions`: isomorphism with a work budget
  (`max_work`), exceeded with `Error::WorkBudgetExceeded`.

### Changed

- **Breaking** `DivisibleSemiring::divide` takes the side of the product it undoes,
  `DivideType::Left`, `Right` or `Any`, as OpenFst's `DivideType`, and returns
  `Result<Option<W>>`: `Ok(None)` when no quotient exists, and
  `Error::SemiringRequirement` naming the side when the semiring does not divide on it.
  `GallicWeight` divides on the left (its divisor's string removed from the front) and on
  the right (from the end), and refuses `Any`. To migrate, `a.divide(&b)` becomes
  `a.divide(&b, DivideType::Right)?` where a caller relied on the previous meaning, which
  was right division for Gallic weights and either side for commutative semirings.
- Weighted determinization normalizes each subset by the sum of its weights in a
  zero-sum-free semiring, as Mohri's construction does, and by its least non-zero weight
  otherwise, dividing on the left. Determinized log and probability weights now carry the
  subset's sum where they carried its least weight; the relation is unchanged. Tropical
  and Boolean results are unchanged.
- **Breaking** `minimize_hopcroft` and `parallel::minimize_parallel` require a
  `DivisibleSemiring` (with `Eq + Hash`). They trim the machine and push its weights toward
  the start state before the refinement, then compare weights quantized to a grid of step `1e-6`
  (OpenFst's `kShortestDelta`, as its `Minimize` uses it). On deterministic weighted
  acceptors they return as many states as `minimize`. For semirings without division
  (integer, min-max and string weights), use `merge_equivalent_states`, the refinement
  without pushing.
- **Breaking** The interchange schema is version 2 (`SCHEMA_VERSION`).
  `ProvenanceArrays` gains `final_arc_offsets` (CSR rows by state and leaf) and
  `final_arc_indices`. An output final weight is the product, leaf by leaf, of the leaf's
  listed final arcs and then its listed final weights. Arrays of version 1 are refused.
- **Breaking** `ArcSource` gains the required method `final_arc_leaves`. An implementation
  outside the crate adds it (a source with no failure-arc compositions inside visits
  nothing).
- `determinize_parallel` numbers its states as `determinize` does, so the two return the
  same machine state for state, for any number of threads. Before, the two machines were
  equal only up to renumbering.
- `shortest_distance` with `DistanceMethod::Auto` closes a large component where
  shortest-first order applies (nonnegative tropical costs, for instance) by first-in
  first-out relaxation for up to four passes over its arcs, then continues in
  shortest-first order from the states still queued. The distances are unchanged, bit for
  bit. The strongly connected components and the propagation graph are built in flat
  arrays, with no allocation per state.

### Fixed

- Composition multiplies every composed weight in the canonical order of its provenance:
  leaf by leaf from left to right, within a leaf its arcs in path order, then its final
  arcs, then its final weight, each factor times the product of those before it. This
  order holds through failure chains and through an operand that is itself a composition.
  The provenance law now holds exactly in floating point. Composed weights change in their
  last bits where an operand on the right is a composition, or a phi chain is followed on
  the right.
- Weighted determinization (`determinize`, `minimize`, `n_best_strings`) no longer drops
  a transition when a subset's residual does not divide one of its weights; it refuses
  with `Error::Precondition` naming `determinize`. Subsets of Gallic weights, divided on
  the right before, are divided on the left, so a min-Gallic machine whose arcs were dropped
  keeps them and its relation.
  `RestrictGallic` weights are not zero-sum-free (summands with different strings sum to
  zero) and are normalized by their least weight.
- `compile_plan` and the other plan compilers form every arc and final weight of a join,
  composition or intersection from the leaf weights its provenance lists,
  in the canonical order of `Provenance` (`((w1 ⊗ w2) ⊗ w3) ⊗ ...`). A composition whose
  right operand is itself a composition, such as `compose([a, compose([b, c])])`, multiplied
  `a ⊗ (b ⊗ c)`, which differs from the provenance law in the last bits in the log,
  probability and real semirings.
- `minimize` and `minimize_with` determinize each reversed machine from the weighted
  subset of its initial states, as Brzozowski's construction requires, rather than from a
  new start state with epsilon arcs to them. A minimal machine that re-enters its start
  state is now found (the machine of `a*` has one state, where two were returned).
  Subsets are identified after rounding their weights to a grid of step `1e-6`
  (`Semiring::quantize`), the tolerance `minimize_hopcroft` uses, so log-semiring states
  whose weights differ only by rounding are merged. The initial weight of the minimal
  machine goes on the arcs and final weight of its start state, or, when an arc enters the
  start state, on every final weight (commutative semirings), which needs no new start
  state; `minimize_hopcroft` and `minimize_parallel` place the total weight of their pushed
  start state the same way. Both minimizations return as many states.
- `isomorphic` compares the parts of the two machines reached from their start states, as
  OpenFst's `Isomorphic` does, so a machine with unreached states is isomorphic to itself.
  Arcs that share labels and weight are paired by a search over their targets' images, and
  the state map is a bijection, so isomorphic machines with such arcs are recognized under
  any numbering and a map that merges two states is not accepted. A machine whose arcs
  leaving each state differ in labels or weight is decided without backtracking.

## [0.3.0] - 2026-01-31

Performance optimization release focused on speed improvements across the library.

### Added

- Build configuration optimizations (LTO, codegen-units=1, target-cpu=native)
- Custom allocator support with mimalloc (`fast-alloc` feature)
- `FxHashMap` for faster hash operations in composition and determinization
- `SmallVec` for inline arc storage (reduces heap allocations)
- Hopcroft's O(n log n) minimization algorithm (`minimize_hopcroft`)
- Acyclic shortest distance algorithm O(V+E) for DAGs
- Lazy composition FST (`LazyComposeFst`) for on-demand arc computation
- CSR (Compressed Sparse Row) FST format for cache-optimized traversal
- AVX2/AVX-512 SIMD operations for weight computations
- Delta-stepping parallel shortest path algorithm
- Comprehensive benchmark suite for optimization validation

### Changed

- Consolidated Python tests to `pyo3-bindings/tests/` (industry standard location)
- Improved parallel composition with work-stealing

### Fixed

- Documentation link escaping for rustdoc compatibility
- Ambiguous intra-doc links disambiguated with `()` suffix for functions
- Redundant explicit link targets simplified for automatic resolution
- All doc tests now pass (528 tests, 0 ignored)
- Unused variable warnings in Python bindings
- Dead code warnings for AVX2 utility functions
- Various clippy lints (needless_range_loop, type_complexity, etc.)

### Documentation

- Homogenized all Rust documentation to industry standards
- Added comprehensive `# See Also` sections with cross-references
- Mathematical complexity notation using KaTeX ($`O(n \log n)`$)
- ACM bibliography-style citations for all algorithm references
- Consistent section ordering: Brief → Arguments → Returns → Errors → Examples → References

## [0.2.0] - 2026-01-26

Major update expanding ArcWeight's capabilities with new algorithms, FST types, Python bindings, and improved infrastructure.

### Added

#### Core FST Types

- `FailureFst` - Failure transition automata for memory-efficient representation of large automata, supporting failure transitions similar to Aho-Corasick automata

#### Core Algorithms

**Composition Algorithms**
- `compose_with_lookahead()` - Composition with label and matcher lookahead filters for more efficient composition operations, reducing unnecessary arc exploration

**Path Extraction Algorithms**
- `decode_linear_fst()` - Extract complete paths from linear FSTs (single path automata)
- `decode_linear_fst_input()` - Extract input label sequences from linear FSTs
- `decode_linear_fst_output()` - Extract output label sequences from linear FSTs

**Streaming Algorithms**
- `StreamingShortestPath` - Iterator for memory-efficient streaming of shortest paths from FSTs
- `compose_bounded()` - Bounded composition for memory-efficient processing of large FSTs with configurable memory limits

#### I/O and Serialization

- `FarReader` - Reader for FST Archive (FAR) format, enabling efficient batch reading of multiple FSTs from a single archive file
- `FarWriter` - Writer for FST Archive (FAR) format, enabling efficient batch writing of multiple FSTs to a single archive file
- FAR format support for OpenFST-compatible archive files

#### Utilities

**Visualization**
- `draw_fst()` - Generate Graphviz DOT format output for FST visualization with customizable options
- `draw_fst_default()` - Generate Graphviz DOT format output with default styling

**Path Iteration**
- `FstPath` - Iterator type for convenient traversal of paths through FSTs, providing access to states, arcs, and weights along paths

**Macros**
- `fst!()` - Macro for convenient FST construction from arc definitions, reducing boilerplate code
- `symt![]` - Macro for creating symbol tables from symbol lists
- `fst_path!()` - Macro for creating FstPath instances from path definitions

#### Python Bindings

**PyO3 Integration**
- Complete Python bindings in `pyo3-bindings/` crate using PyO3 0.27
- Full-featured Python API with comprehensive bindings for:
  - All FST types (`VectorFst`, `ConstFst`, `CompactFst`, `LazyFst`, `CacheFst`, `FailureFst`)
  - All core algorithms (composition, determinization, minimization, etc.)
  - All semiring types (`TropicalWeight`, `LogWeight`, `ProbabilityWeight`, etc.)
  - I/O operations (binary format, text format, FAR archives)
  - Utility functions (drawing, path iteration, symbol tables)

**Python Package**
- Maturin-based build configuration in `py/` directory
- Python package structure with `__init__.py` and comprehensive README
- Installable via `pip install arcweight` (after release)

**Python Testing**
- Comprehensive Python test suite in `pyo3-bindings/tests/` covering:
  - Basic FST operations (`test_basic.py`)
  - All algorithms (`test_algorithms.py`, `test_all_algorithms.py`)
  - Decode operations (`test_decode.py`)
  - Drawing utilities (`test_drawing.py`)
  - Edge cases (`test_edge_cases.py`)
  - Failure FST (`test_failure_fst.py`)
  - FAR archive I/O (`test_far.py`)
  - FST types (`test_fst.py`)
  - Path iteration (`test_path_iter.py`)
  - Streaming operations (`test_streaming.py`)
  - Utility functions (`test_utils.py`)

#### Development

**Test Organization**
- Reorganized integration tests from monolithic files into focused per-module test files:
  - `algorithms_tests.rs` - Core algorithm tests
  - `compose_lookahead_tests.rs` - Compose lookahead algorithm tests
  - `decode_tests.rs` - Decode operation tests
  - `distance_and_arc_ops_tests.rs` - Distance and arc operation tests
  - `drawing_tests.rs` - Drawing utility tests
  - `encode_decode_tests.rs` - Encode/decode tests
  - `failure_fst_tests.rs` - Failure FST tests
  - `fst_tests.rs` - FST type tests
  - `integer_semiring_tests.rs` - Integer semiring tests
  - `io_tests.rs` - I/O operation tests
  - `isomorphic_tests.rs` - Isomorphism tests
  - `macros_tests.rs` - Macro tests
  - `path_iter_tests.rs` - Path iteration tests
  - `semiring_tests.rs` - Semiring tests
  - `state_sort_tests.rs` - State sorting tests
  - `streaming_tests.rs` - Streaming algorithm tests

**Benchmark Organization**
- Reorganized benchmarks from single file into modular structure:
  - `benches/core/` - Core algorithm benchmarks (composition, determinization, minimization, etc.)
  - `benches/optimization/` - Optimization algorithm benchmarks (connect, prune, etc.)
  - `benches/parallel/` - Parallel processing benchmarks
  - `benches/memory/` - Memory usage and management benchmarks
  - `benches/io/` - I/O operation benchmarks
  - `benches/semirings/` - Semiring operation benchmarks
  - `benches/fst_types/` - FST type comparison benchmarks

**Workspace Configuration**
- Added `Cargo-workspace.toml` for better multi-crate management
- Configured workspace for `pyo3-bindings` crate

**CI/CD**
- Enhanced CI workflow with improved matrix configuration
- Added automated publish workflow for releases
- Updated test scripts for better coverage

#### Documentation

- Updated README with Python bindings quick start guide and examples
- Added comprehensive Python bindings README (`py/arcweight/README.md`) with full API documentation
- Updated CHANGELOG with detailed version 0.2.0 changes

### Changed

**Algorithm Improvements**
- `compose()` - Enhanced filter selection and arc matching logic for better performance
- `remove_epsilons()` - Improved state and arc handling with better cycle detection

**Semiring Enhancements**
- `TropicalWeight` - Enhanced operations and trait implementations for better performance and correctness

**Infrastructure**
- Benchmarks split from single file into modular structure (`benches/core/`, `benches/optimization/`, etc.)
- Integration tests split from monolithic files into focused per-module test files
- CI matrix configuration updated with better test coverage
- Test scripts enhanced with additional checks

### Fixed

**Critical Bug Fixes**
- Epsilon closure computation in `remove_epsilons()` now correctly handles cycles using strongly connected component (SCC) detection with Tarjan's algorithm and star semiring operations, preventing infinite loops and incorrect weight calculations
- Epsilon closure in `compose()` now includes cycle detection with iteration limits to prevent infinite loops for non-idempotent semirings
- Determinize normalization now explicitly handles infinity weights (zero element) and returns `None` when all weights are infinity, preventing incorrect normalization results

**Code Quality**
- Removed unnecessary `clone()` calls on `Copy` types in test code (clippy compliance)
- Fixed PyO3 0.27 compatibility by replacing `RefCell` with `RwLock` in `PyFarWriter` to satisfy `Sync` requirement for `PyClass` types

## [0.1.0] - 2025-10-16

Initial release of ArcWeight, a high-performance Rust library for weighted finite-state transducers.

### Added

#### Core FST Types

- `VectorFst` - Mutable FST with dynamic vector-based storage
- `ConstFst` - Immutable FST optimized for read-only operations
- `CompactFst` - Memory-efficient compressed FST representation
- `LazyFst` - On-demand computation wrapper for deferred evaluation
- `CacheFst` - Caching layer for expensive FST operations

#### Semiring Implementations

- `TropicalWeight` - Tropical semiring (min, +) for shortest path problems
- `LogWeight` - Log semiring for probabilistic computations
- `ProbabilityWeight` - Direct probability representation with standard operations
- `BooleanWeight` - Boolean semiring for unweighted automata
- `IntegerWeight` - Integer semiring for counting problems
- `RealWeight` - Real-valued semiring for general numeric computations
- `StringWeight` - String concatenation semiring for label sequences
- `MinMaxWeight` - Min/max semiring for optimization problems
- `ProductWeight<W1, W2>` - Cartesian product of two semirings
- `GallicWeight<W, V>` - Label-weighted semiring with five variants:
  - `LeftGallic` - Left-canonical composition
  - `RightGallic` - Right-canonical composition
  - `MinGallic` - Minimum-weight path selection
  - `RestrictGallic` - Restricted functional composition
  - `UnionGallic` - General union composition

#### Core Algorithms

**Rational Operations**
- `compose()` - Composition of two FSTs with configurable filters
- `concat()` - Sequential concatenation of FSTs
- `union()` - Union of multiple FSTs
- `closure()`, `closure_plus()` - Kleene star and plus closure operations
- `reverse()` - Reverse FST direction (swap initial/final states)

**Optimization Algorithms**
- `determinize()` - Convert non-deterministic FST to deterministic form
- `minimize()` - State minimization using Brzozowski's algorithm
- `remove_epsilons()` - Epsilon transition removal
- `connect()` - Remove non-accessible and non-coaccessible states
- `prune()` - Prune paths above weight threshold

**Path Algorithms**
- `shortest_path()` - Extract k-shortest paths
- `shortest_distance()` - Compute shortest distances from start state
- `randgen()` - Random path generation with configurable sampling

**Transformation Algorithms**
- `project_input()`, `project_output()` - Project to input/output labels
- `encode()`, `decode()` - Encode labels/weights for optimization
- `push_weights()` - Push weights toward initial or final states
- `push_labels()` - Push labels through epsilon transitions
- `reweight()` - Reweight FST using potential function
- `synchronize()` - Synchronize transducer for simultaneous label output
- `weight_convert()` - Convert between compatible semiring types

**Graph Algorithms**
- `state_sort()` - Sort states by BFS, DFS, or topological order
- `topsort()` - Topological sorting of acyclic FSTs
- `condense()` - Condense strongly connected components using Tarjan's algorithm
- `partition()` - Partition states into bisimulation equivalence classes

**Utility Algorithms**
- `arc_sort()` - Sort arcs by input or output label
- `arc_sum()` - Sum arc weights between duplicate transitions
- `arc_unique()` - Remove duplicate arcs
- `isomorphic()` - Test structural isomorphism between FSTs
- `intersect()` - Intersection for acceptor FSTs
- `difference()` - Set difference for acceptor FSTs
- `replace()` - Replace labels with sub-FSTs

#### I/O and Serialization

- OpenFST binary format reading and writing
- Text format for human-readable FSTs
- Serde-based serialization (feature-gated with `serde`)
- Binary format with bincode (feature-gated with `serde`)

#### Properties System

- Comprehensive FST property detection (acceptor, deterministic, acyclic, etc.)
- Automatic property computation and caching
- Property preservation tracking through operations
- Properties used for algorithm selection and optimization

#### Examples

- `edit_distance` - Levenshtein distance with configurable operation costs
- `spell_checking` - Spell checker with correction suggestions
- `morphological_analyzer` - Two-level morphology for word analysis
- `phonological_rules` - Phonological rule application
- `pronunciation_lexicon` - Grapheme-to-phoneme conversion
- `number_date_normalizer` - Text normalization for numbers and dates
- `transliteration` - Cross-script transliteration
- `string_alignment` - Sequence alignment with FSTs

#### Features

- `parallel` (default) - Rayon-based parallel processing for large FSTs
- `serde` (default) - Serialization support via serde and bincode

#### Performance

- Zero-copy arc iteration for minimal allocations
- Cache-friendly data structures optimized for modern CPUs
- Optional parallelization for compute-intensive algorithms
- Multiple FST representations for different use cases
- Automatic algorithm selection based on FST properties

#### Development

- Comprehensive benchmark suite covering all major operations
- Property-based testing with proptest
- Strict clippy configuration for code quality
- Minimum Supported Rust Version (MSRV): 1.85.0
- Cross-platform CI testing (Linux, macOS, Windows)
- Multi-version Rust testing (stable, beta, nightly)

#### Documentation

- Complete API documentation with rustdoc
- Complexity analysis for all algorithms
- Mathematical foundations and algorithm descriptions
- Runnable examples in all public API documentation
- Contributing guidelines and development workflow
- Citation format for academic use

### Notes

- State and label IDs are 32-bit unsigned integers
- Pure Rust implementation with no unsafe code in public APIs
- OpenFST file format compatibility for easy migration
- Apache 2.0 license

[0.3.0]: https://github.com/aaronstevenwhite/arcweight/releases/tag/v0.3.0
[0.2.0]: https://github.com/aaronstevenwhite/arcweight/releases/tag/v0.2.0
[0.1.0]: https://github.com/aaronstevenwhite/arcweight/releases/tag/v0.1.0
