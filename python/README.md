# ArcWeight Python Bindings

Python bindings for the ArcWeight Rust library for weighted finite-state transducers.

## Installation

```bash
pip install arcweight
```

Or from source:

```bash
pip install -e .
```

## Quick Start

```python
import arcweight

# Create a new FST
fst = arcweight.VectorFst()

# Add states
s0 = fst.add_state()
s1 = fst.add_state()

# Set start state
fst.set_start(s0)

# Add an arc: from s0 to s1, input=1, output=1, weight=1.0
fst.add_arc(s0, 1, 1, 1.0, s1)

# Set final state
fst.set_final(s1, 0.5)

# Perform operations
minimized = arcweight.minimize(fst)
composed = arcweight.compose(fst1, fst2)
```

## API Reference

### FST Types

#### VectorFst

Main FST type for construction and manipulation.

**Methods:**
- `add_state() -> int`: Add a new state, returns state ID
- `set_start(state: int)`: Set the start state
- `start() -> Optional[int]`: Get the start state
- `add_arc(from_state, ilabel, olabel, weight, to_state)`: Add an arc
- `set_final(state, weight)`: Set a state as final with weight
- `is_final(state) -> bool`: Check if a state is final
- `num_states() -> int`: Get number of states
- `num_arcs(state) -> int`: Get number of arcs from a state
- `arcs(state) -> List[Arc]`: Get all arcs from a state
- `paths_iter() -> List[FstPath]`: Get all paths through the FST
- `compose(other: VectorFst) -> VectorFst`: Compose with another FST
- `minimize() -> VectorFst`: Minimize this FST
- `determinize() -> VectorFst`: Determinize this FST
- `properties() -> FstProperties`: Get FST properties

#### ConstFst

Immutable FST optimized for read-only operations.

**Methods:**
- `arcs(state) -> List[Arc]`: Get all arcs from a state
- `properties() -> FstProperties`: Get FST properties

#### FailureFst

FST with failure transitions for efficient matching.

**Methods:**
- `new(fst: VectorFst) -> FailureFst`: Create from a VectorFst

### Algorithms

#### Core Operations
- `compose(fst1, fst2) -> VectorFst`: Compose two FSTs
- `union(fst1, fst2) -> VectorFst`: Union of two FSTs
- `concat(fst1, fst2) -> VectorFst`: Concatenate two FSTs
- `intersect(fst1, fst2) -> VectorFst`: Intersection of two FSTs
- `difference(fst1, fst2) -> VectorFst`: Difference of two FSTs
- `reverse(fst) -> VectorFst`: Reverse an FST

#### Optimization Algorithms
- `minimize(fst) -> VectorFst`: Minimize an FST using Brzozowski's algorithm
- `minimize_hopcroft(fst) -> VectorFst`: Minimize using Hopcroft's O(n log n) algorithm
- `determinize(fst) -> VectorFst`: Determinize an FST
- `remove_epsilons(fst) -> VectorFst`: Remove epsilon transitions
- `connect(fst) -> VectorFst`: Remove non-accessible and non-coaccessible states
- `prune(fst, threshold=None) -> VectorFst`: Prune paths above weight threshold

#### Path Algorithms
- `shortest_path(fst, nshortest=None, unique=None) -> VectorFst`: Find k-shortest paths
- `shortest_path_single(fst) -> VectorFst`: Find single shortest path
- `shortest_distance(fst) -> List[float]`: Compute shortest distances from start
- `shortest_distance_acyclic(fst) -> List[float]`: O(V+E) shortest distances for DAGs
- `shortest_distance_acyclic_reverse(fst) -> List[float]`: Reverse shortest distances for DAGs
- `shortest_distance_auto(fst) -> List[float]`: Auto-select algorithm based on FST structure
- `is_acyclic(fst) -> bool`: Check if FST is acyclic
- `randgen(fst, n=None) -> VectorFst`: Generate random paths

#### Transformation Algorithms
- `project_input(fst) -> VectorFst`: Project to input labels
- `project_output(fst) -> VectorFst`: Project to output labels
- `synchronize(fst) -> VectorFst`: Synchronize transducer
- `push_weights(fst) -> VectorFst`: Push weights toward initial/final states
- `push_labels(fst) -> VectorFst`: Push labels through epsilon transitions
- `weight_convert(fst, converter_type=None) -> VectorFst`: Convert weight types

#### Utility Algorithms
- `state_sort(fst, sort_type=None) -> VectorFst`: Sort states by BFS/DFS/topological order
- `topsort(fst) -> VectorFst`: Topological sort
- `arc_sort(fst, sort_type=None) -> VectorFst`: Sort arcs by input/output label
- `arc_sum(fst) -> VectorFst`: Sum weights of duplicate arcs
- `arc_unique(fst) -> VectorFst`: Remove duplicate arcs

#### Advanced Algorithms
- `reweight(fst, potentials, reweight_type=None) -> VectorFst`: Reweight using potential function
- `condense(fst) -> VectorFst`: Condense strongly connected components
- `partition(fst) -> List[int]`: Partition states into equivalence classes
- `isomorphic(fst1, fst2) -> bool`: Test structural isomorphism
- `replace(root, rules_dict, max_depth=None) -> VectorFst`: Replace labels with sub-FSTs

#### Encoding/Decoding
- `encode(fst) -> Tuple[VectorFst, EncodeTable]`: Encode labels/weights
- `decode(fst, encode_table) -> VectorFst`: Decode labels/weights
- `decode_linear_fst(fst) -> FstPath`: Decode a linear FST to path
- `decode_linear_fst_input(fst) -> List[int]`: Decode input labels from linear FST
- `decode_linear_fst_output(fst) -> List[int]`: Decode output labels from linear FST

#### Specialized Composition
- `compose_with_lookahead(fst1, fst2) -> VectorFst`: Composition with lookahead filters
- `compose_bounded(fst1, fst2, max_states) -> VectorFst`: Bounded composition for streaming

#### Parallel Algorithms
- `compose_parallel(fst1, fst2) -> VectorFst`: Parallel composition with work-stealing
- `determinize_parallel(fst) -> VectorFst`: Parallel determinization
- `minimize_parallel(fst) -> VectorFst`: Parallel minimization
- `shortest_distance_parallel(fst) -> List[float]`: Parallel shortest distances

### Semiring Types

ArcWeight supports multiple semiring types for different use cases:

- `TropicalWeight(value)`: Min-plus semiring for shortest path problems
  - `TropicalWeight.infinity()`: Infinity value
  - `TropicalWeight.one()`: Multiplicative identity (0.0)
  - `TropicalWeight.zero()`: Additive identity (infinity)
  
- `BooleanWeight(value)`: Boolean semiring for recognition
- `LogWeight(value)`: Log semiring for probabilistic computations
- `ProbabilityWeight(value)`: Direct probability representation
- `RealWeight(value)`: Real-valued semiring
- `IntegerWeight(value)`: Integer semiring for counting
- `StringWeight(value)`: String concatenation semiring
- `MinWeight(value)`: Min semiring
- `MaxWeight(value)`: Max semiring

### Arc Types

#### Arc

Represents a transition in an FST.

**Methods:**
- `Arc(ilabel, olabel, weight, nextstate)`: Create a new arc
- `Arc.epsilon(weight, nextstate)`: Create an epsilon arc
- `ilabel() -> int`: Get input label
- `olabel() -> int`: Get output label
- `weight() -> float`: Get arc weight
- `nextstate() -> int`: Get destination state
- `is_epsilon() -> bool`: Check if both input and output are epsilon
- `is_epsilon_input() -> bool`: Check if input is epsilon
- `is_epsilon_output() -> bool`: Check if output is epsilon

### Utility Types

#### SymbolTable

Manage symbol-to-label mappings.

**Methods:**
- `add_symbol(symbol: str) -> int`: Add a symbol, returns ID
- `find_id(symbol: str) -> Optional[int]`: Find ID for symbol
- `find(id: int) -> Optional[str]`: Find symbol for ID
- `find_symbol(symbol: str) -> Optional[int]`: Alias for find_id
- `find_key(id: int) -> Optional[str]`: Alias for find
- `contains_symbol(symbol: str) -> bool`: Check if symbol exists
- `contains_key(id: int) -> bool`: Check if ID exists
- `len() -> int`: Get number of symbols
- `size() -> int`: Alias for len
- `clear()`: Clear all symbols
- `symbols() -> List[str]`: Get all symbols
- `keys() -> List[int]`: Get all IDs

#### FstPath

Represents a path through an FST.

**Methods:**
- `input_labels() -> List[int]`: Get input labels along path
- `output_labels() -> List[int]`: Get output labels along path
- `io_pairs() -> List[Tuple[int, int]]`: Get input/output pairs
- `states() -> List[int]`: Get states visited along path
- `weight() -> float`: Get path weight

#### Drawing Functions

- `draw_fst(fst, show_weights=None, show_state_ids=None, horizontal=None, input_symbols=None, output_symbols=None) -> str`: Draw FST to GraphViz DOT format
- `draw_fst_default(fst) -> str`: Draw FST with default configuration

### I/O Operations

#### File I/O

- `read_text(path: str) -> VectorFst`: Read FST from text format
- `write_text(fst, path: str)`: Write FST to text format
- `read_openfst(path: str) -> VectorFst`: Read FST from OpenFST binary format
- `write_openfst(fst, path: str)`: Write FST to OpenFST binary format

#### FST Archives (FAR)

- `open_far(path: str) -> FarReader`: Open an FST archive for reading
- `create_far(path: str) -> FarWriter`: Create a new FST archive for writing

#### FarReader

Read FSTs from an archive.

**Methods:**
- `list() -> List[str]`: List all FST names in archive
- `read(name: str) -> Optional[VectorFst]`: Read an FST by name

#### FarWriter

Write FSTs to an archive.

**Methods:**
- `add(name: str, fst: VectorFst)`: Add an FST to the archive
- `finish()`: Finalize and close the archive

## Examples

See the `examples/` directory for more complete examples.

## Version

The Python bindings version matches the Rust library version. Check the version with:

```python
import arcweight
print(arcweight.__version__)
```
