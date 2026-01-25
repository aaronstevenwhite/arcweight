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

### VectorFst

Main FST type for construction and manipulation.

#### Methods

- `add_state() -> int`: Add a new state, returns state ID
- `set_start(state: int)`: Set the start state
- `start() -> Optional[int]`: Get the start state
- `add_arc(from_state, ilabel, olabel, weight, to_state)`: Add an arc
- `set_final(state, weight)`: Set a state as final with weight
- `is_final(state) -> bool`: Check if a state is final
- `num_states() -> int`: Get number of states
- `num_arcs(state) -> int`: Get number of arcs from a state

### Algorithms

- `compose(fst1, fst2) -> VectorFst`: Compose two FSTs
- `minimize(fst) -> VectorFst`: Minimize an FST
- `determinize(fst) -> VectorFst`: Determinize an FST
- `union(fst1, fst2) -> VectorFst`: Union of two FSTs
- `concat(fst1, fst2) -> VectorFst`: Concatenate two FSTs
- `reverse(fst) -> VectorFst`: Reverse an FST
- `shortest_path(fst) -> VectorFst`: Find shortest path

### SymbolTable

Manage symbol-to-label mappings.

- `add_symbol(symbol: str) -> int`: Add a symbol, returns ID
- `find_id(symbol: str) -> Optional[int]`: Find ID for symbol
- `find(id: int) -> Optional[str]`: Find symbol for ID

## Examples

See the `examples/` directory for more complete examples.
