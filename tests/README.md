# Test Organization

This directory contains all tests for ArcWeight, organized following industry-standard Rust practices.

## Directory Structure

```
tests/
├── *_tests.rs            # Integration test files (Rust convention)
├── *_integration.rs      # Integration tests for specific components
├── python/               # Python binding tests
│   ├── conftest.py       # Pytest fixtures
│   ├── test_basic.py     # Basic smoke tests
│   ├── test_fst.py       # FST type tests
│   ├── test_algorithms.py # Algorithm tests
│   ├── test_utils.py     # Utility tests
│   └── test_edge_cases.py # Edge case tests
├── README.md             # This file
└── TEST_SUMMARY.md       # Test coverage summary
```

## Test File Organization

**Note**: Rust's test discovery only works for files directly in `tests/`, not in subdirectories. Therefore, all integration test files are kept in the root `tests/` directory with descriptive names.

Integration test files follow a consistent naming convention:
- All files end with `_tests.rs` for consistency
- Files are organized by functionality using descriptive names
- Examples: `algorithms_tests.rs`, `fst_tests.rs`, `io_tests.rs`, `compose_lookahead_tests.rs`

## Test Types

### Unit Tests
Unit tests are located in source files (in `#[cfg(test)]` modules) and test individual functions and methods in isolation.

### Integration Tests
Integration tests are in `tests/*.rs` files and test how components work together. They verify complete workflows and cross-component interactions.

### Python Tests
Python tests in `tests/python/` verify the PyO3 bindings work correctly from Python.

## Test Types

### Unit Tests
Unit tests are located in the source files themselves (in `#[cfg(test)]` modules).
They test individual functions and methods in isolation.

### Integration Tests
Integration tests are in `tests/integration/` and test how components work together.
They verify complete workflows and cross-component interactions.

### Python Tests
Python tests in `tests/python/` verify the PyO3 bindings work correctly from Python.

## Running Tests

```bash
# Run all Rust tests
cargo test

# Run only unit tests (in source files)
cargo test --lib

# Run only integration tests
cargo test --test '*'

# Run Python tests
cd tests/python
pytest

# Run specific test file
cargo test --test path_iter_tests
```

## Test Coverage

- **Unit Tests**: Test individual functions and methods
- **Integration Tests**: Test component interactions
- **Python Tests**: Test Python API correctness
- **Edge Cases**: Test error conditions and boundary cases
