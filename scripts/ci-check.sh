#!/bin/bash
# CI simulation script to catch issues locally before pushing
# This script runs the same checks as our GitHub CI

set -e  # Exit on any error

echo "🔍 Running CI simulation checks..."

echo ""
echo "📋 1. Running tests (all features)..."
cargo test --workspace --all-features --verbose

echo ""
echo "📋 2. Running tests (no default features)..."
cargo test --workspace --no-default-features --verbose

echo ""
echo "📋 3. Running tests (parallel only)..."
cargo test --workspace --no-default-features --features parallel --verbose

echo ""
echo "📋 4. Running tests (serde only)..."
cargo test --workspace --no-default-features --features serde --verbose

echo ""
echo "📋 5. Running Clippy (all features)..."
cargo clippy --workspace --all-features --all-targets -- -D warnings

echo ""
echo "📋 6. Running Clippy (no default features)..."
cargo clippy --workspace --no-default-features --all-targets -- -D warnings

echo ""
echo "📋 7. Checking code formatting..."
cargo fmt --all -- --check

echo ""
echo "📋 8. Building documentation..."
cargo doc --workspace --all-features --no-deps --document-private-items

echo ""
echo "📋 9. Compiling benchmarks..."
cargo bench --workspace --no-run --verbose

echo ""
echo "📋 10. Running examples..."
cargo run --example edit_distance
cargo run --example string_alignment
cargo run --example morphological_analyzer
cargo run --example phonological_rules
cargo run --example pronunciation_lexicon
cargo run --example transliteration
cargo run --example number_date_normalizer
cargo run --example spell_checking

echo ""
echo "📋 11. Installing Python development dependencies..."
if ! command -v python3 &> /dev/null; then
    echo "❌ ERROR: python3 not found. Please install Python 3.8 or later."
    exit 1
fi

# Install Python dev dependencies from pyproject.toml [project.optional-dependencies.dev]
# These are: pytest>=7.0.0, maturin>=1.0,<2.0
pip install "pytest>=7.0.0" "maturin>=1.0,<2.0" || {
    echo "❌ ERROR: Failed to install Python development dependencies"
    echo "   Required packages (from pyproject.toml): pytest>=7.0.0, maturin>=1.0,<2.0"
    exit 1
}
echo "✅ Python development dependencies installed"

echo ""
echo "📋 12. Building and installing Python bindings..."
if ! command -v maturin &> /dev/null; then
    echo "❌ ERROR: maturin not found after installing dev dependencies"
    exit 1
fi

# Use maturin develop for local development (builds and installs in one step)
maturin develop --release --manifest-path pyo3-bindings/Cargo.toml || {
    echo "❌ ERROR: Failed to build and install Python bindings"
    exit 1
}
echo "✅ Python bindings built and installed successfully"

echo ""
echo "📋 13. Running Python tests..."
if ! command -v pytest &> /dev/null; then
    echo "❌ ERROR: pytest not found after installing dev dependencies"
    exit 1
fi

python -m pytest tests/python/ -v || {
    echo "❌ ERROR: Python tests failed"
    exit 1
}
echo "✅ Python tests passed"

echo ""
echo "✅ All CI checks passed! Safe to push to GitHub."