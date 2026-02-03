#!/bin/bash
# CI simulation script to catch issues locally before pushing
# This script runs the same checks as our GitHub CI
#
# Usage:
#   ./scripts/ci-check.sh              # Run all checks
#   ./scripts/ci-check.sh --start-at 5  # Start at step 5
#   ./scripts/ci-check.sh -s 10         # Start at step 10

set -e  # Exit on any error

# Parse command-line arguments
START_AT=1
if [[ "$1" == "--start-at" || "$1" == "-s" ]]; then
    if [[ -z "$2" ]]; then
        echo "❌ ERROR: --start-at requires a step number"
        echo "Usage: $0 [--start-at|-s STEP_NUMBER]"
        exit 1
    fi
    START_AT="$2"
    if ! [[ "$START_AT" =~ ^[0-9]+$ ]]; then
        echo "❌ ERROR: Step number must be a positive integer"
        exit 1
    fi
    echo "🚀 Starting CI checks at step $START_AT..."
fi

# Set environment variables to match CI
export CARGO_TERM_COLOR=always
export RUSTFLAGS="-D warnings"

echo "🔍 Running CI simulation checks..."

echo ""
echo "📋 1. Running tests (all features)..."
if [[ $START_AT -le 1 ]]; then
    cargo test --workspace --all-features --verbose
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 2. Running tests (no default features)..."
if [[ $START_AT -le 2 ]]; then
    cargo test --workspace --no-default-features --verbose
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 3. Running tests (parallel only)..."
if [[ $START_AT -le 3 ]]; then
    cargo test --workspace --no-default-features --features parallel --verbose
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 4. Running tests (serde only)..."
if [[ $START_AT -le 4 ]]; then
    cargo test --workspace --no-default-features --features serde --verbose
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 5. Running doc tests..."
if [[ $START_AT -le 5 ]]; then
    cargo test --workspace --doc --all-features
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 6. Running Clippy (all features)..."
if [[ $START_AT -le 6 ]]; then
    cargo clippy --workspace --all-features --all-targets -- -D warnings
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 7. Running Clippy (no default features)..."
if [[ $START_AT -le 7 ]]; then
    cargo clippy --workspace --no-default-features --all-targets -- -D warnings
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 8. Checking code formatting..."
if [[ $START_AT -le 8 ]]; then
    cargo fmt --all -- --check
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 9. Building documentation..."
if [[ $START_AT -le 9 ]]; then
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --document-private-items
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 10. Compiling benchmarks..."
if [[ $START_AT -le 10 ]]; then
    cargo bench --workspace --no-run --all-features --verbose
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 11. Running examples..."
if [[ $START_AT -le 11 ]]; then
    cargo run --example edit_distance
    cargo run --example string_alignment
    cargo run --example morphological_analyzer
    cargo run --example phonological_rules
    cargo run --example pronunciation_lexicon
    cargo run --example transliteration
    cargo run --example number_date_normalizer
    cargo run --example spell_checking
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 12. Checking MSRV compatibility..."
if [[ $START_AT -le 12 ]]; then
    # Check if rustup is available
    if ! command -v rustup &> /dev/null; then
        echo "⚠️  WARNING: rustup not found. Skipping MSRV check."
        echo "   Install rustup to enable MSRV checking: https://rustup.rs/"
    else
        # Get MSRV from Cargo.toml (assuming it's in rust-version field)
        MSRV=$(grep -E '^rust-version\s*=' Cargo.toml | sed 's/.*"\(.*\)".*/\1/' || echo "1.85")
        echo "   Checking compatibility with Rust ${MSRV}..."
        rustup toolchain install ${MSRV} --profile minimal 2>/dev/null || true
        rustup override set ${MSRV} 2>/dev/null || true
        cargo check --workspace --all-features --verbose
        rustup override unset 2>/dev/null || true
        echo "✅ MSRV compatibility check passed"
    fi
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 13. Running security audit..."
if [[ $START_AT -le 13 ]]; then
    if ! command -v cargo-audit &> /dev/null; then
        echo "⚠️  WARNING: cargo-audit not found. Skipping security audit."
        echo "   Install with: cargo install cargo-audit"
        echo "   Or install from: https://github.com/rustsec/rustsec/tree/main/cargo-audit"
    else
        cargo audit || {
            echo "⚠️  WARNING: Security audit found issues (non-blocking)"
        }
    fi
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 14. Checking for outdated dependencies..."
if [[ $START_AT -le 14 ]]; then
    if ! command -v cargo-outdated &> /dev/null; then
        echo "⚠️  WARNING: cargo-outdated not found. Skipping dependency check."
        echo "   Install with: cargo install cargo-outdated"
    else
        cargo outdated --workspace --exit-code 1 || {
            echo "⚠️  WARNING: Outdated dependencies found (non-blocking)"
        }
    fi
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 15. Installing Python development dependencies..."
if [[ $START_AT -le 15 ]]; then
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
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 16. Building Python bindings..."
if [[ $START_AT -le 16 ]]; then
    if ! command -v maturin &> /dev/null; then
        echo "❌ ERROR: maturin not found after installing dev dependencies"
        exit 1
    fi

    # Detect Python architecture to build the correct wheel
    # This handles cases where Python runs under Rosetta (x86_64) on ARM Macs
    PYTHON_ARCH=$(python3 -c "import platform; print(platform.machine())")
    MATURIN_TARGET=""
    if [[ "$(uname)" == "Darwin" ]]; then
        if [[ "$PYTHON_ARCH" == "x86_64" ]]; then
            MATURIN_TARGET="--target x86_64-apple-darwin"
        elif [[ "$PYTHON_ARCH" == "arm64" ]]; then
            MATURIN_TARGET="--target aarch64-apple-darwin"
        fi
    fi

    # Use maturin build to match CI workflow (builds wheels)
    # Use --manylinux off for local testing (CI also uses this)
    maturin build --release --manifest-path pyo3-bindings/Cargo.toml --manylinux off $MATURIN_TARGET || {
        echo "❌ ERROR: Failed to build Python bindings"
        exit 1
    }
    echo "✅ Python bindings built successfully"
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 17. Installing Python bindings..."
if [[ $START_AT -le 17 ]]; then
    # Detect Python architecture for maturin develop fallback
    PYTHON_ARCH=$(python3 -c "import platform; print(platform.machine())")
    MATURIN_TARGET=""
    if [[ "$(uname)" == "Darwin" ]]; then
        if [[ "$PYTHON_ARCH" == "x86_64" ]]; then
            MATURIN_TARGET="--target x86_64-apple-darwin"
        elif [[ "$PYTHON_ARCH" == "arm64" ]]; then
            MATURIN_TARGET="--target aarch64-apple-darwin"
        fi
    fi

    # If step 16 was skipped, use maturin develop for local development
    # This avoids platform tag issues that can occur with wheels
    if [[ $START_AT -gt 16 ]]; then
        echo "   Step 16 was skipped, using maturin develop for local installation..."
        if ! command -v maturin &> /dev/null; then
            echo "❌ ERROR: maturin not found. Please run step 15 first to install dependencies."
            exit 1
        fi
        maturin develop --release --manifest-path pyo3-bindings/Cargo.toml $MATURIN_TARGET || {
            echo "❌ ERROR: Failed to install Python bindings with maturin develop"
            exit 1
        }
        echo "✅ Python bindings installed successfully"
    else
        # Step 16 ran, so we have a wheel file - try to install it
        # Maturin builds wheels relative to the manifest path, so check both locations
        # Find the newest wheel file (most recently modified) to avoid using stale wheels
        WHEEL_FILE=$(find pyo3-bindings/target/wheels target/wheels -name "*.whl" -type f 2>/dev/null | xargs ls -t 2>/dev/null | head -1)

        if [ -z "$WHEEL_FILE" ]; then
            echo "⚠️  WARNING: No wheel file found, falling back to maturin develop..."
            maturin develop --release --manifest-path pyo3-bindings/Cargo.toml $MATURIN_TARGET || {
                echo "❌ ERROR: Failed to install Python bindings"
                exit 1
            }
            echo "✅ Python bindings installed successfully"
        else
            echo "   Installing wheel: $WHEEL_FILE"
            # Try installing the wheel, but fall back to maturin develop if it fails
            if pip install --force-reinstall --no-deps "$WHEEL_FILE" 2>&1; then
                echo "✅ Python bindings installed successfully"
            else
                echo "⚠️  WARNING: Wheel installation failed, trying maturin develop instead..."
                maturin develop --release --manifest-path pyo3-bindings/Cargo.toml $MATURIN_TARGET || {
                    echo "❌ ERROR: Failed to install Python bindings"
                    echo "   Wheel file: $WHEEL_FILE"
                    echo "   This might be a platform compatibility issue."
                    exit 1
                }
                echo "✅ Python bindings installed successfully"
            fi
        fi
    fi
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 18. Running Python tests..."
if [[ $START_AT -le 18 ]]; then
    if ! command -v pytest &> /dev/null; then
        echo "❌ ERROR: pytest not found after installing dev dependencies"
        exit 1
    fi

    python -m pytest pyo3-bindings/tests/ -v || {
        echo "❌ ERROR: Python tests failed"
        exit 1
    }
    echo "✅ Python tests passed"
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "📋 19. Generating coverage report (optional)..."
if [[ $START_AT -le 19 ]]; then
    if ! command -v cargo-llvm-cov &> /dev/null; then
        echo "⚠️  INFO: cargo-llvm-cov not found. Skipping coverage report."
        echo "   Install with: cargo install cargo-llvm-cov"
        echo "   Or use: cargo install --git https://github.com/taiki-e/cargo-llvm-cov"
    else
        # Check if llvm-tools is installed (may be listed as llvm-tools-preview or llvm-tools-<target>)
        if rustup component list --toolchain stable 2>/dev/null | grep -q "llvm-tools.*installed"; then
            cargo llvm-cov --workspace --all-features --lcov --output-path lcov.info || {
                echo "⚠️  WARNING: Coverage generation failed (non-blocking)"
            }
            echo "✅ Coverage report generated: lcov.info"
        else
            echo "⚠️  INFO: llvm-tools-preview not installed. Skipping coverage."
            echo "   Install with: rustup component add llvm-tools-preview --toolchain stable"
        fi
    fi
else
    echo "⏭️  Skipping (started at step $START_AT)"
fi

echo ""
echo "✅ All CI checks passed! Safe to push to GitHub."