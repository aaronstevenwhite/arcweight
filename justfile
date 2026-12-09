# Developer entry point: `just <recipe>`; `just` lists the recipes.
#
# Every recipe runs the same command as the CI job of the same name, so a green
# `just ci` predicts a green CI run (CI adds other platforms, MSRV toolchains and
# services it can reach). Requires: just, cargo-nextest, cargo-hack, cargo-deny,
# cargo-llvm-cov, typos, taplo, and uv for the Python recipes (versions in
# CONTRIBUTING.md, "Tool versions").

set shell := ["bash", "-euo", "pipefail", "-c"]

python := "3.14"
venv := ".venv"

# pyo3's build script and the scripts in ci/ need CPython 3.11 or later (the floor of the
# stable ABI the extension is built for; ci/ reads TOML with tomllib). pyo3 takes
# PYO3_PYTHON, then the active virtual or conda environment, then the first `python3` on
# PATH, any of which may be older. So the recipes run ci/ under the CPython of `python`
# through uv, which installs it when it is missing, and set PYO3_PYTHON to that
# interpreter unless it is already set.
ci_python := "uv run --no-project --quiet --python " + python
# the x86_64 target the AVX-512 compile check builds for
x86_target := if os() == "macos" { "x86_64-apple-darwin" } else { "x86_64-unknown-linux-gnu" }
pyo3_python := "PYO3_PYTHON=\"${PYO3_PYTHON:-$(" + ci_python + " python -c 'import sys; print(sys.executable)')}\""

# List the recipes.
default:
    @just --list

# Every check, in the order CI runs them (the 19 steps of the former scripts/ci-check.sh
# map onto these recipes; see CONTRIBUTING.md).
ci: fmt lint check test doc examples msrv deny python test-markers

# Formatting, spelling, TOML formatting.
fmt:
    cargo fmt --all --check
    typos
    taplo fmt --check

# Apply formatting.
fmt-fix:
    cargo fmt --all
    taplo fmt

# Clippy with all features and with no default features, warnings denied.
lint:
    {{ pyo3_python }} RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets --all-features --locked
    RUSTFLAGS="-D warnings" cargo clippy -p arcweight --all-targets --no-default-features --locked

# Every feature combination (without gpu), gpu alone, everything with all targets, the
# AVX-512 code (compiled only when the target enables `avx512f`; the x86_64 target of this
# operating system, whose C compiler builds the C dependencies), and the Python extension
# with mimalloc as its allocator.
check:
    RUSTFLAGS="-D warnings" cargo hack check -p arcweight --feature-powerset --exclude-features gpu --locked
    RUSTFLAGS="-D warnings" cargo check -p arcweight --no-default-features --features gpu --locked
    RUSTFLAGS="-D warnings" cargo check -p arcweight --all-features --all-targets --locked
    rustup target add {{ x86_target }}
    RUSTFLAGS="-D warnings -C target-feature=+avx512f,+avx512vl,+avx2,+fma" cargo check -p arcweight --all-features --lib --tests --locked --target {{ x86_target }}
    {{ pyo3_python }} RUSTFLAGS="-D warnings" cargo check -p arcweight-python --features fast-alloc --locked

# The test suite with default, all, and no default features, then the doctests. The
# benchmark targets are compiled here but run by `just bench` and the CodSpeed job: run
# as tests in the debug profile, the suite needs more than 4 GB.
test:
    cargo nextest run -p arcweight --all-targets --locked -E 'not kind(bench)'
    cargo nextest run -p arcweight --all-targets --all-features --locked -E 'not kind(bench)'
    cargo nextest run -p arcweight --all-targets --no-default-features --locked -E 'not kind(bench)'
    cargo test -p arcweight --doc --all-features --locked

# Tests with each feature on its own (the parallel-only and serde-only steps of 0.3.0).
test-each-feature:
    cargo hack nextest run -p arcweight --each-feature --exclude-features gpu --locked

# Documentation with warnings denied, as docs.rs builds it and under each feature set a
# dependent can choose (default, none, each feature alone), and the README check.
doc:
    RUSTDOCFLAGS="-D warnings --cfg docsrs" cargo +nightly doc -p arcweight --all-features --no-deps
    RUSTDOCFLAGS="-D warnings" cargo hack doc -p arcweight --each-feature --no-deps --locked
    RUSTDOCFLAGS="-D warnings" cargo doc -p arcweight-python --no-deps --locked
    cargo rdme install-rust-toolchain-for-intralinks
    cargo rdme --check

# Compile the benchmarks; `just bench` runs them.
bench-build:
    cargo bench --bench suite --all-features --no-run --locked

# Run the benchmark suite (wall clock). Pass a filter: `just bench compose/`.
bench filter="":
    cargo bench --bench suite --all-features --locked -- {{ filter }}

# Run every example that builds with the default features (`gpu_report` needs `gpu`; CI
# runs it in the `gpu-metal` job).
examples:
    for example in $(cargo metadata --no-deps --format-version 1 --locked | {{ ci_python }} ci/examples.py); do cargo run --locked --quiet --example "$example" > /dev/null; done

# Check the library with the minimum supported Rust version.
msrv:
    cargo hack check -p arcweight --rust-version --each-feature --locked

# Advisories, licenses, banned and duplicate crates, sources.
deny:
    cargo deny check

# Dependencies with newer releases (compatible and incompatible).
outdated:
    cargo update --dry-run --verbose

# Line coverage, and the coverage floor of ci/coverage-floor.toml. The CI job's commands,
# with the test run and the lcov report as two steps: on macOS a target directory on a FAT
# or exFAT volume gets an AppleDouble `._` file beside every profile, which llvm-profdata
# cannot read, so it refuses the whole merge; they are removed before the reports.
coverage:
    rustup component add llvm-tools
    cargo llvm-cov nextest -p arcweight --all-features --locked --profile ci --no-report
    find "${CARGO_LLVM_COV_TARGET_DIR:-${CARGO_TARGET_DIR:-target}/llvm-cov-target}" -maxdepth 1 -name '._*.profraw' -delete
    cargo llvm-cov report -p arcweight --lcov --output-path lcov.info
    cargo llvm-cov report -p arcweight --json --summary-only --output-path coverage-summary.json
    {{ ci_python }} ci/check_coverage_floor.py coverage-summary.json

# Miri over the unit tests of the modules with unsafe code, with strict provenance, under
# Tree Borrows and Stacked Borrows (ci/miri.py). Under Stacked Borrows the tests pinned by
# name in ci/miri-stacked-borrows-known.txt must fail at the Stacked Borrows violation in
# rkyv's derived `ArchivedOption` check (reproduced without ArcWeight; passes under Tree
# Borrows); every other test must pass.
miri:
    rustup component add miri rust-src --toolchain nightly
    cargo +nightly miri setup --target {{ x86_target }}
    {{ ci_python }} ci/miri.py --target {{ x86_target }}

# Mutation testing of the algorithm modules (slow; CI runs it weekly).
mutants:
    cargo mutants -p arcweight --in-place --no-shuffle -f 'src/algorithms/**/*.rs'

# Create the Python environment, build the extension, run the Python suite, stubtest.
python:
    uv venv -q --allow-existing -p {{ python }} {{ venv }}
    VIRTUAL_ENV={{ venv }} uv pip install -q maturin --group python/pyproject.toml:test
    cd python && VIRTUAL_ENV=../{{ venv }} ../{{ venv }}/bin/maturin develop --uv
    cd python && ../{{ venv }}/bin/python -m pytest
    cd python && ../{{ venv }}/bin/python -m mypy.stubtest arcweight --allowlist stubtest-allowlist.txt

# Build release wheels and the sdist into dist/ (what the release workflow uploads).
wheels:
    uv venv -q --allow-existing -p {{ python }} {{ venv }}
    VIRTUAL_ENV={{ venv }} uv pip install -q "maturin>=1.16,<2"
    cd python && ../{{ venv }}/bin/maturin build --release --locked -i ../{{ venv }}/bin/python --out ../dist
    cd python && ../{{ venv }}/bin/maturin sdist --out ../dist

# No test is ignored or skipped without a linked reason; every 0.3.0 capability is mapped.
test-markers:
    {{ ci_python }} ci/check_test_markers.py
    {{ ci_python }} ci/check_capability_map.py

# Lint the workflows.
workflows:
    actionlint

# Prepare a release: a changelog draft from history in changelog-draft.md, to be merged by
# hand into the [Unreleased] section of CHANGELOG.md (see PUBLISHING.md).
release-prepare version:
    git cliff --unreleased --tag v{{ version }} --output changelog-draft.md
    @echo "Merge changelog-draft.md into CHANGELOG.md as the [{{ version }}] section, delete the draft, commit, then run: cargo release {{ version }} --execute"

# Regenerate the migration guide from the capability maps in docs/capability-map/.
migration-guide:
    {{ ci_python }} ci/migration_guide.py > docs/migration-0.4.md

# Re-import a capability map kept as a Markdown list (kind: rust or python), then
# regenerate the migration guide and check the maps.
import-capability-map kind map:
    {{ ci_python }} ci/import_capability_map.py {{ kind }} {{ map }}
    {{ ci_python }} ci/migration_guide.py > docs/migration-0.4.md
    {{ ci_python }} ci/check_capability_map.py
