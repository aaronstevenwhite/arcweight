# Contributing to ArcWeight

This document describes how the repository is organized, what CI checks, and how to run
the same checks locally.

## Repository layout

| path | contents |
|---|---|
| `src/` | the `arcweight` library crate |
| `tests/` | integration tests, the enumeration oracle (`tests/kernel/oracle.rs`), golden files |
| `examples/` | example programs (each runs in CI, `gpu_report` on a macOS runner) |
| `benches/suite/` | the benchmark suite (one Criterion binary) and its seeded input generators |
| `python/` | the Python package: the `arcweight-python` crate (`src/`), the Python sources (`arcweight/`), the tests (`tests/`) |
| `bench-compare/` | the comparison with rustfst and OpenFst (outside the workspace) |
| `ci/` | scripts that CI runs (test markers, capability map, coverage floor, wheel smoke test) |
| `docs/` | capability map, test migration, benchmark results |

The repository is one Cargo workspace (`Cargo.toml` at the root); the version is written
once, in `[workspace.package]`.

## Toolchain

`rust-toolchain.toml` pins the stable toolchain that CI uses; `rustup` installs it on the
first `cargo` command. The pin is raised in a commit of its own, after fixing what the new
toolchain's lints report.

The minimum supported Rust version (MSRV) is `rust-version` in `Cargo.toml` (1.87, the
oldest Rust that builds the `gpu` feature's wgpu 31; edition 2024 needs 1.85). It is tested in CI with `cargo hack check --rust-version`. It is
raised only in a minor release, and never above the stable release before the previous one.

The Python package supports CPython 3.11 and later (each version until its end of life);
one stable-ABI (`abi3`) wheel per platform serves every supported version.

Building the extension crate `arcweight-python`, which `cargo clippy --workspace` and
`cargo build --workspace` include, runs pyo3's build script, and that needs CPython 3.11 or
later, the floor of the stable ABI the extension targets. pyo3 takes the interpreter named
by `PYO3_PYTHON`, then the active virtual or conda environment, then the first `python3` on
`PATH`. Where that interpreter is older (a conda base environment with CPython 3.9 is
common on macOS), the build fails with "cannot set a minimum Python version 3.11 higher than
the interpreter version". The `just` recipes set `PYO3_PYTHON` to the CPython that uv finds
or installs for the recipes' Python version (3.14) unless `PYO3_PYTHON` is already set, and
run the scripts in `ci/` (which read TOML with `tomllib`, new in 3.11) under the same
interpreter. Cargo commands run outside `just` need the same setting:

```sh
export PYO3_PYTHON="$(uv python find 3.14)"
```

## Running the checks

`just` lists the recipes in `justfile`; each runs the same command as the CI job of the
same name.

| recipe | what it checks |
|---|---|
| `just fmt` | rustfmt, typos, taplo |
| `just lint` | clippy with all features and with no default features, warnings denied |
| `just check` | every feature combination (`cargo hack`), the `gpu` feature, all targets |
| `just test` | nextest with default, all and no default features; doctests |
| `just test-each-feature` | the tests with each feature on its own |
| `just doc` | rustdoc as docs.rs builds it and under each feature set, and the Python extension's Rust docs, warnings denied; README against the crate docs |
| `just examples` | every example program whose required features are on by default |
| `just msrv` | the library on the MSRV toolchain |
| `just deny` | advisories, licenses, sources (cargo-deny) |
| `just coverage` | line coverage and the coverage floor |
| `just miri` | Miri over the modules with `unsafe` code, under Tree Borrows and Stacked Borrows (`ci/miri.py`) |
| `just mutants` | mutation testing of the algorithm modules (slow) |
| `just python` | builds the extension in `.venv`, runs the Python suite and stubtest |
| `just test-markers` | no test disabled without a linked reason; every 0.3.0 capability mapped |
| `just ci` | all of the above that CI runs on every pull request |

Tool versions used by CI: cargo-nextest 0.9.152, cargo-hack 0.6.47, cargo-deny 0.22.3,
cargo-llvm-cov 0.9.4, cargo-semver-checks 0.52.0, cargo-minimal-versions 0.1.40,
cargo-mutants 27.1.0, cargo-rdme 2.2.3, typos 1.53.0, taplo 0.10.0, maturin 1.16.0,
actionlint 1.7.12, git-cliff 2.14.2, cargo-release 1.1.7.

## What CI checks

Every pull request runs `.github/workflows/ci.yml`; the required check is **CI passed**.
It covers formatting, clippy, the feature powerset, tests on Linux (x86_64 and aarch64),
macOS and Windows, the `gpu` feature on a software Vulkan adapter, documentation under
each feature set and the README check, MSRV, minimal dependency versions, Miri under both
aliasing models, coverage with a floor that only
rises (`ci/coverage-floor.toml`), the test-marker and capability-map checks, and the Python
package on CPython 3.11 to 3.15 on five platforms. `bench.yml` runs the benchmark suite
under CodSpeed on every pull request. `scheduled.yml` runs daily (advisories, newest
dependencies, the beta toolchain, links) and weekly (mutation testing).

The GPU tests have run only on Metal (Apple silicon). The `gpu-metal` job runs them and the
`gpu_report` command on a macOS runner with `ARCWEIGHT_REQUIRE_GPU=1`; it is not required
until a run shows that the hosted runner exposes a Metal adapter. The browser (wasm) target
is not supported: the GPU code blocks on `pollster` and `poll(wait)`, which a browser's event
loop cannot do.

## Tests

A test checks a result against an expectation that does not come from the code under
test: the enumeration oracle, a value derived by hand with the derivation written in the
test, or a property that must hold by definition. A test that only checks that a call
returns, or compares the implementation with itself, does not count.

A test is never weakened to pass. A test that exposes a defect that cannot be fixed in the
same change is marked as an expected failure with a linked reason (an issue, or a `KW-n`
entry while the 0.4.0 revamp is in progress): `#[ignore = "<reason with link>"]` in Rust,
`@pytest.mark.xfail(strict=True, reason="<reason with link>")` in Python.
`ci/check_test_markers.py` fails CI on any other disabled test.

Property tests (proptest, Hypothesis) pin their case counts in the test.

### OpenFst checks

Some tests compare with OpenFst itself, through `pywrapfst`, the OpenFst wrapper that
pynini ships:

| where | what it checks | how it finds OpenFst |
|---|---|---|
| `tests/kernel/formats.rs`, `openfst_reads_files_and_archives_this_crate_writes` | OpenFst reads the files and FAR archives the crate writes | the interpreter in `ARCWEIGHT_PYNINI_PYTHON`, else `python3` |
| `python/tests/test_openfst_containers.py` | OpenFst reads the archives the Python package writes | `import pywrapfst` in the interpreter that runs pytest, which needs both pynini and `arcweight` |
| `bench-compare/openfst_bench.py` | OpenFst's results and timings in the comparison of `docs/benchmarks.md` | run with an interpreter that has pynini |
| `tests/golden/openfst_*.py` | write the golden files in `tests/golden/` | run with an interpreter that has pynini |

Without pynini the first two print a reason and skip; `ARCWEIGHT_REQUIRE_OPENFST=1` makes
a missing pynini a failure. CI installs pynini and sets the variable in one Rust test job
and one Python test job (Linux x86_64).

pynini 2.1.7 is on PyPI only as wheels for Linux x86_64 (CPython 3.9 to 3.14); conda-forge
builds it for Linux (x86_64, aarch64), macOS (x86_64, arm64) and Windows (x86_64). On Linux
x86_64, from PyPI:

```sh
uv venv -p 3.14 "$OPENFST_ENV" && uv pip install -p "$OPENFST_ENV" "pynini==2.1.7"
```

On macOS, and on the other platforms, from conda-forge:

```sh
conda create -y -p "$OPENFST_ENV" -c conda-forge --override-channels python=3.14 pynini=2.1.7
```

Here `OPENFST_ENV` is a directory outside the repository. Then the Rust checks, and the
Python checks against a wheel built by `just wheels` and installed into that environment
(`-P` keeps the source tree's `arcweight` directory, which has no compiled extension, off
the import path):

```sh
ARCWEIGHT_PYNINI_PYTHON="$OPENFST_ENV/bin/python" ARCWEIGHT_REQUIRE_OPENFST=1 \
    cargo nextest run -p arcweight --test kernel -E 'test(openfst)'
uv pip install -p "$OPENFST_ENV/bin/python" --no-deps dist/arcweight-*.whl
cd python && ARCWEIGHT_REQUIRE_OPENFST=1 "$OPENFST_ENV/bin/python" -P -m pytest \
    tests/test_openfst_containers.py tests/test_openfst_golden.py
```

## Documentation

Documentation follows `docs-voice` conventions: plain present-tense statements of what
the library does, no sales language, performance stated as a complexity bound or a
measured number with a link to the benchmark. Every public Rust item has a summary line,
the sections that apply (`# Examples`, `# Errors`, `# Panics`, `# Safety`) and examples
that run as doctests. Python docstrings are NumPy style with examples that run under
`tests/test_docstrings.py`.

## Changes and commits

- Commit messages are one sentence in the third person present, ending with a period:
  "Adds the epsilon-sequencing composition filter and makes it the default."
- Every user-visible change has an entry under `[Unreleased]` in `CHANGELOG.md`.
- No capability of a released version is removed. Merging duplicate entry points into one
  with options is fine; record the mapping in the capability map.

## Releases

Releases are made by the maintainer; see `PUBLISHING.md`.

## License

Contributions are licensed under the Apache License, Version 2.0.
