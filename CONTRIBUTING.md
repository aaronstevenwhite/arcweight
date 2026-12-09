# Contributing to ArcWeight

This document describes how the repository is organized, what CI checks, and how to run
the same checks locally.

## Repository layout

| path | contents |
|---|---|
| `src/` | the `arcweight` library crate |
| `tests/` | integration tests, the enumeration oracle (`tests/kernel/oracle.rs`), golden files |
| `examples/` | example programs (each runs in CI) |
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

The minimum supported Rust version (MSRV) is `rust-version` in `Cargo.toml` (1.85, the
floor of edition 2024). It is tested in CI with `cargo hack check --rust-version`. It is
raised only in a minor release, and never above the stable release before the previous one.

The Python package supports CPython 3.11 and later (each version until its end of life);
one stable-ABI (`abi3`) wheel per platform serves every supported version.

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
| `just doc` | rustdoc as docs.rs builds it, warnings denied; README against the crate docs |
| `just examples` | every example program |
| `just msrv` | the library on the MSRV toolchain |
| `just deny` | advisories, licenses, sources (cargo-deny) |
| `just coverage` | line coverage and the coverage floor |
| `just miri` | Miri over the modules with `unsafe` code |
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
macOS and Windows, the `gpu` feature on a software Vulkan adapter, documentation and the
README check, MSRV, minimal dependency versions, Miri, coverage with a floor that only
rises (`ci/coverage-floor.toml`), the test-marker and capability-map checks, and the Python
package on CPython 3.11 to 3.15 on five platforms. `bench.yml` runs the benchmark suite
under CodSpeed on every pull request. `scheduled.yml` runs daily (advisories, newest
dependencies, the beta toolchain, links) and weekly (mutation testing).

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
