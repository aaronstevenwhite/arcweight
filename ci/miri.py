"""Runs the unit tests of every module with `unsafe` code under Miri, in both aliasing models.

Usage: ``python3 ci/miri.py --target TRIPLE`` from the repository root, with a nightly
toolchain that has the `miri` and `rust-src` components, ``cargo +nightly miri setup
--target TRIPLE`` run, and cargo-nextest installed (`just miri` and the CI `miri` job).
TRIPLE is an x86_64 target of the host's operating system (``x86_64-apple-darwin`` on
macOS, ``x86_64-unknown-linux-gnu`` on Linux): the SIMD code is x86_64 only, so a run for
an arm64 host's own target would skip it, and the host's C compiler builds the C
dependencies for its own operating system.

Three runs, each of which must succeed:

1. Tree Borrows (``-Zmiri-tree-borrows``): every test passes.
2. Stacked Borrows (Miri's default model): every test passes except the tests listed in
   ``ci/miri-stacked-borrows-known.txt``.
3. Stacked Borrows, each listed test alone: it fails, and its output names the known
   finding (the Stacked Borrows message and the rkyv source line the list gives). A listed
   test that passes, or that fails for another reason, fails this script, so the list
   cannot hide a new finding and is noticed when the upstream code changes.

The list holds the Stacked Borrows violation in rkyv's derived ``ArchivedOption`` check
(``rkyv/src/option.rs``), reproduced without ArcWeight; every test passes under Tree
Borrows.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KNOWN = ROOT / "ci" / "miri-stacked-borrows-known.txt"
# the modules that contain `unsafe`; `main` refuses to run when the source disagrees
MODULES = (
    "optimization::simd_ops",
    "fst::csr_fst",
    "fst::concurrent_fst::directory",
    "fst::held",
    "io::rkyv_format",
)
STRICT = "-Zmiri-strict-provenance"
STACKED_BORROWS = "tag does not exist in the borrow stack"


def known() -> dict[str, str]:
    """Reads the list of tests with a known Stacked Borrows finding.

    Returns
    -------
    dict[str, str]
        Full test name to the source location (``crate-version/path:line``) the finding
        must name.

    Raises
    ------
    SystemExit
        If a line is not ``test<TAB>location``.
    """
    tests = {}
    for line in KNOWN.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 2:
            raise SystemExit(f"{KNOWN.name}: expected `test<TAB>location`, got {line!r}")
        tests[fields[0]] = fields[1]
    return tests


def miri(target: str, flags: str, expression: str) -> subprocess.CompletedProcess[str]:
    """Runs the library's unit tests that match a nextest filter under Miri.

    Parameters
    ----------
    target : str
        The x86_64 target triple Miri interprets the tests for.
    flags : str
        ``MIRIFLAGS`` for the run.
    expression : str
        The nextest filter expression.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The finished run, with standard output and error combined in ``stdout``.
    """
    env = dict(os.environ, MIRIFLAGS=flags, RUSTFLAGS="")
    command = [
        "cargo", "+nightly", "miri", "nextest", "run", "-p", "arcweight", "--lib",
        "--all-features", "--locked", "--target", target, "--no-tests=fail", "-E", expression,
    ]
    print("$ MIRIFLAGS=" + repr(flags), " ".join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout, flush=True)
    return result


def unsafe_modules() -> set[str]:
    """Finds the library modules whose source contains `unsafe`.

    Returns
    -------
    set[str]
        Module paths relative to the crate root, such as ``fst::csr_fst``.
    """
    found = set()
    for path in (ROOT / "src").rglob("*.rs"):
        if re.search(r"\bunsafe\b", re.sub(r"//.*", "", path.read_text(encoding="utf-8"))):
            parts = path.relative_to(ROOT / "src").with_suffix("").parts
            parts = parts[:-1] if parts[-1] == "mod" else parts
            found.add("::".join(parts))
    return found


def finding(output: str, location: str) -> bool:
    """Tells whether Miri's output reports the known Stacked Borrows finding at a location.

    Parameters
    ----------
    output : str
        The output of a Miri run.
    location : str
        The source location (``crate-version/path:line:column``) the report must point to.

    Returns
    -------
    bool
        Whether an undefined-behaviour report with the Stacked Borrows message has that
        location as its primary span (the ``-->`` line right after the message), not merely
        as a frame of its backtrace.
    """
    pattern = (
        r"error: Undefined Behavior: [^\n]*" + re.escape(STACKED_BORROWS)
        + r"[^\n]*\n\s*--> \S*" + re.escape(location) + r"\b"
    )
    return re.search(pattern, output) is not None


def main() -> int:
    if __doc__ is None:
        raise SystemExit("miri.py needs its docstring (run without -OO)")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", required=True, help="the x86_64 target triple of the host's operating system")
    target = parser.parse_args().target
    if not target.startswith("x86_64-"):
        raise SystemExit(f"--target {target}: the SIMD code is x86_64 only; give an x86_64 target")
    if unsafe_modules() != set(MODULES):
        raise SystemExit(f"MODULES {sorted(MODULES)} differ from the modules with `unsafe` code {sorted(unsafe_modules())}")
    tests = known()
    # Also exercise the public ConcurrentFst operations that use its unsafe directory.
    tested_modules = (*MODULES, "fst::concurrent_fst::tests")
    modules = "test(/^(" + "|".join(re.escape(m) for m in tested_modules) + ")::/)"
    problems = []
    if miri(target, f"{STRICT} -Zmiri-tree-borrows", modules).returncode != 0:
        problems.append("Tree Borrows: a test failed")
    excluded = " | ".join(f"test(={name})" for name in tests)
    expression = f"{modules} - ({excluded})" if tests else modules
    if miri(target, STRICT, expression).returncode != 0:
        problems.append("Stacked Borrows: a test outside the known list failed")
    for name, location in tests.items():
        result = miri(target, STRICT, f"test(={name})")
        if result.returncode == 0:
            problems.append(f"Stacked Borrows: {name} passed; remove it from {KNOWN.name}")
        elif not finding(result.stdout, location):
            problems.append(f"Stacked Borrows: {name} failed without the known finding at {location}")
    for problem in problems:
        print(problem)
    if problems:
        return 1
    print(f"Miri: every test passes under Tree Borrows; under Stacked Borrows every test passes "
          f"but the {len(tests)} known at {', '.join(sorted(set(tests.values())))}, each failing there.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
