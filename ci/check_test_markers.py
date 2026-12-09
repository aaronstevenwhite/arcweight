"""Fails when a test is ignored, skipped, or marked as an expected failure without a
linked reason.

A linked reason is a reason string that contains a URL or a reference of the form
``#123`` (a GitHub issue or pull request) or ``KW-<n>`` (an entry under "For the kernel
worker" in the tooling progress log, kept in ``ci/known-failures.md``).

Rust
    ``#[ignore]`` is refused; ``#[ignore = "reason"]`` must carry a link.
Python
    ``pytest.mark.skip``, ``pytest.mark.skipif``, ``pytest.mark.xfail``,
    ``pytest.skip(...)`` and ``pytest.xfail(...)`` must carry a ``reason`` with a link.
    ``pytest.importorskip`` is refused: a missing test dependency is an error.

Usage: ``python3 ci/check_test_markers.py`` from the repository root. Exit status 1 lists
every offending line.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUST_DIRS = ["src", "tests", "benches", "examples", "python/src"]
PYTHON_DIRS = ["python/tests", "python/arcweight"]

LINK = re.compile(r"https?://\S+|#\d+\b|\bKW-\d+\b")
RUST_IGNORE = re.compile(r"#\[\s*ignore\s*(?P<rest>[^\]]*)\]")
PY_MARKER = re.compile(
    r"pytest\.(?:mark\.)?(?P<kind>skipif|skip|xfail|importorskip)\b(?P<rest>.*)"
)


def check_rust(path: Path) -> list[str]:
    problems = []
    for number, line in enumerate((ROOT / path).read_text(encoding="utf-8").splitlines(), 1):
        match = RUST_IGNORE.search(line)
        if match is None:
            continue
        rest = match.group("rest").strip()
        if not rest.startswith("="):
            problems.append(f"{path}:{number}: #[ignore] without a reason")
        elif not LINK.search(rest):
            problems.append(f"{path}:{number}: #[ignore] reason has no link: {rest}")
    return problems


def check_python(path: Path) -> list[str]:
    problems = []
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        match = PY_MARKER.search(line)
        if match is None:
            continue
        kind = match.group("kind")
        if kind == "importorskip":
            problems.append(f"{path}:{number}: pytest.importorskip hides a missing dependency")
            continue
        # a marker's arguments may continue over the next few lines
        window = " ".join(lines[number - 1 : number + 4])
        if not LINK.search(window):
            problems.append(f"{path}:{number}: pytest {kind} without a linked reason")
    return problems


def main() -> int:
    problems: list[str] = []
    for directory in RUST_DIRS:
        for path in sorted((ROOT / directory).rglob("*.rs")):
            problems += check_rust(path.relative_to(ROOT))
    for directory in PYTHON_DIRS:
        base = ROOT / directory
        for path in sorted(base.rglob("*.py")) if base.exists() else []:
            problems += check_python(path.relative_to(ROOT))
    for problem in problems:
        print(problem)
    if problems:
        print(f"\n{len(problems)} test(s) disabled without a linked reason.")
        return 1
    print("No test is ignored, skipped, or expected to fail without a linked reason.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
