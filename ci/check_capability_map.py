"""Fails when a 0.3.0 capability row has no 0.4.0 mapping.

Reads the Python, feature and benchmark rows of the 0.3.0 capability baseline
(``ci/capability-baseline-python.txt``) and checks that ``docs/capability-map-python.md``
maps every one: a checked line ``- [x] <row>: <0.4.0 form>. Test: <test>``, whose
mapping does not say the row was removed.

Usage: ``python3 ci/check_capability_map.py`` from the repository root.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "ci" / "capability-baseline-python.txt"
MAP = ROOT / "docs" / "capability-map-python.md"


def main() -> int:
    rows = []
    for line in BASELINE.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            rows.append(line.split(" ", 1)[1])
    mapped: dict[str, str] = {}
    for line in MAP.read_text(encoding="utf-8").splitlines():
        m = re.match(r"- \[x\] (`[^`]+`): (.*)$", line)
        if m:
            mapped[m.group(1)] = m.group(2)
    problems = []
    for row in rows:
        mapping = mapped.get(row)
        if mapping is None:
            problems.append(f"{row}: no mapping")
        elif "Test:" not in mapping:
            problems.append(f"{row}: mapping names no test")
        elif re.search(r"\bremoved\b", mapping, re.IGNORECASE):
            problems.append(f"{row}: closed as removed")
    for problem in problems:
        print(problem)
    if problems:
        print(f"\n{len(problems)} of {len(rows)} capability rows are not mapped.")
        return 1
    print(f"All {len(rows)} capability rows are mapped to a 0.4.0 form and a test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
