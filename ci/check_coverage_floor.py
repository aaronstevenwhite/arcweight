"""Enforces the line-coverage floor in ``ci/coverage-floor.toml``.

The floor only rises:

1. the measured line coverage of the ``arcweight`` crate must be at least the floor;
2. on a pull request (``BASE_REF`` set), the floor in the working tree must be at least the
   floor on the base branch, so a pull request cannot lower it;
3. when measured coverage exceeds the floor by more than one percentage point, the job
   prints the value to raise the floor to (it does not fail).

Usage: ``python3 ci/check_coverage_floor.py coverage-summary.json``, where the JSON file is
the output of ``cargo llvm-cov report --json --summary-only``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

FLOOR_FILE = Path("ci/coverage-floor.toml")


def read_floor(text: str) -> float:
    return float(tomllib.loads(text)["lines"])


def main() -> int:
    summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    lines = summary["data"][0]["totals"]["lines"]
    measured = 100.0 * lines["covered"] / lines["count"] if lines["count"] else 0.0
    floor = read_floor(FLOOR_FILE.read_text(encoding="utf-8"))
    print(f"line coverage {measured:.2f}% (floor {floor:.2f}%)")

    status = 0
    if measured + 1e-9 < floor:
        print(f"error: line coverage {measured:.2f}% is below the floor {floor:.2f}%")
        status = 1

    base_ref = os.environ.get("BASE_REF")
    if base_ref:
        base = subprocess.run(
            ["git", "show", f"origin/{base_ref}:{FLOOR_FILE.as_posix()}"],
            capture_output=True,
            text=True,
        )
        if base.returncode == 0:
            base_floor = read_floor(base.stdout)
            if floor + 1e-9 < base_floor:
                print(f"error: the floor was lowered from {base_floor:.2f}% to {floor:.2f}%")
                status = 1
        else:
            print(f"note: no floor on origin/{base_ref}; nothing to compare against")

    if status == 0 and measured > floor + 1.0:
        print(f"note: raise `lines` in {FLOOR_FILE} to {int(measured)}")
    return status


if __name__ == "__main__":
    sys.exit(main())
