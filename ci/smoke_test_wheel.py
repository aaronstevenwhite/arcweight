"""Smoke test of an installed ArcWeight wheel, run by the release workflow before upload.

Checks that the installed package imports, reports the expected version, and computes a
path sum whose value is derived by hand below, in two semirings, through the compiled
extension and through a NumPy round trip.

Usage: ``python ci/smoke_test_wheel.py <expected version>``; run it from a directory where
``import arcweight`` cannot pick up the source tree (the workflow runs it with the wheel
installed in a fresh virtual environment).
"""

from __future__ import annotations

import math
import sys

import arcweight as aw


def main() -> int:
    expected = sys.argv[1]
    # maturin maps Cargo pre-release versions to PEP 440 (0.4.0-rc.1 -> 0.4.0rc1); the
    # extension reports the Cargo version
    assert aw.__version__ == expected, (aw.__version__, expected)
    assert "site-packages" in aw.__file__ or "dist-packages" in aw.__file__, aw.__file__

    for semiring, w1, w2, expected_sum in (
        # two parallel arcs of cost 1 and 3: min(1, 3) = 1
        ("tropical", 1.0, 3.0, 1.0),
        # the same in the log semiring: -log(e^-1 + e^-3)
        ("log", 1.0, 3.0, -math.log(math.exp(-1.0) + math.exp(-3.0))),
    ):
        fst = aw.Fst(semiring)
        s, t = fst.add_states(2)
        fst.start = s
        fst.add_arc(s, 1, 1, w1, t)
        fst.add_arc(s, 2, 2, w2, t)
        fst.set_final(t)
        back = aw.Fst.from_arrays(fst.to_arrays())
        assert back == fst
        distance = float(aw.shortest_distance(back)[t])
        assert math.isclose(distance, expected_sum, rel_tol=1e-6), (semiring, distance)

    print(f"arcweight {aw.__version__} OK ({aw.__file__})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
