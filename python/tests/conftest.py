"""Shared pytest configuration.

Hypothesis runs a pinned number of examples per test (set with ``@settings`` on each test)
and derandomizes in CI, so a run is reproducible from the commit alone.
"""

from __future__ import annotations

import os

from hypothesis import HealthCheck, settings

settings.register_profile(
    "ci",
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("dev", deadline=None)
settings.load_profile("ci" if os.environ.get("CI") else "dev")
