"""Checks of two runtime claims of the package: algorithms release the GIL, and array
export hands the core crate's buffers to NumPy without a copy."""

import random
import sys
import threading
import time

import numpy as np

import arcweight as aw


def _machine(n, seed):
    rng = random.Random(seed)
    f = aw.Fst("tropical")
    f.add_states(n)
    f.start = 0
    for s in range(n):
        for _ in range(3):
            i = 0 if rng.random() < 0.2 else rng.randint(1, 10)
            o = 0 if rng.random() < 0.2 else rng.randint(1, 10)
            f.add_arc(s, i, o, rng.randint(0, 63) / 16, rng.randrange(n))
        if rng.random() < 0.1:
            f.set_final(s, 0.0)
    return f


def _longest_pause_during(call):
    """Runs ``call`` in a thread and returns (duration of the call, longest interval in
    which this thread could not run). If the call held the GIL throughout, the second
    is at least the first."""
    timing = {}

    def worker():
        t0 = time.perf_counter()
        call()
        timing["call"] = time.perf_counter() - t0

    thread = threading.Thread(target=worker)
    last = time.perf_counter()
    longest = 0.0
    thread.start()
    while thread.is_alive():
        now = time.perf_counter()
        longest = max(longest, now - last)
        last = now
    thread.join()
    return timing["call"], longest


def test_composition_releases_the_gil():
    a, b = _machine(400, 1), _machine(400, 2)
    previous = sys.getswitchinterval()
    sys.setswitchinterval(0.001)
    try:
        # Three attempts absorb a scheduler stall on a loaded runner; a held GIL fails all.
        attempts = [_longest_pause_during(lambda: aw.compose(a, b)) for _ in range(3)]
    finally:
        sys.setswitchinterval(previous)
    assert any(pause < call / 2 for call, pause in attempts), attempts


def _owner(array):
    while isinstance(array, np.ndarray):
        array = array.base
    return array


def test_array_export_does_not_copy():
    f = _machine(50, 3)
    arrays = f.to_arrays()
    for name in ("final_weights", "arc_offsets", "arc_targets", "arc_labels", "arc_weights"):
        array = getattr(arrays, name)
        assert not array.flags.owndata, name
        # The buffer belongs to the Rust vector PyO3 moved into Python, not to NumPy.
        assert type(_owner(array)).__name__ == "PySliceContainer", name
