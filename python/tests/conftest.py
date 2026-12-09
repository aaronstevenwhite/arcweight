"""Pytest configuration and fixtures for arcweight tests."""

import pytest
import arcweight


@pytest.fixture
def simple_fst():
    """Create a simple linear FST: 0 -> 1 -> 2 (final)."""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    s2 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s2, 0.0)
    fst.add_arc(s0, 1, 1, 1.0, s1)
    fst.add_arc(s1, 2, 2, 2.0, s2)
    return fst


@pytest.fixture
def branching_fst():
    """Create a branching FST with two paths from start to final."""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    s2 = fst.add_state()
    s3 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s3, 0.0)
    # Path 1: s0 -> s1 -> s3 (weight 3.0)
    fst.add_arc(s0, 1, 1, 1.0, s1)
    fst.add_arc(s1, 2, 2, 2.0, s3)
    # Path 2: s0 -> s2 -> s3 (weight 5.0)
    fst.add_arc(s0, 3, 3, 2.0, s2)
    fst.add_arc(s2, 4, 4, 3.0, s3)
    return fst


@pytest.fixture
def cyclic_fst():
    """Create an FST with a cycle."""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    s2 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s2, 0.0)
    fst.add_arc(s0, 1, 1, 1.0, s1)
    fst.add_arc(s1, 2, 2, 1.0, s2)
    # Cycle: s1 -> s0
    fst.add_arc(s1, 3, 3, 10.0, s0)
    return fst


@pytest.fixture
def acceptor_fst():
    """Create an acceptor FST (ilabel == olabel)."""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    s2 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s2, 0.0)
    fst.add_arc(s0, 1, 1, 0.5, s1)
    fst.add_arc(s1, 2, 2, 0.5, s2)
    return fst


@pytest.fixture
def transducer_fst():
    """Create a transducer FST (ilabel != olabel)."""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s1, 0.0)
    fst.add_arc(s0, 1, 10, 1.0, s1)  # Input 1 -> Output 10
    fst.add_arc(s0, 2, 20, 2.0, s1)  # Input 2 -> Output 20
    return fst


@pytest.fixture
def epsilon_fst():
    """Create an FST with epsilon transitions."""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    s2 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s2, 0.0)
    fst.add_arc(s0, 0, 0, 0.0, s1)  # Epsilon transition
    fst.add_arc(s1, 1, 1, 1.0, s2)
    return fst


@pytest.fixture
def composable_fst1():
    """First FST for composition tests."""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s1, 0.0)
    fst.add_arc(s0, 1, 2, 1.0, s1)  # Input 1 -> Output 2
    return fst


@pytest.fixture
def composable_fst2():
    """Second FST for composition tests (matches output of fst1)."""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s1, 0.0)
    fst.add_arc(s0, 2, 3, 2.0, s1)  # Input 2 -> Output 3
    return fst


@pytest.fixture
def large_fst():
    """Create a larger FST for performance-sensitive tests."""
    fst = arcweight.VectorFst()
    n_states = 100

    states = [fst.add_state() for _ in range(n_states)]
    fst.set_start(states[0])
    fst.set_final(states[-1], 0.0)

    for i in range(n_states - 1):
        fst.add_arc(states[i], i + 1, i + 1, 1.0, states[i + 1])
        # Add some branching
        if i + 2 < n_states:
            fst.add_arc(states[i], i + 100, i + 100, 2.0, states[i + 2])

    return fst
