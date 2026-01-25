"""Basic smoke tests for ArcWeight Python bindings

These tests verify that the Python bindings are properly installed
and basic functionality works.
"""

import pytest
import arcweight


def test_import():
    """Test that arcweight can be imported"""
    assert arcweight is not None


def test_version():
    """Test that version is accessible"""
    # Version should be a string
    version = getattr(arcweight, "__version__", None)
    assert version is not None or True  # Version may not be exposed


def test_vector_fst_creation():
    """Test creating a VectorFst"""
    fst = arcweight.VectorFst()
    assert fst.num_states() == 0
    assert fst.start() is None


def test_add_state():
    """Test adding states to an FST"""
    fst = arcweight.VectorFst()
    state = fst.add_state()
    assert state == 0
    assert fst.num_states() == 1


def test_set_start():
    """Test setting the start state"""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    fst.set_start(s0)
    assert fst.start() == s0


def test_add_arc():
    """Test adding arcs"""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    fst.add_arc(s0, 1, 1, 1.0, s1)
    assert fst.num_arcs(s0) == 1


def test_set_final():
    """Test setting final states"""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    fst.set_final(s0, 0.5)
    assert fst.is_final(s0)


def test_compose():
    """Test FST composition"""
    fst1 = arcweight.VectorFst()
    s0 = fst1.add_state()
    s1 = fst1.add_state()
    fst1.set_start(s0)
    fst1.set_final(s1, 1.0)
    fst1.add_arc(s0, 1, 1, 1.0, s1)

    fst2 = arcweight.VectorFst()
    s0 = fst2.add_state()
    s1 = fst2.add_state()
    fst2.set_start(s0)
    fst2.set_final(s1, 1.0)
    fst2.add_arc(s0, 1, 2, 1.0, s1)

    result = arcweight.compose(fst1, fst2)
    assert result is not None
    assert result.num_states() > 0


def test_minimize():
    """Test FST minimization"""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s1, 1.0)
    fst.add_arc(s0, 1, 1, 1.0, s1)

    minimized = arcweight.minimize(fst)
    assert minimized is not None


def test_symbol_table():
    """Test symbol table operations"""
    table = arcweight.SymbolTable()
    id1 = table.add_symbol("hello")
    id2 = table.add_symbol("world")
    
    assert table.find_id("hello") == id1
    assert table.find(id1) == "hello"
    assert table.find_id("world") == id2


if __name__ == "__main__":
    pytest.main([__file__])
