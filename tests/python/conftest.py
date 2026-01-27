"""Pytest configuration and fixtures for Python tests"""

import pytest
import arcweight


@pytest.fixture
def simple_fst():
    """Create a simple FST for testing"""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s1, 1.0)
    fst.add_arc(s0, 1, 1, 1.0, s1)
    return fst


@pytest.fixture
def two_state_fst():
    """Create a two-state FST"""
    fst = arcweight.VectorFst()
    s0 = fst.add_state()
    s1 = fst.add_state()
    fst.set_start(s0)
    fst.set_final(s1, 1.0)
    return fst


@pytest.fixture
def symbol_table():
    """Create a symbol table with common symbols"""
    table = arcweight.SymbolTable()
    table.add_symbol("hello")
    table.add_symbol("world")
    table.add_symbol("test")
    return table
