"""Tests for utility types"""

import pytest
import arcweight


class TestSymbolTable:
    """Test SymbolTable class"""

    def test_creation(self):
        """Test creating an empty symbol table"""
        table = arcweight.SymbolTable()
        assert len(repr(table)) > 0

    def test_add_symbol(self):
        """Test adding symbols"""
        table = arcweight.SymbolTable()
        id1 = table.add_symbol("hello")
        id2 = table.add_symbol("world")

        assert id1 > 0  # Epsilon is 0
        assert id2 > id1

    def test_find_id(self):
        """Test finding symbol ID by name"""
        table = arcweight.SymbolTable()
        id1 = table.add_symbol("hello")
        id2 = table.add_symbol("world")

        assert table.find_id("hello") == id1
        assert table.find_id("world") == id2
        assert table.find_id("nonexistent") is None

    def test_find(self):
        """Test finding symbol name by ID"""
        table = arcweight.SymbolTable()
        id1 = table.add_symbol("hello")
        id2 = table.add_symbol("world")

        assert table.find(id1) == "hello"
        assert table.find(id2) == "world"
        assert table.find(999) is None

    def test_roundtrip(self):
        """Test roundtrip: add -> find_id -> find"""
        table = arcweight.SymbolTable()
        symbols = ["hello", "world", "test", "symbol"]

        ids = []
        for symbol in symbols:
            id_val = table.add_symbol(symbol)
            ids.append(id_val)

        for symbol, id_val in zip(symbols, ids):
            assert table.find_id(symbol) == id_val
            assert table.find(id_val) == symbol

    def test_repr(self):
        """Test string representation"""
        table = arcweight.SymbolTable()
        table.add_symbol("hello")
        table.add_symbol("world")

        repr_str = repr(table)
        assert "SymbolTable" in repr_str

    def test_multiple_symbols(self):
        """Test adding many symbols"""
        table = arcweight.SymbolTable()
        symbols = [f"symbol_{i}" for i in range(100)]

        for symbol in symbols:
            table.add_symbol(symbol)

        for symbol in symbols:
            assert table.find_id(symbol) is not None
            assert table.find(table.find_id(symbol)) == symbol


if __name__ == "__main__":
    pytest.main([__file__])
