"""Tests for utility type bindings."""

import pytest
import arcweight


class TestSymbolTable:
    """Tests for SymbolTable."""

    def test_create_with_epsilon(self):
        """Test creating a symbol table (starts with epsilon)."""
        st = arcweight.SymbolTable()
        # Symbol table starts with <eps> symbol
        assert st.len() >= 1
        assert "<eps>" in st.symbols()

    def test_add_symbol(self):
        """Test adding symbols."""
        st = arcweight.SymbolTable()
        initial_len = st.len()
        id1 = st.add_symbol("hello")
        id2 = st.add_symbol("world")
        assert id1 != id2
        assert st.len() == initial_len + 2

    def test_find_id(self):
        """Test finding symbol ID."""
        st = arcweight.SymbolTable()
        id1 = st.add_symbol("test")
        assert st.find_id("test") == id1
        assert st.find_id("nonexistent") is None

    def test_find(self):
        """Test finding symbol by ID."""
        st = arcweight.SymbolTable()
        id1 = st.add_symbol("hello")
        assert st.find(id1) == "hello"
        assert st.find(9999) is None

    def test_find_symbol(self):
        """Test find_symbol (alias for find_id)."""
        st = arcweight.SymbolTable()
        id1 = st.add_symbol("test")
        assert st.find_symbol("test") == id1

    def test_find_key(self):
        """Test find_key (alias for find)."""
        st = arcweight.SymbolTable()
        id1 = st.add_symbol("hello")
        assert st.find_key(id1) == "hello"

    def test_contains_symbol(self):
        """Test symbol containment check."""
        st = arcweight.SymbolTable()
        st.add_symbol("present")
        assert st.contains_symbol("present")
        assert not st.contains_symbol("absent")

    def test_contains_key(self):
        """Test key containment check."""
        st = arcweight.SymbolTable()
        id1 = st.add_symbol("test")
        assert st.contains_key(id1)
        assert not st.contains_key(9999)

    def test_clear(self):
        """Test clearing the table."""
        st = arcweight.SymbolTable()
        initial_len = st.len()
        st.add_symbol("a")
        st.add_symbol("b")
        assert st.len() == initial_len + 2
        st.clear()
        # After clear, may or may not have epsilon depending on implementation
        assert st.len() <= 1

    def test_symbols(self):
        """Test getting all symbols."""
        st = arcweight.SymbolTable()
        st.add_symbol("alpha")
        st.add_symbol("beta")
        st.add_symbol("gamma")
        symbols = st.symbols()
        assert "alpha" in symbols
        assert "beta" in symbols
        assert "gamma" in symbols

    def test_keys(self):
        """Test getting all keys."""
        st = arcweight.SymbolTable()
        id1 = st.add_symbol("a")
        id2 = st.add_symbol("b")
        keys = st.keys()
        assert id1 in keys
        assert id2 in keys

    def test_size(self):
        """Test size method."""
        st = arcweight.SymbolTable()
        initial_size = st.size()
        st.add_symbol("x")
        st.add_symbol("y")
        assert st.size() == initial_size + 2

    def test_repr(self):
        """Test string representation."""
        st = arcweight.SymbolTable()
        st.add_symbol("test")
        assert "SymbolTable" in repr(st)


class TestFstPath:
    """Tests for FstPath."""

    def test_from_shortest_path(self, simple_fst):
        """Test getting path from shortest path FST."""
        linear = arcweight.shortest_path_single(simple_fst)
        path = arcweight.decode_linear_fst(linear)

        assert len(path.input_labels()) > 0
        assert len(path.output_labels()) > 0

    def test_input_labels(self, simple_fst):
        """Test input labels extraction."""
        linear = arcweight.shortest_path_single(simple_fst)
        path = arcweight.decode_linear_fst(linear)
        labels = path.input_labels()
        assert isinstance(labels, list)
        assert all(isinstance(l, int) for l in labels)

    def test_output_labels(self, simple_fst):
        """Test output labels extraction."""
        linear = arcweight.shortest_path_single(simple_fst)
        path = arcweight.decode_linear_fst(linear)
        labels = path.output_labels()
        assert isinstance(labels, list)
        assert all(isinstance(l, int) for l in labels)

    def test_io_pairs(self, simple_fst):
        """Test input/output label pairs."""
        linear = arcweight.shortest_path_single(simple_fst)
        path = arcweight.decode_linear_fst(linear)
        pairs = path.io_pairs()
        assert isinstance(pairs, list)
        assert all(isinstance(p, tuple) and len(p) == 2 for p in pairs)

    def test_states(self, simple_fst):
        """Test state sequence."""
        linear = arcweight.shortest_path_single(simple_fst)
        path = arcweight.decode_linear_fst(linear)
        states = path.states()
        assert isinstance(states, list)
        assert all(isinstance(s, int) for s in states)

    def test_weight(self, simple_fst):
        """Test path weight."""
        linear = arcweight.shortest_path_single(simple_fst)
        path = arcweight.decode_linear_fst(linear)
        weight = path.weight()
        assert isinstance(weight, float)

    def test_repr(self, simple_fst):
        """Test string representation."""
        linear = arcweight.shortest_path_single(simple_fst)
        path = arcweight.decode_linear_fst(linear)
        assert "FstPath" in repr(path)


class TestDrawingConfig:
    """Tests for DrawingConfig."""

    def test_create_default(self):
        """Test creating with default values."""
        config = arcweight.DrawingConfig()
        assert "DrawingConfig" in repr(config)

    def test_create_custom(self):
        """Test creating with custom values."""
        config = arcweight.DrawingConfig(
            show_weights=False,
            show_state_ids=True,
            horizontal=False,
        )
        assert "DrawingConfig" in repr(config)


class TestDrawFst:
    """Tests for FST drawing functions."""

    def test_draw_fst_default(self, simple_fst):
        """Test default FST drawing."""
        dot = arcweight.draw_fst_default(simple_fst)
        assert isinstance(dot, str)
        assert "digraph" in dot

    def test_draw_fst_custom(self, simple_fst):
        """Test custom FST drawing."""
        dot = arcweight.draw_fst(
            simple_fst,
            show_weights=True,
            show_state_ids=True,
            horizontal=True,
        )
        assert isinstance(dot, str)
        assert "digraph" in dot

    def test_draw_fst_with_symbols(self, simple_fst):
        """Test drawing with symbol tables."""
        isyms = arcweight.SymbolTable()
        isyms.add_symbol("<eps>")
        isyms.add_symbol("a")
        isyms.add_symbol("b")

        osyms = arcweight.SymbolTable()
        osyms.add_symbol("<eps>")
        osyms.add_symbol("x")
        osyms.add_symbol("y")

        dot = arcweight.draw_fst(
            simple_fst,
            input_symbols=isyms,
            output_symbols=osyms,
        )
        assert isinstance(dot, str)
        assert "digraph" in dot
