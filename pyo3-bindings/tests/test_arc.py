"""Tests for Arc type bindings."""

import pytest
import arcweight


class TestArc:
    """Tests for Arc type."""

    def test_create(self):
        """Test creating an Arc."""
        arc = arcweight.Arc(1, 2, 0.5, 3)
        assert arc.ilabel() == 1
        assert arc.olabel() == 2
        assert arc.weight() == pytest.approx(0.5)
        assert arc.nextstate() == 3

    def test_epsilon(self):
        """Test creating an epsilon arc."""
        arc = arcweight.Arc.epsilon(1.0, 5)
        assert arc.ilabel() == 0
        assert arc.olabel() == 0
        assert arc.weight() == pytest.approx(1.0)
        assert arc.nextstate() == 5

    def test_is_epsilon(self):
        """Test epsilon detection."""
        eps_arc = arcweight.Arc.epsilon(0.0, 1)
        normal_arc = arcweight.Arc(1, 2, 0.0, 1)

        assert eps_arc.is_epsilon()
        assert not normal_arc.is_epsilon()

    def test_is_epsilon_input(self):
        """Test input epsilon detection."""
        eps_in = arcweight.Arc(0, 1, 0.0, 1)
        non_eps = arcweight.Arc(1, 1, 0.0, 1)

        assert eps_in.is_epsilon_input()
        assert not non_eps.is_epsilon_input()

    def test_is_epsilon_output(self):
        """Test output epsilon detection."""
        eps_out = arcweight.Arc(1, 0, 0.0, 1)
        non_eps = arcweight.Arc(1, 1, 0.0, 1)

        assert eps_out.is_epsilon_output()
        assert not non_eps.is_epsilon_output()

    def test_repr(self):
        """Test string representation."""
        arc = arcweight.Arc(1, 2, 0.5, 3)
        repr_str = repr(arc)
        assert "Arc" in repr_str
        assert "1" in repr_str
        assert "2" in repr_str
        assert "3" in repr_str


class TestArcInFst:
    """Tests for Arc behavior within FSTs."""

    def test_add_and_retrieve_arc(self):
        """Test adding and retrieving arcs from FST."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()

        fst.add_arc(s0, 1, 2, 0.5, s1)
        arcs = fst.arcs(s0)

        assert len(arcs) == 1
        arc = arcs[0]
        assert arc.ilabel() == 1
        assert arc.olabel() == 2
        assert arc.weight() == pytest.approx(0.5)
        assert arc.nextstate() == s1

    def test_multiple_arcs(self):
        """Test multiple arcs from same state."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()

        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s0, 2, 2, 2.0, s2)
        fst.add_arc(s0, 3, 3, 3.0, s1)

        arcs = fst.arcs(s0)
        assert len(arcs) == 3

        ilabels = [arc.ilabel() for arc in arcs]
        assert 1 in ilabels
        assert 2 in ilabels
        assert 3 in ilabels

    def test_arc_with_zero_weight(self):
        """Test arc with zero tropical weight (identity)."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()

        fst.add_arc(s0, 1, 1, 0.0, s1)
        arcs = fst.arcs(s0)

        assert arcs[0].weight() == pytest.approx(0.0)

    def test_arc_with_large_weight(self):
        """Test arc with large weight."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()

        large_weight = 1e10
        fst.add_arc(s0, 1, 1, large_weight, s1)
        arcs = fst.arcs(s0)

        assert arcs[0].weight() == pytest.approx(large_weight, rel=1e-6)

    def test_arc_with_negative_weight(self):
        """Test arc with negative weight."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()

        fst.add_arc(s0, 1, 1, -1.5, s1)
        arcs = fst.arcs(s0)

        assert arcs[0].weight() == pytest.approx(-1.5)
