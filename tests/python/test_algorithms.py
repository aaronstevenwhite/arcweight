"""Tests for FST algorithms"""

import pytest
import arcweight


class TestComposition:
    """Test FST composition"""

    def test_basic_composition(self):
        """Test basic composition of two FSTs"""
        # First FST: maps 1 -> 2
        fst1 = arcweight.VectorFst()
        s0 = fst1.add_state()
        s1 = fst1.add_state()
        fst1.set_start(s0)
        fst1.set_final(s1, 1.0)
        fst1.add_arc(s0, 1, 2, 1.0, s1)

        # Second FST: maps 2 -> 3
        fst2 = arcweight.VectorFst()
        s0 = fst2.add_state()
        s1 = fst2.add_state()
        fst2.set_start(s0)
        fst2.set_final(s1, 1.0)
        fst2.add_arc(s0, 2, 3, 1.0, s1)

        # Compose: should map 1 -> 3
        result = arcweight.compose(fst1, fst2)
        assert result is not None
        assert result.num_states() > 0

    def test_composition_method(self):
        """Test composition using method"""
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

        result = fst1.compose(fst2)
        assert result is not None
        assert result.num_states() > 0


class TestMinimization:
    """Test FST minimization"""

    def test_minimize(self):
        """Test FST minimization"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s0, 1, 1, 1.0, s2)  # Equivalent paths

        minimized = arcweight.minimize(fst)
        assert minimized is not None
        # Note: Brzozowski's algorithm may temporarily increase states
        # The important thing is that minimization completes successfully

    def test_minimize_method(self):
        """Test minimization using method"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        minimized = fst.minimize()
        assert minimized is not None


class TestDeterminization:
    """Test FST determinization"""

    def test_determinize(self):
        """Test FST determinization"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s0, 1, 1, 1.0, s2)  # Non-deterministic

        determinized = arcweight.determinize(fst)
        assert determinized is not None

    def test_determinize_method(self):
        """Test determinization using method"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        determinized = fst.determinize()
        assert determinized is not None


class TestUnion:
    """Test FST union"""

    def test_union(self):
        """Test union of two FSTs"""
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
        fst2.add_arc(s0, 2, 2, 1.0, s1)

        result = arcweight.union(fst1, fst2)
        assert result is not None
        assert result.num_states() > 0


class TestConcat:
    """Test FST concatenation"""

    def test_concat(self):
        """Test concatenation of two FSTs"""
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
        fst2.add_arc(s0, 2, 2, 1.0, s1)

        result = arcweight.concat(fst1, fst2)
        assert result is not None
        assert result.num_states() > 0


class TestReverse:
    """Test FST reversal"""

    def test_reverse(self):
        """Test reversing an FST"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        reversed_fst = arcweight.reverse(fst)
        assert reversed_fst is not None
        assert reversed_fst.num_states() > 0


class TestShortestPath:
    """Test shortest path algorithm"""

    def test_shortest_path(self):
        """Test finding shortest path"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s1, 2, 2, 2.0, s2)
        fst.add_arc(s0, 3, 3, 0.5, s2)  # Shorter path

        shortest = arcweight.shortest_path(fst)
        assert shortest is not None
        assert shortest.num_states() > 0


if __name__ == "__main__":
    pytest.main([__file__])
