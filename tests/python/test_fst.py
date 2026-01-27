"""Tests for FST types and operations"""

import pytest
import arcweight


class TestVectorFst:
    """Test VectorFst class"""

    def test_creation(self):
        """Test creating an empty VectorFst"""
        fst = arcweight.VectorFst()
        assert fst.num_states() == 0
        assert fst.start() is None

    def test_add_state(self):
        """Test adding states"""
        fst = arcweight.VectorFst()
        state = fst.add_state()
        assert state == 0
        assert fst.num_states() == 1

        state2 = fst.add_state()
        assert state2 == 1
        assert fst.num_states() == 2

    def test_set_start(self):
        """Test setting the start state"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        assert fst.start() is None

        fst.set_start(s0)
        assert fst.start() == s0

    def test_set_final(self):
        """Test setting final states"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()

        assert not fst.is_final(s0)
        assert not fst.is_final(s1)

        fst.set_final(s1, 0.5)
        assert not fst.is_final(s0)
        assert fst.is_final(s1)

    def test_add_arc(self):
        """Test adding arcs"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()

        assert fst.num_arcs(s0) == 0
        fst.add_arc(s0, 1, 1, 1.0, s1)
        assert fst.num_arcs(s0) == 1

        fst.add_arc(s0, 2, 2, 2.0, s1)
        assert fst.num_arcs(s0) == 2

    def test_repr(self):
        """Test string representation"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        repr_str = repr(fst)
        assert "VectorFst" in repr_str
        assert "states=" in repr_str

    def test_multiple_arcs(self):
        """Test FST with multiple arcs"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()

        fst.set_start(s0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s1, 2, 2, 2.0, s2)

        assert fst.num_arcs(s0) == 1
        assert fst.num_arcs(s1) == 1

    def test_epsilon_arcs(self):
        """Test epsilon (label 0) arcs"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()

        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 0, 0, 1.0, s1)  # epsilon arc

        assert fst.num_arcs(s0) == 1


class TestConstFst:
    """Test ConstFst class"""

    def test_creation_from_vector(self):
        """Test creating ConstFst from VectorFst"""
        vector_fst = arcweight.VectorFst()
        s0 = vector_fst.add_state()
        s1 = vector_fst.add_state()
        vector_fst.set_start(s0)
        vector_fst.set_final(s1, 1.0)
        vector_fst.add_arc(s0, 1, 1, 1.0, s1)

        const_fst = arcweight.ConstFst(vector_fst)
        assert const_fst.num_states() == 2
        assert const_fst.start() == s0

    def test_repr(self):
        """Test string representation"""
        vector_fst = arcweight.VectorFst()
        s0 = vector_fst.add_state()
        vector_fst.set_start(s0)

        const_fst = arcweight.ConstFst(vector_fst)
        repr_str = repr(const_fst)
        assert "ConstFst" in repr_str


if __name__ == "__main__":
    pytest.main([__file__])
