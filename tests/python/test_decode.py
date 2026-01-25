"""Tests for linear FST decoding"""

import pytest
import arcweight


class TestDecodeLinearFst:
    """Test linear FST decoding"""

    def test_decode_linear_fst(self):
        """Test decoding a linear FST"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s1, 2, 2, 2.0, s2)

        path = arcweight.decode_linear_fst(fst)
        assert path.states() == [0, 1, 2]
        assert path.input_labels() == [1, 2]

    def test_decode_linear_fst_input(self):
        """Test decoding input labels only"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 10, 1.0, s1)

        input_labels = arcweight.decode_linear_fst_input(fst)
        assert input_labels == [1]

    def test_decode_linear_fst_output(self):
        """Test decoding output labels only"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 10, 1.0, s1)

        output_labels = arcweight.decode_linear_fst_output(fst)
        assert output_labels == [10]


if __name__ == "__main__":
    pytest.main([__file__])
