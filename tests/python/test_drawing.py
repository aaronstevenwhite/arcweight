"""Tests for FST drawing utilities"""

import pytest
import arcweight


class TestDrawing:
    """Test FST drawing functions"""

    def test_draw_fst_default(self):
        """Test default FST drawing"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        dot = arcweight.draw_fst_default(fst)
        assert "digraph FST" in dot
        assert "rankdir=LR" in dot

    def test_draw_fst_with_options(self):
        """Test FST drawing with options"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s0, 1.0)

        dot = arcweight.draw_fst(
            fst,
            show_weights=True,
            show_state_ids=True,
            horizontal=True
        )
        assert "digraph FST" in dot


if __name__ == "__main__":
    pytest.main([__file__])
