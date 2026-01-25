"""Tests for streaming algorithms"""

import pytest
import arcweight


class TestStreaming:
    """Test streaming algorithms"""

    def test_compose_bounded(self):
        """Test bounded composition"""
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

        result = arcweight.compose_bounded(fst1, fst2, 1000)
        assert result is not None
        assert result.num_states() > 0

    def test_compose_bounded_limit(self):
        """Test bounded composition with limit"""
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

        result = arcweight.compose_bounded(fst1, fst2, 10)
        assert result is not None
        assert result.num_states() <= 10


if __name__ == "__main__":
    pytest.main([__file__])
