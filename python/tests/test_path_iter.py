"""Tests for path iteration utilities"""

import pytest
import arcweight


class TestPathIteration:
    """Test FST path iteration"""

    def test_paths_iter_empty(self):
        """Test path iteration on empty FST"""
        fst = arcweight.VectorFst()
        paths = fst.paths_iter()
        assert len(paths) == 0

    def test_paths_iter_single_path(self):
        """Test path iteration with single path"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        paths = fst.paths_iter()
        assert len(paths) == 1
        path = paths[0]
        assert path.states() == [0, 1]
        assert path.input_labels() == [1]
        assert path.output_labels() == [1]

    def test_paths_iter_multiple_paths(self):
        """Test path iteration with multiple paths"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s0, 2, 2, 1.0, s2)

        paths = fst.paths_iter()
        assert len(paths) == 2

    def test_fst_path_methods(self):
        """Test FstPath methods"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        # Use 0.0 as final weight (identity in tropical semiring)
        # so path weight = arc_weight * final_weight = 1.0 * 0.0 = 1.0 + 0.0 = 1.0
        fst.set_final(s1, 0.0)
        fst.add_arc(s0, 1, 10, 1.0, s1)

        paths = fst.paths_iter()
        path = paths[0]
        assert path.input_labels() == [1]
        assert path.output_labels() == [10]
        assert path.io_pairs() == [(1, 10)]
        assert path.weight() == 1.0


if __name__ == "__main__":
    pytest.main([__file__])
