"""Tests for all algorithm bindings"""

import pytest
import arcweight


class TestCoreOperations:
    """Test core FST operations"""

    def test_intersect(self):
        """Test FST intersection"""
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
        fst2.add_arc(s0, 1, 1, 1.0, s1)

        result = arcweight.intersect(fst1, fst2)
        assert result is not None

    def test_difference(self):
        """Test FST difference"""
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

        result = arcweight.difference(fst1, fst2)
        assert result is not None


class TestOptimizationAlgorithms:
    """Test optimization algorithms"""

    def test_connect(self):
        """Test connect algorithm"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        # s1 is not connected to s2

        connected = arcweight.connect(fst)
        assert connected is not None

    def test_prune(self):
        """Test prune algorithm"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s0, 2, 2, 10.0, s2)  # High weight

        pruned = arcweight.prune(fst, threshold=5.0)
        assert pruned is not None

    def test_state_sort(self):
        """Test state sorting"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s1, 2, 2, 1.0, s2)

        sorted_fst = arcweight.state_sort(fst, sort_type="bfs")
        assert sorted_fst is not None
        assert sorted_fst.num_states() == fst.num_states()

    def test_topsort(self):
        """Test topological sort"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s1, 2, 2, 1.0, s2)

        sorted_fst = arcweight.topsort(fst)
        assert sorted_fst is not None


class TestTransformationAlgorithms:
    """Test transformation algorithms"""

    def test_project_input(self):
        """Test project to input"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 10, 1.0, s1)

        projected = arcweight.project_input(fst)
        assert projected is not None

    def test_project_output(self):
        """Test project to output"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 10, 1.0, s1)

        projected = arcweight.project_output(fst)
        assert projected is not None

    def test_synchronize(self):
        """Test synchronize"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        synchronized = arcweight.synchronize(fst)
        assert synchronized is not None

    def test_push_weights(self):
        """Test push weights"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        pushed = arcweight.push_weights(fst)
        assert pushed is not None

    def test_push_labels(self):
        """Test push labels"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        pushed = arcweight.push_labels(fst)
        assert pushed is not None


class TestPathAlgorithms:
    """Test path algorithms"""

    def test_shortest_distance(self):
        """Test shortest distance"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s1, 2, 2, 2.0, s2)

        distances = arcweight.shortest_distance(fst)
        assert len(distances) == 3
        assert distances[0] == 0.0  # Start state

    def test_randgen(self):
        """Test random path generation"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s0, 2, 2, 1.0, s2)

        random_paths = arcweight.randgen(fst, n=5)
        assert random_paths is not None


class TestAdvancedAlgorithms:
    """Test advanced algorithms"""

    def test_reweight(self):
        """Test reweight"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        potentials = [0.0, 0.0]
        reweighted = arcweight.reweight(fst, potentials, "to_initial")
        assert reweighted is not None

    def test_condense(self):
        """Test condense"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        condensed = arcweight.condense(fst)
        assert condensed is not None

    def test_partition(self):
        """Test partition"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s0, 1, 1, 1.0, s2)

        classes = arcweight.partition(fst)
        assert len(classes) == 3

    def test_compose_with_lookahead(self):
        """Test lookahead composition"""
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

        result = arcweight.compose_with_lookahead(fst1, fst2)
        assert result is not None


if __name__ == "__main__":
    pytest.main([__file__])
