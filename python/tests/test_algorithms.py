"""Tests for algorithm bindings."""

import pytest
import arcweight


class TestCoreOperations:
    """Tests for core FST operations."""

    def test_compose(self, composable_fst1, composable_fst2):
        """Test FST composition."""
        result = arcweight.compose(composable_fst1, composable_fst2)
        assert result.num_states() > 0
        # Composition: input 1 -> output 2 composed with input 2 -> output 3
        # Result: input 1 -> output 3

    def test_union(self, simple_fst, acceptor_fst):
        """Test FST union."""
        result = arcweight.union(simple_fst, acceptor_fst)
        # Union creates a new start state
        assert result.num_states() >= simple_fst.num_states()

    def test_concat(self, simple_fst, acceptor_fst):
        """Test FST concatenation."""
        result = arcweight.concat(simple_fst, acceptor_fst)
        # Concatenation connects final states of first to start of second
        assert result.num_states() > 0

    def test_closure(self, simple_fst):
        """Test Kleene star (zero or more repetitions)."""
        result = arcweight.closure(simple_fst)
        # Closure adds a new start/final state
        assert result.num_states() >= simple_fst.num_states()

    def test_closure_plus(self, simple_fst):
        """Test Kleene plus (one or more repetitions)."""
        result = arcweight.closure_plus(simple_fst)
        assert result.num_states() >= simple_fst.num_states()

    def test_intersect(self, acceptor_fst):
        """Test acceptor intersection."""
        # Intersect with itself should give same language
        result = arcweight.intersect(acceptor_fst, acceptor_fst)
        assert result.num_states() > 0

    def test_difference(self, acceptor_fst):
        """Test acceptor difference."""
        # Create a smaller acceptor
        fst2 = arcweight.VectorFst()
        s0 = fst2.add_state()
        s1 = fst2.add_state()
        fst2.set_start(s0)
        fst2.set_final(s1, 0.0)
        fst2.add_arc(s0, 1, 1, 0.5, s1)

        result = arcweight.difference(acceptor_fst, fst2)
        assert result.num_states() > 0


class TestOptimizationAlgorithms:
    """Tests for optimization algorithms."""

    def test_minimize(self, branching_fst):
        """Test FST minimization."""
        result = arcweight.minimize(branching_fst)
        # Minimized FST should exist and have valid structure
        assert result.num_states() > 0

    def test_minimize_hopcroft(self, branching_fst):
        """Test Hopcroft's O(n log n) minimization."""
        result = arcweight.minimize_hopcroft(branching_fst)
        # Should produce equivalent result to standard minimize
        assert result.num_states() > 0

    def test_determinize(self, branching_fst):
        """Test FST determinization."""
        result = arcweight.determinize(branching_fst)
        # Determinized FST should exist
        assert result.num_states() > 0

    def test_remove_epsilons(self, epsilon_fst):
        """Test epsilon removal."""
        result = arcweight.remove_epsilons(epsilon_fst)
        # Check no epsilon arcs remain
        for state in result.states():
            for arc in result.arcs(state):
                assert arc.ilabel() != 0 or arc.olabel() != 0

    def test_connect(self, simple_fst):
        """Test connecting FST (remove inaccessible states)."""
        result = arcweight.connect(simple_fst)
        # All states should be accessible
        assert result.num_states() == simple_fst.num_states()


class TestPathAlgorithms:
    """Tests for path algorithms."""

    def test_shortest_path(self, branching_fst):
        """Test single shortest path."""
        result = arcweight.shortest_path(branching_fst)
        assert result.num_states() > 0

    def test_shortest_path_n(self, branching_fst):
        """Test n-shortest paths."""
        result = arcweight.shortest_path(branching_fst, nshortest=2)
        assert result.num_states() > 0

    def test_shortest_path_single(self, branching_fst):
        """Test optimized single shortest path."""
        result = arcweight.shortest_path_single(branching_fst)
        assert result.num_states() > 0

    def test_shortest_distance(self, simple_fst):
        """Test shortest distance computation."""
        distances = arcweight.shortest_distance(simple_fst)
        assert len(distances) == simple_fst.num_states()
        assert distances[0] == pytest.approx(0.0)  # Start state

    def test_shortest_distance_acyclic(self, simple_fst):
        """Test O(V+E) shortest distance for acyclic FSTs."""
        distances = arcweight.shortest_distance_acyclic(simple_fst)
        assert len(distances) == simple_fst.num_states()

    def test_shortest_distance_acyclic_cyclic_error(self, cyclic_fst):
        """Test that acyclic algorithm fails on cyclic FST."""
        with pytest.raises(Exception):
            arcweight.shortest_distance_acyclic(cyclic_fst)

    def test_shortest_distance_acyclic_reverse(self, simple_fst):
        """Test reverse shortest distance for acyclic FSTs."""
        distances = arcweight.shortest_distance_acyclic_reverse(simple_fst)
        assert len(distances) == simple_fst.num_states()

    def test_shortest_distance_auto(self, simple_fst):
        """Test automatic algorithm selection."""
        distances = arcweight.shortest_distance_auto(simple_fst)
        assert len(distances) == simple_fst.num_states()

    def test_shortest_distance_auto_cyclic(self, cyclic_fst):
        """Test auto falls back to general algorithm for cyclic FSTs."""
        distances = arcweight.shortest_distance_auto(cyclic_fst)
        assert len(distances) == cyclic_fst.num_states()

    def test_is_acyclic_true(self, simple_fst):
        """Test acyclicity check on acyclic FST."""
        assert arcweight.is_acyclic(simple_fst)

    def test_is_acyclic_false(self, cyclic_fst):
        """Test acyclicity check on cyclic FST."""
        assert not arcweight.is_acyclic(cyclic_fst)

    def test_randgen(self, branching_fst):
        """Test random path generation."""
        result = arcweight.randgen(branching_fst)
        assert result.num_states() > 0


class TestTransformationAlgorithms:
    """Tests for transformation algorithms."""

    def test_reverse(self, simple_fst):
        """Test FST reversal."""
        result = arcweight.reverse(simple_fst)
        # Reversed FST should have same number of states (plus super-final)
        assert result.num_states() >= simple_fst.num_states()

    def test_project_input(self, transducer_fst):
        """Test input projection."""
        result = arcweight.project_input(transducer_fst)
        for state in result.states():
            for arc in result.arcs(state):
                assert arc.ilabel() == arc.olabel()

    def test_project_output(self, transducer_fst):
        """Test output projection."""
        result = arcweight.project_output(transducer_fst)
        for state in result.states():
            for arc in result.arcs(state):
                assert arc.ilabel() == arc.olabel()

    def test_synchronize(self, transducer_fst):
        """Test transducer synchronization."""
        result = arcweight.synchronize(transducer_fst)
        assert result.num_states() > 0

    def test_push_weights(self, branching_fst):
        """Test weight pushing."""
        result = arcweight.push_weights(branching_fst)
        assert result.num_states() == branching_fst.num_states()

    def test_push_labels(self, transducer_fst):
        """Test label pushing."""
        result = arcweight.push_labels(transducer_fst)
        assert result.num_states() > 0


class TestUtilityAlgorithms:
    """Tests for utility algorithms."""

    def test_prune(self, large_fst):
        """Test pruning with threshold."""
        result = arcweight.prune(large_fst, threshold=5.0)
        # Pruned FST should have <= states
        assert result.num_states() <= large_fst.num_states()

    def test_state_sort_bfs(self, branching_fst):
        """Test BFS state sorting."""
        result = arcweight.state_sort(branching_fst, sort_type="bfs")
        assert result.num_states() == branching_fst.num_states()

    def test_state_sort_dfs(self, branching_fst):
        """Test DFS state sorting."""
        result = arcweight.state_sort(branching_fst, sort_type="dfs")
        assert result.num_states() == branching_fst.num_states()

    def test_state_sort_topological(self, simple_fst):
        """Test topological state sorting."""
        result = arcweight.state_sort(simple_fst, sort_type="topological")
        assert result.num_states() == simple_fst.num_states()

    def test_topsort(self, simple_fst):
        """Test topological sort."""
        result = arcweight.topsort(simple_fst)
        assert result.num_states() == simple_fst.num_states()

    def test_arc_sort_input(self, branching_fst):
        """Test arc sorting by input label."""
        result = arcweight.arc_sort(branching_fst, sort_type="input")
        assert result.num_states() == branching_fst.num_states()

    def test_arc_sort_output(self, branching_fst):
        """Test arc sorting by output label."""
        result = arcweight.arc_sort(branching_fst, sort_type="output")
        assert result.num_states() == branching_fst.num_states()

    def test_arc_sum(self, simple_fst):
        """Test arc sum (combine parallel arcs)."""
        result = arcweight.arc_sum(simple_fst)
        assert result.num_states() == simple_fst.num_states()

    def test_arc_unique(self, simple_fst):
        """Test arc unique (remove duplicate arcs)."""
        result = arcweight.arc_unique(simple_fst)
        assert result.num_states() == simple_fst.num_states()

    def test_weight_convert_identity(self, simple_fst):
        """Test identity weight conversion."""
        result = arcweight.weight_convert(simple_fst, converter_type="identity")
        assert result.num_states() == simple_fst.num_states()

    def test_weight_convert_negate(self, simple_fst):
        """Test weight negation."""
        result = arcweight.weight_convert(simple_fst, converter_type="negate")
        assert result.num_states() == simple_fst.num_states()


class TestAdvancedAlgorithms:
    """Tests for advanced algorithms."""

    def test_reweight(self, simple_fst):
        """Test reweighting with potentials."""
        potentials = [0.0] * simple_fst.num_states()
        result = arcweight.reweight(simple_fst, potentials)
        assert result.num_states() == simple_fst.num_states()

    def test_condense(self, cyclic_fst):
        """Test SCC condensation."""
        result = arcweight.condense(cyclic_fst)
        assert result.num_states() > 0

    def test_partition(self, branching_fst):
        """Test state partitioning."""
        partition = arcweight.partition(branching_fst)
        assert len(partition) == branching_fst.num_states()

    def test_isomorphic_same(self, simple_fst):
        """Test isomorphism check on same FST."""
        assert arcweight.isomorphic(simple_fst, simple_fst)

    def test_isomorphic_different(self, simple_fst, branching_fst):
        """Test isomorphism check on different FSTs."""
        assert not arcweight.isomorphic(simple_fst, branching_fst)


class TestEncodingDecoding:
    """Tests for encoding/decoding algorithms."""

    def test_encode_decode(self, simple_fst):
        """Test encode and decode round-trip."""
        encoded, table = arcweight.encode(simple_fst)
        assert encoded.num_states() == simple_fst.num_states()
        assert table.size() > 0

        decoded = arcweight.decode(encoded, table)
        assert decoded.num_states() == simple_fst.num_states()

    def test_encode_table(self, simple_fst):
        """Test EncodeTable operations."""
        _, table = arcweight.encode(simple_fst)
        # Table should have entries
        assert table.size() > 0

    def test_decode_linear_fst(self, simple_fst):
        """Test decoding linear FST to path."""
        # First get shortest path (which is linear)
        linear = arcweight.shortest_path_single(simple_fst)
        path = arcweight.decode_linear_fst(linear)
        assert len(path.input_labels()) > 0

    def test_decode_linear_fst_input(self, simple_fst):
        """Test decoding linear FST input labels."""
        linear = arcweight.shortest_path_single(simple_fst)
        labels = arcweight.decode_linear_fst_input(linear)
        assert len(labels) > 0

    def test_decode_linear_fst_output(self, simple_fst):
        """Test decoding linear FST output labels."""
        linear = arcweight.shortest_path_single(simple_fst)
        labels = arcweight.decode_linear_fst_output(linear)
        assert len(labels) > 0


class TestLookaheadComposition:
    """Tests for lookahead composition."""

    def test_compose_with_lookahead(self, composable_fst1, composable_fst2):
        """Test composition with label lookahead."""
        result = arcweight.compose_with_lookahead(composable_fst1, composable_fst2)
        assert result.num_states() > 0


class TestStreamingAlgorithms:
    """Tests for streaming algorithms."""

    def test_compose_bounded(self, composable_fst1, composable_fst2):
        """Test bounded composition."""
        result = arcweight.compose_bounded(composable_fst1, composable_fst2, max_states=100)
        assert result.num_states() > 0


class TestParallelAlgorithms:
    """Tests for parallel algorithms (if available)."""

    def test_compose_parallel(self, composable_fst1, composable_fst2):
        """Test parallel composition."""
        if not hasattr(arcweight, 'compose_parallel'):
            pytest.skip("Parallel feature not enabled")
        result = arcweight.compose_parallel(composable_fst1, composable_fst2)
        assert result.num_states() > 0

    def test_determinize_parallel(self, branching_fst):
        """Test parallel determinization."""
        if not hasattr(arcweight, 'determinize_parallel'):
            pytest.skip("Parallel feature not enabled")
        result = arcweight.determinize_parallel(branching_fst)
        assert result.num_states() > 0

    def test_minimize_parallel(self, branching_fst):
        """Test parallel minimization."""
        if not hasattr(arcweight, 'minimize_parallel'):
            pytest.skip("Parallel feature not enabled")
        result = arcweight.minimize_parallel(branching_fst)
        assert result.num_states() > 0

    def test_shortest_distance_parallel(self, large_fst):
        """Test parallel shortest distance."""
        if not hasattr(arcweight, 'shortest_distance_parallel'):
            pytest.skip("Parallel feature not enabled")
        distances = arcweight.shortest_distance_parallel(large_fst)
        assert len(distances) == large_fst.num_states()
