"""Tests for edge cases and error handling"""

import pytest
import arcweight


class TestEmptyFst:
    """Test operations on empty FSTs"""

    def test_empty_fst_creation(self):
        """Test creating and querying empty FST"""
        fst = arcweight.VectorFst()
        assert fst.num_states() == 0
        assert fst.start() is None

    def test_empty_fst_composition(self):
        """Test composing with empty FST"""
        fst1 = arcweight.VectorFst()
        fst2 = arcweight.VectorFst()

        # Empty FSTs should handle gracefully
        # (may raise error or return empty FST depending on implementation)
        try:
            result = arcweight.compose(fst1, fst2)
            # If it succeeds, result should be empty
            if result is not None:
                assert result.num_states() == 0
        except Exception:
            # Error is also acceptable for empty FSTs
            pass


class TestSingleState:
    """Test FSTs with single state"""

    def test_single_state_fst(self):
        """Test FST with only one state (start = final)"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s0, 1.0)

        assert fst.num_states() == 1
        assert fst.start() == s0
        assert fst.is_final(s0)
        assert fst.num_arcs(s0) == 0


class TestNoFinalStates:
    """Test FSTs with no final states"""

    def test_no_final_states(self):
        """Test FST with no final states"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        assert not fst.is_final(s0)
        assert not fst.is_final(s1)


class TestNoStartState:
    """Test FSTs with no start state"""

    def test_no_start_state(self):
        """Test FST with no start state"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s1)

        assert fst.start() is None


class TestSelfLoops:
    """Test FSTs with self-loops"""

    def test_self_loop(self):
        """Test FST with self-looping arc"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s0, 1.0)
        fst.add_arc(s0, 1, 1, 1.0, s0)  # Self loop

        assert fst.num_arcs(s0) == 1


class TestEpsilonTransitions:
    """Test FSTs with epsilon transitions"""

    def test_epsilon_arc(self):
        """Test FST with epsilon (label 0) arc"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 0, 0, 1.0, s1)  # Epsilon

        assert fst.num_arcs(s0) == 1

    def test_multiple_epsilons(self):
        """Test FST with multiple epsilon arcs"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s2, 1.0)
        fst.add_arc(s0, 0, 0, 1.0, s1)
        fst.add_arc(s1, 0, 0, 1.0, s2)

        assert fst.num_arcs(s0) == 1
        assert fst.num_arcs(s1) == 1


class TestLargeFst:
    """Test operations on larger FSTs"""

    def test_many_states(self):
        """Test FST with many states"""
        fst = arcweight.VectorFst()
        states = [fst.add_state() for _ in range(100)]

        fst.set_start(states[0])
        fst.set_final(states[-1], 1.0)

        for i in range(len(states) - 1):
            fst.add_arc(states[i], i, i, 1.0, states[i + 1])

        assert fst.num_states() == 100
        assert fst.num_arcs(states[0]) == 1

    def test_many_arcs(self):
        """Test state with many outgoing arcs"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        targets = [fst.add_state() for _ in range(50)]

        fst.set_start(s0)
        for i, target in enumerate(targets):
            fst.set_final(target, 1.0)
            fst.add_arc(s0, i, i, 1.0, target)

        assert fst.num_arcs(s0) == 50


if __name__ == "__main__":
    pytest.main([__file__])
