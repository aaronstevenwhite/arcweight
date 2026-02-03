"""Tests for failure FST"""

import pytest
import arcweight


class TestFailureFst:
    """Test FailureFst class"""

    def test_creation(self):
        """Test creating a FailureFst"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        fst.set_start(s0)

        failure_fst = arcweight.FailureFst(fst)
        assert failure_fst.num_states() == 1

    def test_set_failure(self):
        """Test setting failure transitions"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)

        failure_fst = arcweight.FailureFst(fst)
        failure_fst.set_failure(s1, s0)
        assert failure_fst.failure_state(s1) == s0

    def test_failure_state_none(self):
        """Test failure state when not set"""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        fst.set_start(s0)

        failure_fst = arcweight.FailureFst(fst)
        assert failure_fst.failure_state(s0) is None


if __name__ == "__main__":
    pytest.main([__file__])
