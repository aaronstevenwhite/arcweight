"""Tests for semiring type bindings."""

import pytest
import math
import arcweight


class TestTropicalWeight:
    """Tests for TropicalWeight semiring."""

    def test_create(self):
        """Test creating a TropicalWeight."""
        w = arcweight.TropicalWeight(1.5)
        assert w.value() == pytest.approx(1.5)

    def test_zero(self):
        """Test zero element (infinity)."""
        w = arcweight.TropicalWeight.zero()
        assert w.value() == float('inf')

    def test_one(self):
        """Test one element (0.0)."""
        w = arcweight.TropicalWeight.one()
        assert w.value() == pytest.approx(0.0)

    def test_infinity(self):
        """Test infinity constant."""
        w = arcweight.TropicalWeight.infinity()
        assert w.value() == float('inf')

    def test_repr(self):
        """Test string representation."""
        w = arcweight.TropicalWeight(2.5)
        assert "TropicalWeight" in repr(w)
        assert "2.5" in repr(w)


class TestBooleanWeight:
    """Tests for BooleanWeight semiring."""

    def test_create_true(self):
        """Test creating true weight."""
        w = arcweight.BooleanWeight(True)
        assert w.value() is True

    def test_create_false(self):
        """Test creating false weight."""
        w = arcweight.BooleanWeight(False)
        assert w.value() is False

    def test_zero(self):
        """Test zero element (false)."""
        w = arcweight.BooleanWeight.zero()
        assert w.value() is False

    def test_one(self):
        """Test one element (true)."""
        w = arcweight.BooleanWeight.one()
        assert w.value() is True

    def test_repr(self):
        """Test string representation."""
        w = arcweight.BooleanWeight(True)
        assert "BooleanWeight" in repr(w)


class TestLogWeight:
    """Tests for LogWeight semiring."""

    def test_create(self):
        """Test creating a LogWeight."""
        w = arcweight.LogWeight(-2.3)
        assert w.value() == pytest.approx(-2.3)

    def test_zero(self):
        """Test zero element (infinity)."""
        w = arcweight.LogWeight.zero()
        assert w.value() == float('inf')

    def test_one(self):
        """Test one element (0.0)."""
        w = arcweight.LogWeight.one()
        assert w.value() == pytest.approx(0.0)

    def test_repr(self):
        """Test string representation."""
        w = arcweight.LogWeight(-1.5)
        assert "LogWeight" in repr(w)


class TestProbabilityWeight:
    """Tests for ProbabilityWeight semiring."""

    def test_create(self):
        """Test creating a ProbabilityWeight."""
        w = arcweight.ProbabilityWeight(0.8)
        assert w.value() == pytest.approx(0.8)

    def test_zero(self):
        """Test zero element (0.0)."""
        w = arcweight.ProbabilityWeight.zero()
        assert w.value() == pytest.approx(0.0)

    def test_one(self):
        """Test one element (1.0)."""
        w = arcweight.ProbabilityWeight.one()
        assert w.value() == pytest.approx(1.0)

    def test_repr(self):
        """Test string representation."""
        w = arcweight.ProbabilityWeight(0.5)
        assert "ProbabilityWeight" in repr(w)


class TestRealWeight:
    """Tests for RealWeight semiring."""

    def test_create(self):
        """Test creating a RealWeight."""
        w = arcweight.RealWeight(3.14)
        assert w.value() == pytest.approx(3.14)

    def test_zero(self):
        """Test zero element (0.0)."""
        w = arcweight.RealWeight.zero()
        assert w.value() == pytest.approx(0.0)

    def test_one(self):
        """Test one element (1.0)."""
        w = arcweight.RealWeight.one()
        assert w.value() == pytest.approx(1.0)

    def test_repr(self):
        """Test string representation."""
        w = arcweight.RealWeight(2.71828)
        assert "RealWeight" in repr(w)


class TestIntegerWeight:
    """Tests for IntegerWeight semiring."""

    def test_create(self):
        """Test creating an IntegerWeight."""
        w = arcweight.IntegerWeight(42)
        assert w.value() == 42

    def test_zero(self):
        """Test zero element."""
        w = arcweight.IntegerWeight.zero()
        assert w.value() == 0

    def test_one(self):
        """Test one element."""
        w = arcweight.IntegerWeight.one()
        assert w.value() == 1

    def test_repr(self):
        """Test string representation."""
        w = arcweight.IntegerWeight(100)
        assert "IntegerWeight" in repr(w)


class TestStringWeight:
    """Tests for StringWeight semiring."""

    def test_create(self):
        """Test creating a StringWeight."""
        w = arcweight.StringWeight("hello")
        assert w.to_string() == "hello"

    def test_empty(self):
        """Test empty string (one element)."""
        w = arcweight.StringWeight.one()
        assert w.to_string() == ""

    def test_repr(self):
        """Test string representation."""
        w = arcweight.StringWeight("test")
        assert "StringWeight" in repr(w)


class TestMinWeight:
    """Tests for MinWeight semiring."""

    def test_create(self):
        """Test creating a MinWeight."""
        w = arcweight.MinWeight(5.0)
        assert w.value() == pytest.approx(5.0)

    def test_zero(self):
        """Test zero element (infinity)."""
        w = arcweight.MinWeight.zero()
        assert w.value() == float('inf')

    def test_one(self):
        """Test one element (negative infinity)."""
        w = arcweight.MinWeight.one()
        assert w.value() == float('-inf')

    def test_repr(self):
        """Test string representation."""
        w = arcweight.MinWeight(3.0)
        assert "MinWeight" in repr(w)


class TestMaxWeight:
    """Tests for MaxWeight semiring."""

    def test_create(self):
        """Test creating a MaxWeight."""
        w = arcweight.MaxWeight(5.0)
        assert w.value() == pytest.approx(5.0)

    def test_zero(self):
        """Test zero element (negative infinity)."""
        w = arcweight.MaxWeight.zero()
        assert w.value() == float('-inf')

    def test_one(self):
        """Test one element (infinity)."""
        w = arcweight.MaxWeight.one()
        assert w.value() == float('inf')

    def test_repr(self):
        """Test string representation."""
        w = arcweight.MaxWeight(3.0)
        assert "MaxWeight" in repr(w)
