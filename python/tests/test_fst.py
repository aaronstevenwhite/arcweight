"""Tests for FST type bindings (VectorFst, ConstFst, FailureFst)."""

import pytest
import arcweight


class TestVectorFst:
    """Tests for VectorFst."""

    def test_create_empty(self):
        """Test creating an empty VectorFst."""
        fst = arcweight.VectorFst()
        assert fst.num_states() == 0
        assert fst.is_empty()
        assert fst.start() is None

    def test_add_states(self):
        """Test adding states."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        assert s0 == 0
        assert s1 == 1
        assert s2 == 2
        assert fst.num_states() == 3

    def test_set_start(self):
        """Test setting start state."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        fst.set_start(s0)
        assert fst.start() == s0

    def test_set_final(self):
        """Test setting final state with weight."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        fst.set_final(s0, 1.5)
        assert fst.is_final(s0)
        assert fst.final_weight(s0) == pytest.approx(1.5)

    def test_add_arc(self):
        """Test adding arcs."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.add_arc(s0, 1, 2, 0.5, s1)
        assert fst.num_arcs(s0) == 1
        arcs = fst.arcs(s0)
        assert len(arcs) == 1
        assert arcs[0].ilabel() == 1
        assert arcs[0].olabel() == 2
        assert arcs[0].weight() == pytest.approx(0.5)
        assert arcs[0].nextstate() == s1

    def test_num_arcs_total(self):
        """Test total arc count."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        s2 = fst.add_state()
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s0, 2, 2, 1.0, s2)
        fst.add_arc(s1, 3, 3, 1.0, s2)
        assert fst.num_arcs_total() == 3

    def test_states(self):
        """Test getting state list."""
        fst = arcweight.VectorFst()
        fst.add_state()
        fst.add_state()
        fst.add_state()
        states = fst.states()
        assert states == [0, 1, 2]

    def test_copy(self):
        """Test copying an FST."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.set_start(s0)
        fst.set_final(s1, 1.0)
        fst.add_arc(s0, 1, 1, 0.5, s1)

        copy = fst.copy()
        assert copy.num_states() == fst.num_states()
        assert copy.start() == fst.start()
        assert copy.is_final(s1)

    def test_delete_arcs(self):
        """Test deleting arcs from a state."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s0, 2, 2, 1.0, s1)
        assert fst.num_arcs(s0) == 2

        fst.delete_arcs(s0)
        assert fst.num_arcs(s0) == 0

    def test_delete_arc(self):
        """Test deleting a specific arc."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        s1 = fst.add_state()
        fst.add_arc(s0, 1, 1, 1.0, s1)
        fst.add_arc(s0, 2, 2, 2.0, s1)
        assert fst.num_arcs(s0) == 2

        fst.delete_arc(s0, 0)
        assert fst.num_arcs(s0) == 1

    def test_reserve_states(self):
        """Test pre-allocating state storage."""
        fst = arcweight.VectorFst()
        fst.reserve_states(100)
        # Should not crash, states aren't added yet
        assert fst.num_states() == 0

    def test_reserve_arcs(self):
        """Test pre-allocating arc storage."""
        fst = arcweight.VectorFst()
        s0 = fst.add_state()
        fst.reserve_arcs(s0, 100)
        assert fst.num_arcs(s0) == 0

    def test_to_const(self, simple_fst):
        """Test converting to ConstFst."""
        const_fst = simple_fst.to_const()
        assert const_fst.num_states() == simple_fst.num_states()
        assert const_fst.start() == simple_fst.start()

    def test_properties(self, simple_fst):
        """Test getting FST properties."""
        props = simple_fst.properties()
        # Linear FST should be acyclic
        assert props.has_property("acyclic")

    def test_repr(self, simple_fst):
        """Test string representation."""
        repr_str = repr(simple_fst)
        assert "VectorFst" in repr_str
        assert "states=" in repr_str

    def test_paths_iter(self, simple_fst):
        """Test path iteration."""
        paths = simple_fst.paths_iter()
        assert len(paths) == 1
        path = paths[0]
        assert path.input_labels() == [1, 2]
        assert path.output_labels() == [1, 2]


class TestConstFst:
    """Tests for ConstFst."""

    def test_create_from_vector(self, simple_fst):
        """Test creating ConstFst from VectorFst."""
        const_fst = arcweight.ConstFst(simple_fst)
        assert const_fst.num_states() == simple_fst.num_states()

    def test_immutable_access(self, simple_fst):
        """Test read-only access methods."""
        const_fst = arcweight.ConstFst(simple_fst)
        assert const_fst.start() == 0
        assert const_fst.is_final(2)
        assert const_fst.final_weight(2) == pytest.approx(0.0)

    def test_arcs(self, simple_fst):
        """Test arc access."""
        const_fst = arcweight.ConstFst(simple_fst)
        arcs = const_fst.arcs(0)
        assert len(arcs) == 1
        assert arcs[0].ilabel() == 1

    def test_states(self, simple_fst):
        """Test state iteration."""
        const_fst = arcweight.ConstFst(simple_fst)
        states = const_fst.states()
        assert states == [0, 1, 2]

    def test_to_vector(self, simple_fst):
        """Test converting back to VectorFst."""
        const_fst = arcweight.ConstFst(simple_fst)
        vector_fst = const_fst.to_vector()
        assert vector_fst.num_states() == const_fst.num_states()
        assert vector_fst.start() == const_fst.start()

    def test_properties(self, simple_fst):
        """Test properties computation."""
        const_fst = arcweight.ConstFst(simple_fst)
        props = const_fst.properties()
        assert props.has_property("acyclic")

    def test_repr(self, simple_fst):
        """Test string representation."""
        const_fst = arcweight.ConstFst(simple_fst)
        assert "ConstFst" in repr(const_fst)


class TestFailureFst:
    """Tests for FailureFst."""

    def test_create(self, simple_fst):
        """Test creating a FailureFst."""
        failure_fst = arcweight.FailureFst(simple_fst)
        assert failure_fst.num_states() == simple_fst.num_states()

    def test_set_failure(self, simple_fst):
        """Test setting failure transitions."""
        failure_fst = arcweight.FailureFst(simple_fst)
        failure_fst.set_failure(1, 0)  # State 1 fails to state 0
        assert failure_fst.failure_state(1) == 0
        assert failure_fst.failure_state(0) is None

    def test_access_methods(self, simple_fst):
        """Test access methods."""
        failure_fst = arcweight.FailureFst(simple_fst)
        assert failure_fst.start() == 0
        assert failure_fst.is_final(2)
        arcs = failure_fst.arcs(0)
        assert len(arcs) == 1


class TestFstProperties:
    """Tests for FstProperties."""

    def test_has_property(self, simple_fst):
        """Test checking individual properties."""
        props = simple_fst.properties()
        # Test various property checks
        assert isinstance(props.has_property("acyclic"), bool)
        assert isinstance(props.has_property("acceptor"), bool)
        assert isinstance(props.has_property("connected"), bool)

    def test_is_known(self, simple_fst):
        """Test checking if property is known."""
        props = simple_fst.properties()
        # Properties should be known after computation
        assert props.is_known("acyclic")

    def test_unknown_property(self, simple_fst):
        """Test unknown property name."""
        props = simple_fst.properties()
        # Unknown property should return False
        assert not props.has_property("nonexistent_property")

    def test_repr(self, simple_fst):
        """Test string representation."""
        props = simple_fst.properties()
        assert "FstProperties" in repr(props)
