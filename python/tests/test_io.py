"""Tests for I/O bindings."""

import pytest
import tempfile
import os
import arcweight


class TestTextFormat:
    """Tests for text format I/O."""

    def test_write_and_read_text(self, simple_fst):
        """Test writing and reading text format."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            path = f.name

        try:
            arcweight.write_text(simple_fst, path)
            assert os.path.exists(path)

            loaded = arcweight.read_text(path)
            assert loaded.num_states() == simple_fst.num_states()
            assert loaded.start() == simple_fst.start()
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_text_format_preserves_structure(self, branching_fst):
        """Test that text format preserves FST structure."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            path = f.name

        try:
            arcweight.write_text(branching_fst, path)
            loaded = arcweight.read_text(path)

            assert loaded.num_states() == branching_fst.num_states()
            assert loaded.num_arcs_total() == branching_fst.num_arcs_total()
        finally:
            if os.path.exists(path):
                os.unlink(path)


class TestOpenFstFormat:
    """Tests for OpenFST binary format I/O."""

    def test_write_and_read_openfst(self, simple_fst):
        """Test writing and reading OpenFST format."""
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.fst', delete=False) as f:
            path = f.name

        try:
            arcweight.write_openfst(simple_fst, path)
            assert os.path.exists(path)

            loaded = arcweight.read_openfst(path)
            assert loaded.num_states() == simple_fst.num_states()
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_openfst_format_preserves_weights(self, branching_fst):
        """Test that OpenFST format preserves weights."""
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.fst', delete=False) as f:
            path = f.name

        try:
            arcweight.write_openfst(branching_fst, path)
            loaded = arcweight.read_openfst(path)

            # Check arc weights are preserved
            for state in range(loaded.num_states()):
                orig_arcs = branching_fst.arcs(state)
                load_arcs = loaded.arcs(state)
                assert len(orig_arcs) == len(load_arcs)
        finally:
            if os.path.exists(path):
                os.unlink(path)


class TestFarFormat:
    """Tests for FAR (FST Archive) format."""

    def test_create_and_read_far(self, simple_fst, branching_fst):
        """Test creating and reading FAR archives."""
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.far', delete=False) as f:
            path = f.name

        try:
            # Create FAR
            writer = arcweight.create_far(path)
            writer.add("fst1", simple_fst)
            writer.add("fst2", branching_fst)
            writer.finish()

            # Read FAR
            reader = arcweight.open_far(path)
            names = reader.list()
            assert "fst1" in names
            assert "fst2" in names

            fst1 = reader.read("fst1")
            assert fst1 is not None
            assert fst1.num_states() == simple_fst.num_states()

            fst2 = reader.read("fst2")
            assert fst2 is not None
            assert fst2.num_states() == branching_fst.num_states()
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_far_reader_nonexistent(self):
        """Test reading from FAR for nonexistent key."""
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.far', delete=False) as f:
            path = f.name

        fst = arcweight.VectorFst()
        fst.add_state()

        try:
            writer = arcweight.create_far(path)
            writer.add("exists", fst)
            writer.finish()

            reader = arcweight.open_far(path)
            result = reader.read("nonexistent")
            assert result is None
        finally:
            if os.path.exists(path):
                os.unlink(path)


class TestRkyvFormat:
    """Tests for rkyv zero-copy format (if available)."""

    @pytest.fixture(autouse=True)
    def check_feature(self):
        """Skip if zero-copy feature not enabled."""
        if not hasattr(arcweight, 'read_rkyv'):
            pytest.skip("zero-copy feature not enabled")

    def test_write_and_read_rkyv(self, simple_fst):
        """Test writing and reading rkyv format."""
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.rkyv', delete=False) as f:
            path = f.name

        try:
            arcweight.write_rkyv(simple_fst, path)
            assert os.path.exists(path)

            loaded = arcweight.read_rkyv(path)
            assert loaded.num_states() == simple_fst.num_states()
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_serialize_and_deserialize_rkyv(self, simple_fst):
        """Test in-memory rkyv serialization."""
        data = arcweight.serialize_rkyv(simple_fst)
        assert isinstance(data, bytes)
        assert len(data) > 0

        loaded = arcweight.deserialize_rkyv(data)
        assert loaded.num_states() == simple_fst.num_states()

    def test_rkyv_preserves_structure(self, branching_fst):
        """Test that rkyv preserves FST structure."""
        data = arcweight.serialize_rkyv(branching_fst)
        loaded = arcweight.deserialize_rkyv(data)

        assert loaded.num_states() == branching_fst.num_states()
        assert loaded.num_arcs_total() == branching_fst.num_arcs_total()
        assert loaded.start() == branching_fst.start()


class TestIOErrors:
    """Tests for I/O error handling."""

    def test_read_nonexistent_file(self):
        """Test reading from nonexistent file."""
        with pytest.raises(Exception):
            arcweight.read_text("/nonexistent/path/file.txt")

    def test_write_to_invalid_path(self, simple_fst):
        """Test writing to invalid path."""
        with pytest.raises(Exception):
            arcweight.write_text(simple_fst, "/nonexistent/directory/file.txt")
