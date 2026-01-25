"""Tests for FAR (FST Archive) operations"""

import pytest
import arcweight
import tempfile
import os


class TestFarArchives:
    """Test FAR archive operations"""

    def test_create_and_read_far(self):
        """Test creating and reading a FAR file"""
        with tempfile.NamedTemporaryFile(delete=False, suffix='.far') as tmp:
            far_path = tmp.name

        try:
            # Create FAR with one FST
            writer = arcweight.create_far(far_path)
            fst = arcweight.VectorFst()
            s0 = fst.add_state()
            fst.set_start(s0)
            fst.set_final(s0, 1.0)
            writer.add("test_fst", fst)
            writer.finish()

            # Read it back
            reader = arcweight.open_far(far_path)
            entries = reader.list()
            assert len(entries) == 1
            assert "test_fst" in entries

            read_fst = reader.read("test_fst")
            assert read_fst is not None
            assert read_fst.num_states() == 1
        finally:
            if os.path.exists(far_path):
                os.unlink(far_path)

    def test_far_multiple_fsts(self):
        """Test FAR with multiple FSTs"""
        with tempfile.NamedTemporaryFile(delete=False, suffix='.far') as tmp:
            far_path = tmp.name

        try:
            writer = arcweight.create_far(far_path)
            
            fst1 = arcweight.VectorFst()
            s0 = fst1.add_state()
            fst1.set_start(s0)
            writer.add("fst1", fst1)

            fst2 = arcweight.VectorFst()
            s0 = fst2.add_state()
            fst2.set_start(s0)
            writer.add("fst2", fst2)
            writer.finish()

            reader = arcweight.open_far(far_path)
            entries = reader.list()
            assert len(entries) == 2
            assert "fst1" in entries
            assert "fst2" in entries
        finally:
            if os.path.exists(far_path):
                os.unlink(far_path)


if __name__ == "__main__":
    pytest.main([__file__])
