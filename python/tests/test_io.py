"""File formats: lossless round trips and refusals."""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import arcweight as aw
from oracle import assert_same_relation, relation
from strategies import SEMIRINGS, machines

TEXT_READABLE = ["tropical", "probability", "real", "boolean", "integer"]


@settings(max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.sampled_from(SEMIRINGS).flatmap(lambda s: machines(s, acyclic=False)))
def test_binary_round_trip_is_exact(tmp_path, fst):
    path = tmp_path / "m.bin"
    aw.write_binary(fst, path)
    assert aw.read_binary(path, fst.semiring) == fst


@settings(max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.sampled_from(TEXT_READABLE).flatmap(machines))
def test_text_round_trip_preserves_the_relation(tmp_path, fst):
    path = tmp_path / "m.txt"
    aw.write_text(fst, path)
    back = aw.read_text(path, fst.semiring)
    assert_same_relation(fst.semiring, relation(back), relation(fst))


@pytest.mark.parametrize("semiring", ["log", "min", "max"])
def test_text_reading_is_refused_where_the_library_has_no_parser(tmp_path, semiring):
    path = tmp_path / "m.txt"
    path.write_text("0 1 1 1 0.5\n1\n")
    with pytest.raises(aw.SemiringError):
        aw.read_text(path, semiring)


@settings(max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.sampled_from(["tropical", "log"]).flatmap(lambda s: machines(s, acyclic=False)))
def test_openfst_round_trip_is_exact(tmp_path, fst):
    path = tmp_path / "m.fst"
    aw.write_openfst(fst, path)
    assert aw.read_openfst(path) == fst


@pytest.mark.parametrize("semiring", ["probability", "real", "boolean", "integer", "min", "max"])
def test_openfst_refuses_other_semirings(tmp_path, semiring):
    # OpenFst files hold tropical ("standard") or log arcs
    with pytest.raises(aw.SemiringError):
        aw.write_openfst(aw.Fst(semiring), tmp_path / "m.fst")


@settings(max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.sampled_from(["tropical", "log"]).flatmap(lambda s: machines(s, acyclic=False)))
def test_rkyv_round_trip_is_exact(tmp_path, fst):
    path = tmp_path / "m.rkyv"
    aw.write_rkyv(fst, path)
    assert aw.read_rkyv(path, fst.semiring) == fst


def test_far_round_trip_keeps_keys_in_order(tmp_path):
    a, b = aw.Fst(), aw.Fst()
    a.add_states(2)
    a.start = 0
    a.add_arc(0, 1, 2, 0.5, 1)
    a.set_final(1)
    path = tmp_path / "m.far"
    aw.write_far(path, {"first": a, "second": b})
    back = aw.read_far(path)
    assert list(back) == ["first", "second"]
    assert back["first"] == a
    assert back["second"] == b


def test_far_round_trip_of_machines_with_a_start_state(tmp_path):
    a = aw.Fst()
    a.add_states(2)
    a.start = 0
    a.add_arc(0, 1, 2, 0.5, 1)
    a.set_final(1)
    path = tmp_path / "m.far"
    aw.write_far(path, {"first": a, "second": a.copy()})
    back = aw.read_far(path)
    assert list(back) == ["first", "second"]
    assert back["first"] == a and back["second"] == a


def test_missing_files_raise_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        aw.read_binary(tmp_path / "missing.bin")


def test_garbage_is_a_format_error(tmp_path):
    path = tmp_path / "junk.fst"
    path.write_bytes(b"not an fst at all")
    with pytest.raises(aw.FormatError):
        aw.read_openfst(path)
