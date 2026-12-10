"""Component-wise shortest distances and expectations over the path distribution."""

from __future__ import annotations

import heapq
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arcweight as aw
from oracle import close, total_weight
from strategies import SEMIRINGS, machines


def _cycle(semiring, w_loop):
    # 0 -1/0.5-> 1 (final 1) with a loop on 1 of weight w_loop
    fst = aw.Fst(semiring)
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, 0.5, 1)
    fst.add_arc(1, 2, 2, w_loop, 1)
    fst.set_final(1)
    return fst


@pytest.mark.parametrize("closure", ["auto", "exact", "iterative"])
def test_cyclic_probability_distance(closure):
    # distance to 1 is 0.5 * (1 + 0.5 + 0.25 + ...) = 0.5 / (1 - 0.5) = 1
    d = aw.shortest_distance(_cycle("probability", 0.5), closure=closure, delta=1e-12)
    assert d[1] == pytest.approx(1.0, abs=1e-9)


def _ring(semiring, n, cost):
    # one strongly connected component: i -> i+1 (mod n) and a chord i -> 7i+3 (mod n),
    # with arc weights cost(i, 0) and cost(i, 1)
    fst = aw.Fst(semiring)
    fst.add_states(n)
    fst.start = 0
    for i in range(n):
        fst.add_arc(i, 1, 1, cost(i, 0), (i + 1) % n)
        fst.add_arc(i, 2, 2, cost(i, 1), (7 * i + 3) % n)
    fst.set_final(n - 1)
    return fst


def _dijkstra(fst, n, cost):
    # tropical distances from state 0 of _ring(..., n, cost), by Dijkstra's algorithm
    best = [math.inf] * n
    best[0] = 0.0
    heap = [(0.0, 0)]
    while heap:
        d, q = heapq.heappop(heap)
        if d > best[q]:
            continue
        for k, r in ((0, (q + 1) % n), (1, (7 * q + 3) % n)):
            if d + cost(q, k) < best[r]:
                best[r] = d + cost(q, k)
                heapq.heappush(heap, (best[r], r))
    return best


def _nonnegative(i, k):
    return float((i * 37 + k * 11) % 23) / 4.0


@pytest.mark.parametrize("closure", ["auto", "exact", "iterative", "shortest_first"])
def test_tropical_closures_agree_with_dijkstra(closure):
    # 300 states: above exact_threshold, so "auto" closes the component in shortest-first
    # order; every closure must give Dijkstra's distances
    n = 300
    fst = _ring("tropical", n, _nonnegative)
    d = aw.shortest_distance(
        fst, closure=closure, exact_threshold=n if closure == "exact" else 64
    )
    assert d.tolist() == pytest.approx(_dijkstra(fst, n, _nonnegative), rel=1e-5)


def test_shortest_first_refuses_a_negative_cost():
    fst = _ring("tropical", 10, lambda i, k: -0.5 if (i, k) == (4, 0) else 1.0)
    with pytest.raises(aw.ArcWeightError):
        aw.shortest_distance(fst, closure="shortest_first")


def test_shortest_first_refuses_a_semiring_without_the_path_property():
    with pytest.raises(aw.ArcWeightError):
        aw.shortest_distance(_cycle("log", -math.log(0.5)), closure="shortest_first")


def test_unknown_closure_is_refused():
    with pytest.raises(ValueError, match="shortest_first"):
        aw.shortest_distance(_cycle("tropical", 1.0), closure="dijkstra")


def test_max_relaxations_none_scales_and_a_number_caps():
    n = 300
    fst = _ring("tropical", n, _nonnegative)
    expected = _dijkstra(fst, n, _nonnegative)
    # None, the default, scales the budget with the component, and the iterative method
    # converges; a fixed budget far below one pass over the arcs refuses
    for f in (aw.shortest_distance, aw.shortest_distance_f64):
        assert f(fst, closure="iterative").tolist() == pytest.approx(expected, rel=1e-5)
        assert f(
            fst, closure="iterative", max_relaxations=None
        ).tolist() == pytest.approx(expected, rel=1e-5)
        with pytest.raises(aw.ArcWeightError):
            f(fst, closure="iterative", max_relaxations=10)


def test_divergent_cycle_is_refused():
    # a loop of weight 2 in the probability semiring: 1 + 2 + 4 + ... diverges
    with pytest.raises(aw.ArcWeightError):
        aw.shortest_distance(
            _cycle("probability", 2.0), closure="iterative", max_relaxations=1000
        )


@pytest.mark.parametrize("queue", ["fifo", "lifo", "state"])
def test_queue_disciplines_agree_on_the_log_semiring(queue):
    fst = _cycle("log", -math.log(0.5))
    d = aw.shortest_distance(fst, closure="iterative", queue=queue, delta=1e-12)
    # arc weight 0.5 is probability e^-0.5; the loop has probability 0.5, so the distance
    # is -log(e^-0.5 / (1 - 0.5)) = 0.5 - log 2
    assert d[1] == pytest.approx(0.5 - math.log(2), abs=1e-9)


@settings(max_examples=100)
@given(st.sampled_from(SEMIRINGS).flatmap(machines))
def test_reverse_distance_of_the_start_is_the_total_weight(fst):
    d = aw.shortest_distance(fst, reverse=True)
    assert close(fst.semiring, d[fst.start].item(), total_weight(fst))


@settings(max_examples=100)
@given(st.sampled_from(SEMIRINGS).flatmap(machines))
def test_f64_distances_follow_the_encoding(fst):
    d = aw.shortest_distance(fst)
    f = aw.shortest_distance_f64(fst)
    assert f.dtype == np.float64 and f.shape == d.shape
    assert [float(x) for x in d.tolist()] == pytest.approx(f.tolist(), rel=1e-6)


def _two_arcs(p1=0.25, p2=0.75):
    fst = aw.Fst("probability")
    s, t = fst.add_states(2)
    fst.start = s
    fst.add_arc(s, 1, 1, p1, t)
    fst.add_arc(s, 2, 2, p2, t)
    fst.set_final(t)
    return fst


def test_expectations_on_a_hand_built_machine():
    fst = _two_arcs()
    assert aw.total_weight(fst) == pytest.approx(1.0)
    assert aw.arc_posteriors(fst).tolist() == pytest.approx([0.25, 0.75])
    # entropy -(0.25 ln 0.25 + 0.75 ln 0.75)
    assert aw.entropy(fst) == pytest.approx(
        -(0.25 * math.log(0.25) + 0.75 * math.log(0.75))
    )
    values = np.array([4.0, 8.0])
    assert aw.expectation(fst, values) == pytest.approx(7.0)
    assert aw.variance(fst, values) == pytest.approx(0.25 * 16 + 0.75 * 64 - 49)


def test_unnormalized_weights_are_normalized_by_the_total():
    # weights 1 and 3: Z = 4, posteriors 1/4 and 3/4
    fst = _two_arcs(1.0, 3.0)
    assert aw.total_weight(fst) == pytest.approx(4.0)
    assert aw.arc_posteriors(fst).tolist() == pytest.approx([0.25, 0.75])


@settings(max_examples=100)
@given(machines("probability"))
def test_posteriors_against_path_enumeration(fst):
    z = total_weight(fst)
    if z == 0:
        with pytest.raises(aw.ArcWeightError):
            aw.arc_posteriors(fst)
        return
    assert aw.total_weight(fst) == pytest.approx(z)
    # posterior of arc i = sum over accepting paths through i of path weight / Z
    arrays = fst.to_arrays()
    expected = np.zeros(arrays.num_arcs)

    def walk(q, w, used):
        if fst.is_final(q):
            for i in used:
                expected[i] += w * fst.final_weight(q) / z
        for k, a in enumerate(fst.arcs(q)):
            walk(a.nextstate, w * a.weight, used + [arrays.arc_offsets[q] + k])

    walk(fst.start, 1.0, [])
    assert aw.arc_posteriors(fst).tolist() == pytest.approx(expected.tolist(), abs=1e-9)


def test_expectation_values_are_checked():
    fst = _two_arcs()
    with pytest.raises(ValueError):
        aw.expectation(fst, np.array([1.0]))
    with pytest.raises(TypeError):
        aw.expectation(fst, [1.0, 2.0])


@pytest.mark.parametrize("semiring", ["tropical", "boolean", "integer", "min", "max"])
def test_expectations_refuse_non_probability_semirings(semiring):
    fst = aw.Fst(semiring)
    s, t = fst.add_states(2)
    fst.start = s
    fst.add_arc(s, 1, 1, _one(semiring), t)
    fst.set_final(t)
    with pytest.raises(aw.SemiringError):
        aw.total_weight(fst)


def _one(semiring):
    probe = aw.Fst(semiring)
    probe.add_state()
    probe.set_final(0)
    return probe.final_weight(0)


def test_expectations_refuse_an_empty_tropical_machine():
    with pytest.raises(aw.SemiringError):
        aw.total_weight(aw.Fst("tropical"))
