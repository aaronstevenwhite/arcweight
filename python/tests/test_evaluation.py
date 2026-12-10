"""Plan evaluation: the total weight of a compiled plan and the gradient of its logarithm
with respect to the leaf weights, against hand-derived values, closed forms and central
finite differences."""

import math

import numpy as np
import pytest

import arcweight as aw

R = aw.Recipe


def _branches(semiring, w1, w2, final):
    # 0 -1:1/w1-> 1, 0 -2:2/w2-> 1, 1 final with weight `final`
    fst = aw.Fst(semiring)
    fst.add_states(2)
    fst.start = 0
    fst.add_arc(0, 1, 1, w1, 1)
    fst.add_arc(0, 2, 2, w2, 1)
    fst.set_final(1, final)
    return fst


def _pair_plan():
    # a has two branches; b maps 1 -> 3 and 2 -> 3 with their own weights: the plan sums
    # two paths, each the product of one arc of a, one arc of b and both finals
    a = _branches("log", 0.5, 1.5, 0.25)
    b = aw.Fst("log")
    b.add_states(2)
    b.start = 0
    b.add_arc(0, 1, 3, 0.75, 1)
    b.add_arc(0, 2, 3, 0.125, 1)
    b.set_final(1, 0.0)
    return aw.compile_plan([a, b], R.compose([R.leaf(0), R.leaf(1)]))


def test_log_total_by_hand():
    plan = _pair_plan()
    ev = plan.evaluator()
    theta = plan.leaf_weights()
    # layout: a's arcs (0.5, 1.5), a's finals (inf, 0.25), b's arcs (0.75, 0.125), b's finals
    assert ev.num_params == 8
    arcs, finals = ev.layout()
    assert arcs.tolist() == [0, 4] and finals.tolist() == [2, 6]
    assert theta.tolist() == [0.5, 1.5, math.inf, 0.25, 0.75, 0.125, math.inf, 0.0]
    z = math.exp(-(0.5 + 0.75 + 0.25)) + math.exp(-(1.5 + 0.125 + 0.25))
    r = ev.evaluate(theta)
    # the total is in the weights' encoding: a negated logarithm for the log semiring
    assert r.total == pytest.approx(-math.log(z))
    assert r.log_total == pytest.approx(math.log(z))
    # log encoding: d ln Z / d c = -counts; the final weight of a is on both paths
    assert r.gradient.tolist() == pytest.approx((-r.counts).tolist())
    assert r.counts[3] == pytest.approx(1.0)
    p1 = math.exp(-(0.5 + 0.75 + 0.25)) / z
    assert r.counts.tolist() == pytest.approx([p1, 1 - p1, 0, 1, p1, 1 - p1, 0, 1])


def test_gradient_matches_central_differences():
    plan = _pair_plan()
    ev = plan.evaluator()
    theta = plan.leaf_weights()
    grad = ev.evaluate(theta).gradient
    h = 1e-6
    for s in np.flatnonzero(np.isfinite(theta)):
        up, down = theta.copy(), theta.copy()
        up[s] += h
        down[s] -= h
        numeric = (ev.evaluate(up).log_total - ev.evaluate(down).log_total) / (2 * h)
        assert grad[s] == pytest.approx(numeric, abs=1e-6), s


def test_batch_equals_single_calls_under_permutation():
    plan = _pair_plan()
    ev = plan.evaluator()
    base = plan.leaf_weights()
    rows = []
    for k in range(5):
        t = base.copy()
        finite = np.isfinite(t)
        t[finite] += 0.1 * k
        rows.append(t)
    thetas = np.stack(rows)
    totals, logs, residuals, grads, counts = ev.evaluate_many(thetas)
    assert grads.shape == counts.shape == (5, ev.num_params)
    for k, t in enumerate(rows):
        r = ev.evaluate(t)
        assert (totals[k], logs[k], residuals[k]) == pytest.approx((r.total, r.log_total, r.residual))
        assert grads[k].tolist() == pytest.approx(r.gradient.tolist())
        assert counts[k].tolist() == pytest.approx(r.counts.tolist())
    order = [3, 0, 4, 1, 2]
    batch = aw.evaluate_batch([(ev, rows[k]) for k in order])
    for r, k in zip(batch, order):
        assert r.log_total == pytest.approx(logs[k])
        assert r.gradient.tolist() == pytest.approx(grads[k].tolist())


def test_empty_plan_has_zero_total_and_gradient():
    # nothing matches: a writes 2, b reads 5
    a = _branches("log", 0.5, 0.5, 0.0)
    b = aw.Fst("log")
    b.add_states(2)
    b.start = 0
    b.add_arc(0, 5, 5, 0.0, 1)
    b.set_final(1, 0.0)
    plan = aw.compile_plan([a, b], R.compose([R.leaf(0), R.leaf(1)]))
    r = plan.evaluator().evaluate(plan.leaf_weights())
    # the semiring zero in the log encoding is +inf
    assert r.total == math.inf and r.log_total == -math.inf
    assert not r.gradient.any() and not r.counts.any()


def test_zero_weight_in_the_real_semiring():
    # Z = w1 * f + w2 * f with w1 = 0: d ln Z / d w1 = f / Z = 1 / w2, finite
    fst = _branches("real", 0.0, 0.5, 2.0)
    plan = aw.compile_plan([fst], R.leaf(0))
    ev = plan.evaluator(semiring="real")
    r = ev.evaluate(np.array([0.0, 0.5, 0.0, 2.0]))
    assert r.total == pytest.approx(1.0)
    assert r.gradient.tolist() == pytest.approx([2.0, 2.0, 0.0, 0.5])


def _loop(weight, final):
    fst = aw.Fst("real")
    fst.add_state()
    fst.start = 0
    fst.add_arc(0, 1, 1, weight, 0)
    fst.set_final(0, final)
    return fst


@pytest.mark.parametrize("p", [0.25, -0.5, 0.9])
def test_cyclic_plan_matches_the_geometric_series(p):
    # one state with a loop p and final f: Z = f / (1 - p); d ln Z / dp = 1 / (1 - p),
    # d ln Z / df = 1 / f
    f = 0.5
    plan = aw.compile_plan([_loop(p, f)], R.leaf(0))
    r = plan.evaluator(semiring="real").evaluate(np.array([p, f]))
    assert r.total == pytest.approx(f / (1 - p))
    assert r.gradient.tolist() == pytest.approx([1 / (1 - p), 1 / f])


def test_divergent_cycle_is_refused():
    plan = aw.compile_plan([_loop(1.5, 1.0)], R.leaf(0))
    ev = plan.evaluator(semiring="real")
    with pytest.raises(aw.DivergenceError):
        ev.evaluate(np.array([1.5, 1.0]))
    assert issubclass(aw.DivergenceError, aw.AlgorithmError)
    with pytest.raises(aw.DivergenceError, match="row 1"):
        ev.evaluate_many(np.array([[0.5, 1.0], [1.5, 1.0]]))


def test_wrong_length_is_refused():
    ev = aw.compile_plan([_loop(0.5, 1.0)], R.leaf(0)).evaluator(semiring="real")
    with pytest.raises(aw.InvalidMachineError):
        ev.evaluate(np.array([0.5]))


def test_compile_plan_batch_equals_single_compilations():
    a, b = _branches("log", 0.5, 1.5, 0.25), _branches("log", 0.25, 0.5, 0.0)
    recipe = R.compose([R.leaf(0), R.leaf(1)])
    jobs = [([a, b], recipe, None), ([b, a], recipe, [[1], None])]
    plans = aw.compile_plan_batch(jobs)
    for plan, (inputs, rec, obs) in zip(plans, jobs):
        single = aw.compile_plan(inputs, rec, observation=obs)
        assert plan.machine.num_states == single.machine.num_states
        assert plan.leaf_inputs.tolist() == single.leaf_inputs.tolist()
        assert plan.evaluator().evaluate(plan.leaf_weights()).log_total == pytest.approx(
            single.evaluator().evaluate(single.leaf_weights()).log_total
        )
