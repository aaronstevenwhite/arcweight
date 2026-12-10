"""Direct evaluation of fully observed recipes (``ObservedEvaluator``) against compiling
the plan for each observation and evaluating it (``Plan.evaluator``), against finite
differences, and in batches."""

import math

import numpy as np
import pytest

import arcweight as aw

R = aw.Recipe


def _edit(semiring, sigma=3):
    # one-state edit transducer: matches 0.1 (log) / 0.5 (real), substitutions,
    # deletions and insertions cheaper in probability
    real = semiring == "real"
    m = aw.MultiTapeFst(2, semiring)
    s = m.add_state()
    m.start = s
    m.set_final(s, 1.0 if real else 0.0)
    for a in range(1, sigma + 1):
        for b in range(1, sigma + 1):
            m.add_arc(s, [a, b], (0.05 if a == b else 0.01) if real else (0.1 if a == b else 3.0), s)
        m.add_arc(s, [a, 0], 0.01 if real else 4.0, s)
        m.add_arc(s, [0, a], 0.01 if real else 4.0, s)
    return m


def _two_tape(semiring, arcs, final):
    f = aw.Fst(semiring)
    f.add_states(2)
    f.start = 0
    for i, o, w in arcs:
        f.add_arc(0, i, o, w, 1)
    f.set_final(1, final)
    return f


CASES = {
    "leaf": lambda s: ([_edit(s)], R.leaf(0), [[1, 2, 3], [1, 3]]),
    "composed": lambda s: (
        [_edit(s), _edit(s)],
        R.compose([R.leaf(0), R.leaf(1)]),
        [[2, 1], [2, 2]],
    ),
    # the star of a one-arc-per-pair transducer: a cycle through the start state
    "cyclic": lambda s: (
        [_two_tape(s, [(1, 1, 0.5 if s == "real" else 0.7), (2, 2, 0.25 if s == "real" else 1.4)],
                   0.5 if s == "real" else 0.7)],
        R.closure(R.leaf(0)),
        [[1, 2, 1], [1, 2, 1]],
    ),
}


@pytest.mark.parametrize("semiring", ["log", "real"])
@pytest.mark.parametrize("case", list(CASES))
def test_equals_the_compiled_plan(case, semiring):
    inputs, recipe, words = CASES[case](semiring)
    obs = aw.ObservedEvaluator(inputs, recipe, semiring=semiring)
    theta = obs.leaf_weights()
    plan = aw.compile_plan(inputs, recipe, observation=words)
    assert theta.tolist() == plan.leaf_weights().tolist()
    expected = plan.evaluator(semiring=semiring).evaluate(theta)
    got = obs.evaluate(words, theta)
    assert got.log_total == pytest.approx(expected.log_total, rel=1e-9)
    assert got.total == pytest.approx(expected.total, rel=1e-9)
    assert got.gradient.tolist() == pytest.approx(expected.gradient.tolist(), rel=1e-7, abs=1e-12)
    assert got.counts.tolist() == pytest.approx(expected.counts.tolist(), rel=1e-7, abs=1e-12)


def test_gradient_matches_central_differences():
    inputs, recipe, words = CASES["composed"]("log")
    obs = aw.ObservedEvaluator(inputs, recipe)
    theta = obs.leaf_weights()
    grad = obs.evaluate(words, theta).gradient
    h = 1e-6
    for s in np.flatnonzero(np.isfinite(theta))[::7]:
        up, down = theta.copy(), theta.copy()
        up[s] += h
        down[s] -= h
        numeric = (obs.evaluate(words, up).log_total - obs.evaluate(words, down).log_total) / (2 * h)
        assert grad[s] == pytest.approx(numeric, abs=1e-6), s


def test_batch_equals_single_calls_under_permutation():
    obs = aw.ObservedEvaluator([_edit("log")], R.leaf(0))
    base = obs.leaf_weights()
    jobs = [([[1, 2][: k % 2 + 1], [3] * (k % 3 + 1)], base + 0.05 * k) for k in range(6)]
    order = [4, 1, 5, 0, 3, 2]
    totals, logs, residuals, grads, counts = obs.evaluate_many([jobs[k] for k in order])
    assert grads.shape == (6, obs.num_params)
    for row, k in enumerate(order):
        single = obs.evaluate(*jobs[k])
        assert logs[row] == pytest.approx(single.log_total)
        assert grads[row].tolist() == pytest.approx(single.gradient.tolist())
        assert counts[row].tolist() == pytest.approx(single.counts.tolist())


def test_refusals():
    obs = aw.ObservedEvaluator([_edit("log")], R.leaf(0))
    theta = obs.leaf_weights()
    with pytest.raises(aw.InvalidMachineError):
        obs.evaluate([[1, 2]], theta)  # one word for two tapes
    with pytest.raises(aw.InvalidMachineError):
        obs.evaluate([[1, 0], [1]], theta)  # epsilon in a word
    with pytest.raises(aw.InvalidMachineError):
        obs.evaluate([[1], [1]], theta[:-1])  # wrong length
    small = aw.ObservedEvaluator([_edit("log")], R.leaf(0), max_states=4)
    with pytest.raises(aw.BudgetExceededError):
        small.evaluate([[1, 2, 3], [1, 2, 3]], theta)
    with pytest.raises(aw.InvalidMachineError, match="row 1|job 1"):
        obs.evaluate_many([([[1], [1]], theta), ([[1]], theta)])


def test_unobservable_pair_has_zero_total():
    # a transducer that only maps 1 to 1: the observation (2, 2) has no path
    f = _two_tape("log", [(1, 1, 0.5)], 0.0)
    obs = aw.ObservedEvaluator([f], R.leaf(0))
    r = obs.evaluate([[2], [2]], obs.leaf_weights())
    assert r.log_total == -math.inf and not r.gradient.any()
