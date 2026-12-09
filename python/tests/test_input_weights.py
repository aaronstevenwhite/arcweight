"""Evaluation with weights given per input machine (``evaluate_inputs`` and
``evaluate_inputs_many`` of ``PlanEvaluator`` and ``ObservedEvaluator``) against the flat
parameter vector, against finite differences, and in batches; the pushed form of the
observed evaluator; the condition node's ``drop_tape``; and the one-state empty plan."""

import math

import numpy as np
import pytest

import arcweight as aw

R = aw.Recipe


def _edit(semiring, sigma=3, scale=1.0):
    # one-state edit transducer; `scale` makes two inputs differ
    real = semiring == "real"
    m = aw.MultiTapeFst(2, semiring)
    s = m.add_state()
    m.start = s
    m.set_final(s, 1.0 if real else 0.0)
    for a in range(1, sigma + 1):
        for b in range(1, sigma + 1):
            w = (0.05 if a == b else 0.01) * scale if real else (0.1 if a == b else 3.0) * scale
            m.add_arc(s, [a, b], w, s)
        m.add_arc(s, [a, 0], 0.01 * scale if real else 4.0 * scale, s)
        m.add_arc(s, [0, a], 0.01 * scale if real else 4.0 * scale, s)
    return m


def _two_tape(semiring, arcs, final):
    f = aw.Fst(semiring)
    f.add_states(2)
    f.start = 0
    for i, o, w in arcs:
        f.add_arc(0, i, o, w, 1)
    f.set_final(1, final)
    return f


def _cyclic(semiring):
    real = semiring == "real"
    return _two_tape(
        semiring,
        [(1, 1, 0.5 if real else 0.7), (2, 2, 0.25 if real else 1.4)],
        0.5 if real else 0.7,
    )


# each case: inputs, recipe, words; the composed case uses two different inputs and
# reuses the first one, so one input has two occurrences sharing its weights
CASES = {
    "leaf": lambda s: ([_edit(s)], R.leaf(0), [[1, 2, 3], [1, 3]]),
    "composed": lambda s: (
        [_edit(s), _edit(s, scale=1.5)],
        R.compose([R.leaf(0), R.leaf(1), R.leaf(0)]),
        [[2, 1], [2, 2]],
    ),
    "cyclic": lambda s: ([_cyclic(s)], R.closure(R.leaf(0)), [[1, 2, 1], [1, 2, 1]]),
}


def _flat(pairs):
    return np.concatenate([np.concatenate([a, f]) for a, f in pairs])


def _assert_pairs_equal_flat(pairs, flat, layout):
    arcs, finals = layout
    ends = list(arcs[1:]) + [len(flat)]
    assert len(pairs) == len(arcs)
    for (a, f), start, mid, end in zip(pairs, arcs, finals, ends):
        assert a.dtype == np.float64 and f.dtype == np.float64
        assert a.tolist() == pytest.approx(flat[start:mid].tolist(), rel=1e-12, abs=1e-300)
        assert f.tolist() == pytest.approx(flat[mid:end].tolist(), rel=1e-12, abs=1e-300)


@pytest.mark.parametrize("semiring", ["log", "real"])
@pytest.mark.parametrize("case", list(CASES))
def test_plan_evaluator_inputs_equal_the_flat_vector(case, semiring):
    inputs, recipe, words = CASES[case](semiring)
    plan = aw.compile_plan(inputs, recipe, observation=words)
    ev = plan.evaluator(semiring=semiring)
    pairs = plan.input_weights()
    assert len(pairs) == len(inputs)
    assert _flat(pairs).tolist() == plan.leaf_weights().tolist()
    flat = ev.evaluate(plan.leaf_weights())
    got = ev.evaluate_inputs(pairs)
    assert (got.total, got.log_total, got.residual) == (flat.total, flat.log_total, flat.residual)
    _assert_pairs_equal_flat(got.gradient, flat.gradient, ev.layout())
    _assert_pairs_equal_flat(got.counts, flat.counts, ev.layout())


@pytest.mark.parametrize("semiring", ["log", "real"])
@pytest.mark.parametrize("case", list(CASES))
def test_observed_evaluator_inputs_equal_the_flat_vector(case, semiring):
    inputs, recipe, words = CASES[case](semiring)
    obs = aw.ObservedEvaluator(inputs, recipe, semiring=semiring)
    pairs = obs.input_weights()
    assert _flat(pairs).tolist() == obs.leaf_weights().tolist()
    flat = obs.evaluate(words, obs.leaf_weights())
    got = obs.evaluate_inputs(words, pairs)
    assert (got.total, got.log_total, got.residual) == (flat.total, flat.log_total, flat.residual)
    _assert_pairs_equal_flat(got.gradient, flat.gradient, obs.layout())
    _assert_pairs_equal_flat(got.counts, flat.counts, obs.layout())
    # and both equal the compiled plan's per-input evaluation
    plan = aw.compile_plan(inputs, recipe, observation=words)
    want = plan.evaluator(semiring=semiring).evaluate_inputs(pairs)
    assert got.log_total == pytest.approx(want.log_total, rel=1e-9)
    for (ga, gf), (wa, wf) in zip(got.gradient, want.gradient):
        assert ga.tolist() == pytest.approx(wa.tolist(), rel=1e-7, abs=1e-12)
        assert gf.tolist() == pytest.approx(wf.tolist(), rel=1e-7, abs=1e-12)


def test_hand_derived_real_gradient_per_input():
    # one arc 1:1 of weight a into a state of final weight f: z = a f,
    # d ln z / d a = 1 / a, d ln z / d f = 1 / f, the start state's final weight unused
    m = aw.MultiTapeFst(2, "real")
    s, t = m.add_state(), m.add_state()
    m.start = s
    m.set_final(t, 1.0)
    m.add_arc(s, [1, 1], 1.0, t)
    ev = aw.compile_plan([m], R.leaf(0)).evaluator(semiring="real")
    r = ev.evaluate_inputs([(np.array([0.5]), np.array([0.0, 2.0]))])
    assert r.total == 1.0
    assert r.gradient[0][0].tolist() == [2.0]
    assert r.gradient[0][1].tolist() == [0.0, 0.5]
    assert r.counts[0][0].tolist() == [1.0] and r.counts[0][1].tolist() == [0.0, 1.0]


def test_occurrences_get_their_own_weights_when_listed_twice():
    # the same machine listed twice and named once per occurrence: one pair per
    # occurrence; with equal weights the total equals the shared form
    e = _edit("log")
    words = [[2, 1], [2, 2]]
    shared = aw.compile_plan([e], R.compose([R.leaf(0), R.leaf(0)]), observation=words)
    apart = aw.compile_plan([e, e], R.compose([R.leaf(0), R.leaf(1)]), observation=words)
    s = shared.evaluator().evaluate_inputs(shared.input_weights())
    a = apart.evaluator().evaluate_inputs(apart.input_weights())
    assert a.log_total == pytest.approx(s.log_total, rel=1e-12)
    # the shared gradient is the sum of the two occurrences' gradients
    (sa, sf), = s.gradient
    (a0, f0), (a1, f1) = a.gradient
    assert sa.tolist() == pytest.approx((a0 + a1).tolist(), rel=1e-9, abs=1e-15)
    assert sf.tolist() == pytest.approx((f0 + f1).tolist(), rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("which", ["plan", "observed"])
def test_gradient_per_input_matches_central_differences(which):
    inputs, recipe, words = CASES["composed"]("log")
    if which == "plan":
        ev = aw.compile_plan(inputs, recipe, observation=words).evaluator()
        pairs = aw.compile_plan(inputs, recipe, observation=words).input_weights()

        def run(p):
            return ev.evaluate_inputs(p)
    else:
        obs = aw.ObservedEvaluator(inputs, recipe)
        pairs = obs.input_weights()

        def run(p):
            return obs.evaluate_inputs(words, p)

    grad = run(pairs).gradient
    h = 1e-6
    for i, (arcs, finals) in enumerate(pairs):
        for part, array in ((0, arcs), (1, finals)):
            for s in np.flatnonzero(np.isfinite(array))[::5]:
                up = [(a.copy(), f.copy()) for a, f in pairs]
                down = [(a.copy(), f.copy()) for a, f in pairs]
                up[i][part][s] += h
                down[i][part][s] -= h
                numeric = (run(up).log_total - run(down).log_total) / (2 * h)
                assert grad[i][part][s] == pytest.approx(numeric, abs=1e-6), (i, part, s)


def test_plan_batch_equals_single_calls_under_permutation():
    inputs, recipe, words = CASES["composed"]("log")
    plan = aw.compile_plan(inputs, recipe, observation=words)
    ev = plan.evaluator()
    base = plan.input_weights()
    batch = [[(a + 0.03 * k * np.isfinite(a), f + 0.02 * k * np.isfinite(f)) for a, f in base]
             for k in range(5)]
    order = [3, 0, 4, 2, 1]
    stacked = [(np.stack([batch[k][i][0] for k in order]), np.stack([batch[k][i][1] for k in order]))
               for i in range(len(base))]
    totals, logs, residuals, grads, counts = ev.evaluate_inputs_many(stacked)
    assert totals.shape == logs.shape == residuals.shape == (5,)
    assert len(grads) == len(counts) == len(base)
    for i, (a, f) in enumerate(base):
        assert grads[i][0].shape == counts[i][0].shape == (5, a.size)
        assert grads[i][1].shape == counts[i][1].shape == (5, f.size)
    for row, k in enumerate(order):
        single = ev.evaluate_inputs(batch[k])
        assert totals[row] == single.total and logs[row] == single.log_total
        for i in range(len(base)):
            assert grads[i][0][row].tolist() == single.gradient[i][0].tolist()
            assert grads[i][1][row].tolist() == single.gradient[i][1].tolist()
            assert counts[i][0][row].tolist() == single.counts[i][0].tolist()
            assert counts[i][1][row].tolist() == single.counts[i][1].tolist()


def test_observed_batch_equals_single_calls_under_permutation():
    inputs, recipe, _ = CASES["composed"]("real")
    obs = aw.ObservedEvaluator(inputs, recipe, semiring="real")
    base = obs.input_weights()
    jobs = [([[1, 2][: k % 2 + 1], [3] * (k % 3 + 1)],
             [(a * (1 + 0.1 * k), f) for a, f in base]) for k in range(6)]
    order = [4, 1, 5, 0, 3, 2]
    totals, logs, residuals, grads, counts = obs.evaluate_inputs_many([jobs[k] for k in order])
    for row, k in enumerate(order):
        single = obs.evaluate_inputs(*jobs[k])
        flat = obs.evaluate(jobs[k][0], _flat(jobs[k][1]))
        assert totals[row] == single.total == flat.total
        for i in range(len(base)):
            assert grads[i][0][row].tolist() == single.gradient[i][0].tolist()
            assert grads[i][1][row].tolist() == single.gradient[i][1].tolist()
            assert counts[i][0][row].tolist() == single.counts[i][0].tolist()


def test_per_input_refusals():
    inputs, recipe, words = CASES["composed"]("log")
    plan = aw.compile_plan(inputs, recipe, observation=words)
    ev = plan.evaluator()
    obs = aw.ObservedEvaluator(inputs, recipe)
    pairs = plan.input_weights()
    (a0, f0), (a1, f1) = pairs
    with pytest.raises(aw.InvalidMachineError, match="2 inputs, got 1"):
        ev.evaluate_inputs(pairs[:1])
    with pytest.raises(aw.InvalidMachineError, match="input 1 needs"):
        ev.evaluate_inputs([(a0, f0), (a1[:-1], f1)])
    with pytest.raises(aw.InvalidMachineError, match="input 0 needs"):
        obs.evaluate_inputs(words, [(a0, f0[:-1]), (a1, f1)])
    with pytest.raises(TypeError):
        ev.evaluate_inputs([(a0.astype(np.float32), f0), (a1, f1)])
    with pytest.raises(TypeError):
        ev.evaluate_inputs(_flat(pairs))
    with pytest.raises(aw.InvalidMachineError):
        obs.evaluate_inputs([[1, 0], [1]], pairs)  # epsilon in a word
    # batches: a row count that differs between arrays, a job naming its index
    rows = [(np.stack([a, a]), np.stack([f, f])) for a, f in pairs]
    rows[1] = (rows[1][0][:1], rows[1][1][:1])
    with pytest.raises(aw.InvalidMachineError, match="same number of rows"):
        ev.evaluate_inputs_many(rows)
    with pytest.raises(aw.InvalidMachineError, match="job 1"):
        obs.evaluate_inputs_many([(words, pairs), (words, pairs[:1])])
    with pytest.raises(aw.InvalidMachineError, match="job 1"):
        obs.evaluate_inputs_many([(words, pairs), ([[1]], pairs)])
    # a divergent cycle names its row
    loop = aw.Fst("real")
    loop.add_states(1)
    loop.start = 0
    loop.add_arc(0, 1, 1, 0.5, 0)
    loop.set_final(0, 1.0)
    lev = aw.compile_plan([loop], R.leaf(0)).evaluator(semiring="real")
    (la, lf), = aw.compile_plan([loop], R.leaf(0)).input_weights()
    with pytest.raises(aw.DivergenceError, match="row 1"):
        lev.evaluate_inputs_many([(np.stack([la, la * 0 + 1.5]), np.stack([lf, lf]))])


def test_pushed_observed_evaluator_equals_the_shared_one():
    for case in CASES:
        inputs, recipe, words = CASES[case]("log")
        shared = aw.ObservedEvaluator(inputs, recipe)
        pushed = aw.ObservedEvaluator.new_pushed(inputs, recipe)
        assert shared.shares_expansion and not pushed.shares_expansion
        assert pushed.num_params == shared.num_params
        theta = shared.leaf_weights()
        a, b = shared.evaluate(words, theta), pushed.evaluate(words, theta)
        assert b.log_total == pytest.approx(a.log_total, rel=1e-9)
        assert b.gradient.tolist() == pytest.approx(a.gradient.tolist(), rel=1e-7, abs=1e-12)
        p = pushed.evaluate_inputs(words, pushed.input_weights())
        assert p.log_total == b.log_total


def _ring(n):
    # n states in a ring reading 1:1 with weight 0.5, every state final with weight 1
    m = aw.MultiTapeFst(2, "real")
    for _ in range(n):
        m.add_state()
    m.start = 0
    for i in range(n):
        m.add_arc(i, [1, 1], 0.5, (i + 1) % n)
        m.set_final(i, 1.0)
    return m


def test_constructor_falls_back_to_the_pushed_form_when_the_expansion_is_refused():
    # the ring composed with itself has 10 states, over a budget of 8; observed on
    # one symbol it needs 2, so the constructor compiles each observation instead
    m = _ring(10)
    recipe = R.compose([R.leaf(0), R.leaf(0)])
    ev = aw.ObservedEvaluator([m], recipe, semiring="real", max_states=8)
    assert not ev.shares_expansion
    r = ev.evaluate([[1], [1]], ev.leaf_weights())
    # z = 0.5 * 0.5 * final 1 = 0.25
    assert r.total == pytest.approx(0.25)
    plan = aw.compile_plan([m], recipe, observation=[[1], [1]], max_states=8)
    assert plan.evaluator(semiring="real").evaluate(plan.leaf_weights()).total == r.total


def test_dense_product_over_the_budget_is_compiled_not_refused():
    # one state with loops eps:eps / 0.5 and 1:1 / 0.25, final 1. The dense product of
    # states and cells for ("1 1", "1 1") is 9, over a budget of 3; compiled, the plan
    # has the 3 states (0,0), (1,1), (2,2), so a budget of 3 gives the plan path's
    # result and a budget of 2 is refused by both
    m = aw.MultiTapeFst(2, "real")
    s = m.add_state()
    m.start = s
    m.set_final(s, 1.0)
    m.add_arc(s, [0, 0], 0.5, s)
    m.add_arc(s, [1, 1], 0.25, s)
    words = [[1, 1], [1, 1]]
    for limit, fits in ((3, True), (2, False)):
        ev = aw.ObservedEvaluator([m], R.leaf(0), semiring="real", max_states=limit)
        assert ev.shares_expansion
        if fits:
            got = ev.evaluate(words, ev.leaf_weights())
            plan = aw.compile_plan([m], R.leaf(0), observation=words, max_states=limit)
            want = plan.evaluator(semiring="real").evaluate(plan.leaf_weights())
            assert got.total == want.total
            assert got.gradient.tolist() == want.gradient.tolist()
            # z = (1/(1-x)) a (1/(1-x)) a (1/(1-x)) with x = 1/2, a = 1/4
            assert got.total == pytest.approx(0.5)
        else:
            with pytest.raises(aw.BudgetExceededError):
                ev.evaluate(words, ev.leaf_weights())
            with pytest.raises(aw.BudgetExceededError):
                aw.compile_plan([m], R.leaf(0), observation=words, max_states=limit)


def test_condition_can_drop_the_conditioned_tape():
    # a maps 1 to 2 (0.5) and 3 to 4 (0.25); conditioning tape 0 on "1" keeps the pair
    # (1, 2), and with drop_tape the result reads only the output tape: {"2": 0.5}
    a = _two_tape("probability", [(1, 2, 0.5), (3, 4, 0.25)], 1.0)
    kept = aw.compile_plan([a], R.condition(R.leaf(0), 0, [1]))
    dropped = aw.compile_plan([a], R.condition(R.leaf(0), 0, [1], drop_tape=True))
    assert kept.machine.num_tapes == 2 and dropped.machine.num_tapes == 1
    arrays = dropped.machine.to_arrays()
    labels = arrays.arc_labels[0][arrays.arc_labels[0] != 0].tolist()
    assert labels == [2]
    total = dropped.evaluator(semiring="real").evaluate(dropped.leaf_weights()).total
    assert total == pytest.approx(0.5)
    assert repr(R.condition(R.leaf(0), 0, [1], drop_tape=True)).endswith("drop_tape: true })")


def test_an_empty_plan_is_its_start_state_alone():
    # nothing matches: a writes 2, b reads 5. The plan has one state (the start state,
    # not final, no arcs), its provenance names no leaf state, and it is one acyclic
    # component
    a = _two_tape("log", [(1, 2, 0.5)], 0.0)
    b = _two_tape("log", [(5, 5, 0.0)], 0.0)
    plan = aw.compile_plan([a, b], R.compose([R.leaf(0), R.leaf(1)]))
    arrays = plan.machine.to_arrays()
    assert plan.machine.num_states == 1 and arrays.start == 0
    assert arrays.num_arcs == 0 and arrays.final_weights.tolist() == [math.inf]
    assert plan.provenance.state_leaves.tolist() == [[-1, -1]]
    assert plan.num_components == 1 and plan.component_cyclic.tolist() == [False]
    r = plan.evaluator().evaluate(plan.leaf_weights())
    assert r.total == math.inf and r.log_total == -math.inf
