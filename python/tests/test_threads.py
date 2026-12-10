"""Concurrent use of one package from many threads: shared evaluators, compositions of
shared machines, array export and import, symbol tables. On a free-threaded interpreter
(``python3.14t``, the module declares that it does not need the GIL) the threads run in
parallel; on a GIL build they interleave at every GIL release. Every result must equal
the single-threaded one, and concurrent mutation of one object must be refused, never
corrupt it."""

import sys
import threading

import numpy as np
import pytest

import arcweight as aw

R = aw.Recipe
THREADS = 8
ROUNDS = 25


def _edit(sigma=4):
    m = aw.MultiTapeFst(2, "log")
    s = m.add_state()
    m.start = s
    m.set_final(s, 0.0)
    for a in range(1, sigma + 1):
        for b in range(1, sigma + 1):
            m.add_arc(s, [a, b], 0.1 if a == b else 3.0, s)
        m.add_arc(s, [a, 0], 4.0, s)
        m.add_arc(s, [0, a], 4.0, s)
    return m


def _chain(labels, weights):
    f = aw.Fst("tropical")
    f.add_states(len(labels) + 1)
    f.start = 0
    for i, (x, w) in enumerate(zip(labels, weights)):
        f.add_arc(i, x, x, w, i + 1)
    f.set_final(len(labels), 0.0)
    return f


def _run(work):
    errors = []
    barrier = threading.Barrier(THREADS)

    def body(k):
        try:
            barrier.wait()
            for r in range(ROUNDS):
                work(k, r)
        except BaseException as e:  # noqa: BLE001 - reported to the main thread
            errors.append(e)

    threads = [threading.Thread(target=body, args=(k,)) for k in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def test_the_module_declares_whether_it_needs_the_gil():
    # on a free-threaded interpreter importing the module must not turn the GIL back on
    if hasattr(sys, "_is_gil_enabled") and "t" in getattr(sys, "abiflags", ""):
        assert not sys._is_gil_enabled()


def test_one_evaluator_shared_by_many_threads():
    words = [[1, 2, 3, 4, 1], [1, 3, 3, 4]]
    plan = aw.compile_plan([_edit()], R.leaf(0), observation=words)
    ev = plan.evaluator()
    obs = aw.ObservedEvaluator([_edit()], R.leaf(0))
    theta = plan.leaf_weights()
    pairs = plan.input_weights()
    want = ev.evaluate(theta)
    want_obs = obs.evaluate(words, theta)

    def work(k, r):
        t = theta + 0.01 * ((k + r) % 3) * np.isfinite(theta)
        got = ev.evaluate(t)
        ref = ev.evaluate(t)
        assert got.log_total == ref.log_total
        assert np.array_equal(got.gradient, ref.gradient)
        assert ev.evaluate(theta).log_total == want.log_total
        assert ev.evaluate_inputs(pairs).log_total == want.log_total
        assert obs.evaluate(words, theta).log_total == want_obs.log_total
        _, logs, _, grads, _ = obs.evaluate_many([(words, theta), (words, t)])
        assert logs[0] == want_obs.log_total

    _run(work)


def test_compositions_and_arrays_of_shared_machines():
    a = _chain([1, 2, 3], [0.5, 1.0, 0.25])
    b = _chain([1, 2, 3], [0.25, 0.25, 0.25])
    table = aw.SymbolTable(["x", "y", "z"])
    a.output_symbols = table
    b.input_symbols = table
    want = aw.compose(a, b)
    want_arrays = want.to_arrays()

    def work(k, r):
        c = aw.compose(a, b)
        assert c == want and c.input_symbols is None and c.output_symbols is None
        arrays = c.to_arrays()
        assert np.array_equal(arrays.arc_weights, want_arrays.arc_weights)
        back = aw.Fst.from_arrays(arrays)
        assert back == want
        lazy = aw.LazyComposition(a, b).expand(max_states=100)
        assert aw.isomorphic(lazy, want) or lazy.num_arcs == want.num_arcs
        assert aw.shortest_distance(c).tolist() == aw.shortest_distance(want).tolist()

    _run(work)


def test_reading_one_numpy_array_from_many_threads():
    arrays = _chain([1, 2, 3, 4], [0.5, 1.0, 1.5, 2.0]).to_arrays()
    want = aw.Fst.from_arrays(arrays)

    def work(k, r):
        assert aw.Fst.from_arrays(arrays) == want

    _run(work)


def test_concurrent_mutation_of_one_machine_is_refused_or_serialized():
    # adding states from many threads to one machine: each call either succeeds or is
    # refused with RuntimeError (PyO3's borrow flag); the machine stays consistent
    f = aw.Fst("tropical")
    added = []
    lock = threading.Lock()

    def work(k, r):
        try:
            f.add_state()
        except RuntimeError:
            return
        with lock:
            added.append(1)

    _run(work)
    assert f.num_states == len(added)
    assert all(f.num_arcs_of(q) == 0 for q in f.states())


def test_one_table_changed_and_attached_from_many_threads():
    # copy-on-write under concurrency: half the threads add symbols to one table while
    # the others attach it to new machines. Each machine keeps the table as it was at one
    # moment of its attachment: read once every thread is done, its table is a prefix of
    # the final table (labels are dense and assigned in order) no shorter than the table
    # just before the attachment and no longer than just after it, so the additions made
    # after the attachment, which take the table far past that length, never reach it.
    # (The object a machine returns while the attached table is unchanged is that table
    # itself, which other threads may change after the read; the machine's table is
    # checked after the threads stop for that reason.)
    table = aw.SymbolTable()
    lock = threading.Lock()
    attached = []

    def work(k, r):
        if k % 2 == 0:
            assert table.add(f"s{k}-{r}") >= 1
        else:
            before = len(table)
            g = aw.Fst(input_symbols=table)
            after = len(table)
            with lock:
                attached.append((g, before, after))

    _run(work)
    final = table.symbols()
    assert len(final) == 1 + (THREADS // 2) * ROUNDS and len(set(final)) == len(final)
    assert len(attached) == (THREADS // 2) * ROUNDS
    for g, before, after in attached:
        held = g.input_symbols.symbols()
        assert before <= len(held) <= after and held == final[: len(held)]


def test_a_machines_table_read_from_many_threads_is_one_object():
    # the machine's table has no Python holder (the attached object changed after
    # attaching), so the first reads race to create one; every thread must get the same
    # object while any of them is alive
    table = aw.SymbolTable(["a"])
    f = _chain([1], [0.5])
    f.input_symbols = table
    table.add("b")
    lock = threading.Lock()
    held = []

    def work(k, r):
        got = f.input_symbols
        assert got.symbols() == ["<eps>", "a"] and got is not table
        with lock:
            held.append(got)

    _run(work)
    assert len(held) == THREADS * ROUNDS and len({id(t) for t in held}) == 1
