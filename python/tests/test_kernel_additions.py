"""On-demand replacement (``LazyReplace``, alone and as an operand of
``LazyComposition``), value-preserving semiring conversion (``convert_semiring``) and its
refusals, a converter that refuses (``weight_convert``), and the kernel's behaviour
changes: a cost of minus infinity is a weight, and a plan's statistics count the form it
built."""

import math

import numpy as np
import pytest

import arcweight as aw
from oracle import relation

R = aw.Recipe


def _chain(semiring, labels, weights, final):
    fst = aw.Fst(semiring)
    fst.add_states(len(labels) + 1)
    fst.start = 0
    for i, (label, w) in enumerate(zip(labels, weights)):
        fst.add_arc(i, label, label, w, i + 1)
    fst.set_final(len(labels), final)
    return fst


def _anbn(semiring="probability"):
    # S -> 1 S 2 | eps (S = 100): the strings 1^n 2^n, not right-linear
    one = 1.0 if semiring == "probability" else 0.0
    s = aw.Fst(semiring)
    s.add_states(4)
    s.start = 0
    s.set_final(0, one)
    s.set_final(3, one)
    s.add_arc(0, 1, 1, one, 1)
    s.add_arc(1, 100, 100, one, 2)
    s.add_arc(2, 2, 2, one, 3)
    return {100: s}


def _word(xs, semiring="probability"):
    return _chain(semiring, xs, [1.0] * len(xs), 1.0)


# --- LazyReplace --------------------------------------------------------------------------


def test_lazy_replace_of_a_non_recursive_grammar_materializes_to_the_eager_relation():
    # root 100: 1 then the non-terminal 200 then 4; 200: 2 3 or 5. Relation (tropical):
    # "1 2 3 4" with 0.5 + 1 + 2 + 0.25 and "1 5 4" with 0.5 + 3 + 0.25
    root = _chain("tropical", (1, 200, 4), (0.5, 0.0, 0.25), 0.0)
    rule = aw.Fst("tropical")
    rule.add_states(3)
    rule.start = 0
    rule.add_arc(0, 2, 2, 1.0, 1)
    rule.add_arc(1, 3, 3, 2.0, 2)
    rule.add_arc(0, 5, 5, 3.0, 2)
    rule.set_final(2, 0.0)
    grammar = {100: root, 200: rule}
    lazy = aw.LazyReplace(100, grammar, max_states=100)
    assert (lazy.root, lazy.max_states, lazy.semiring) == (100, 100, "tropical")
    expected = {((1, 2, 3, 4), (1, 2, 3, 4)): 3.75, ((1, 5, 4), (1, 5, 4)): 3.75}
    assert relation(lazy.materialize(), 24) == expected
    assert relation(aw.replace(100, grammar), 24) == expected


def test_lazy_replace_of_a_right_linear_grammar_is_finite():
    # S -> 1 S | 2: the strings 1^n 2, as the eager replace expands them
    s = aw.Fst()
    s.add_states(3)
    s.start = 0
    s.add_arc(0, 1, 1, 0.0, 1)
    s.add_arc(1, 100, 100, 0.0, 2)
    s.add_arc(0, 2, 2, 0.0, 2)
    s.set_final(2, 0.0)
    lazy = aw.LazyReplace(100, {100: s}).materialize()
    short = {k: w for k, w in relation(lazy, 40).items() if len(k[0]) <= 6}
    assert short == {((1,) * n + (2,), (1,) * n + (2,)): 0.0 for n in range(6)}


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_a_non_right_linear_grammar_is_read_on_demand_by_composition(k):
    grammar = aw.LazyReplace(100, _anbn(), max_states=1000)
    inside = aw.LazyComposition(_word([1] * k + [2] * k), grammar).expand(max_states=1000)
    outside = aw.LazyComposition(_word([1] * k + [2] * (k + 1)), grammar).expand(max_states=1000)
    assert aw.total_weight(inside) == 1.0
    assert aw.total_weight(outside) == 0.0
    # the grammar on the left and the acceptor on the right give the same relation
    right = aw.LazyComposition(grammar, _word([1] * k + [2] * k)).expand(max_states=1000)
    assert relation(right, 40) == relation(inside, 40) == {((1,) * k + (2,) * k,) * 2: 1.0}


def test_materializing_an_infinite_grammar_is_refused_by_the_budget():
    with pytest.raises(aw.BudgetExceededError):
        aw.LazyReplace(100, _anbn(), max_states=50).materialize()


def test_lazy_replace_honours_its_state_budget():
    # a chain of 6 arcs has 7 states: a budget of 7 builds it, 6 is refused
    grammar = {100: _chain("tropical", (1, 2, 3, 4, 5, 6), (0.0,) * 6, 0.0)}
    assert aw.LazyReplace(100, grammar, max_states=7).materialize().num_states == 7
    with pytest.raises(aw.BudgetExceededError):
        aw.LazyReplace(100, grammar, max_states=6).materialize()
    # the budget of the grammar applies inside a composition too
    with pytest.raises(aw.BudgetExceededError):
        aw.LazyComposition(aw.LazyReplace(100, _anbn(), max_states=3), _word([1, 1, 2, 2])).expand()


def test_lazy_replace_refusals():
    with pytest.raises(aw.SemiringError):
        aw.LazyReplace(100, {100: _word([1]), 200: _word([2], "log")})
    with pytest.raises(ValueError):
        aw.LazyReplace(100, {})
    grammar = aw.LazyReplace(100, _anbn())
    with pytest.raises(aw.SemiringError):
        aw.LazyComposition(_word([1], "log"), grammar)
    with pytest.raises(TypeError):
        aw.LazyComposition(_word([1]), "not a machine")
    # provenance refers to the operands' arcs, which a grammar has only on demand
    with pytest.raises(aw.InvalidMachineError, match="LazyReplace"):
        aw.LazyComposition(_word([1, 2]), grammar).expand_with_provenance()


# --- semiring conversion --------------------------------------------------------------------


def _probability_machine():
    p = aw.Fst("probability")
    p.add_states(3)
    p.start = 0
    p.add_arc(0, 1, 1, 0.25, 1)
    p.add_arc(0, 2, 2, 0.75, 2)
    p.add_arc(1, 3, 3, 0.5, 2)
    p.set_final(2, 1.0)
    return p


def _masses(fst):
    # the relation as masses, whatever the convention of the semiring
    rel = relation(fst, 24)
    if fst.semiring in ("log", "tropical"):
        return {k: math.exp(-w) for k, w in rel.items()}
    return {k: float(w) for k, w in rel.items()}


@pytest.mark.parametrize("target", ["log", "real"])
def test_embeddings_keep_every_path_mass(target):
    p = _probability_machine()
    converted = aw.convert_semiring(p, target)
    assert converted.semiring == target
    got, want = _masses(converted), _masses(p)
    assert got.keys() == want.keys()
    for k in want:
        assert got[k] == pytest.approx(want[k], rel=1e-12)
    # and back to probabilities within rounding
    back = aw.convert_semiring(converted, "probability")
    assert [a.weight for q in back.states() for a in back.arcs(q)] == pytest.approx(
        [a.weight for q in p.states() for a in p.arcs(q)], rel=1e-12
    )


def test_tropical_and_log_convert_cost_for_cost_and_boolean_gives_the_support():
    t = _chain("tropical", (1, 2), (0.5, 1.5), 0.25)
    log = aw.convert_semiring(t, "log")
    assert [a.weight for q in log.states() for a in log.arcs(q)] == [0.5, 1.5]
    assert relation(aw.convert_semiring(log, "tropical")) == relation(t)
    support = aw.convert_semiring(_probability_machine(), "boolean")
    assert set(relation(support, 24)) == set(relation(_probability_machine(), 24))


def test_integer_conversions_are_exact_and_refuse_non_integers():
    r = _chain("real", (1,), (3.0,), 2.0)
    i = aw.convert_semiring(r, "integer")
    assert i.semiring == "integer" and relation(i) == {((1,), (1,)): 6}
    assert relation(aw.convert_semiring(i, "real")) == {((1,), (1,)): 6.0}
    with pytest.raises(aw.InvalidMachineError, match="integer"):
        aw.convert_semiring(_chain("real", (1,), (0.5,), 1.0), "integer")


def test_conversion_refusals_name_the_weight():
    # a negative value is not a probability or a log weight
    neg = _chain("real", (1,), (-0.5,), 1.0)
    for target in ("probability", "log"):
        with pytest.raises(aw.InvalidMachineError, match="-0.5"):
            aw.convert_semiring(neg, target)
    # a log cost of -inf is an infinite mass: refused out of the log semiring
    inf = _chain("log", (1,), (-math.inf,), 0.0)
    with pytest.raises(aw.InvalidMachineError, match="infinite"):
        aw.convert_semiring(inf, "probability")
    # pairs without a value-preserving conversion
    for source, target in (("tropical", "probability"), ("min", "real"), ("log", "max")):
        with pytest.raises(aw.SemiringError, match="no value-preserving conversion"):
            aw.convert_semiring(aw.Fst(source), target)


def test_conversion_keeps_symbol_tables_and_converting_to_the_same_semiring_copies():
    p = _probability_machine()
    p.input_symbols = aw.SymbolTable(["<eps>", "a", "b", "c"])
    log = aw.convert_semiring(p, "log")
    assert log.input_symbols == p.input_symbols
    same = aw.convert_semiring(p, "probability")
    assert same is not p and relation(same, 24) == relation(p, 24)


def test_weight_convert_stops_at_a_refusing_converter():
    # the 0.4.0 Rust try_weight_convert: in Python, the converter raises
    def refuse_negative(w):
        if w < 0:
            raise ValueError(f"{w} is negative")
        return w

    ok = aw.weight_convert(_chain("real", (1,), (0.5,), 1.0), refuse_negative, "probability")
    assert relation(ok) == {((1,), (1,)): 0.5}
    with pytest.raises(ValueError, match="-0.5 is negative"):
        aw.weight_convert(_chain("real", (1,), (-0.5,), 1.0), refuse_negative, "probability")


# --- behaviour changes ----------------------------------------------------------------------


@pytest.mark.parametrize("semiring", ["tropical", "log"])
def test_a_cost_of_minus_infinity_is_a_weight_not_zero(semiring):
    # a final weight of -inf (an infinite mass) keeps the state final; only +inf is zero
    f = aw.Fst(semiring)
    f.add_states(2)
    f.start = 0
    f.add_arc(0, 1, 1, 0.0, 1)
    f.set_final(1, -math.inf)
    assert f.is_final(1) and f.final_weight(1) == -math.inf
    assert f.to_arrays().final_weights.tolist() == [math.inf, -math.inf]
    assert relation(f) == {((1,), (1,)): -math.inf}
    f.set_final(1, math.inf)
    assert not f.is_final(1)


def _ring(n):
    m = aw.MultiTapeFst(2, "real")
    for _ in range(n):
        m.add_state()
    m.start = 0
    for i in range(n):
        m.add_arc(i, [1, 1], 0.5, (i + 1) % n)
        m.set_final(i, 1.0)
    return m


def test_plan_statistics_count_the_form_built():
    # the ring of 1000 states composed with itself has 1000 states unobserved; observed
    # on one symbol per tape the observation is pushed into the composition (the
    # unobserved expansion exceeds 64 moves per observation cell), which visits a few
    # states only. The plan's statistics count that, not the abandoned probe.
    m = _ring(1000)
    recipe = R.compose([R.leaf(0), R.leaf(0)])
    full = aw.compile_plan([m], recipe)
    assert full.stats.visited_states >= 1000
    observed = aw.compile_plan([m], recipe, observation=[[1], [1]])
    assert observed.stats.visited_states < 10
    r = observed.evaluator(semiring="real").evaluate(observed.leaf_weights())
    assert r.total == pytest.approx(0.25)
    assert np.isfinite(r.gradient).all()


def test_randgen_with_a_seed_is_reproducible():
    # two accepting paths of equal weight; the same seed draws the same sample, and every
    # sampled string is one of the two
    f = aw.Fst("probability")
    f.add_states(2)
    f.start = 0
    f.add_arc(0, 1, 1, 0.5, 1)
    f.add_arc(0, 2, 2, 0.5, 1)
    f.set_final(1, 1.0)
    a = relation(aw.randgen(f, 20, seed=11), 4)
    b = relation(aw.randgen(f, 20, seed=11), 4)
    assert a == b and set(a) <= {((1,), (1,)), ((2,), (2,))}


# --- symbol tables through the core crate's interchange ---------------------------------


def test_exported_tables_are_the_tables_as_attached():
    # a machine keeps a table as it was when attached, as in OpenFst: with pywrapfst
    # 2.1.7, after m.set_input_symbols(t) and t.add_symbol("b"), m.input_symbols() still
    # has 2 symbols while t has 3, and m.input_symbols() is not t (SetInputSymbols stores
    # a copy). The arrays carry the machine's tables, so an export after the change still
    # holds the table as attached, and an import gives the machine that table
    table = aw.SymbolTable(["a"])
    f = aw.Fst("tropical")
    f.add_states(2)
    f.start = 0
    f.add_arc(0, 1, 1, 0.5, 1)
    f.set_final(1, 0.0)
    f.input_symbols = table
    arrays = f.to_arrays()
    # unchanged, the attached object is the machine's and the arrays' table
    assert f.input_symbols is table and arrays.symbols[0] is table and arrays.symbols[1] is None
    assert aw.Fst.from_arrays(arrays).input_symbols is table
    table.add("b")
    assert table.symbols() == ["<eps>", "a", "b"]
    assert f.input_symbols.symbols() == ["<eps>", "a"] and f.input_symbols is not table
    assert arrays.symbols[0].symbols() == ["<eps>", "a"] and arrays.symbols[0] is not table
    later = f.to_arrays()
    assert later.symbols[0].symbols() == ["<eps>", "a"] and later.symbols[0] is not table
    back = aw.Fst.from_arrays(later)
    assert back.input_symbols.symbols() == ["<eps>", "a"] and back.output_symbols is None
    # the arrays are validated against the table as attached: label 2 ("b") is not in it
    # until the changed table is attached again
    f.add_arc(0, 2, 2, 0.5, 1)
    with pytest.raises(aw.InvalidMachineError, match="symbol table lacks"):
        aw.Fst.from_arrays(f.to_arrays())
    f.input_symbols = table
    again = f.to_arrays()
    assert again.symbols[0] is table and aw.Fst.from_arrays(again).input_symbols is table
    # the same for the tapes of a multi-tape machine
    m = aw.MultiTapeFst(3, "log", symbols=[None, table, aw.SymbolTable(["x"])])
    out = m.to_arrays()
    assert out.symbols[1] is table and out.symbols[2].symbols() == ["<eps>", "x"]
    table.add("c")
    assert m.symbols[1].symbols() == ["<eps>", "a", "b"] and m.symbols[1] is not table
    restored = aw.MultiTapeFst.from_arrays(out)
    assert [t is None or t.symbols() for t in restored.symbols] == [True, ["<eps>", "a", "b"], ["<eps>", "x"]]
    assert restored.symbols[1] is not table


def test_a_table_changed_after_attaching_makes_machines_incompatible_until_reattached():
    # pywrapfst 2.1.7: a machine attached to a table t before t.add_symbol("b") keeps the
    # table without "b" while a machine attached after it has the table with "b"; their
    # tables differ, so OpenFst refuses compose ("Output symbol table of 1st argument
    # does not match input symbol table of 2nd argument") and union ("Input/output symbol
    # tables of 1st argument do not match"), and attaching t to the first machine again
    # makes them compatible (the composition then has t's three symbols)
    table = aw.SymbolTable(["a"])

    def machine():
        f = aw.Fst()
        f.add_states(2)
        f.start = 0
        f.add_arc(0, 1, 1, 0.0, 1)
        f.set_final(1, 0.0)
        f.input_symbols = table
        f.output_symbols = table
        return f

    a = aw.Fst.from_arrays(machine().to_arrays())
    table.add("b")
    b = aw.Fst.from_arrays(machine().to_arrays())
    assert a.output_symbols.symbols() == ["<eps>", "a"]
    assert b.input_symbols is table and b.input_symbols.symbols() == ["<eps>", "a", "b"]
    refusing = {
        "compose": lambda **k: aw.compose(a, b, **k),
        "compose_bounded": lambda **k: aw.compose_bounded(a, b, 10, **k)[0],
        "LazyComposition": lambda **k: aw.LazyComposition(a, b, **k).expand(),
    }
    for name, call in refusing.items():
        with pytest.raises(aw.IncompatibleSymbolsError, match="incompatible symbol tables"):
            call()
        # composing anyway gives the relation and the outer tapes' tables
        out = call(check_symbols=False)
        assert relation(out) == {((1,), (1,)): 0.0}, name
        assert out.input_symbols.symbols() == ["<eps>", "a"] and out.output_symbols is table, name
    for op in (aw.union, aw.concat):
        with pytest.raises(aw.IncompatibleSymbolsError, match="incompatible symbol tables"):
            op(a, b)
    # attached again, the tables are the same and every operation accepts the machines
    a.input_symbols = table
    a.output_symbols = table
    assert relation(aw.compose(a, b)) == {((1,), (1,)): 0.0}
    assert relation(aw.union(a, b)) == {((1,), (1,)): 0.0}
    assert relation(aw.LazyComposition(a, b).expand()) == {((1,), (1,)): 0.0}
    assert aw.compose(a, b).input_symbols is table and len(aw.compose(a, b).input_symbols) == 3
    # tables that differ are still refused
    b.input_symbols = aw.SymbolTable(["z"])
    with pytest.raises(aw.SymbolTableError):
        aw.compose(a, b)


def test_result_tables_follow_the_core_crates_rules():
    # OpenFst's rules, as the core crate applies them: union and concatenation take the
    # first operand's table per tape or else the second's; intersection and composition
    # take the first operand's input table and the second's output table; decode restores
    # the tables of the machine that was encoded
    t = aw.SymbolTable(["a"])

    def m(i=None, o=None):
        f = aw.Fst()
        f.add_states(2)
        f.start = 0
        f.add_arc(0, 1, 1, 0.0, 1)
        f.set_final(1, 0.0)
        f.input_symbols, f.output_symbols = i, o
        return f

    for op in (aw.union, aw.concat):
        r = op(m(), m(t, t))
        assert r.input_symbols is t and r.output_symbols is t
    r = aw.union_with_provenance(m(), m(t, t))[0]
    assert r.input_symbols is t and r.output_symbols is t
    for op in (aw.intersect, aw.compose):
        r = op(m(), m(t, t))
        assert r.input_symbols is None and r.output_symbols is t
    coded, table = aw.encode(m(t, None))
    assert coded.input_symbols is None
    back = aw.decode(coded, table)
    assert back.input_symbols is t and back.output_symbols is None


def test_incompatible_middle_tables_are_refused_unless_check_symbols_is_false():
    def m(i=None, o=None):
        f = aw.Fst()
        f.add_states(2)
        f.start = 0
        f.add_arc(0, 1, 1, 0.0, 1)
        f.set_final(1, 0.0)
        f.input_symbols, f.output_symbols = i, o
        return f

    a, b = m(o=aw.SymbolTable(["x"])), m(i=aw.SymbolTable(["y"]))
    expected = {((1,), (1,)): 0.0}
    calls = {
        "compose": lambda **k: aw.compose(a, b, **k),
        "compose_with_provenance": lambda **k: aw.compose_with_provenance(a, b, **k)[0],
        "compose_with_provenance_stats": lambda **k: aw.compose_with_provenance_stats(a, b, **k)[0],
        "compose_chain": lambda **k: aw.compose_chain([a, b], **k)[0],
        "compose_bounded": lambda **k: aw.compose_bounded(a, b, 10, **k)[0],
        "LazyComposition": lambda **k: aw.LazyComposition(a, b, **k).expand(),
    }
    for name, call in calls.items():
        with pytest.raises(aw.IncompatibleSymbolsError, match="incompatible symbol tables"):
            call()
        assert relation(call(check_symbols=False)) == expected, name
    assert issubclass(aw.IncompatibleSymbolsError, aw.SymbolTableError)
    # equal tables (distinct objects) are compatible, as in OpenFst
    assert relation(aw.compose(m(o=aw.SymbolTable(["x"])), m(i=aw.SymbolTable(["x"])))) == expected
