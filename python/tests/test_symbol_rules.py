"""Symbol tables as OpenFst keeps them: a machine holds a table as it was when attached,
algorithms give their results the tables OpenFst's rules give them, and operands whose
identified tapes carry incompatible tables are refused.

The tables ``X, Y, Z, W`` below are distinct and pairwise incompatible (each binds label
1 to a different symbol), so every expected table is told apart by identity: a result's
table is the operand's table object, read back through the registry that keeps Python
identity for an unchanged table."""

import pytest

import arcweight as aw


def tables():
    return {name: aw.SymbolTable([name.lower()]) for name in "XYZW"}


def machine(i=None, o=None, semiring="tropical"):
    f = aw.Fst(semiring, input_symbols=i, output_symbols=o)
    f.add_states(2)
    f.start = 0
    f.add_arc(0, 1, 1, 0.5, 1)
    f.set_final(1, 0.0)
    return f


def names(t, result):
    """The names of a result's tables (``None`` for no table, ``"new"`` for a table that
    is none of ``t``)."""
    if isinstance(result, tuple):
        result = result[0]
    found = result.symbols if isinstance(result, aw.MultiTapeFst) else (
        result.input_symbols,
        result.output_symbols,
    )
    by_id = {id(v): k for k, v in t.items()}
    return tuple(None if s is None else by_id.get(id(s), "new") for s in found)


# --- operations of one machine keep its tables ------------------------------------------

UNARY_KEEP = {
    "connect": aw.connect,
    "reverse": aw.reverse,
    "topsort": aw.topsort,
    "determinize": aw.determinize,
    "determinize parallel": lambda f: aw.determinize(f, parallel=True),
    "minimize": aw.minimize,
    "minimize hopcroft": lambda f: aw.minimize(f, method="hopcroft"),
    "remove_epsilons": aw.remove_epsilons,
    "synchronize": aw.synchronize,
    "push_weights": aw.push_weights,
    "push_labels": aw.push_labels,
    "arc_sort": aw.arc_sort,
    "arc_sort olabel": lambda f: aw.arc_sort(f, "olabel"),
    "arc_sum": aw.arc_sum,
    "arc_unique": aw.arc_unique,
    "state_sort": aw.state_sort,
    "shortest_path": aw.shortest_path,
    "shortest_path single": lambda f: aw.shortest_path(f, method="single"),
    "prune": lambda f: aw.prune(f, 1.0),
    "randgen": lambda f: aw.randgen(f, 2, seed=1),
    "closure": aw.closure,
    "closure plus": lambda f: aw.closure(f, plus=True),
    "condense": aw.condense,
    "reweight": lambda f: aw.reweight(f, [0.0, 0.0]),
    "convert_semiring": lambda f: aw.convert_semiring(f, "log"),
    "copy": lambda f: f.copy(),
    "ConstFst": lambda f: f.to_const(),
    "ConstFst.to_fst": lambda f: f.to_const().to_fst(),
    "arrays": lambda f: aw.Fst.from_arrays(f.to_arrays()),
    "encode then decode": lambda f: aw.decode(*aw.encode(f)),
    "closure_with_provenance": aw.closure_with_provenance,
    "reverse_with_provenance": aw.reverse_with_provenance,
    "topsort_with_provenance": aw.topsort_with_provenance,
    "connect_with_provenance": aw.connect_with_provenance,
    "MultiTapeFst.from_fst": aw.MultiTapeFst.from_fst,
    "MultiTapeFst.to_fst": lambda f: aw.MultiTapeFst.from_fst(f).to_fst(),
}


@pytest.mark.parametrize("op", sorted(UNARY_KEEP))
def test_operations_of_one_machine_keep_its_tables(op):
    t = tables()
    assert names(t, UNARY_KEEP[op](machine(t["X"], t["Y"]))) == ("X", "Y")
    assert names(t, UNARY_KEEP[op](machine())) == (None, None)


def test_most_probable_path_keeps_the_tables():
    t = tables()
    assert names(t, aw.most_probable_path(machine(t["X"], t["Y"], "log"))) == ("X", "Y")


@pytest.mark.parametrize("op", [aw.invert, aw.invert_with_provenance])
def test_inversion_swaps_the_tables(op):
    t = tables()
    assert names(t, op(machine(t["X"], t["Y"]))) == ("Y", "X")


@pytest.mark.parametrize("op", [aw.project, aw.project_with_provenance])
def test_projection_copies_the_kept_table_to_both_tapes(op):
    t = tables()
    assert names(t, op(machine(t["X"], t["Y"]))) == ("X", "X")
    assert names(t, op(machine(t["X"], t["Y"]), "output")) == ("Y", "Y")


def test_encode_clears_the_tables_and_decode_restores_them():
    # OpenFst's Encode with labels clears the tables and keeps them in the mapper, and
    # Decode sets the mapper's tables; where the encoder kept none, the encoded machine's
    # own table is kept
    t = tables()
    coded, table = aw.encode(machine(t["X"], None))
    assert names(t, coded) == (None, None)
    coded.output_symbols = t["Z"]
    assert names(t, aw.decode(coded, table)) == ("X", "Z")


# --- operations of two machines ---------------------------------------------------------


@pytest.mark.parametrize("op", [aw.union, aw.concat, aw.union_with_provenance, aw.concat_with_provenance])
def test_union_and_concatenation_take_the_first_table_per_tape_and_check_both_tapes(op):
    # OpenFst's Union and Concat: each tape's tables must be compatible, and the result
    # has the first operand's table, or the second's when the first has none
    t = tables()
    assert names(t, op(machine(), machine(t["Z"], t["W"]))) == ("Z", "W")
    assert names(t, op(machine(t["X"], None), machine(None, t["W"]))) == ("X", "W")
    assert names(t, op(machine(t["X"], t["Y"]), machine(t["X"], t["Y"]))) == ("X", "Y")
    for a, b in [((t["X"], None), (t["Z"], None)), ((None, t["Y"]), (None, t["W"]))]:
        with pytest.raises(aw.IncompatibleSymbolsError, match="incompatible symbol tables"):
            op(machine(*a), machine(*b))


@pytest.mark.parametrize("op", [aw.intersect, aw.difference])
def test_intersection_and_difference_check_the_identified_tapes_as_composition_does(op):
    # OpenFst's Intersect and Difference are compositions: with pywrapfst 2.1.7 and
    # acceptors a, b, intersect and difference accept a=(X, X), b=(X, W) with the result
    # tables (X, W), accept a=(W, X), b=(X, X) with (W, X), and refuse a=(X, X),
    # b=(W, X) ("Output symbol table of 1st argument does not match input symbol table
    # of 2nd argument"): only a's output table and b's input table are compared
    t = tables()
    x, w = t["X"], t["W"]
    assert names(t, op(machine(x, x), machine(x, w))) == ("X", "W")
    assert names(t, op(machine(w, x), machine(x, x))) == ("W", "X")
    assert names(t, op(machine(), machine(t["Z"], w))) == (None, "W")
    with pytest.raises(aw.IncompatibleSymbolsError, match="incompatible symbol tables"):
        op(machine(x, x), machine(w, x))


COMPOSE = {
    "compose": lambda a, b, **k: aw.compose(a, b, **k),
    "compose lookahead": lambda a, b, **k: aw.compose(a, b, method="lookahead", **k),
    "compose parallel": lambda a, b, **k: aw.compose(a, b, method="parallel", **k),
    "compose_with_provenance": aw.compose_with_provenance,
    "compose_with_provenance lookahead": lambda a, b, **k: aw.compose_with_provenance(
        a, b, method="lookahead", **k
    ),
    "compose_with_provenance_stats": aw.compose_with_provenance_stats,
    "compose_bounded": lambda a, b, **k: aw.compose_bounded(a, b, 10, **k),
    "compose_bounded without states": lambda a, b, **k: aw.compose_bounded(a, b, 0, **k),
    "compose_chain": lambda a, b, **k: aw.compose_chain([a, b], **k),
    "LazyComposition": lambda a, b, **k: aw.LazyComposition(a, b, **k).expand(),
    "LazyComposition with provenance": lambda a, b, **k: aw.LazyComposition(a, b, **k).expand_with_provenance(),
}


@pytest.mark.parametrize("op", sorted(COMPOSE))
def test_compositions_take_the_outer_tables_and_check_the_middle_ones(op):
    # OpenFst's ComposeFst: a's output table must be compatible with b's input table
    # unless the check is turned off; the result has a's input and b's output tables
    t = tables()
    call = COMPOSE[op]
    assert names(t, call(machine(t["X"], t["Y"]), machine(t["Y"], t["Z"]))) == ("X", "Z")
    with pytest.raises(aw.IncompatibleSymbolsError, match="incompatible symbol tables"):
        call(machine(t["X"], t["Y"]), machine(t["W"], t["Z"]))
    assert names(t, call(machine(t["X"], t["Y"]), machine(t["W"], t["Z"]), check_symbols=False)) == ("X", "Z")


def test_a_composition_chain_checks_every_adjacent_pair():
    t = tables()
    chain = [machine(t["X"], t["Y"]), machine(t["Y"], t["Z"]), machine(t["Z"], t["W"])]
    assert names(t, aw.compose_chain(chain)) == ("X", "W")
    with pytest.raises(aw.IncompatibleSymbolsError):
        aw.compose_chain([machine(t["X"], t["Y"]), machine(t["Y"], t["Z"]), machine(t["Y"], t["W"])])


def test_replacement_takes_the_rules_tables_and_refuses_incompatible_ones():
    # OpenFst's Replace: the rules' tables must be compatible; the result has them
    t = tables()
    rules = {0: machine(t["X"], t["Y"]), 5: machine(t["X"], t["Y"])}
    assert names(t, aw.replace(0, rules)) == ("X", "Y")
    assert names(t, aw.LazyReplace(0, rules).materialize()) == ("X", "Y")
    bad = {0: machine(t["X"], t["Y"]), 5: machine(t["Z"], t["W"])}
    for build in (lambda: aw.replace(0, bad), lambda: aw.LazyReplace(0, bad).materialize()):
        with pytest.raises(aw.IncompatibleSymbolsError, match="incompatible symbol tables"):
            build()


def test_a_lazy_replacement_operand_brings_its_tables_to_the_composition():
    t = tables()
    grammar = aw.LazyReplace(0, {0: machine(t["X"], t["Y"])})
    assert names(t, aw.LazyComposition(grammar, machine(t["Y"], t["Z"])).expand()) == ("X", "Z")
    with pytest.raises(aw.IncompatibleSymbolsError):
        aw.LazyComposition(grammar, machine(t["W"], t["Z"]))


# --- multi-tape machines ----------------------------------------------------------------


def multi(*syms):
    m = aw.MultiTapeFst(len(syms), symbols=list(syms))
    s, e = m.add_state(), m.add_state()
    m.start = s
    m.add_arc(s, [1] * len(syms), 0.5, e)
    m.set_final(e)
    return m


def test_multi_tape_operations_carry_and_check_the_tables_of_their_tapes():
    t = tables()
    x, y, z, w = (t[k] for k in "XYZW")
    assert names(t, multi(x, y, z).select_tapes([2, 0])) == ("Z", "X")
    assert names(t, aw.MultiTapeFst.from_arrays(multi(x, y, z).to_arrays())) == ("X", "Y", "Z")
    assert names(t, aw.join(multi(x, y), 1, multi(y, z), 0)) == ("X", "Y", "Z")
    assert names(t, aw.join_on(multi(x, y), multi(y, z), [(1, 0)], 4)) == ("X", "Y", "Z")
    # auto-intersection keeps every tape, and every tape keeps its table
    intersected = aw.auto_intersect(multi(x, y, x), 0, 2, 4)
    assert intersected.num_tapes == 3 and names(t, intersected) == ("X", "Y", "X")
    for build in (
        lambda: aw.join(multi(x, y), 1, multi(w, z), 0),
        lambda: aw.join_on(multi(x, y), multi(w, z), [(1, 0)], 4),
        lambda: aw.auto_intersect(multi(x, y, z), 0, 2, 4),
    ):
        with pytest.raises(aw.IncompatibleSymbolsError, match="incompatible symbol tables"):
            build()


# --- copy-on-write ------------------------------------------------------------------------


def test_a_table_attached_to_many_machines_and_tapes_is_one_object_until_it_changes():
    t = aw.SymbolTable(["a"])
    f, g = machine(t, t), machine(None, t)
    m = aw.MultiTapeFst(2, symbols=[t, None])
    assert f.input_symbols is t and f.output_symbols is t and g.output_symbols is t
    assert m.symbols[0] is t and aw.connect(f).input_symbols is t
    # adding a symbol that is already there changes nothing
    assert t.add("a") == 1 and f.input_symbols is t
    t.add("b")
    for held in (f.input_symbols, f.output_symbols, g.output_symbols, m.symbols[0]):
        assert held.symbols() == ["<eps>", "a"] and held is not t
    # the machines that held one table still hold one table, read back as one object
    assert f.input_symbols is f.output_symbols is g.output_symbols is m.symbols[0]
    assert f.input_symbols == aw.SymbolTable(["a"]) and f.input_symbols != t
    # attaching the changed table again changes only the machine it is attached to
    g.output_symbols = t
    assert g.output_symbols is t and f.output_symbols.symbols() == ["<eps>", "a"]


def test_a_change_after_attaching_leaves_the_machine_and_its_results_unchanged():
    # pywrapfst 2.1.7: after m.set_input_symbols(t), t.add_symbol and the other changes
    # to t leave m's table as attached
    t = aw.SymbolTable(["a", "b"])
    f = machine(t, None)
    before = aw.reverse(f)
    t.clear()
    assert len(t) == 1 and f.input_symbols.symbols() == ["<eps>", "a", "b"]
    assert before.input_symbols.symbols() == ["<eps>", "a", "b"]
    assert aw.reverse(f).input_symbols is f.input_symbols
    held = f.input_symbols
    held.add("c")
    assert f.input_symbols.symbols() == ["<eps>", "a", "b"] and held.symbols() == ["<eps>", "a", "b", "c"]
    # a table attached to no machine changes in place
    free = aw.SymbolTable()
    free.add("x")
    assert free.symbols() == ["<eps>", "x"]


def test_a_copy_is_a_new_table_with_the_same_bindings():
    t = aw.SymbolTable(["a"])
    c = t.copy()
    f, g = machine(t), machine(c)
    assert c == t and c is not t
    assert f.input_symbols is t and g.input_symbols is c
    c.add("b")
    assert t.symbols() == ["<eps>", "a"] and g.input_symbols.symbols() == ["<eps>", "a"]


def test_tables_read_from_files_and_given_to_readers_are_attached(tmp_path):
    t = aw.SymbolTable(["a"])
    path = tmp_path / "m.fst"
    aw.write_openfst(machine(t, t), path)
    t.add("b")
    assert aw.read_openfst(path).input_symbols.symbols() == ["<eps>", "a"]
    text = tmp_path / "m.txt"
    text.write_text("0 1 a a 0.5\n1 0\n")
    read = aw.read_text(text, input_symbols=t, output_symbols=t)
    assert read.input_symbols is t and read.output_symbols is t
