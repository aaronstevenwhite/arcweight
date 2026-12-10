"""Provenance laws: every output weight is the product of the factors its provenance lists.

The check reads the factors from the leaves' own arrays and multiplies them with the
oracle's semiring operations, which are defined independently of the library, in the
canonical order of the core crate's ``Provenance``: leaf by leaf from left to right, and
within a leaf in the order the row lists them (an arc's sources in path order; a final
weight's final arcs, then its final weights), each factor times the product of those
before it. Composition multiplies in the same order, so the law holds exactly; the tests'
weights are small integers and powers of two, whose products every semiring's dtype holds
exactly.
"""

from __future__ import annotations

from oracle import SEMIRINGS as OPS


def _value(semiring: str, x: float) -> float | int | bool:
    """Returns an array value as the Python scalar the oracle's operations take."""
    return bool(x) if semiring == "boolean" else int(x) if semiring == "integer" else float(x)


def check_factors(out, prov, leaves):
    """Asserts that every output arc weight and final weight equals the product of its
    factors, multiplied in the canonical order (a left fold from the semiring's one).

    An arc's factors are the leaf arc and final weights its rows list, leaf by leaf; a
    final weight's are, leaf by leaf, the leaf arcs its final-arc row lists (the failure
    arcs a phi matcher followed) and then the leaf final weights its final row lists.
    Reweighted provenance (a filter moved weight) is not checked.

    Parameters
    ----------
    out : Fst
        The output machine.
    prov : ProvenanceArrays
        Its provenance.
    leaves : list of Fst
        The leaf machines, in leaf order.

    Raises
    ------
    AssertionError
        If a weight differs from the product of its factors, or the final rows do not
        have one entry per output state and leaf, plus one.
    """
    s = out.semiring
    ops = OPS[s]
    if prov.reweighted:
        return
    n = prov.num_leaves
    assert n == len(leaves)
    leaf_arrays = [leaf.to_arrays() for leaf in leaves]
    oa = out.to_arrays()
    offs, kinds, idx = prov.arc_source_offsets, prov.arc_source_kinds, prov.arc_source_indices
    for a in range(oa.num_arcs):
        w = ops.one
        for leaf in range(n):
            for k in range(offs[a * n + leaf], offs[a * n + leaf + 1]):
                arrays = leaf_arrays[leaf]
                factor = arrays.arc_weights[idx[k]] if kinds[k] == 0 else arrays.final_weights[idx[k]]
                w = ops.times(w, _value(s, factor))
        assert w == _value(s, oa.arc_weights[a]), f"arc {a}: {w} != {oa.arc_weights[a]}"
    final_offs, fs = prov.final_offsets, prov.final_states
    arc_offs, fa = prov.final_arc_offsets, prov.final_arc_indices
    assert len(final_offs) == len(arc_offs) == oa.num_states * n + 1
    for q in range(oa.num_states):
        if not out.is_final(q):
            continue
        w = ops.one
        for leaf in range(n):
            # the failure arcs a phi matcher followed, then the leaf final weights
            for k in range(arc_offs[q * n + leaf], arc_offs[q * n + leaf + 1]):
                w = ops.times(w, _value(s, leaf_arrays[leaf].arc_weights[fa[k]]))
            for k in range(final_offs[q * n + leaf], final_offs[q * n + leaf + 1]):
                w = ops.times(w, _value(s, leaf_arrays[leaf].final_weights[fs[k]]))
        assert w == out.final_weight(q), f"final {q}: {w} != {out.final_weight(q)}"
