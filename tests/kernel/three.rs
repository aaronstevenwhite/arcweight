//! Three-way composition against nested composition, against the oracle,
//! and in the work it does.

use crate::chain::spread_weights;
use crate::machines::{self, Bridge, GenParams, Spec, acyclic_spec, cyclic_spec};
use crate::oracle::{self, diff_relations};
use crate::provenance::check_laws;
use arcweight::algorithms::compose::{
    AltSequenceFilter, ArcSource, ComposeFilter, ComposeOptions, EpsilonFilter, LazyCompose, Leaf,
    MatchFilter, MatcherKind, Provenance, SequenceFilter, SpecialMatcher, ThreeWayCompose,
    compose_chain_materialize, compose_three,
};
use arcweight::prelude::*;
use proptest::prelude::*;

type TestResult = std::result::Result<(), String>;

/// Returns where two machines first differ: start, final weights, or arcs
/// (labels, weights, targets), compared exactly and in order.
fn difference<W: Semiring>(a: &VectorFst<W>, b: &VectorFst<W>) -> Option<String> {
    if a.num_states() != b.num_states() || a.start() != b.start() {
        return Some(format!(
            "{} states from {:?} vs {} from {:?}",
            a.num_states(),
            a.start(),
            b.num_states(),
            b.start()
        ));
    }
    for q in a.states() {
        if a.final_weight(q) != b.final_weight(q) {
            return Some(format!(
                "state {q}: final weights {:?} vs {:?}",
                a.final_weight(q),
                b.final_weight(q)
            ));
        }
        let (x, y): (Vec<_>, Vec<_>) = (a.arcs(q).collect(), b.arcs(q).collect());
        if x != y {
            return Some(format!("state {q}: arcs {x:?} vs {y:?}"));
        }
    }
    None
}

/// Returns where two provenances of the same machine first differ: leaf
/// states, final and arc sources exactly, and filter states up to a
/// renumbering of each node's filter states (each composition numbers them
/// in the order it meets them).
fn provenance_difference(a: &Provenance, b: &Provenance) -> Option<String> {
    if (a.num_leaves(), a.num_nodes(), a.num_states(), a.num_arcs())
        != (b.num_leaves(), b.num_nodes(), b.num_states(), b.num_arcs())
        || a.is_reweighted() != b.is_reweighted()
    {
        return Some("provenance shapes differ".into());
    }
    let mut renumber: Vec<std::collections::HashMap<u32, u32>> =
        vec![std::collections::HashMap::new(); a.num_nodes()];
    let mut inverse = renumber.clone();
    for q in 0..a.num_states() as StateId {
        if a.leaf_states(q) != b.leaf_states(q) {
            return Some(format!("state {q}: leaf states differ"));
        }
        for (node, (&x, &y)) in a
            .filter_states(q)
            .iter()
            .zip(b.filter_states(q))
            .enumerate()
        {
            if *renumber[node].entry(x).or_insert(y) != y
                || *inverse[node].entry(y).or_insert(x) != x
            {
                return Some(format!(
                    "state {q}: node {node} filter states not a renumbering"
                ));
            }
        }
        for l in 0..a.num_leaves() {
            if a.final_sources(q, l) != b.final_sources(q, l)
                || a.final_arc_sources(q, l) != b.final_arc_sources(q, l)
            {
                return Some(format!("state {q}: final sources of leaf {l} differ"));
            }
        }
    }
    for i in 0..a.num_arcs() {
        for l in 0..a.num_leaves() {
            if a.arc_sources(i, l) != b.arc_sources(i, l) {
                return Some(format!("arc {i}: sources of leaf {l} differ"));
            }
        }
    }
    None
}

/// Composes `t` as the nested composition `(t0 ∘ t1) ∘ t2` under filters
/// `f` and `g` and as the three-way composition, and requires the same
/// machine and provenance, with no state discovered that is not reachable.
fn against_nested<W, F, G>(t: [&VectorFst<W>; 3], f: F, g: G) -> TestResult
where
    W: Semiring,
    F: EpsilonFilter + ComposeFilter<W> + Clone,
    G: EpsilonFilter + ComposeFilter<W> + Clone,
{
    let o = ComposeOptions::default();
    let e = |e: Error| e.to_string();
    let inner = LazyCompose::new(Leaf(t[0]), Leaf(t[1]), f.clone(), &o).map_err(e)?;
    let nested = LazyCompose::new(inner, Leaf(t[2]), g.clone(), &o).map_err(e)?;
    let (want, want_prov): (VectorFst<W>, _) = nested.materialize().map_err(e)?;
    let three = ThreeWayCompose::new(Leaf(t[0]), Leaf(t[1]), Leaf(t[2]), f, g, &o).map_err(e)?;
    let (got, got_prov): (VectorFst<W>, _) = three.materialize().map_err(e)?;
    let name = format!("{:?}", three);
    if let Some(d) = difference(&want, &got) {
        return Err(format!("{name}: {d}"));
    }
    if let Some(d) = provenance_difference(&want_prov, &got_prov) {
        return Err(format!("{name}: {d}"));
    }
    if three.num_discovered() != got.num_states() {
        return Err(format!(
            "{name}: {} states discovered, {} reachable",
            three.num_discovered(),
            got.num_states()
        ));
    }
    Ok(())
}

/// Every pair of epsilon filters, at the inner and the outer node.
fn every_filter_pair<W: Semiring>(t: [&VectorFst<W>; 3]) -> TestResult {
    against_nested(t, SequenceFilter::default(), SequenceFilter::default())?;
    against_nested(t, MatchFilter::default(), MatchFilter::default())?;
    against_nested(
        t,
        AltSequenceFilter::default(),
        AltSequenceFilter::default(),
    )?;
    against_nested(t, SequenceFilter::default(), MatchFilter::default())?;
    against_nested(t, MatchFilter::default(), AltSequenceFilter::default())?;
    against_nested(t, AltSequenceFilter::default(), SequenceFilter::default())
}

/// Many epsilons on random machines, so the filters' decisions matter.
fn params() -> GenParams {
    GenParams {
        epsilon_percent: 45,
        ..GenParams::default()
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 192, ..ProptestConfig::default() })]

    /// The three-way composition is the nested composition under the same
    /// filters, state for state and bit for bit, on cyclic machines, in
    /// counting and in log weights spread so that every grouping of a
    /// product shows in the last bits.
    #[test]
    fn three_way_composition_is_nested_composition(
        a in cyclic_spec(params()),
        b in cyclic_spec(params()),
        c in cyclic_spec(params()),
    ) {
        let n: Vec<VectorFst<IntegerWeight>> = [&a, &b, &c].map(machines::build).into();
        every_filter_pair([&n[0], &n[1], &n[2]]).map_err(TestCaseError::fail)?;
        let l: Vec<VectorFst<LogWeight>> = [&a, &b, &c].map(spread_weights).into();
        every_filter_pair([&l[0], &l[1], &l[2]]).map_err(TestCaseError::fail)?;
        // compose_three is compose_chain of the three machines
        let (chain, chain_prov): (VectorFst<LogWeight>, _) =
            compose_chain_materialize(&[&l[0], &l[1], &l[2]], &ComposeOptions::default()).unwrap();
        let (three, three_prov): (VectorFst<LogWeight>, _) =
            compose_three(&l[0], &l[1], &l[2], &ComposeOptions::default())
                .unwrap()
                .materialize()
                .unwrap();
        prop_assert_eq!(difference(&chain, &three), None);
        prop_assert_eq!(provenance_difference(&chain_prov, &three_prov), None);
    }

    /// The three-way composition of acyclic machines has the relation of
    /// the relational composition, and its provenance keeps the laws.
    #[test]
    fn three_way_composition_matches_oracle(
        a in acyclic_spec(params()),
        b in acyclic_spec(params()),
        c in acyclic_spec(params()),
    ) {
        check_oracle::<IntegerWeight>(&[a.clone(), b.clone(), c.clone()])
            .map_err(TestCaseError::fail)?;
        check_oracle::<LogWeight>(&[a, b, c]).map_err(TestCaseError::fail)?;
    }

    /// Operands that are themselves compositions: the three-way composition
    /// of `a ∘ b`, `c`, and `d ∘ e`, and of `a`, `b ∘ c`, and `d`, is the
    /// nested composition of the same operands, with the leaves numbered
    /// left to right through them.
    #[test]
    fn three_way_composition_of_compositions(
        specs in prop::collection::vec(cyclic_spec(params()), 5),
    ) {
        let t: Vec<VectorFst<LogWeight>> = specs.iter().map(spread_weights).collect();
        nested_operands(&t).map_err(TestCaseError::fail)?;
    }
}

fn check_oracle<W: Bridge>(specs: &[Spec]) -> TestResult {
    let t: Vec<VectorFst<W>> = specs.iter().map(machines::build::<W>).collect();
    let (m, prov): (VectorFst<W>, _) =
        compose_three(&t[0], &t[1], &t[2], &ComposeOptions::default())
            .map_err(|e| e.to_string())?
            .materialize()
            .map_err(|e| e.to_string())?;
    let mut expected = machines::spec_relation::<W>(&specs[0]);
    for s in &specs[1..] {
        expected = oracle::compose_relations(&expected, &machines::spec_relation::<W>(s));
    }
    if let Some(d) = diff_relations(&expected, &machines::fst_relation::<W, _>(&m)) {
        return Err(format!("three-way: {d}"));
    }
    check_laws::<W, _, _>(&[&t[0], &t[1], &t[2]], &m, &prov)?;
    if prov.num_nodes() != 2 {
        return Err("wrong number of composition nodes".into());
    }
    Ok(())
}

fn nested_operands(t: &[VectorFst<LogWeight>]) -> TestResult {
    let o = ComposeOptions::default();
    let seq = SequenceFilter::default;
    let e = |e: Error| e.to_string();
    let pair = |i: usize| LazyCompose::new(Leaf(&t[i]), Leaf(&t[i + 1]), seq(), &o);
    // (a ∘ b), c, (d ∘ e)
    let three = ThreeWayCompose::new(
        pair(0).map_err(e)?,
        Leaf(&t[2]),
        pair(3).map_err(e)?,
        seq(),
        seq(),
        &o,
    )
    .map_err(e)?;
    let inner = LazyCompose::new(pair(0).map_err(e)?, Leaf(&t[2]), seq(), &o).map_err(e)?;
    let nested = LazyCompose::new(inner, pair(3).map_err(e)?, seq(), &o).map_err(e)?;
    let (got, got_prov): (VectorFst<LogWeight>, _) = three.materialize().map_err(e)?;
    let (want, want_prov): (VectorFst<LogWeight>, _) = nested.materialize().map_err(e)?;
    if three.num_leaves() != 5 {
        return Err(format!("{} leaves", three.num_leaves()));
    }
    if let Some(d) =
        difference(&want, &got).or_else(|| provenance_difference(&want_prov, &got_prov))
    {
        return Err(format!("outer operands nested: {d}"));
    }
    check_laws::<LogWeight, _, _>(&t.iter().collect::<Vec<_>>(), &got, &got_prov)?;
    // a, (b ∘ c), d
    let three = ThreeWayCompose::new(
        Leaf(&t[0]),
        pair(1).map_err(e)?,
        Leaf(&t[3]),
        seq(),
        seq(),
        &o,
    )
    .map_err(e)?;
    let inner = LazyCompose::new(Leaf(&t[0]), pair(1).map_err(e)?, seq(), &o).map_err(e)?;
    let nested = LazyCompose::new(inner, Leaf(&t[3]), seq(), &o).map_err(e)?;
    let (got, got_prov): (VectorFst<LogWeight>, _) = three.materialize().map_err(e)?;
    let (want, want_prov): (VectorFst<LogWeight>, _) = nested.materialize().map_err(e)?;
    if let Some(d) =
        difference(&want, &got).or_else(|| provenance_difference(&want_prov, &got_prov))
    {
        return Err(format!("middle operand nested: {d}"));
    }
    check_laws::<LogWeight, _, _>(&t[..4].iter().collect::<Vec<_>>(), &got, &got_prov)
}

/// A one-state edit transducer over labels `1..=k`: every substitution
/// (identity included), deletion, and insertion, with weight 1.
fn edit_transducer(k: u32) -> VectorFst<TropicalWeight> {
    let mut t = VectorFst::new();
    let q = t.add_state();
    t.set_start(q);
    t.set_final(q, TropicalWeight::one());
    for x in 0..=k {
        for y in 0..=k {
            if (x, y) != (0, 0) {
                let w = if x == y { 0.0 } else { 1.0 };
                t.add_arc(q, Arc::new(x, y, TropicalWeight::new(w), q));
            }
        }
    }
    t
}

fn word(labels: &[u32]) -> VectorFst<TropicalWeight> {
    let mut f = VectorFst::new();
    let mut q = f.add_state();
    f.set_start(q);
    for &l in labels {
        let n = f.add_state();
        f.add_arc(q, Arc::new(l, l, TropicalWeight::one(), n));
        q = n;
    }
    f.set_final(q, TropicalWeight::one());
    f
}

/// Edit distance between two words through an edit transducer over 30
/// labels, the case of \[Allauzen and Mohri 2008, Section 3.1\]: nested
/// composition forms every edit of the first word, three-way composition
/// only the edits the second word reads. Both give the same machine; the
/// three-way composition creates only its states and examines fewer moves.
#[test]
fn three_way_composition_forms_only_what_the_right_machine_reads() {
    let (x, t, y) = (
        word(&[1, 2, 3, 4, 5, 6]),
        edit_transducer(30),
        word(&[2, 2, 3, 5, 6, 7]),
    );
    let o = ComposeOptions::default();
    let inner = LazyCompose::new(Leaf(&x), Leaf(&t), SequenceFilter::default(), &o).unwrap();
    let nested = LazyCompose::new(inner, Leaf(&y), SequenceFilter::default(), &o).unwrap();
    let (want, _): (VectorFst<TropicalWeight>, _) = nested.materialize().unwrap();
    let three = compose_three(&x, &t, &y, &o).unwrap();
    let (got, _): (VectorFst<TropicalWeight>, _) = three.materialize().unwrap();
    assert_eq!(difference(&want, &got), None);
    let (n, s) = (nested.compose_stats(), three.compose_stats());
    // the outer node's states are the three-way composition's states; the
    // inner node's states are extra
    assert_eq!(s.visited_states, got.num_states());
    assert!(
        n.visited_states > got.num_states(),
        "nested composition created {} states",
        n.visited_states
    );
    assert!(
        s.examined_arcs < n.examined_arcs,
        "three-way composition examined {} moves, nested {}",
        s.examined_arcs,
        n.examined_arcs
    );
    // the edit distance is 3: substitute 1 → 2, delete 4, insert 7
    let d = arcweight::algorithms::shortest_distance(&got).unwrap();
    let total = got
        .states()
        .filter_map(|q| got.final_weight(q).map(|w| d[q as usize].times(w)))
        .fold(TropicalWeight::zero(), |a, b| a.plus(&b));
    assert_eq!(total, TropicalWeight::new(3.0));
}

/// An infinite on-demand middle operand is read only as far as the outer
/// machines lead: the grammar S → 1 S 2 | 3, against the word 1 1 3 2 2 on
/// both sides.
#[test]
fn three_way_composition_keeps_an_infinite_operand_on_demand() {
    use arcweight::algorithms::{LazyReplace, ReplaceFst};
    let mut s = VectorFst::<TropicalWeight>::new();
    let q: Vec<_> = (0..4).map(|_| s.add_state()).collect();
    s.set_start(q[0]);
    s.set_final(q[3], TropicalWeight::one());
    s.add_arc(q[0], Arc::new(1, 1, TropicalWeight::one(), q[1]));
    s.add_arc(q[1], Arc::new(100, 100, TropicalWeight::one(), q[2]));
    s.add_arc(q[2], Arc::new(2, 2, TropicalWeight::one(), q[3]));
    s.add_arc(q[0], Arc::new(3, 3, TropicalWeight::one(), q[3]));
    let grammar = ReplaceFst::new(100, std::collections::HashMap::from([(100, s)]));
    let lazy = LazyReplace::new(&grammar, 1_000_000).unwrap();
    let w = word(&[1, 1, 3, 2, 2]);
    let three = ThreeWayCompose::new(
        Leaf(&w),
        &lazy,
        Leaf(&w),
        SequenceFilter::default(),
        SequenceFilter::default(),
        &ComposeOptions::default(),
    )
    .unwrap();
    let (m, _): (VectorFst<TropicalWeight>, _) = three.materialize().unwrap();
    assert!(m.states().any(|q| m.final_weight(q).is_some()));
    assert!(
        lazy.num_expanded() < 50,
        "{} grammar states expanded",
        lazy.num_expanded()
    );
}

#[test]
fn three_way_composition_refuses_what_it_does_not_do() {
    let (x, t) = (word(&[1, 2]), edit_transducer(3));
    // special labels are matched by nested composition
    let o = ComposeOptions {
        special: Some(SpecialMatcher::rho(9)),
        ..ComposeOptions::default()
    };
    assert!(matches!(
        compose_three(&x, &t, &x, &o),
        Err(Error::Precondition { .. })
    ));
    // the sorted matcher refuses an unsorted middle state, as nested
    // composition does
    let mut unsorted = t.clone();
    let arcs: Vec<_> = unsorted.arcs(0).collect();
    unsorted.delete_arcs(0);
    for a in arcs.into_iter().rev() {
        unsorted.add_arc(0, a);
    }
    let o = ComposeOptions {
        matcher: MatcherKind::Sorted,
        ..ComposeOptions::default()
    };
    let r: Result<(VectorFst<TropicalWeight>, _)> =
        compose_three(&x, &unsorted, &x, &o).unwrap().materialize();
    assert!(matches!(r, Err(Error::Precondition { .. })), "{r:?}");
    // budgets
    let o = ComposeOptions {
        max_states: Some(2),
        ..ComposeOptions::default()
    };
    let r: Result<(VectorFst<TropicalWeight>, _)> =
        compose_three(&x, &t, &x, &o).unwrap().materialize();
    assert!(
        matches!(r, Err(Error::BudgetExceeded { limit: 2, .. })),
        "{r:?}"
    );
    let o = ComposeOptions {
        max_work: Some(5),
        ..ComposeOptions::default()
    };
    let r: Result<(VectorFst<TropicalWeight>, _)> =
        compose_three(&x, &t, &x, &o).unwrap().materialize();
    assert!(
        matches!(r, Err(Error::WorkBudgetExceeded { limit: 5, .. })),
        "{r:?}"
    );
    // symbol tables of the middle and right machines
    let mut a = arcweight::utils::SymbolTable::new();
    a.add_symbol("a");
    let mut b = arcweight::utils::SymbolTable::new();
    b.add_symbol("b");
    let mut left = t.clone();
    left.set_output_symbols(Some(std::sync::Arc::new(a)));
    let mut right = x.clone();
    right.set_input_symbols(Some(std::sync::Arc::new(b)));
    assert!(matches!(
        compose_three(&x, &left, &right, &ComposeOptions::default()),
        Err(Error::IncompatibleSymbols { .. })
    ));
}

/// Three acceptors compose into an acceptor known without expansion.
#[test]
fn three_way_composition_of_acceptors_is_a_known_acceptor() {
    let x = word(&[1, 2]);
    let c = compose_three(&x, &x, &x, &ComposeOptions::default()).unwrap();
    assert_eq!(c.known_acceptor().unwrap(), Some(true));
    let t = edit_transducer(2);
    let c = compose_three(&x, &t, &x, &ComposeOptions::default()).unwrap();
    assert_eq!(c.known_acceptor().unwrap(), None);
}

/// A pair of final states whose final weights multiply to zero (in a
/// product semiring, which has zero divisors) is not final, so the outer
/// filter sees a pair that offers only epsilons: under the sequencing
/// filter the right machine's epsilon move is refused there.
#[test]
fn a_pair_with_a_zero_final_product_is_not_final() {
    use arcweight::semiring::ProductWeight;
    type P = ProductWeight<TropicalWeight, TropicalWeight>;
    let p = |a: f32, b: f32| P::new(TropicalWeight::new(a), TropicalWeight::new(b));
    let inf = f32::INFINITY;
    let mut t1 = VectorFst::<P>::new();
    let (a0, a1) = (t1.add_state(), t1.add_state());
    t1.set_start(a0);
    t1.set_final(a0, p(0.0, inf));
    t1.set_final(a1, P::one());
    t1.add_arc(a0, Arc::new(1, 0, P::one(), a1));
    let mut t2 = VectorFst::<P>::new();
    let b0 = t2.add_state();
    t2.set_start(b0);
    t2.set_final(b0, p(inf, 0.0));
    let mut t3 = VectorFst::<P>::new();
    let (c0, c1) = (t3.add_state(), t3.add_state());
    t3.set_start(c0);
    t3.set_final(c1, P::one());
    t3.add_arc(c0, Arc::new(0, 2, P::one(), c1));
    every_filter_pair([&t1, &t2, &t3]).unwrap();
    let (m, _): (VectorFst<P>, _) = compose_three(&t1, &t2, &t3, &ComposeOptions::default())
        .unwrap()
        .materialize()
        .unwrap();
    // 1:ε then ε:2, and no ε:2 move from the start
    assert_eq!(
        m.arcs(0).map(|a| (a.ilabel, a.olabel)).collect::<Vec<_>>(),
        vec![(1, 0)]
    );
}
