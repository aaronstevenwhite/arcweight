//! Three-way composition against nested composition, against the oracle,
//! and in the work it does.

use crate::chain::spread_weights;
use crate::machines::{self, Bridge, GenParams, Spec, acyclic_spec, cyclic_spec};
use crate::oracle::{self, diff_relations};
use crate::provenance::check_laws;
use crate::special::{kind_strategy, matched_spec, swap};
use arcweight::algorithms::compose::{
    AltSequenceFilter, ArcSource, ComposeFilter, ComposeOptions, EpsilonFilter, LazyCompose, Leaf,
    MatchFilter, MatchSide, MatcherKind, Provenance, RewriteMode, SequenceFilter, SpecialMatcher,
    ThreeWayCompose, compose_chain_materialize, compose_three,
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

/// Composes `t` as the nested composition `(t0 ∘ t1) ∘ t2` under filters
/// `f` and `g` with special matchers `inner` and `outer` at its two nodes,
/// and as the three-way composition with the same, and requires that both
/// refuse or both give the same machine and provenance. Returns whether
/// they composed.
fn special_against_nested<W, F, G>(
    t: [&VectorFst<W>; 3],
    f: F,
    g: G,
    inner: Option<SpecialMatcher>,
    outer: Option<SpecialMatcher>,
) -> std::result::Result<bool, String>
where
    W: Semiring,
    F: EpsilonFilter + ComposeFilter<W> + Clone,
    G: EpsilonFilter + ComposeFilter<W> + Clone,
{
    let options = |special| ComposeOptions {
        special,
        ..ComposeOptions::default()
    };
    let nested = LazyCompose::new(Leaf(t[0]), Leaf(t[1]), f.clone(), &options(inner))
        .and_then(|i| LazyCompose::new(i, Leaf(t[2]), g.clone(), &options(outer)))
        .and_then(|n| n.materialize::<VectorFst<W>>());
    let three = ThreeWayCompose::new(
        Leaf(t[0]),
        Leaf(t[1]),
        Leaf(t[2]),
        f,
        g,
        &ComposeOptions::default(),
    )
    .and_then(|c| c.with_specials(inner, outer))
    .and_then(|c| c.materialize::<VectorFst<W>>());
    let name = format!("{inner:?} {outer:?}");
    match (nested, three) {
        (Ok((want, want_prov)), Ok((got, got_prov))) => {
            if let Some(d) = difference(&want, &got) {
                return Err(format!("{name}: {d}"));
            }
            if let Some(d) = provenance_difference(&want_prov, &got_prov) {
                return Err(format!("{name}: {d}"));
            }
            Ok(true)
        }
        (Err(_), Err(_)) => Ok(false),
        (Ok(_), Err(e)) => Err(format!("{name}: three-way refuses ({e}), nested composes")),
        (Err(e), Ok(_)) => Err(format!("{name}: nested refuses ({e}), three-way composes")),
    }
}

/// Every pair of epsilon filters; returns whether the case composed.
fn special_every_filter_pair<W: Semiring>(
    t: [&VectorFst<W>; 3],
    inner: Option<SpecialMatcher>,
    outer: Option<SpecialMatcher>,
) -> std::result::Result<bool, String> {
    let s = SequenceFilter::default;
    let m = MatchFilter::default;
    let a = AltSequenceFilter::default;
    let mut composed = special_against_nested(t, s(), s(), inner, outer)?;
    composed &= special_against_nested(t, m(), m(), inner, outer)?;
    composed &= special_against_nested(t, a(), a(), inner, outer)?;
    composed &= special_against_nested(t, s(), m(), inner, outer)?;
    composed &= special_against_nested(t, m(), a(), inner, outer)?;
    composed &= special_against_nested(t, a(), s(), inner, outer)?;
    Ok(composed)
}

/// A special matcher: kind, label, side, and rewrite mode.
fn matcher() -> impl Strategy<Value = SpecialMatcher> {
    (
        kind_strategy(),
        prop_oneof![Just(MatchSide::Right), Just(MatchSide::Left)],
        prop_oneof![
            Just(RewriteMode::Auto),
            Just(RewriteMode::Always),
            Just(RewriteMode::Never)
        ],
    )
        .prop_map(|((kind, label), side, rewrite)| SpecialMatcher {
            kind,
            label,
            side,
            rewrite,
        })
}

/// A machine with special arcs on its input (`input`) or output, or a
/// cyclic machine over the plain labels.
fn operand(sp: Option<(SpecialMatcher, bool)>) -> BoxedStrategy<Spec> {
    match sp {
        Some((m, true)) => matched_spec(m.kind, m.label).boxed(),
        Some((m, false)) => matched_spec(m.kind, m.label).prop_map(|s| swap(&s)).boxed(),
        None => cyclic_spec(GenParams {
            max_states: 5,
            max_arcs: 7,
            max_label: 3,
            epsilon_percent: 30,
        })
        .boxed(),
    }
}

/// A case: special matchers at one or both nodes, and the three machines,
/// each carrying the special arcs its node matches. With the special label
/// of the inner node on the middle machine's input and that of the outer
/// node on its output, the middle machine carries both: some of its arcs
/// write the outer label.
fn special_case()
-> impl Strategy<Value = ([Spec; 3], Option<SpecialMatcher>, Option<SpecialMatcher>)> {
    (prop::option::of(matcher()), prop::option::of(matcher()))
        .prop_filter("a special label at some node", |(i, o)| {
            i.is_some() || o.is_some()
        })
        .prop_flat_map(|(inner, outer)| {
            let on = |m: Option<SpecialMatcher>, side| m.filter(|m| m.side == side);
            let t1 = operand(on(inner, MatchSide::Left).map(|m| (m, false)));
            let t2 = match (on(inner, MatchSide::Right), on(outer, MatchSide::Left)) {
                (Some(m), _) => operand(Some((m, true))),
                (None, Some(m)) => operand(Some((m, false))),
                (None, None) => operand(None),
            };
            let t3 = operand(on(outer, MatchSide::Right).map(|m| (m, true)));
            let both = on(inner, MatchSide::Right).zip(on(outer, MatchSide::Left));
            (
                t1,
                t2,
                t3,
                prop::collection::vec(any::<bool>(), 16),
                Just(inner),
                Just(outer),
            )
                .prop_map(move |(t1, mut t2, t3, marks, inner, outer)| {
                    if let Some((_, o)) = both {
                        for (a, &m) in t2.arcs.iter_mut().zip(&marks) {
                            if m && a.1 != o.label {
                                a.2 = o.label;
                            }
                        }
                    }
                    ([t1, t2, t3], inner, outer)
                })
        })
}

/// A weighted copy of the labels of `t` on one tape (`output` or input):
/// one final state with a loop `l:l` for each label, each with its own
/// weight.
fn copy(t: &VectorFst<LogWeight>, output: bool) -> VectorFst<LogWeight> {
    let mut labels: Vec<u32> = (0..t.num_states() as StateId)
        .flat_map(|q| t.arcs(q).map(|a| if output { a.olabel } else { a.ilabel }))
        .filter(|&l| l != 0)
        .collect();
    labels.sort_unstable();
    labels.dedup();
    let mut c = VectorFst::new();
    let q = c.add_state();
    c.set_start(q);
    c.set_final(q, LogWeight::new(0.0371));
    for (k, l) in labels.into_iter().enumerate() {
        c.add_arc(
            q,
            Arc::new(l, l, LogWeight::new(0.0729 * (k + 1) as f64), q),
        );
    }
    c
}

/// As [`special_against_nested`] with each operand composed with a
/// weighted copy of its shared tape: `t0 ∘ c0`, `t1 ∘ c1`, and `c2 ∘ t2`,
/// so that the operands' weights are products over two leaves.
fn special_composed_against_nested(
    t: [&VectorFst<LogWeight>; 3],
    inner: Option<SpecialMatcher>,
    outer: Option<SpecialMatcher>,
) -> std::result::Result<bool, String> {
    let o = ComposeOptions::default();
    let seq = SequenceFilter::default;
    let c = [copy(t[0], true), copy(t[1], true), copy(t[2], false)];
    let operands = || -> arcweight::Result<_> {
        Ok((
            LazyCompose::new(Leaf(t[0]), Leaf(&c[0]), seq(), &o)?,
            LazyCompose::new(Leaf(t[1]), Leaf(&c[1]), seq(), &o)?,
            LazyCompose::new(Leaf(&c[2]), Leaf(t[2]), seq(), &o)?,
        ))
    };
    let options = |special| ComposeOptions {
        special,
        ..ComposeOptions::default()
    };
    let nested = operands()
        .and_then(|(a, b, d)| {
            let i = LazyCompose::new(a, b, seq(), &options(inner))?;
            LazyCompose::new(i, d, seq(), &options(outer))
        })
        .and_then(|n| n.materialize::<VectorFst<LogWeight>>());
    let three = operands()
        .and_then(|(a, b, d)| ThreeWayCompose::new(a, b, d, seq(), seq(), &o))
        .and_then(|c| c.with_specials(inner, outer))
        .and_then(|c| c.materialize::<VectorFst<LogWeight>>());
    let name = format!("composed {inner:?} {outer:?}");
    match (nested, three) {
        (Ok((want, want_prov)), Ok((got, got_prov))) => difference(&want, &got)
            .or_else(|| provenance_difference(&want_prov, &got_prov))
            .map_or(Ok(true), |d| Err(format!("{name}: {d}"))),
        (Err(_), Err(_)) => Ok(false),
        (Ok(_), Err(e)) => Err(format!("{name}: three-way refuses ({e}), nested composes")),
        (Err(e), Ok(_)) => Err(format!("{name}: nested refuses ({e}), three-way composes")),
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// With sigma, rho, or phi labels at either node, on either side, in
    /// every rewrite mode, the three-way composition is the nested
    /// composition with the same special matchers, state for state and bit
    /// for bit, and refuses exactly when it refuses.
    #[test]
    fn three_way_composition_with_special_labels_is_nested_composition(
        (specs, inner, outer) in special_case(),
    ) {
        let n: Vec<VectorFst<IntegerWeight>> = specs.iter().map(machines::build).collect();
        special_every_filter_pair([&n[0], &n[1], &n[2]], inner, outer)
            .map_err(TestCaseError::fail)?;
        let l: Vec<VectorFst<LogWeight>> = specs.iter().map(spread_weights).collect();
        special_every_filter_pair([&l[0], &l[1], &l[2]], inner, outer)
            .map_err(TestCaseError::fail)?;
        special_composed_against_nested([&l[0], &l[1], &l[2]], inner, outer)
            .map_err(TestCaseError::fail)?;
    }
}

/// A backoff language model over labels 1 to 3 with a phi label: state 1
/// reads 1 and falls back to state 0, which reads 1 to 3.
fn backoff(phi: u32) -> VectorFst<TropicalWeight> {
    let mut lm = VectorFst::new();
    let (s0, s1) = (lm.add_state(), lm.add_state());
    lm.set_start(s1);
    lm.set_final(s0, TropicalWeight::one());
    lm.add_arc(s1, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
    lm.add_arc(s1, Arc::new(phi, 0, TropicalWeight::new(0.5), s0));
    for l in 1..=3 {
        lm.add_arc(s0, Arc::new(l, l, TropicalWeight::new(2.0), s0));
    }
    lm
}

/// Edits of a word scored by a backoff model with failure arcs: the
/// labels the model reads at a state and the states its failure arcs reach
/// are finite, so three-way composition forms only the edits it can read,
/// where nested composition forms every edit over 30 labels. Both give the
/// same machine.
#[test]
fn three_way_composition_through_failure_arcs_forms_only_what_they_read() {
    let phi = 99;
    let (x, t, lm) = (word(&[1, 2]), edit_transducer(30), backoff(phi));
    let outer = ComposeOptions {
        special: Some(SpecialMatcher::phi(phi)),
        ..ComposeOptions::default()
    };
    let o = ComposeOptions::default();
    let inner = LazyCompose::new(Leaf(&x), Leaf(&t), SequenceFilter::default(), &o).unwrap();
    let nested = LazyCompose::new(inner, Leaf(&lm), SequenceFilter::default(), &outer).unwrap();
    let (want, _): (VectorFst<TropicalWeight>, _) = nested.materialize().unwrap();
    let three = ThreeWayCompose::new(
        Leaf(&x),
        Leaf(&t),
        Leaf(&lm),
        SequenceFilter::default(),
        SequenceFilter::default(),
        &o,
    )
    .unwrap()
    .with_specials(None, Some(SpecialMatcher::phi(phi)))
    .unwrap();
    let (got, _): (VectorFst<TropicalWeight>, _) = three.materialize().unwrap();
    assert_eq!(difference(&want, &got), None);
    let (n, s) = (nested.compose_stats(), three.compose_stats());
    assert!(
        s.examined_arcs < n.examined_arcs && s.visited_states < n.visited_states,
        "three-way {s:?}, nested {n:?}"
    );
}

/// Special labels on the composition of the left and middle machines: a
/// rho arc of the middle machine's output stands for every label the right
/// machine reads that no other arc writes. The lateral matcher forms the
/// composed arcs by label, so the rho arcs are formed once per label read,
/// not for every label the left machine offers.
#[test]
fn rho_on_the_middle_output_matches_laterally() {
    let rho = 99;
    // the middle machine copies 1 and maps every other label to rho
    let mut m = VectorFst::<TropicalWeight>::new();
    let q = m.add_state();
    m.set_start(q);
    m.set_final(q, TropicalWeight::one());
    m.add_arc(q, Arc::new(1, 1, TropicalWeight::one(), q));
    for l in 2..=30 {
        m.add_arc(q, Arc::new(l, rho, TropicalWeight::new(1.0), q));
    }
    let (x, y) = (word(&[1, 5, 9]), word(&[1, 7, 7]));
    let sp = SpecialMatcher::rho(rho)
        .on(MatchSide::Left)
        .with_rewrite(RewriteMode::Never);
    let composed = special_against_nested(
        [&x, &m, &y],
        SequenceFilter::default(),
        SequenceFilter::default(),
        None,
        Some(sp),
    );
    assert_eq!(composed, Ok(true));
    let three = ThreeWayCompose::new(
        Leaf(&x),
        Leaf(&m),
        Leaf(&y),
        SequenceFilter::default(),
        SequenceFilter::default(),
        &ComposeOptions::default(),
    )
    .unwrap()
    .with_specials(None, Some(sp))
    .unwrap();
    let (got, _): (VectorFst<TropicalWeight>, _) = three.materialize().unwrap();
    // 1 5 9 : 1 7 7 through 1:1, 5:rho, 9:rho, weight 2
    assert_eq!(got.num_states(), 4);
    let path: Vec<_> = (0..3)
        .map(|q| {
            let a = got.arcs(q).next().expect("an arc");
            (a.ilabel, a.olabel, *a.weight.value())
        })
        .collect();
    assert_eq!(path, vec![(1, 1, 0.0), (5, 7, 1.0), (9, 7, 1.0)]);
}

/// The refusals of special matching: the right machine reading the special
/// label of the composition of the left and middle machines, two failure
/// arcs at one composed pair, and a sigma label of epsilon.
#[test]
fn three_way_special_matching_refuses_as_nested_composition_does() {
    let phi = 9;
    let mut m = VectorFst::<TropicalWeight>::new();
    let (q, r) = (m.add_state(), m.add_state());
    m.set_start(q);
    m.set_final(r, TropicalWeight::one());
    // two arcs writing the phi label from one state: two failure arcs of
    // the composition at the pair
    m.add_arc(q, Arc::new(1, phi, TropicalWeight::one(), r));
    m.add_arc(q, Arc::new(1, phi, TropicalWeight::new(1.0), r));
    let (x, y) = (word(&[1]), word(&[2]));
    let sp = SpecialMatcher::phi(phi).on(MatchSide::Left);
    let r = special_against_nested(
        [&x, &m, &y],
        SequenceFilter::default(),
        SequenceFilter::default(),
        None,
        Some(sp),
    );
    assert_eq!(r, Ok(false));
    // the right machine reads the special label
    let z = word(&[phi]);
    let r = special_against_nested(
        [&x, &m, &z],
        SequenceFilter::default(),
        SequenceFilter::default(),
        None,
        Some(sp),
    );
    assert_eq!(r, Ok(false));
    let three = ThreeWayCompose::new(
        Leaf(&x),
        Leaf(&m),
        Leaf(&z),
        SequenceFilter::default(),
        SequenceFilter::default(),
        &ComposeOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        three.with_specials(Some(SpecialMatcher::sigma(0)), None),
        Err(Error::Precondition { .. })
    ));
}

/// The same special matcher at both nodes through the options, as
/// `compose_chain` applies its options at every node.
#[test]
fn options_set_the_special_label_of_both_nodes() {
    let rho = 9;
    let mut g = VectorFst::<TropicalWeight>::new();
    let q = g.add_state();
    g.set_start(q);
    g.set_final(q, TropicalWeight::one());
    g.add_arc(q, Arc::new(1, 1, TropicalWeight::one(), q));
    g.add_arc(q, Arc::new(rho, rho, TropicalWeight::new(1.0), q));
    let x = word(&[1, 2, 3]);
    let o = ComposeOptions {
        special: Some(SpecialMatcher::rho(rho)),
        ..ComposeOptions::default()
    };
    let (chain, chain_prov): (VectorFst<TropicalWeight>, _) =
        compose_chain_materialize(&[&x, &g, &g], &o).unwrap();
    let (three, three_prov): (VectorFst<TropicalWeight>, _) = compose_three(&x, &g, &g, &o)
        .unwrap()
        .materialize()
        .unwrap();
    assert_eq!(difference(&chain, &three), None);
    assert_eq!(provenance_difference(&chain_prov, &three_prov), None);
    assert_eq!(three.num_states(), 4);
}

/// A failure arc on the output of a left operand that is itself a
/// composition, followed to a final state: the final weight of the pair is
/// the product of the failure arc and the final weight, each a product over
/// the two leaves, and nested composition multiplies the factors leaf by
/// leaf. The weights are chosen so that this grouping and the product of
/// the composed weights differ in the last bit.
#[test]
fn failure_final_weight_of_a_composed_operand_is_grouped_by_leaf() {
    let phi = 9;
    let w = LogWeight::new;
    let mut t0 = VectorFst::<LogWeight>::new();
    let (p, q) = (t0.add_state(), t0.add_state());
    t0.set_start(p);
    t0.set_final(q, w(0.1));
    t0.add_arc(p, Arc::new(1, phi, w(0.13), q));
    let mut c0 = VectorFst::<LogWeight>::new();
    let r = c0.add_state();
    c0.set_start(r);
    c0.set_final(r, w(0.1));
    c0.add_arc(r, Arc::new(phi, phi, w(0.13), r));
    let mut t1 = VectorFst::<LogWeight>::new();
    let s = t1.add_state();
    t1.set_start(s);
    t1.set_final(s, LogWeight::one());
    t1.add_arc(s, Arc::new(5, 5, LogWeight::one(), s));
    let t2 = t1.clone();
    let o = ComposeOptions::default();
    let seq = SequenceFilter::default;
    let inner = SpecialMatcher::phi(phi).on(MatchSide::Left);
    let left = || LazyCompose::new(Leaf(&t0), Leaf(&c0), seq(), &o).unwrap();
    let with_phi = ComposeOptions {
        special: Some(inner),
        ..ComposeOptions::default()
    };
    let nested = LazyCompose::new(left(), Leaf(&t1), seq(), &with_phi).unwrap();
    let nested = LazyCompose::new(nested, Leaf(&t2), seq(), &o).unwrap();
    let (want, want_prov): (VectorFst<LogWeight>, _) = nested.materialize().unwrap();
    let three = ThreeWayCompose::new(left(), Leaf(&t1), Leaf(&t2), seq(), seq(), &o)
        .unwrap()
        .with_specials(Some(inner), None)
        .unwrap();
    let (got, got_prov): (VectorFst<LogWeight>, _) = three.materialize().unwrap();
    assert_eq!(difference(&want, &got), None);
    assert_eq!(provenance_difference(&want_prov, &got_prov), None);
    let start = got.start().expect("a start state");
    // leaf by leaf, each leaf's arc then its final weight, against the
    // composed arc then the composed final weight
    let by_leaf: f64 = ((0.13 + 0.1) + 0.13) + 0.1;
    let by_arc: f64 = (0.13 + 0.13) + (0.1 + 0.1);
    assert_ne!(by_leaf, by_arc);
    assert_eq!(got.final_weight(start), Some(&w(by_leaf)));
}
