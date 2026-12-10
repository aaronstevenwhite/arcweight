//! N-way composition against the oracle and against pairwise composition.

use crate::machines::{
    self, Bridge, CycleTape, GenParams, Spec, acyclic_spec, cyclic_reading_spec,
};
use crate::oracle::{self, diff_relations};
use crate::provenance::check_laws;
use arcweight::algorithms::compose::{
    ArcSource, ComposeOptions, compose_chain, compose_chain_materialize,
};
use arcweight::prelude::*;
use proptest::prelude::*;

type TestResult = std::result::Result<(), String>;

fn check_chain<W: Bridge>(specs: &[Spec]) -> TestResult {
    let fsts: Vec<VectorFst<W>> = specs.iter().map(machines::build::<W>).collect();
    let refs: Vec<&VectorFst<W>> = fsts.iter().collect();
    let (c, prov): (VectorFst<W>, _) =
        compose_chain_materialize(&refs, &ComposeOptions::default()).map_err(|e| e.to_string())?;
    // Oracle: fold relational composition left to right.
    let mut expected = machines::spec_relation::<W>(&specs[0]);
    for s in &specs[1..] {
        expected = oracle::compose_relations(&expected, &machines::spec_relation::<W>(s));
    }
    let actual = machines::fst_relation::<W, _>(&c);
    if let Some(d) = diff_relations(&expected, &actual) {
        return Err(format!("chain of {}: {d}", specs.len()));
    }
    check_laws::<W, _, _>(&refs, &c, &prov)?;
    if prov.num_nodes() != specs.len() - 1 {
        return Err("wrong number of composition nodes".into());
    }
    // Pairwise eager composition gives the same machine shape (for one
    // machine the chain keeps only accessible states, so there is nothing
    // to compare).
    if fsts.len() < 2 {
        return Ok(());
    }
    let mut pair: VectorFst<W> = fsts[0].clone();
    for f in &fsts[1..] {
        pair = compose(&pair, f).map_err(|e| e.to_string())?;
    }
    if pair.num_states() != c.num_states() || pair.num_arcs_total() != c.num_arcs_total() {
        return Err(format!(
            "chain has {}/{} states/arcs, pairwise {}/{}",
            c.num_states(),
            c.num_arcs_total(),
            pair.num_states(),
            pair.num_arcs_total()
        ));
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn chain_of_three_and_four_matches_oracle(
        a in acyclic_spec(GenParams::default()),
        b in acyclic_spec(GenParams::default()),
        c in acyclic_spec(GenParams::default()),
        d in acyclic_spec(GenParams::default()),
    ) {
        check_chain::<IntegerWeight>(&[a.clone(), b.clone(), c.clone()]).map_err(TestCaseError::fail)?;
        check_chain::<LogWeight>(&[a.clone(), b.clone(), c.clone(), d.clone()]).map_err(TestCaseError::fail)?;
        check_chain::<TropicalWeight>(&[a.clone(), b.clone()]).map_err(TestCaseError::fail)?;
        check_chain::<ProbabilityWeight>(&[a]).map_err(TestCaseError::fail)?;
    }

    /// Lazy expansion stays exact on cyclic machines, and a budget too small
    /// for the reachable result fails with the budget error.
    #[test]
    fn chain_on_cyclic_machines(
        a in cyclic_reading_spec(GenParams::default(), CycleTape::Input),
        b in cyclic_reading_spec(GenParams::default(), CycleTape::Output),
        c in cyclic_reading_spec(GenParams::default(), CycleTape::Output),
    ) {
        let fa = machines::build::<LogWeight>(&a);
        let fb = machines::build::<LogWeight>(&b);
        let fc = machines::build::<LogWeight>(&c);
        let (m, _): (VectorFst<LogWeight>, _) =
            compose_chain_materialize(&[&fa, &fb, &fc], &ComposeOptions::default()).unwrap();
        let ab: VectorFst<LogWeight> = compose(&fa, &fb).unwrap();
        let abc: VectorFst<LogWeight> = compose(&ab, &fc).unwrap();
        prop_assert_eq!(m.num_states(), abc.num_states());
        prop_assert_eq!(m.num_arcs_total(), abc.num_arcs_total());
        if m.num_states() > 1 {
            let opts = ComposeOptions { max_states: Some(1), ..ComposeOptions::default() };
            let r: Result<(VectorFst<LogWeight>, _)> =
                compose_chain_materialize(&[&fa, &fb, &fc], &opts);
            let budget_hit = matches!(r, Err(Error::BudgetExceeded { .. }));
            prop_assert!(budget_hit);
        }
    }
}

#[test]
fn empty_chain_is_refused() {
    let none: [&VectorFst<LogWeight>; 0] = [];
    assert!(compose_chain(&none, &ComposeOptions::default()).is_err());
}

#[test]
fn chain_reports_leaf_states() {
    let s = Spec::new(2, &[(1, 1)], &[(0, 1, 1, 1, 1)]);
    let f = machines::build::<LogWeight>(&s);
    let chain = compose_chain(&[&f, &f, &f], &ComposeOptions::default()).unwrap();
    let start = chain.start().unwrap().unwrap();
    let mut leaves = Vec::new();
    chain.leaf_states(start, &mut leaves).unwrap();
    assert_eq!(leaves, vec![0, 0, 0]);
    let next = chain.arcs(start).unwrap()[0].nextstate;
    leaves.clear();
    chain.leaf_states(next, &mut leaves).unwrap();
    assert_eq!(leaves, vec![1, 1, 1]);
    let mut finals = Vec::new();
    chain
        .final_leaves(next, &mut |l, q| finals.push((l, q)))
        .unwrap();
    assert_eq!(finals, vec![(0, 1), (1, 1), (2, 1)]);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// A composition whose right operand is a composition: the composed
    /// weights are the products of the three leaves' factors from left to
    /// right, as the provenance law multiplies them. Floating-point
    /// products are not associative, so with weights spread over many
    /// values (each a different multiple of 0.1 plus an offset) the law
    /// holds exactly only if the engine multiplies the right operand's leaf
    /// factors one by one rather than its product.
    #[test]
    fn right_nested_composition_keeps_the_provenance_law(
        a in acyclic_spec(GenParams::default()),
        b in acyclic_spec(GenParams::default()),
        c in acyclic_spec(GenParams::default()),
    ) {
        right_nested(&[a, b, c]).map_err(TestCaseError::fail)?;
    }
}

/// Builds the machine of `spec` in the log semiring with the weight of its
/// `k`-th arc or final weight (arcs first, in state order) `0.1 k + 0.0123`.
pub(crate) fn spread_weights(spec: &Spec) -> VectorFst<LogWeight> {
    let mut f = machines::build::<LogWeight>(spec);
    let mut k = 0u32;
    let mut next = || {
        k += 1;
        LogWeight::new(0.1 * f64::from(k) + 0.0123)
    };
    for q in 0..f.num_states() as StateId {
        let arcs: Vec<_> = f
            .arcs(q)
            .map(|a| Arc::new(a.ilabel, a.olabel, next(), a.nextstate))
            .collect();
        f.delete_arcs(q);
        for a in arcs {
            f.add_arc(q, a);
        }
    }
    for q in 0..f.num_states() as StateId {
        if f.final_weight(q).is_some() {
            f.set_final(q, next());
        }
    }
    f
}

fn right_nested(specs: &[Spec]) -> TestResult {
    use arcweight::algorithms::compose::{LazyCompose, Leaf, SequenceFilter};
    let fsts: Vec<VectorFst<LogWeight>> = specs.iter().map(spread_weights).collect();
    let o = ComposeOptions::default();
    let inner = LazyCompose::new(
        Leaf(&fsts[1]),
        Leaf(&fsts[2]),
        SequenceFilter::default(),
        &o,
    )
    .map_err(|e| e.to_string())?;
    let outer = LazyCompose::new(Leaf(&fsts[0]), &inner, SequenceFilter::default(), &o)
        .map_err(|e| e.to_string())?;
    let (c, prov): (VectorFst<LogWeight>, _) = outer.materialize().map_err(|e| e.to_string())?;
    let refs: Vec<&VectorFst<LogWeight>> = fsts.iter().collect();
    check_laws::<LogWeight, _, _>(&refs, &c, &prov)?;
    // the same machine as composing with the materialized inner composition
    let bc: VectorFst<LogWeight> = compose(&fsts[1], &fsts[2]).map_err(|e| e.to_string())?;
    let abc: VectorFst<LogWeight> = compose(&fsts[0], &bc).map_err(|e| e.to_string())?;
    if (abc.num_states(), abc.num_arcs_total()) != (c.num_states(), c.num_arcs_total()) {
        return Err("right-nested and pairwise composition differ in size".into());
    }
    Ok(())
}
