//! Every `*_parallel` function in `algorithms::parallel` against its
//! sequential counterpart and against the enumeration oracle.
//!
//! The parallel forms are equal to their sequential definitions: same
//! relation (by enumeration), and for the deterministic constructions the
//! same machine for any thread count.

use crate::machines::{self, Bridge, GenParams, acyclic_spec, cyclic_spec};
use crate::oracle::{self, OSemiring, Relation, diff_relations};
use arcweight::algorithms::parallel::{
    collect_arcs_parallel, determinize_parallel, map_weights_parallel, parallel_state_map,
};
use arcweight::prelude::*;
use proptest::prelude::*;

fn rel<W: Bridge, F: Fst<W>>(f: &F) -> std::result::Result<Relation<W::O>, String> {
    let m = machines::to_oracle::<W, F>(f);
    if m.is_cyclic() {
        return Err("result is cyclic".into());
    }
    Ok(oracle::relation(&m, m.num_states.max(1)))
}

fn same<O: OSemiring>(
    what: &str,
    e: &Relation<O>,
    a: &Relation<O>,
) -> std::result::Result<(), TestCaseError> {
    match diff_relations(e, a) {
        None => Ok(()),
        Some(d) => Err(TestCaseError::fail(format!("{what}: {d}"))),
    }
}

fn is_deterministic_on_pairs<W: Semiring, F: Fst<W>>(f: &F) -> bool {
    f.states().all(|s| {
        let mut seen = std::collections::HashSet::new();
        f.arcs(s).all(|a| seen.insert((a.ilabel, a.olabel)))
    })
}

#[test]
fn determinize_parallel_keeps_output_labels() {
    // a transducer with one path 1:2 (weight 0) into a final state; its
    // relation is {([1], [2]): 0}, and determinization must keep it.
    let mut f = VectorFst::<TropicalWeight>::new();
    f.add_state();
    f.add_state();
    f.set_start(0);
    f.set_final(1, TropicalWeight::one());
    f.add_arc(0, Arc::new(1, 2, TropicalWeight::one(), 1));
    let p: VectorFst<TropicalWeight> = determinize_parallel(&f).unwrap();
    let expected = rel::<TropicalWeight, _>(&f).unwrap();
    assert_eq!(rel::<TropicalWeight, _>(&p).unwrap(), expected, "{p:?}");
}

fn check_determinize<W>(spec: &machines::Spec) -> std::result::Result<(), TestCaseError>
where
    W: Bridge + DivisibleSemiring + std::hash::Hash + Eq + Ord + Send + Sync,
{
    let f = machines::build::<W>(spec);
    let expected = rel::<W, _>(&f).map_err(TestCaseError::fail)?;
    let s: VectorFst<W> = determinize(&f).map_err(|e| TestCaseError::fail(e.to_string()))?;
    let p: VectorFst<W> =
        determinize_parallel(&f).map_err(|e| TestCaseError::fail(e.to_string()))?;
    same(
        "determinize",
        &expected,
        &rel::<W, _>(&s).map_err(TestCaseError::fail)?,
    )?;
    same(
        "determinize_parallel",
        &expected,
        &rel::<W, _>(&p).map_err(TestCaseError::fail)?,
    )?;
    prop_assert!(is_deterministic_on_pairs(&p), "not deterministic: {p:?}");
    // the subsets reached do not depend on the order of expansion
    prop_assert_eq!(p.num_states(), s.num_states());
    prop_assert_eq!(p.num_arcs_total(), s.num_arcs_total());
    // the result is the same machine for every run (state numbering is
    // fixed, not decided by thread timing)
    let q: VectorFst<W> = determinize_parallel(&f).unwrap();
    prop_assert_eq!(format!("{p:?}"), format!("{q:?}"));
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn determinize_parallel_equals_determinize_on_transducers(
        spec in acyclic_spec(GenParams::default())
    ) {
        check_determinize::<TropicalWeight>(&spec)?;
        check_determinize::<LogWeight>(&spec)?;
        check_determinize::<ProbabilityWeight>(&spec)?;
    }

    #[test]
    fn map_weights_parallel_maps_every_weight(spec in cyclic_spec(GenParams::default())) {
        // the definition: same states, start, labels and targets, with every
        // arc and final weight replaced by its image.
        let f = machines::build::<ProbabilityWeight>(&spec);
        let g = |w: &ProbabilityWeight| ProbabilityWeight::new(*w.value() * 3.0 + 1.0);
        let m: VectorFst<ProbabilityWeight> = map_weights_parallel(&f, g).unwrap();
        prop_assert_eq!(m.num_states(), f.num_states());
        prop_assert_eq!(m.start(), f.start());
        for s in f.states() {
            prop_assert_eq!(m.final_weight(s).cloned(), f.final_weight(s).map(g));
            let want: Vec<_> = f.arcs(s).map(|a| Arc::new(a.ilabel, a.olabel, g(&a.weight), a.nextstate)).collect();
            let got: Vec<_> = m.arcs(s).collect();
            prop_assert_eq!(got, want);
        }
    }

    #[test]
    fn state_map_and_arc_collection_follow_state_order(spec in cyclic_spec(GenParams::default())) {
        let f = machines::build::<TropicalWeight>(&spec);
        let degrees = parallel_state_map(&f, |s, f: &VectorFst<TropicalWeight>| (s, f.num_arcs(s)));
        let want: Vec<_> = f.states().map(|s| (s, f.num_arcs(s))).collect();
        prop_assert_eq!(degrees, want);
        let arcs = collect_arcs_parallel(&f);
        let want: Vec<_> = f.states().map(|s| (s, f.arcs(s).collect::<Vec<_>>())).collect();
        prop_assert_eq!(arcs, want);
    }
}

mod relax {
    use super::*;
    use arcweight::algorithms::parallel::parallel_relax_arcs;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn parallel_relax_arcs_is_one_relaxation_step(
            spec in cyclic_spec(GenParams::default()),
            d in prop::collection::vec(0u8..4, 5)
        ) {
            // definition: d'[t] = d[t] + sum over arcs s -> t of d[s] * w, in
            // the counting semiring (exact, so the order of sums is immaterial).
            let f = machines::build::<IntegerWeight>(&spec);
            let n = f.num_states();
            let dist: Vec<IntegerWeight> = (0..n).map(|q| IntegerWeight::new(d[q % d.len()] as i64)).collect();
            let arcs = collect_arcs_parallel(&f);
            let got = parallel_relax_arcs(&dist, &arcs);
            let mut want = dist.clone();
            for s in f.states() {
                for a in f.arcs(s) {
                    let c = dist[s as usize].times(&a.weight);
                    want[a.nextstate as usize] = want[a.nextstate as usize].plus(&c);
                }
            }
            prop_assert_eq!(got, want);
        }
    }
}
