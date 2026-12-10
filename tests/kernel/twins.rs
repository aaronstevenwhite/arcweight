//! The preconditions of weighted determinization, against the enumeration
//! oracle: it terminates on cyclic machines with the twins property and
//! keeps their relation, and it determinizes a transducer over pairs of
//! labels, so the relation of a non-functional transducer is kept and its
//! result need not be deterministic on the input tape.

use crate::machines::{self, Bridge, GenParams, Spec, cyclic_spec};
use crate::oracle::{self, Relation, diff_relations};
use arcweight::prelude::*;
use proptest::prelude::*;

/// The relation of `f` on pairs reading at most `n` input labels. Every arc
/// of the machines here reads an input label, so this is exhaustive.
fn bounded<W: Bridge>(f: &VectorFst<W>, n: usize) -> Relation<W::O> {
    oracle::relation_bounded(&machines::to_oracle::<W, _>(f), n, n, n + 1)
}

/// Requires each state of `d` to have at most one arc per label pair.
fn deterministic_on_pairs<W: Semiring>(d: &VectorFst<W>) -> std::result::Result<(), TestCaseError> {
    for q in d.states() {
        let mut pairs: Vec<(u32, u32)> = d.arcs(q).map(|a| (a.ilabel, a.olabel)).collect();
        let n = pairs.len();
        pairs.sort_unstable();
        pairs.dedup();
        prop_assert_eq!(
            pairs.len(),
            n,
            "state {} has two arcs with one label pair",
            q
        );
    }
    Ok(())
}

/// A tropical machine with the twins property, built on the arcs of `spec`:
/// every arc reads an input label (epsilon read as 1), and an arc with
/// labels `(i, o)` from `p` to `q` costs `c(i, o) + g(q) - g(p)` for a cost
/// `c` of the label pair alone and a potential `g` of the states. Around a
/// cycle the potentials cancel, so two cycles reading the same pairs cost
/// the same: the twins property (Mohri 1997, Allauzen and Mohri 2003),
/// under which the residual weights of the subsets, the differences of the
/// potentials of their states, take finitely many values. Weights are small
/// integers, exact in `f32`.
fn twins_machine(spec: &Spec) -> VectorFst<TropicalWeight> {
    let g = |q: usize| ((q * q) % 5) as f32;
    let c = |i: u32, o: u32| ((i + 2 * o) % 3 + 1) as f32;
    let mut f = VectorFst::new();
    for _ in 0..spec.num_states {
        f.add_state();
    }
    f.set_start(spec.start as StateId);
    for (q, w) in spec.finals.iter().enumerate() {
        if let Some(w) = w {
            f.set_final(q as StateId, TropicalWeight::new(f32::from(*w)));
        }
    }
    for &(p, i, o, _, q) in &spec.arcs {
        let i = i.max(1);
        let w = c(i, o) + g(q) - g(p);
        f.add_arc(
            p as StateId,
            Arc::new(i, o, TropicalWeight::new(w), q as StateId),
        );
    }
    f
}

fn cyclic() -> GenParams {
    GenParams {
        max_states: 5,
        max_arcs: 9,
        ..GenParams::default()
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// Cyclic tropical machines with the twins property determinize, and
    /// the result is deterministic on label pairs and has the relation of
    /// the input on every pair reading up to five input labels.
    #[test]
    fn cyclic_machines_with_the_twins_property_determinize(spec in cyclic_spec(cyclic())) {
        let f = twins_machine(&spec);
        let d: VectorFst<TropicalWeight> = determinize(&f).map_err(|e| TestCaseError::fail(e.to_string()))?;
        deterministic_on_pairs(&d)?;
        if let Some(diff) = diff_relations(&bounded(&f, 5), &bounded(&d, 5)) {
            return Err(TestCaseError::fail(format!("determinize: {diff}")));
        }
    }

    /// Every Boolean machine has the twins property (each cycle weighs one),
    /// so cyclic Boolean machines determinize, keeping their relation.
    #[test]
    fn cyclic_boolean_machines_determinize(spec in cyclic_spec(cyclic())) {
        let mut spec = spec;
        for a in &mut spec.arcs {
            a.1 = a.1.max(1);
        }
        let f = machines::build::<BooleanWeight>(&spec);
        let d: VectorFst<BooleanWeight> = determinize(&f).map_err(|e| TestCaseError::fail(e.to_string()))?;
        deterministic_on_pairs(&d)?;
        if let Some(diff) = diff_relations(&bounded(&f, 5), &bounded(&d, 5)) {
            return Err(TestCaseError::fail(format!("determinize: {diff}")));
        }
    }
}

/// A non-functional transducer, reading `a` as `x` at cost 1 and as `y` at
/// cost 2: determinization treats each label pair as one letter, so it keeps
/// both outputs, and its result has two arcs reading `a` at the start.
#[test]
fn a_non_functional_transducer_keeps_both_outputs() {
    let (a, x, y) = (1, 7, 8);
    let mut f = VectorFst::<TropicalWeight>::new();
    let (s, p, q) = (f.add_state(), f.add_state(), f.add_state());
    f.set_start(s);
    f.set_final(p, TropicalWeight::one());
    f.set_final(q, TropicalWeight::one());
    f.add_arc(s, Arc::new(a, x, TropicalWeight::new(1.0), p));
    f.add_arc(s, Arc::new(a, y, TropicalWeight::new(2.0), q));
    f.add_arc(s, Arc::new(a, x, TropicalWeight::new(3.0), q));
    let d: VectorFst<TropicalWeight> = determinize(&f).unwrap();
    deterministic_on_pairs(&d).unwrap();
    let start = d.start().unwrap();
    let mut out: Vec<(u32, u32)> = d.arcs(start).map(|e| (e.ilabel, e.olabel)).collect();
    out.sort_unstable();
    assert_eq!(out, vec![(a, x), (a, y)]);
    assert!(diff_relations(&bounded(&f, 2), &bounded(&d, 2)).is_none());
    let r = bounded(&d, 1);
    assert_eq!(r.len(), 2, "{r:?}");
}
