//! Demonstrates the composition defect of 0.3.0 against the oracle: with
//! epsilons on both sides, composition must count each pair of matched paths
//! exactly once (Mohri, Pereira, and Riley's epsilon filter).

use crate::machines::{self, Bridge, GenParams, Spec, acyclic_spec};
use crate::oracle::{self, diff_relations};
use arcweight::prelude::*;
use proptest::prelude::*;

/// The running example of Mohri, Pereira, and Riley: T1 maps `abcd` to `ad`
/// with output epsilons on `b` and `c`; T2 maps `ad` to `dea` with an input
/// epsilon producing `e`. Labels: a=1, b=2, c=3, d=4, e=5.
pub fn mpr_example() -> (Spec, Spec) {
    let t1 = Spec::new(
        5,
        &[(4, 1)],
        &[
            (0, 1, 1, 1, 1),
            (1, 2, 0, 1, 2),
            (2, 3, 0, 1, 3),
            (3, 4, 4, 1, 4),
        ],
    );
    let t2 = Spec::new(
        4,
        &[(3, 1)],
        &[(0, 1, 4, 1, 1), (1, 0, 5, 1, 2), (2, 4, 1, 1, 3)],
    );
    (t1, t2)
}

fn check_compose<W: Bridge>(t1: &Spec, t2: &Spec) -> std::result::Result<(), String> {
    let f1 = machines::build::<W>(t1);
    let f2 = machines::build::<W>(t2);
    let expected = oracle::compose_relations(
        &machines::spec_relation::<W>(t1),
        &machines::spec_relation::<W>(t2),
    );
    let c: VectorFst<W> = compose_default(&f1, &f2).map_err(|e| e.to_string())?;
    let actual = machines::fst_relation::<W, _>(&c);
    match diff_relations(&expected, &actual) {
        None => Ok(()),
        Some(d) => Err(d),
    }
}

#[test]
#[ignore = "demonstrates the 0.3.0 composition defect; enabled by the fix"]
fn mpr_example_counts_one_path() {
    let (t1, t2) = mpr_example();
    // abcd -> dea with exactly one path in the counting semiring.
    check_compose::<IntegerWeight>(&t1, &t2).unwrap();
    let f1 = machines::build::<IntegerWeight>(&t1);
    let f2 = machines::build::<IntegerWeight>(&t2);
    let c: VectorFst<IntegerWeight> = compose_default(&f1, &f2).unwrap();
    let m = machines::to_oracle::<IntegerWeight, _>(&c);
    assert_eq!(oracle::path_count(&m, m.num_states), 1);
}

#[test]
#[ignore = "demonstrates the 0.3.0 composition defect; enabled by the fix"]
fn mpr_example_state_count() {
    // With the epsilon-sequencing filter (OpenFst's default), the trimmed
    // composition of the example is a single path of 6 states: the matched
    // a:a/a:d move, then b:eps and c:eps on T1 in sequence (filter state 1
    // blocks interleaving T2's eps:e before them would create a second path;
    // the sequencing filter allows T1's output-epsilons first, then T2's
    // input-epsilon), then d:d/d:a.
    let (t1, t2) = mpr_example();
    let f1 = machines::build::<IntegerWeight>(&t1);
    let f2 = machines::build::<IntegerWeight>(&t2);
    let c: VectorFst<IntegerWeight> = compose_default(&f1, &f2).unwrap();
    let c: VectorFst<IntegerWeight> = connect(&c).unwrap();
    assert_eq!(c.num_states(), 5 + 1, "states: {}", c.num_states());
}

/// Two machines whose only epsilons sit on the shared tape, side by side:
/// T1 emits `x` then an output epsilon; T2 reads an input epsilon then `x`.
/// Every interleaving of the two epsilon moves is a distinct path in an
/// unfiltered product.
#[test]
#[ignore = "demonstrates the 0.3.0 composition defect; enabled by the fix"]
fn epsilon_on_both_sides_counted_once() {
    let t1 = Spec::new(3, &[(2, 1)], &[(0, 1, 1, 1, 1), (1, 2, 0, 1, 2)]);
    let t2 = Spec::new(3, &[(2, 1)], &[(0, 0, 3, 1, 1), (1, 1, 1, 1, 2)]);
    check_compose::<IntegerWeight>(&t1, &t2).unwrap();
    check_compose::<ProbabilityWeight>(&t1, &t2).unwrap();
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    #[ignore = "demonstrates the 0.3.0 composition defect; enabled by the fix"]
    fn compose_default_matches_oracle_counting(
        t1 in acyclic_spec(GenParams::default()),
        t2 in acyclic_spec(GenParams::default()),
    ) {
        check_compose::<IntegerWeight>(&t1, &t2).map_err(TestCaseError::fail)?;
    }

    #[test]
    #[ignore = "demonstrates the 0.3.0 composition defect; enabled by the fix"]
    fn compose_default_matches_oracle_probability(
        t1 in acyclic_spec(GenParams::default()),
        t2 in acyclic_spec(GenParams::default()),
    ) {
        check_compose::<ProbabilityWeight>(&t1, &t2).map_err(TestCaseError::fail)?;
    }

    #[test]
    #[ignore = "demonstrates the 0.3.0 composition defect; enabled by the fix"]
    fn compose_default_matches_oracle_tropical(
        t1 in acyclic_spec(GenParams::default()),
        t2 in acyclic_spec(GenParams::default()),
    ) {
        check_compose::<TropicalWeight>(&t1, &t2).map_err(TestCaseError::fail)?;
    }
}
