//! Composition against the enumeration oracle.
//!
//! Every filter that claims exactness is checked on random acyclic machines
//! (exhaustive enumeration) and on random cyclic machines whose cycles read
//! on the outer tapes (enumeration pruned on string length, exhaustive for
//! the pairs it keeps), in every semiring the bridge supports. The
//! epsilon-sequencing defect of 0.3.0 is pinned by the hand-built cases at
//! the top.

use crate::machines::{
    self, Bridge, CycleTape, GenParams, Spec, acyclic_spec, cyclic_reading_spec,
};
use crate::oracle::{self, Relation, diff_relations};
use arcweight::algorithms::compose::{
    AltSequenceFilter, ArcSource, ComposeFilter, ComposeOptions, LazyCompose, Leaf,
    LookaheadFilter, MatchFilter, MatcherKind, Move, NullFilter, PushWeightsFilter, SequenceFilter,
    StateView, TrivialFilter, compose_with, compose_with_provenance,
};
use arcweight::prelude::*;
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use std::hash::Hash;

type TestResult = std::result::Result<(), String>;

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

/// Bound on string lengths for cyclic machines.
const K: usize = 3;

fn expected<W: Bridge>(t1: &Spec, t2: &Spec, cyclic: bool) -> Relation<W::O> {
    if cyclic {
        let m1 = machines::spec_oracle::<W>(t1);
        let m2 = machines::spec_oracle::<W>(t2);
        let cap1 = 4 * (K + 1) * (t1.num_states + 1);
        let cap2 = 4 * (K + 1) * (t2.num_states + 1);
        let r1 = oracle::relation_bounded(&m1, K, usize::MAX, cap1);
        let r2 = oracle::relation_bounded(&m2, usize::MAX, K, cap2);
        oracle::restrict(&oracle::compose_relations(&r1, &r2), K, K)
    } else {
        oracle::compose_relations(
            &machines::spec_relation::<W>(t1),
            &machines::spec_relation::<W>(t2),
        )
    }
}

fn actual<W: Bridge, F: Fst<W>>(c: &F, cyclic: bool, cap_states: usize) -> Relation<W::O> {
    let m = machines::to_oracle::<W, F>(c);
    if cyclic {
        oracle::relation_bounded(&m, K, K, 4 * (K + 1) * (cap_states + c.num_states() + 1))
    } else {
        assert!(!m.is_cyclic(), "composition of acyclic machines is cyclic");
        oracle::relation(&m, m.num_states.max(1))
    }
}

/// Composes with `filter` and compares with the oracle.
fn check<W: Bridge, F: ComposeFilter<W>>(
    t1: &Spec,
    t2: &Spec,
    filter: F,
    cyclic: bool,
) -> TestResult {
    let f1 = machines::build::<W>(t1);
    let f2 = machines::build::<W>(t2);
    let c: VectorFst<W> =
        compose_with(&f1, &f2, filter, &ComposeOptions::default()).map_err(|e| e.to_string())?;
    let exp = expected::<W>(t1, t2, cyclic);
    let act = actual::<W, _>(&c, cyclic, t1.num_states * t2.num_states * 3);
    diff_relations(&exp, &act).map_or(Ok(()), Err)
}

fn check_all_filters<W: Bridge>(t1: &Spec, t2: &Spec, cyclic: bool) -> TestResult {
    check::<W, _>(t1, t2, SequenceFilter::default(), cyclic)
        .map_err(|e| format!("sequence: {e}"))?;
    check::<W, _>(t1, t2, AltSequenceFilter::default(), cyclic)
        .map_err(|e| format!("alt-sequence: {e}"))?;
    check::<W, _>(t1, t2, MatchFilter::default(), cyclic).map_err(|e| format!("match: {e}"))?;
    check::<W, _>(
        t1,
        t2,
        LookaheadFilter::new(SequenceFilter::default()),
        cyclic,
    )
    .map_err(|e| format!("lookahead(sequence): {e}"))?;
    check::<W, _>(t1, t2, LookaheadFilter::new(MatchFilter::default()), cyclic)
        .map_err(|e| format!("lookahead(match): {e}"))?;
    Ok(())
}

fn check_push<W: Bridge + DivisibleSemiring + Eq + Hash>(
    t1: &Spec,
    t2: &Spec,
    cyclic: bool,
) -> TestResult {
    check::<W, _>(
        t1,
        t2,
        PushWeightsFilter::<W, _>::new(SequenceFilter::default()),
        cyclic,
    )
    .map_err(|e| format!("push-weights(sequence): {e}"))
}

#[test]
fn mpr_example_counts_one_path() {
    let (t1, t2) = mpr_example();
    // abcd -> dea with exactly one path in the counting semiring.
    check_all_filters::<IntegerWeight>(&t1, &t2, false).unwrap();
    let f1 = machines::build::<IntegerWeight>(&t1);
    let f2 = machines::build::<IntegerWeight>(&t2);
    let c: VectorFst<IntegerWeight> = compose(&f1, &f2).unwrap();
    let m = machines::to_oracle::<IntegerWeight, _>(&c);
    assert_eq!(oracle::path_count(&m, m.num_states), 1);
}

#[test]
fn mpr_example_state_count() {
    // Derivation, with the sequencing filter: from (0,0) the match a:a/a:d
    // reaches (1,1). Left state 1 has only the output-epsilon arc b:eps and
    // is not final, so right moves are rejected there; the left move
    // reaches (2,1), and likewise c:eps reaches (3,1). Left state 3 has no
    // output epsilons, so the right move eps:e reaches (3,2) in filter state
    // 0, and the match d:d/d:a reaches (4,3). Six states, five arcs, all on
    // the single path; OpenFst gives the same (see the golden tests).
    let (t1, t2) = mpr_example();
    let f1 = machines::build::<IntegerWeight>(&t1);
    let f2 = machines::build::<IntegerWeight>(&t2);
    let c: VectorFst<IntegerWeight> = compose(&f1, &f2).unwrap();
    assert_eq!(c.num_states(), 6);
    assert_eq!(c.num_arcs_total(), 5);
}

/// T1 emits `x` then an output epsilon; T2 reads an input epsilon then `x`.
/// An unfiltered product has two interleavings of the two epsilon moves.
#[test]
fn epsilon_on_both_sides_counted_once() {
    let t1 = Spec::new(3, &[(2, 1)], &[(0, 1, 1, 1, 1), (1, 2, 0, 1, 2)]);
    let t2 = Spec::new(3, &[(2, 1)], &[(0, 0, 3, 1, 1), (1, 1, 1, 1, 2)]);
    check_all_filters::<IntegerWeight>(&t1, &t2, false).unwrap();
    check_all_filters::<ProbabilityWeight>(&t1, &t2, false).unwrap();
}

/// The minimal case proptest found against 0.3.0: both machines are one
/// epsilon arc into a final state. The composed relation is ([], []) with
/// count 1; 0.3.0 gave 2.
#[test]
fn single_epsilon_arcs_compose_to_one_path() {
    let t = Spec::new(2, &[(1, 1)], &[(0, 0, 0, 1, 1)]);
    check_all_filters::<IntegerWeight>(&t, &t, false).unwrap();
}

#[test]
fn non_commutative_semiring_is_refused() {
    let mut f = VectorFst::<StringWeight>::new();
    let s = f.add_state();
    f.set_start(s);
    let r: Result<VectorFst<StringWeight>> = compose(&f, &f);
    assert!(matches!(
        r,
        Err(Error::SemiringRequirement {
            requirement: "commutative",
            ..
        })
    ));
}

#[test]
fn empty_operands_give_empty_result() {
    let empty = VectorFst::<LogWeight>::new();
    let (t1, _) = mpr_example();
    let f1 = machines::build::<LogWeight>(&t1);
    let c: VectorFst<LogWeight> = compose(&empty, &f1).unwrap();
    assert_eq!(c.num_states(), 0);
    assert!(c.start().is_none());
    let c: VectorFst<LogWeight> = compose(&f1, &empty).unwrap();
    assert!(c.start().is_none());
}

#[test]
fn single_state_machines() {
    // One final state with an x:x self-loop and an eps:eps self-loop: the
    // relation is infinite, and with string bounds the oracle sees
    // {(x^n, x^n) : n <= K} only if eps loops are excluded, so use the
    // cycle-reading variant (loop x:x) plus a final weight.
    let t = Spec::new(1, &[(0, 2)], &[(0, 1, 1, 3, 0)]);
    check_all_filters::<IntegerWeight>(&t, &t, true).unwrap();
    check_all_filters::<LogWeight>(&t, &t, true).unwrap();
}

#[test]
fn trivial_filter_refuses_shared_epsilons_on_both_sides() {
    let (t1, t2) = mpr_example();
    let f1 = machines::build::<LogWeight>(&t1);
    let f2 = machines::build::<LogWeight>(&t2);
    let r: Result<VectorFst<LogWeight>> =
        compose_with(&f1, &f2, TrivialFilter, &ComposeOptions::default());
    assert!(matches!(r, Err(Error::Precondition { .. })), "{r:?}");
}

#[test]
fn sorted_matcher_refuses_unsorted_state() {
    let t1 = Spec::new(2, &[(1, 1)], &[(0, 1, 1, 1, 1)]);
    let t2 = Spec::new(2, &[(1, 1)], &[(0, 2, 2, 1, 1), (0, 1, 1, 1, 1)]);
    let f1 = machines::build::<LogWeight>(&t1);
    let f2 = machines::build::<LogWeight>(&t2);
    let options = ComposeOptions {
        matcher: MatcherKind::Sorted,
        ..ComposeOptions::default()
    };
    let r: Result<VectorFst<LogWeight>> =
        compose_with(&f1, &f2, SequenceFilter::default(), &options);
    assert!(matches!(r, Err(Error::Precondition { .. })), "{r:?}");
}

#[test]
fn state_budget_is_enforced() {
    let (t1, t2) = mpr_example();
    let f1 = machines::build::<LogWeight>(&t1);
    let f2 = machines::build::<LogWeight>(&t2);
    for limit in 0..6 {
        let options = ComposeOptions {
            max_states: Some(limit),
            ..ComposeOptions::default()
        };
        let r: Result<VectorFst<LogWeight>> =
            compose_with(&f1, &f2, SequenceFilter::default(), &options);
        assert!(
            matches!(r, Err(Error::BudgetExceeded { limit: l, .. }) if l == limit),
            "{limit}: {r:?}"
        );
    }
    let options = ComposeOptions {
        max_states: Some(6),
        ..ComposeOptions::default()
    };
    let r: Result<VectorFst<LogWeight>> =
        compose_with(&f1, &f2, SequenceFilter::default(), &options);
    assert_eq!(r.unwrap().num_states(), 6);
}

#[test]
fn intersect_refuses_transducers() {
    let (t1, _) = mpr_example();
    let f1 = machines::build::<LogWeight>(&t1);
    let r: Result<VectorFst<LogWeight>> = intersect(&f1, &f1);
    assert!(matches!(r, Err(Error::Precondition { .. })));
}

/// Checks provenance: every output arc's labels, weight, source, and target
/// are those of the leaf arcs it lists, and lazy expansion reproduces the
/// eager result exactly.
fn check_provenance<W: Bridge, F: ComposeFilter<W> + Clone>(
    t1: &Spec,
    t2: &Spec,
    filter: F,
) -> TestResult {
    let f1 = machines::build::<W>(t1);
    let f2 = machines::build::<W>(t2);
    let opts = ComposeOptions::default();
    let (c, prov): (VectorFst<W>, _) =
        compose_with_provenance(&f1, &f2, filter.clone(), &opts).map_err(|e| e.to_string())?;
    if prov.num_states() != c.num_states() || prov.num_arcs() != c.num_arcs_total() {
        return Err("provenance size mismatch".into());
    }
    let mut a = 0usize;
    for s in c.states() {
        let src = prov.leaf_states(s).to_vec();
        for arc in c.arcs(s) {
            let l: Vec<_> = prov.arc_arcs(a, 0).collect();
            let r: Vec<_> = prov.arc_arcs(a, 1).collect();
            if l.len() != prov.arc_sources(a, 0).len() || r.len() != prov.arc_sources(a, 1).len() {
                return Err(format!("arc {a}: composition lists a final-weight source"));
            }
            let dst = prov.leaf_states(arc.nextstate);
            let (mut il, mut ol, mut w) = (0, 0, W::one());
            let (mut d1, mut d2) = (src[0], src[1]);
            if let [x] = l[..] {
                let la = &f1.arcs_slice(x.state)[x.position as usize];
                if x.state != src[0] {
                    return Err(format!(
                        "arc {a}: left source state {} != {}",
                        x.state, src[0]
                    ));
                }
                il = la.ilabel;
                w = w.times(&la.weight);
                d1 = la.nextstate;
            }
            if let [x] = r[..] {
                let ra = &f2.arcs_slice(x.state)[x.position as usize];
                if x.state != src[1] {
                    return Err(format!(
                        "arc {a}: right source state {} != {}",
                        x.state, src[1]
                    ));
                }
                ol = ra.olabel;
                w = w.times(&ra.weight);
                d2 = ra.nextstate;
            }
            if l.len() > 1 || r.len() > 1 || (l.is_empty() && r.is_empty()) {
                return Err(format!("arc {a}: bad source lists {l:?} {r:?}"));
            }
            if (il, ol) != (arc.ilabel, arc.olabel) || w != arc.weight || [d1, d2] != dst {
                return Err(format!("arc {a}: provenance does not reproduce {arc:?}"));
            }
            a += 1;
        }
    }
    let lazy = LazyCompose::new(Leaf(&f1), Leaf(&f2), filter, &opts).map_err(|e| e.to_string())?;
    let (lc, lprov): (VectorFst<W>, _) = lazy.materialize().map_err(|e| e.to_string())?;
    if lprov != prov {
        return Err("lazy provenance differs from eager".into());
    }
    for s in c.states() {
        let x: Vec<_> = c.arcs(s).collect();
        let y: Vec<_> = lc.arcs(s).collect();
        if x != y || c.final_weight(s) != lc.final_weight(s) {
            return Err(format!("lazy state {s} differs from eager"));
        }
    }
    if lazy.num_leaves() != 2 {
        return Err("lazy composition of two leaves must have two leaves".into());
    }
    Ok(())
}

fn params() -> GenParams {
    GenParams::default()
}

macro_rules! oracle_props {
    ($($name:ident: $w:ty;)*) => {
        proptest! {
            #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]
            $(
                #[test]
                fn $name(
                    a1 in acyclic_spec(params()),
                    a2 in acyclic_spec(params()),
                    c1 in cyclic_reading_spec(params(), CycleTape::Input),
                    c2 in cyclic_reading_spec(params(), CycleTape::Output),
                ) {
                    check_all_filters::<$w>(&a1, &a2, false).map_err(TestCaseError::fail)?;
                    check_all_filters::<$w>(&c1, &c2, true).map_err(TestCaseError::fail)?;
                    check_provenance::<$w, _>(&a1, &a2, SequenceFilter::default())
                        .map_err(TestCaseError::fail)?;
                    check_provenance::<$w, _>(&c1, &c2, MatchFilter::default())
                        .map_err(TestCaseError::fail)?;
                }
            )*
        }
    };
}

oracle_props! {
    compose_matches_oracle_counting: IntegerWeight;
    compose_matches_oracle_probability: ProbabilityWeight;
    compose_matches_oracle_real: RealWeight;
    compose_matches_oracle_log: LogWeight;
    compose_matches_oracle_tropical: TropicalWeight;
    compose_matches_oracle_tropical64: Tropical64Weight;
    compose_matches_oracle_boolean: BooleanWeight;
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn push_weights_preserves_relation(
        a1 in acyclic_spec(params()),
        a2 in acyclic_spec(params()),
        c1 in cyclic_reading_spec(params(), CycleTape::Input),
        c2 in cyclic_reading_spec(params(), CycleTape::Output),
    ) {
        check_push::<LogWeight>(&a1, &a2, false).map_err(TestCaseError::fail)?;
        check_push::<TropicalWeight>(&a1, &a2, false).map_err(TestCaseError::fail)?;
        check_push::<Tropical64Weight>(&a1, &a2, false).map_err(TestCaseError::fail)?;
        check_push::<RealWeight>(&a1, &a2, false).map_err(TestCaseError::fail)?;
        check_push::<LogWeight>(&c1, &c2, true).map_err(TestCaseError::fail)?;
        check_push::<TropicalWeight>(&c1, &c2, true).map_err(TestCaseError::fail)?;
    }

    /// The trivial filter is exact when the left machine has no output
    /// epsilons.
    #[test]
    fn trivial_filter_without_shared_epsilons(
        a1 in acyclic_spec(params()),
        a2 in acyclic_spec(params()),
    ) {
        let mut a1 = a1;
        for a in &mut a1.arcs {
            if a.2 == 0 {
                a.2 = 1;
            }
        }
        check::<IntegerWeight, _>(&a1, &a2, TrivialFilter, false).map_err(TestCaseError::fail)?;
    }

    /// The null filter composes with epsilon read as an ordinary symbol: it
    /// equals the oracle composition after relabeling shared-tape epsilons
    /// to a fresh symbol.
    #[test]
    fn null_filter_treats_epsilon_as_symbol(
        a1 in acyclic_spec(params()),
        a2 in acyclic_spec(params()),
    ) {
        const FRESH: u32 = 99;
        let mut r1 = a1.clone();
        for a in &mut r1.arcs {
            if a.2 == 0 { a.2 = FRESH; }
        }
        let mut r2 = a2.clone();
        for a in &mut r2.arcs {
            if a.1 == 0 { a.1 = FRESH; }
        }
        let f1 = machines::build::<IntegerWeight>(&a1);
        let f2 = machines::build::<IntegerWeight>(&a2);
        let c: VectorFst<IntegerWeight> =
            compose_with(&f1, &f2, NullFilter, &ComposeOptions::default()).unwrap();
        let exp = oracle::compose_relations(
            &machines::spec_relation::<IntegerWeight>(&r1),
            &machines::spec_relation::<IntegerWeight>(&r2),
        );
        let act = machines::fst_relation::<IntegerWeight, _>(&c);
        prop_assert!(diff_relations(&exp, &act).is_none(), "{:?}", diff_relations(&exp, &act));
    }

    /// The sorted matcher on an input-sorted right machine gives the same
    /// machine as the automatic matcher on the unsorted one, up to arc
    /// order within states.
    #[test]
    fn sorted_matcher_equals_auto(
        a1 in acyclic_spec(params()),
        a2 in acyclic_spec(params()),
    ) {
        let f1 = machines::build::<LogWeight>(&a1);
        let f2 = machines::build::<LogWeight>(&a2);
        let mut sorted = f2.clone();
        arc_sort(&mut sorted, ArcSortType::ByInput).unwrap();
        let auto: VectorFst<LogWeight> =
            compose_with(&f1, &f2, SequenceFilter::default(), &ComposeOptions::default()).unwrap();
        let opts = ComposeOptions { matcher: MatcherKind::Sorted, ..ComposeOptions::default() };
        let srt: VectorFst<LogWeight> =
            compose_with(&f1, &sorted, SequenceFilter::default(), &opts).unwrap();
        prop_assert_eq!(auto.num_states(), srt.num_states());
        prop_assert_eq!(auto.num_arcs_total(), srt.num_arcs_total());
        let e = machines::fst_relation::<LogWeight, _>(&auto);
        let s = machines::fst_relation::<LogWeight, _>(&srt);
        prop_assert!(diff_relations(&e, &s).is_none());
    }
}

/// A filter with an injected fault, to show that the oracle tests detect
/// filter defects.
#[derive(Clone, Copy, Debug)]
enum Fault {
    /// Admits epsilon-epsilon matches in the sequencing filter.
    AdmitEpsilonPairs,
    /// Ignores the filter state (the 0.3.0 behaviour).
    Stateless,
    /// Drops right moves.
    DropRightMoves,
}

#[derive(Clone, Copy, Debug)]
struct Faulty(Fault, SequenceFilter);

impl<W: Semiring> ComposeFilter<W> for Faulty {
    type State = u8;
    fn start(&self) -> u8 {
        0
    }
    fn set_state(&mut self, view: &StateView<'_, W>, state: &u8) {
        ComposeFilter::<W>::set_state(&mut self.1, view, state);
    }
    fn filter_move(&mut self, mv: &Move<'_, W>, weight: &mut W) -> Option<u8> {
        match (self.0, mv) {
            (Fault::AdmitEpsilonPairs, Move::Match { .. }) => Some(0),
            (Fault::Stateless, _) => Some(0),
            (Fault::DropRightMoves, Move::Right(_)) => None,
            _ => self.1.filter_move(mv, weight),
        }
    }
}

#[test]
fn injected_filter_faults_are_detected() {
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    for fault in [
        Fault::AdmitEpsilonPairs,
        Fault::Stateless,
        Fault::DropRightMoves,
    ] {
        let mut detected = false;
        for _ in 0..200 {
            let a1 = acyclic_spec(params())
                .new_tree(&mut runner)
                .unwrap()
                .current();
            let a2 = acyclic_spec(params())
                .new_tree(&mut runner)
                .unwrap()
                .current();
            if check::<IntegerWeight, _>(&a1, &a2, Faulty(fault, SequenceFilter::default()), false)
                .is_err()
            {
                detected = true;
                break;
            }
        }
        assert!(
            detected,
            "fault {fault:?} was not detected in 200 random cases"
        );
    }
}

fn identical<W: Semiring>(a: &VectorFst<W>, b: &VectorFst<W>) -> bool {
    a.num_states() == b.num_states()
        && a.start() == b.start()
        && a.states().all(|s| {
            a.final_weight(s) == b.final_weight(s)
                && a.arcs(s).collect::<Vec<_>>() == b.arcs(s).collect::<Vec<_>>()
        })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    /// Parallel composition is identical to serial composition (same state
    /// numbers, same arcs in the same order) for every filter.
    #[test]
    fn parallel_equals_serial(
        c1 in cyclic_reading_spec(params(), CycleTape::Input),
        c2 in cyclic_reading_spec(params(), CycleTape::Output),
    ) {
        use arcweight::algorithms::compose::compose_parallel;
        let f1 = machines::build::<LogWeight>(&c1);
        let f2 = machines::build::<LogWeight>(&c2);
        let o = ComposeOptions::default();
        macro_rules! eq {
            ($f:expr) => {{
                let s: VectorFst<LogWeight> = compose_with(&f1, &f2, $f, &o).unwrap();
                let p: VectorFst<LogWeight> = compose_parallel(&f1, &f2, $f, &o).unwrap();
                prop_assert!(identical(&s, &p));
            }};
        }
        eq!(SequenceFilter::default());
        eq!(AltSequenceFilter::default());
        eq!(MatchFilter::default());
        eq!(LookaheadFilter::new(SequenceFilter::default()));
        eq!(PushWeightsFilter::<LogWeight, _>::new(SequenceFilter::default()));
    }

    /// Bounded composition is the full composition restricted to its first
    /// k states, with the arcs among them, and reports completeness.
    #[test]
    fn bounded_is_a_prefix_of_the_full_composition(
        a in acyclic_spec(params()),
        b in acyclic_spec(params()),
        k in 0usize..8,
    ) {
        use arcweight::algorithms::compose_bounded;
        let f1 = machines::build::<IntegerWeight>(&a);
        let f2 = machines::build::<IntegerWeight>(&b);
        let full: VectorFst<IntegerWeight> = compose(&f1, &f2).unwrap();
        let (part, complete): (VectorFst<IntegerWeight>, bool) = compose_bounded(&f1, &f2, k).unwrap();
        let n = part.num_states();
        prop_assert_eq!(n, full.num_states().min(k));
        let mut dropped = false;
        for s in 0..n as u32 {
            prop_assert_eq!(part.final_weight(s), full.final_weight(s));
            let kept: Vec<_> = full.arcs(s).filter(|x| (x.nextstate as usize) < n).collect();
            dropped |= kept.len() != full.num_arcs(s);
            prop_assert_eq!(part.arcs(s).collect::<Vec<_>>(), kept);
        }
        prop_assert_eq!(complete, !dropped && n == full.num_states());

        // the work budget: the reported work suffices and one less refuses.
        use arcweight::algorithms::compose_bounded_with;
        let (p2, c2, stats): (VectorFst<IntegerWeight>, bool, _) =
            compose_bounded_with(&f1, &f2, k, None).unwrap();
        let same_as_part = |m: &VectorFst<IntegerWeight>| m.num_states() == part.num_states()
            && (0..m.num_states() as u32).all(|q| m.final_weight(q) == part.final_weight(q)
                && m.arcs(q).collect::<Vec<_>>() == part.arcs(q).collect::<Vec<_>>());
        prop_assert!(same_as_part(&p2) && c2 == complete);
        let w = stats.examined_arcs;
        let (p3, _, _): (VectorFst<IntegerWeight>, bool, _) =
            compose_bounded_with(&f1, &f2, k, Some(w)).unwrap();
        prop_assert!(same_as_part(&p3));
        if w > 0 {
            let r = compose_bounded_with::<_, _, _, VectorFst<IntegerWeight>>(&f1, &f2, k, Some(w - 1));
            prop_assert!(matches!(r, Err(Error::WorkBudgetExceeded { .. })), "{:?}", r.map(|x| x.1));
        }
    }
}

#[test]
fn predicate_filter_restricts_moves() {
    // Composition of {1:1, 2:2} with itself restricted to label 2 is the
    // single pair (2, 2).
    let t = Spec::new(2, &[(1, 1)], &[(0, 1, 1, 1, 1), (0, 2, 2, 1, 1)]);
    let f = machines::build::<IntegerWeight>(&t);
    let only_two =
        |mv: &Move<'_, IntegerWeight>| matches!(mv, Move::Match { left, .. } if left.olabel == 2);
    let c: VectorFst<IntegerWeight> = compose_with(
        &f,
        &f,
        arcweight::algorithms::compose::PredicateFilter::new(SequenceFilter::default(), only_two),
        &ComposeOptions::default(),
    )
    .unwrap();
    let r = machines::fst_relation::<IntegerWeight, _>(&c);
    assert_eq!(r.len(), 1);
    assert!(r.contains_key(&(vec![2], vec![2])));
}
