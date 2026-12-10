//! Lookahead composition on hand-built machines.
//!
//! These are the scenarios of the lookahead tests the crate had before its
//! filters were rebuilt, written against the current filters and held to
//! exact expectations: the relation of every composition is compared with
//! the one derived by hand (and with plain composition), and where the
//! lookahead removes a state, the state counts are pinned.

use crate::machines::{self, Spec};
use crate::oracle::{self, MinPlus, Relation, diff_relations};
use arcweight::algorithms::compose::{
    ComposeFilter, ComposeOptions, Leaf, LookaheadFilter, Move, PredicateFilter, PushLabelsFilter,
    SequenceFilter, StateView, compose_with,
};
use arcweight::prelude::*;

type T = TropicalWeight;

/// A tropical machine with start state 0.
fn machine(
    num_states: usize,
    finals: &[(StateId, f32)],
    arcs: &[(StateId, u32, u32, f32, StateId)],
) -> VectorFst<T> {
    let mut f = VectorFst::<T>::new();
    for _ in 0..num_states {
        f.add_state();
    }
    f.set_start(0);
    for &(s, w) in finals {
        f.set_final(s, T::new(w));
    }
    for &(s, i, o, w, d) in arcs {
        f.add_arc(s, Arc::new(i, o, T::new(w), d));
    }
    f
}

/// A relation from `(input, output, cost)` triples.
fn rel(entries: &[(&[u32], &[u32], f64)]) -> Relation<MinPlus> {
    entries
        .iter()
        .map(|&(i, o, w)| ((i.to_vec(), o.to_vec()), MinPlus(w)))
        .collect()
}

fn compose_filtered<F: ComposeFilter<T>>(a: &VectorFst<T>, b: &VectorFst<T>, f: F) -> VectorFst<T> {
    compose_with(a, b, f, &ComposeOptions::default()).unwrap()
}

/// Composition under label-reachability lookahead around the sequencing
/// filter.
fn lookahead(a: &VectorFst<T>, b: &VectorFst<T>) -> VectorFst<T> {
    compose_filtered(a, b, LookaheadFilter::new(SequenceFilter::default()))
}

/// Checks that `c` has exactly the relation `expected` and that plain
/// composition of the operands has it too.
fn assert_relation(
    a: &VectorFst<T>,
    b: &VectorFst<T>,
    c: &VectorFst<T>,
    expected: &Relation<MinPlus>,
) {
    let actual = machines::fst_relation::<T, _>(c);
    if let Some(d) = diff_relations(expected, &actual) {
        panic!("composition: {d}");
    }
    let plain: VectorFst<T> = compose(a, b).unwrap();
    if let Some(d) = diff_relations(expected, &machines::fst_relation::<T, _>(&plain)) {
        panic!("plain composition: {d}");
    }
}

#[test]
fn lookahead_filter_admits_exactly_the_viable_moves() {
    // Left: 0 -1:1-> 1 (final), 0 -2:3-> 2 (no arcs, not final).
    // Right: 0 -1:1-> 1 (final), 0 -3:3-> 2 (no arcs, not final).
    let left_arcs = vec![Arc::new(1, 1, T::one(), 1), Arc::new(2, 3, T::one(), 2)];
    let right_arcs = vec![Arc::new(1, 1, T::one(), 1), Arc::new(3, 3, T::one(), 2)];
    let a = machine(3, &[(1, 0.0)], &[(0, 1, 1, 0.0, 1), (0, 2, 3, 0.0, 2)]);
    let b = machine(3, &[(1, 0.0)], &[(0, 1, 1, 0.0, 1), (0, 3, 3, 0.0, 2)]);
    let view = StateView {
        left_state: 0,
        right_state: 0,
        left_arcs: &left_arcs,
        right_arcs: &right_arcs,
        left_final: None,
        right_final: None,
    };
    let viable = Move::Match {
        left: &left_arcs[0],
        right: &right_arcs[0],
    };
    let dead = Move::Match {
        left: &left_arcs[1],
        right: &right_arcs[1],
    };

    // The sequencing filter alone admits both matches.
    let mut seq = SequenceFilter::default();
    ComposeFilter::<T>::prepare(&mut seq, &Leaf(&a), &Leaf(&b)).unwrap();
    let s0 = ComposeFilter::<T>::start(&seq);
    seq.set_state(&view, &s0);
    let mut w = T::one();
    assert!(seq.filter_move(&viable, &mut w).is_some());
    assert!(seq.filter_move(&dead, &mut w).is_some());

    // The lookahead rejects the match into (2, 2), from which neither
    // machine can read or finish, and keeps the one into (1, 1), where both
    // can finish.
    let mut la = LookaheadFilter::new(SequenceFilter::default());
    la.prepare(&Leaf(&a), &Leaf(&b)).unwrap();
    let s0 = ComposeFilter::<T>::start(&la);
    la.set_state(&view, &s0);
    let mut w = T::one();
    assert!(la.filter_move(&viable, &mut w).is_some());
    assert_eq!(w, T::one(), "the lookahead filter does not reweight");
    assert!(la.filter_move(&dead, &mut w).is_none());
}

#[test]
fn predicate_filter_keeps_matches_whose_weights_agree() {
    let a = machine(2, &[(1, 0.0)], &[(0, 1, 1, 1.0, 1)]);
    let b = machine(2, &[(1, 0.0)], &[(0, 1, 1, 1.0, 1), (0, 1, 2, 2.0, 1)]);
    let same_weight = |mv: &Move<'_, T>| match mv {
        Move::Match { left, right } => left.weight == right.weight,
        _ => true,
    };
    let c = compose_filtered(
        &a,
        &b,
        PredicateFilter::new(LookaheadFilter::new(SequenceFilter::default()), same_weight),
    );
    let got = machines::fst_relation::<T, _>(&c);
    assert!(diff_relations(&rel(&[(&[1], &[1], 2.0)]), &got).is_none());
    // Without the predicate both right arcs match.
    assert_relation(
        &a,
        &b,
        &lookahead(&a, &b),
        &rel(&[(&[1], &[1], 2.0), (&[1], &[2], 3.0)]),
    );
}

#[test]
fn composition_with_lookahead_maps_through_both_machines() {
    let a = machine(2, &[(1, 0.0)], &[(0, 1, 1, 0.0, 1)]);
    let b = machine(2, &[(1, 0.0)], &[(0, 1, 2, 0.0, 1)]);
    let c = lookahead(&a, &b);
    assert_eq!(c.num_states(), 2);
    assert_relation(&a, &b, &c, &rel(&[(&[1], &[2], 0.0)]));
}

#[test]
fn predicate_filter_with_a_weight_threshold() {
    let a = machine(2, &[(1, 0.0)], &[(0, 1, 1, 3.0, 1)]);
    let b = machine(2, &[(1, 0.0)], &[(0, 1, 1, 4.0, 1), (0, 1, 2, 10.0, 1)]);
    let cheap = |mv: &Move<'_, T>| match mv {
        Move::Match { left, right } => *left.weight.value() < 5.0 && *right.weight.value() < 5.0,
        _ => true,
    };
    let c = compose_filtered(
        &a,
        &b,
        PredicateFilter::new(LookaheadFilter::new(SequenceFilter::default()), cheap),
    );
    let got = machines::fst_relation::<T, _>(&c);
    assert!(diff_relations(&rel(&[(&[1], &[1], 7.0)]), &got).is_none());
}

#[test]
fn predicate_filter_on_target_states() {
    let a = machine(2, &[(1, 0.0)], &[(0, 1, 1, 0.0, 1)]);
    let b = machine(
        3,
        &[(1, 0.0), (2, 0.0)],
        &[(0, 1, 1, 0.0, 1), (0, 1, 2, 0.0, 2)],
    );
    let same_target = |mv: &Move<'_, T>| match mv {
        Move::Match { left, right } => left.nextstate == right.nextstate,
        _ => true,
    };
    let c = compose_filtered(
        &a,
        &b,
        PredicateFilter::new(LookaheadFilter::new(SequenceFilter::default()), same_target),
    );
    let got = machines::fst_relation::<T, _>(&c);
    assert!(diff_relations(&rel(&[(&[1], &[1], 0.0)]), &got).is_none());
}

#[test]
fn lookahead_composition_preserves_the_relation() {
    let (a_, b_, c_) = ('a' as u32, 'b' as u32, 'c' as u32);
    let a = machine(2, &[(1, 0.0)], &[(0, a_, b_, 0.0, 1)]);
    let b = machine(2, &[(1, 0.0)], &[(0, b_, c_, 0.0, 1)]);
    assert_relation(&a, &b, &lookahead(&a, &b), &rel(&[(&[a_], &[c_], 0.0)]));
}

#[test]
fn lookahead_and_plain_composition_build_the_same_machine_without_dead_states() {
    let a = machine(2, &[(1, 0.0)], &[(0, 1, 1, 0.0, 1)]);
    let b = machine(2, &[(1, 0.0)], &[(0, 1, 2, 0.0, 1)]);
    let plain: VectorFst<T> = compose(&a, &b).unwrap();
    let la = lookahead(&a, &b);
    assert_eq!(plain.num_states(), la.num_states());
    assert_eq!(plain.num_arcs_total(), la.num_arcs_total());
    assert_relation(&a, &b, &la, &rel(&[(&[1], &[2], 0.0)]));
}

#[test]
fn lookahead_removes_a_dead_epsilon_branch() {
    // Left: 0 -1:1-> 1 -2:2-> 2 (final), and 0 -3:eps-> 3 -4:99-> 2.
    // Right reads 1 then 2 and never 99.
    let a = machine(
        4,
        &[(2, 0.0)],
        &[
            (0, 1, 1, 0.0, 1),
            (1, 2, 2, 0.0, 2),
            (0, 3, 0, 0.0, 3),
            (3, 4, 99, 0.0, 2),
        ],
    );
    let b = machine(3, &[(2, 0.0)], &[(0, 1, 10, 0.0, 1), (1, 2, 20, 0.0, 2)]);
    // Plain composition follows the left epsilon move into (3, 0), which
    // has no match: (0,0), (1,1), (2,2) and the dead (3,0).
    let plain = compose_filtered(&a, &b, SequenceFilter::default());
    assert_eq!(plain.num_states(), 4);
    // The lookahead sees that state 3 can only output 99, which right
    // state 0 cannot read, and does not create (3, 0).
    let la = lookahead(&a, &b);
    assert_eq!(la.num_states(), 3);
    assert_relation(&a, &b, &la, &rel(&[(&[1, 2], &[10, 20], 0.0)]));
}

#[test]
fn left_epsilon_before_a_match() {
    let a = machine(3, &[(2, 0.0)], &[(0, 0, 0, 0.0, 1), (1, 1, 1, 0.0, 2)]);
    let b = machine(2, &[(1, 0.0)], &[(0, 1, 2, 0.0, 1)]);
    assert_relation(&a, &b, &lookahead(&a, &b), &rel(&[(&[1], &[2], 0.0)]));
}

#[test]
fn right_epsilon_before_a_match() {
    let a = machine(2, &[(1, 0.0)], &[(0, 1, 1, 0.0, 1)]);
    let b = machine(3, &[(2, 0.0)], &[(0, 0, 0, 0.0, 1), (1, 1, 2, 0.0, 2)]);
    assert_relation(&a, &b, &lookahead(&a, &b), &rel(&[(&[1], &[2], 0.0)]));
}

#[test]
fn epsilons_on_both_sides_give_one_path() {
    // Both machines are a single epsilon arc. In the counting semiring the
    // composed machine must count the pair of paths once.
    let spec = Spec::new(2, &[(1, 1)], &[(0, 0, 0, 1, 1)]);
    let a = machines::build::<IntegerWeight>(&spec);
    let c: VectorFst<IntegerWeight> = compose_with(
        &a,
        &a,
        LookaheadFilter::new(SequenceFilter::default()),
        &ComposeOptions::default(),
    )
    .unwrap();
    let m = machines::to_oracle::<IntegerWeight, _>(&c);
    assert_eq!(oracle::path_count(&m, m.num_states), 1);
    let counted = machines::fst_relation::<IntegerWeight, _>(&c);
    let expected = oracle::compose_relations(
        &machines::spec_relation::<IntegerWeight>(&spec),
        &machines::spec_relation::<IntegerWeight>(&spec),
    );
    assert!(diff_relations(&expected, &counted).is_none());
    assert_eq!(expected.len(), 1);
    assert!(expected.contains_key(&(vec![], vec![])));

    let t = machine(2, &[(1, 0.0)], &[(0, 0, 0, 0.0, 1)]);
    assert_relation(&t, &t, &lookahead(&t, &t), &rel(&[(&[], &[], 0.0)]));
}

#[test]
fn two_left_arcs_with_the_same_output_both_match() {
    let a = machine(
        3,
        &[(1, 0.0), (2, 0.0)],
        &[(0, 1, 10, 1.0, 1), (0, 2, 10, 2.0, 2)],
    );
    let b = machine(2, &[(1, 0.0)], &[(0, 10, 20, 0.0, 1)]);
    assert_relation(
        &a,
        &b,
        &lookahead(&a, &b),
        &rel(&[(&[1], &[20], 1.0), (&[2], &[20], 2.0)]),
    );
}

#[test]
fn lookahead_along_long_paths() {
    let a = machine(
        4,
        &[(3, 0.0)],
        &[(0, 1, 1, 0.0, 1), (1, 2, 2, 0.0, 2), (2, 3, 3, 0.0, 3)],
    );
    let b = machine(
        4,
        &[(3, 0.0)],
        &[(0, 1, 10, 0.0, 1), (1, 2, 20, 0.0, 2), (2, 3, 30, 0.0, 3)],
    );
    let c = lookahead(&a, &b);
    assert_eq!(c.num_states(), 4);
    assert_relation(&a, &b, &c, &rel(&[(&[1, 2, 3], &[10, 20, 30], 0.0)]));
}

#[test]
fn an_unreadable_left_arc_adds_no_path() {
    let a = machine(
        3,
        &[(2, 0.0)],
        &[(0, 1, 1, 0.0, 1), (1, 2, 2, 0.0, 2), (0, 3, 999, 0.0, 1)],
    );
    let b = machine(3, &[(2, 0.0)], &[(0, 1, 10, 0.0, 1), (1, 2, 20, 0.0, 2)]);
    let c = lookahead(&a, &b);
    assert_eq!(c.num_states(), 3);
    assert_relation(&a, &b, &c, &rel(&[(&[1, 2], &[10, 20], 0.0)]));
}

#[test]
fn epsilon_then_match_carries_every_weight() {
    let a = machine(3, &[(2, 0.0)], &[(0, 0, 0, 0.5, 1), (1, 1, 2, 1.0, 2)]);
    let b = machine(2, &[(1, 0.0)], &[(0, 2, 3, 2.0, 1)]);
    assert_relation(&a, &b, &lookahead(&a, &b), &rel(&[(&[1], &[3], 3.5)]));
}

#[test]
fn arc_and_final_weights_are_products_of_the_operands() {
    let a = machine(2, &[(1, 0.5)], &[(0, 1, 1, 2.0, 1)]);
    let b = machine(2, &[(1, 0.3)], &[(0, 1, 2, 1.5, 1)]);
    let c = lookahead(&a, &b);
    assert_eq!(c.num_states(), 2);
    let start = c.start().unwrap();
    let arcs: Vec<_> = c.arcs(start).collect();
    assert_eq!(arcs.len(), 1);
    assert_eq!(arcs[0].weight, T::new(2.0).times(&T::new(1.5)));
    assert_eq!(
        c.final_weight(arcs[0].nextstate),
        Some(&T::new(0.5).times(&T::new(0.3)))
    );
    assert_relation(&a, &b, &c, &rel(&[(&[1], &[2], 2.0 + 1.5 + 0.5 + 0.3)]));
}

/// Composition under label pushing around the sequencing filter.
fn push_labels(a: &VectorFst<T>, b: &VectorFst<T>) -> VectorFst<T> {
    compose_filtered(
        a,
        b,
        PushLabelsFilter::<T, _>::new(SequenceFilter::default()),
    )
}

/// The labels and weights along the single path of an acyclic machine whose
/// states have at most one arc each.
fn only_path(c: &VectorFst<T>) -> Vec<(u32, u32, T)> {
    let mut out = Vec::new();
    let mut q = c.start().unwrap();
    loop {
        let arcs: Vec<_> = c.arcs(q).collect();
        match arcs.as_slice() {
            [] => return out,
            [a] => {
                out.push((a.ilabel, a.olabel, a.weight));
                q = a.nextstate;
            }
            _ => panic!("state {q} has {} arcs", arcs.len()),
        }
    }
}

/// Left: `1:eps` then `2:5`; the left machine must output 5 after its first
/// arc.
fn late_output() -> VectorFst<T> {
    machine(3, &[(2, 0.0)], &[(0, 1, 0, 1.0, 1), (1, 2, 5, 2.0, 2)])
}

#[test]
fn push_labels_reads_the_right_arc_early() {
    let a = late_output();
    let b = machine(2, &[(1, 0.0)], &[(0, 5, 9, 4.0, 1)]);
    let c = push_labels(&a, &b);
    // Unpushed, the output 9 appears on the second arc; pushed, on the
    // first, with the right arc's weight, and the second arc outputs
    // epsilon.
    let plain: VectorFst<T> = compose(&a, &b).unwrap();
    assert_eq!(
        only_path(&plain),
        vec![(1, 0, T::new(1.0)), (2, 9, T::new(2.0).times(&T::new(4.0)))]
    );
    assert_eq!(
        only_path(&c),
        vec![(1, 9, T::new(1.0).times(&T::new(4.0))), (2, 0, T::new(2.0))]
    );
    assert_relation(&a, &b, &c, &rel(&[(&[1, 2], &[9], 7.0)]));
}

#[test]
fn push_labels_does_not_push_past_a_right_epsilon() {
    // The right machine may move on epsilon before reading 5, so nothing
    // is read early.
    let a = late_output();
    let b = machine(
        3,
        &[(2, 0.0)],
        &[(0, 0, 7, 0.0, 1), (1, 5, 9, 0.0, 2), (0, 5, 8, 0.0, 2)],
    );
    let c = push_labels(&a, &b);
    let plain: VectorFst<T> = compose(&a, &b).unwrap();
    assert_eq!(c.num_states(), plain.num_states());
    let start = c.start().unwrap();
    assert!(
        c.arcs(start)
            .all(|x| x.olabel != 9 && x.olabel != 8 || x.ilabel == 0)
    );
    assert_relation(
        &a,
        &b,
        &c,
        &rel(&[(&[1, 2], &[8], 3.0), (&[1, 2], &[7, 9], 3.0)]),
    );
}

#[test]
fn push_labels_does_not_push_when_two_right_arcs_read_the_label() {
    let a = late_output();
    let b = machine(2, &[(1, 0.0)], &[(0, 5, 9, 0.0, 1), (0, 5, 8, 1.0, 1)]);
    let c = push_labels(&a, &b);
    let start = c.start().unwrap();
    let first: Vec<_> = c.arcs(start).collect();
    assert_eq!(first.len(), 1);
    assert_eq!((first[0].ilabel, first[0].olabel), (1, 0));
    assert_relation(
        &a,
        &b,
        &c,
        &rel(&[(&[1, 2], &[9], 3.0), (&[1, 2], &[8], 4.0)]),
    );
}

#[test]
fn push_labels_does_not_push_when_the_left_machine_may_stop() {
    // State 1 is final, so the left machine need not output 5 at all.
    let a = machine(
        3,
        &[(1, 0.5), (2, 0.0)],
        &[(0, 1, 0, 1.0, 1), (1, 2, 5, 2.0, 2)],
    );
    let b = machine(2, &[(0, 0.25), (1, 0.0)], &[(0, 5, 9, 4.0, 1)]);
    let c = push_labels(&a, &b);
    let start = c.start().unwrap();
    let first: Vec<_> = c.arcs(start).collect();
    assert_eq!(first.len(), 1);
    assert_eq!((first[0].ilabel, first[0].olabel), (1, 0));
    assert_relation(&a, &b, &c, &rel(&[(&[1], &[], 1.75), (&[1, 2], &[9], 7.0)]));
}

#[test]
fn a_state_that_owes_a_pushed_label_is_not_final() {
    // After the push the left machine sits in a final-looking position on
    // the right (right state 1 is final) but still owes 5; only the state
    // after the release is final.
    let a = late_output();
    let b = machine(2, &[(1, 0.0)], &[(0, 5, 9, 0.0, 1)]);
    let c = push_labels(&a, &b);
    let start = c.start().unwrap();
    let after_push = c.arcs(start).next().unwrap().nextstate;
    assert_eq!(c.final_weight(after_push), None);
    let after_release = c.arcs(after_push).next().unwrap().nextstate;
    assert_eq!(c.final_weight(after_release), Some(&T::one()));
}

#[test]
fn right_moves_wait_until_the_pushed_label_is_released() {
    // Left: 1:eps then 2:5. Right: 5:9 then eps:7. One pair of paths, so the
    // counting semiring must give weight 1; a right move while 5 is owed
    // would add a second interleaving.
    let left = Spec::new(3, &[(2, 1)], &[(0, 1, 0, 1, 1), (1, 2, 5, 1, 2)]);
    let right = Spec::new(3, &[(2, 1)], &[(0, 5, 9, 1, 1), (1, 0, 7, 1, 2)]);
    let a = machines::build::<IntegerWeight>(&left);
    let b = machines::build::<IntegerWeight>(&right);
    let c: VectorFst<IntegerWeight> = compose_with(
        &a,
        &b,
        PushLabelsFilter::<IntegerWeight, _>::new(SequenceFilter::default()),
        &ComposeOptions::default(),
    )
    .unwrap();
    let m = machines::to_oracle::<IntegerWeight, _>(&c);
    assert_eq!(oracle::path_count(&m, m.num_states), 1);
    let expected = oracle::compose_relations(
        &machines::spec_relation::<IntegerWeight>(&left),
        &machines::spec_relation::<IntegerWeight>(&right),
    );
    assert!(diff_relations(&expected, &machines::fst_relation::<IntegerWeight, _>(&c)).is_none());
    // The push happened: the first arc already outputs 9.
    let start = c.start().unwrap();
    assert_eq!(c.arcs(start).next().unwrap().olabel, 9);
}
