//! Integration tests for lookahead composition filters
//!
//! These tests verify correctness of composition with lookahead filters,
//! language preservation, and optimization effectiveness.

use arcweight::algorithms::{
    compose_with_lookahead, LabelLookaheadFilter, LabelPairLookaheadFilter, LookaheadComposeFilter,
    MatcherLookaheadFilter,
};
use arcweight::prelude::*;

#[test]
fn test_label_lookahead_filter() {
    let filter = LabelLookaheadFilter;

    let arc1 = Arc::new(1, 1, TropicalWeight::one(), 0);
    let arc2 = Arc::new(1, 1, TropicalWeight::one(), 0);

    assert!(filter.filter_arc(0, 0, &arc1, &arc2));

    // Test non-matching: arc1.olabel (1) != arc2.ilabel (3)
    let arc3 = Arc::new(3, 2, TropicalWeight::one(), 0);
    assert!(!filter.filter_arc(0, 0, &arc1, &arc3));
}

#[test]
fn test_matcher_lookahead_filter() {
    let filter: MatcherLookaheadFilter<TropicalWeight, _> =
        MatcherLookaheadFilter::new(|arc1: &Arc<TropicalWeight>, arc2: &Arc<TropicalWeight>| {
            arc1.ilabel == arc2.olabel && *arc1.weight.value() == *arc2.weight.value()
        });

    let arc1 = Arc::new(1, 1, TropicalWeight::new(1.0), 0);
    let arc2 = Arc::new(1, 1, TropicalWeight::new(1.0), 0);
    assert!(filter.filter_arc(0, 0, &arc1, &arc2));

    let arc3 = Arc::new(1, 1, TropicalWeight::new(2.0), 0);
    assert!(!filter.filter_arc(0, 0, &arc1, &arc3));
}

#[test]
fn test_compose_with_lookahead() {
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s1, TropicalWeight::one());
    fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s1, TropicalWeight::one());
    fst2.add_arc(s0, Arc::new(1, 2, TropicalWeight::one(), s1));

    let filter = LabelLookaheadFilter;
    let result: VectorFst<TropicalWeight> = compose_with_lookahead(&fst1, &fst2, filter).unwrap();
    assert!(result.num_states() > 0);
}

#[test]
fn test_lookahead_filter_custom_matcher() {
    // Custom matcher that requires both label match and weight threshold
    let filter: MatcherLookaheadFilter<TropicalWeight, _> =
        MatcherLookaheadFilter::new(|arc1: &Arc<TropicalWeight>, arc2: &Arc<TropicalWeight>| {
            arc1.ilabel == arc2.olabel && *arc1.weight.value() < 5.0 && *arc2.weight.value() < 5.0
        });

    let arc1 = Arc::new(1, 1, TropicalWeight::new(3.0), 0);
    let arc2 = Arc::new(1, 1, TropicalWeight::new(4.0), 0);
    assert!(filter.filter_arc(0, 0, &arc1, &arc2));

    let arc3 = Arc::new(1, 1, TropicalWeight::new(10.0), 0);
    assert!(!filter.filter_arc(0, 0, &arc1, &arc3));
}

#[test]
fn test_lookahead_filter_state_aware() {
    // Filter that considers state IDs
    let filter: MatcherLookaheadFilter<TropicalWeight, _> =
        MatcherLookaheadFilter::new(|arc1: &Arc<TropicalWeight>, arc2: &Arc<TropicalWeight>| {
            arc1.ilabel == arc2.olabel && arc1.nextstate == arc2.nextstate
        });

    let arc1 = Arc::new(1, 1, TropicalWeight::one(), 5);
    let arc2 = Arc::new(1, 1, TropicalWeight::one(), 5);
    assert!(filter.filter_arc(0, 0, &arc1, &arc2));

    let arc3 = Arc::new(1, 1, TropicalWeight::one(), 10);
    assert!(!filter.filter_arc(0, 0, &arc1, &arc3));
}

/// Test that lookahead composition preserves language
#[test]
fn test_lookahead_composition_preserves_language() {
    // Create FST1: "a" -> "b"
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s1, TropicalWeight::one());
    fst1.add_arc(
        s0,
        Arc::new('a' as u32, 'b' as u32, TropicalWeight::one(), s1),
    );

    // Create FST2: "b" -> "c"
    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s1, TropicalWeight::one());
    fst2.add_arc(
        s0,
        Arc::new('b' as u32, 'c' as u32, TropicalWeight::one(), s1),
    );

    // Compose with lookahead
    let filter = LabelLookaheadFilter;
    let composed: VectorFst<TropicalWeight> = compose_with_lookahead(&fst1, &fst2, filter).unwrap();

    // Result should be "a" -> "c"
    let paths: Vec<_> = composed.paths_iter().collect();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].input_labels(), vec!['a' as u32]);
    assert_eq!(paths[0].output_labels(), vec!['c' as u32]);
}

/// Test composition with standard compose vs lookahead compose
#[test]
fn test_lookahead_vs_standard_composition() {
    use arcweight::algorithms::{compose, DefaultComposeFilter};

    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s1, TropicalWeight::one());
    fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s1, TropicalWeight::one());
    fst2.add_arc(s0, Arc::new(1, 2, TropicalWeight::one(), s1));

    // Standard composition
    let filter = DefaultComposeFilter;
    let standard: VectorFst<TropicalWeight> = compose(&fst1, &fst2, filter).unwrap();

    // Lookahead composition
    let filter = LabelLookaheadFilter;
    let lookahead: VectorFst<TropicalWeight> =
        compose_with_lookahead(&fst1, &fst2, filter).unwrap();

    // Languages should be identical
    let standard_paths: Vec<_> = standard.paths_iter().collect();
    let lookahead_paths: Vec<_> = lookahead.paths_iter().collect();

    assert_eq!(standard_paths.len(), lookahead_paths.len());
    if !standard_paths.is_empty() {
        assert_eq!(
            standard_paths[0].input_labels(),
            lookahead_paths[0].input_labels()
        );
        assert_eq!(
            standard_paths[0].output_labels(),
            lookahead_paths[0].output_labels()
        );
    }
}

/// Test label pair lookahead optimization
#[test]
fn test_label_pair_lookahead_optimization() {
    // Create FSTs where lookahead can filter unproductive paths
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    let s2 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s2, TropicalWeight::one());
    // Path 1: productive
    fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
    fst1.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));
    // Path 2: dead end (no matching in fst2)
    fst1.add_arc(s0, Arc::new(3, 99, TropicalWeight::one(), s1));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    let s2 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s2, TropicalWeight::one());
    fst2.add_arc(s0, Arc::new(1, 3, TropicalWeight::one(), s1));
    fst2.add_arc(s1, Arc::new(2, 4, TropicalWeight::one(), s2));
    // No arc matching ilabel=99

    // Without lookahead: creates states for dead-end path
    let filter_no_lookahead = LabelLookaheadFilter;
    let result_no_lookahead: VectorFst<TropicalWeight> =
        compose_with_lookahead(&fst1, &fst2, filter_no_lookahead).unwrap();

    // With label pair lookahead: should filter dead-end path
    let filter_lookahead = LabelPairLookaheadFilter::with_max_depth(2);
    let result_lookahead: VectorFst<TropicalWeight> =
        compose_with_lookahead(&fst1, &fst2, filter_lookahead).unwrap();

    // Both should produce same language, but lookahead may have fewer states
    let paths_no_lookahead: Vec<_> = result_no_lookahead.paths_iter().collect();
    let paths_lookahead: Vec<_> = result_lookahead.paths_iter().collect();

    // Languages should match
    assert_eq!(paths_no_lookahead.len(), paths_lookahead.len());
}

/// Test epsilon handling in lookahead composition
#[test]
fn test_lookahead_composition_epsilon() {
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    let s2 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s2, TropicalWeight::one());
    // Epsilon transition followed by non-epsilon
    fst1.add_arc(s0, Arc::epsilon(TropicalWeight::one(), s1));
    fst1.add_arc(s1, Arc::new(1, 1, TropicalWeight::one(), s2));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s1, TropicalWeight::one());
    fst2.add_arc(s0, Arc::new(1, 2, TropicalWeight::one(), s1));

    let filter = LabelLookaheadFilter;
    let result: VectorFst<TropicalWeight> = compose_with_lookahead(&fst1, &fst2, filter).unwrap();

    // Epsilon on FST1 output should match FST2 input
    // Result should have path: epsilon -> (1,2)
    assert!(result.num_states() > 0);
    let paths: Vec<_> = result.paths_iter().collect();
    assert!(!paths.is_empty());

    // Verify the path has correct labels
    // Epsilon from fst1 should allow matching with arc (1,2) from fst2
    // Composed arc should have ilabel from fst1 (epsilon or 1) and olabel from fst2 (2)
    let has_correct_path = paths.iter().any(|path| {
        path.output_labels().contains(&2) // Output label 2 from fst2
    });
    assert!(has_correct_path);
}

/// Test epsilon on FST2 input
#[test]
fn test_lookahead_composition_epsilon_fst2() {
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s1, TropicalWeight::one());
    fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    let s2 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s2, TropicalWeight::one());
    // Epsilon on input followed by non-epsilon
    fst2.add_arc(s0, Arc::epsilon(TropicalWeight::one(), s1));
    fst2.add_arc(s1, Arc::new(1, 2, TropicalWeight::one(), s2));

    let filter = LabelLookaheadFilter;
    let result: VectorFst<TropicalWeight> = compose_with_lookahead(&fst1, &fst2, filter).unwrap();

    // Any FST1 output should match epsilon on FST2 input
    assert!(result.num_states() > 0);
    let paths: Vec<_> = result.paths_iter().collect();
    assert!(!paths.is_empty());
}

/// Test both epsilon
#[test]
fn test_lookahead_composition_both_epsilon() {
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s1, TropicalWeight::one());
    fst1.add_arc(s0, Arc::epsilon(TropicalWeight::one(), s1));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s1, TropicalWeight::one());
    fst2.add_arc(s0, Arc::epsilon(TropicalWeight::one(), s1));

    let filter = LabelLookaheadFilter;
    let result: VectorFst<TropicalWeight> = compose_with_lookahead(&fst1, &fst2, filter).unwrap();

    // Both epsilon should match, resulting in epsilon arc
    assert!(result.num_states() > 0);
    let paths: Vec<_> = result.paths_iter().collect();
    assert!(!paths.is_empty());

    // Verify epsilon path exists
    let has_epsilon_path = paths
        .iter()
        .any(|path| path.arcs.iter().any(|arc| arc.is_epsilon()));
    assert!(has_epsilon_path);
}

/// Test composition with multiple matching arcs
#[test]
fn test_lookahead_composition_multiple_arcs() {
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    let s2 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s1, TropicalWeight::one());
    fst1.set_final(s2, TropicalWeight::one());
    // Two arcs with same output label
    fst1.add_arc(s0, Arc::new(1, 10, TropicalWeight::new(1.0), s1));
    fst1.add_arc(s0, Arc::new(2, 10, TropicalWeight::new(2.0), s2));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s1, TropicalWeight::one());
    fst2.add_arc(s0, Arc::new(10, 20, TropicalWeight::one(), s1));

    let filter = LabelLookaheadFilter;
    let result: VectorFst<TropicalWeight> = compose_with_lookahead(&fst1, &fst2, filter).unwrap();

    // Should have two paths: (1,20) and (2,20)
    let paths: Vec<_> = result.paths_iter().collect();
    assert_eq!(paths.len(), 2);
}

/// Test label pair lookahead with deep paths
#[test]
fn test_label_pair_lookahead_deep_paths() {
    // Create FSTs with paths of different lengths
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    let s2 = fst1.add_state();
    let s3 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s3, TropicalWeight::one());
    fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
    fst1.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));
    fst1.add_arc(s2, Arc::new(3, 3, TropicalWeight::one(), s3));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    let s2 = fst2.add_state();
    let s3 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s3, TropicalWeight::one());
    fst2.add_arc(s0, Arc::new(1, 10, TropicalWeight::one(), s1));
    fst2.add_arc(s1, Arc::new(2, 20, TropicalWeight::one(), s2));
    fst2.add_arc(s2, Arc::new(3, 30, TropicalWeight::one(), s3));

    let filter = LabelPairLookaheadFilter::with_max_depth(3);
    let result: VectorFst<TropicalWeight> = compose_with_lookahead(&fst1, &fst2, filter).unwrap();

    // Should successfully compose
    assert!(result.num_states() > 0);
    let paths: Vec<_> = result.paths_iter().collect();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].input_labels(), vec![1, 2, 3]);
    assert_eq!(paths[0].output_labels(), vec![10, 20, 30]);
}

/// Test lookahead with non-productive paths
#[test]
fn test_lookahead_filters_non_productive() {
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    let s2 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s2, TropicalWeight::one());
    // Productive path
    fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
    fst1.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));
    // Non-productive path (no matching in fst2)
    fst1.add_arc(s0, Arc::new(3, 999, TropicalWeight::one(), s1));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    let s2 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s2, TropicalWeight::one());
    fst2.add_arc(s0, Arc::new(1, 10, TropicalWeight::one(), s1));
    fst2.add_arc(s1, Arc::new(2, 20, TropicalWeight::one(), s2));
    // No arc with ilabel=999

    let filter = LabelPairLookaheadFilter::with_max_depth(2);
    let result: VectorFst<TropicalWeight> = compose_with_lookahead(&fst1, &fst2, filter).unwrap();

    // Should only have productive path
    let paths: Vec<_> = result.paths_iter().collect();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].input_labels(), vec![1, 2]);
}

/// Test that epsilon composition works correctly
///
/// Note: Standard composition with DefaultComposeFilter doesn't handle epsilon transitions.
/// Lookahead composition now fully supports epsilon, making it more capable than standard composition
/// for FSTs with epsilon transitions.
#[test]
fn test_epsilon_composition_correctness() {
    // Create FSTs with epsilon that should compose correctly
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    let s2 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s2, TropicalWeight::one());
    // Epsilon followed by matching arc
    fst1.add_arc(s0, Arc::epsilon(TropicalWeight::new(0.5), s1));
    fst1.add_arc(s1, Arc::new(1, 2, TropicalWeight::new(1.0), s2));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s1, TropicalWeight::one());
    // Arc that matches the output from fst1
    fst2.add_arc(s0, Arc::new(2, 3, TropicalWeight::new(2.0), s1));

    // Lookahead composition with epsilon support
    let lookahead_filter = LabelLookaheadFilter;
    let lookahead: VectorFst<TropicalWeight> =
        compose_with_lookahead(&fst1, &fst2, lookahead_filter).unwrap();

    // Should successfully compose epsilon with non-epsilon
    let lookahead_paths: Vec<_> = lookahead.paths_iter().collect();
    assert!(
        !lookahead_paths.is_empty(),
        "Lookahead composition should handle epsilon transitions"
    );

    // Verify the path is correct: epsilon allows matching, then (1,2) matches (2,3)
    // Result should be: epsilon -> (1,3) or similar
    let has_valid_path = lookahead_paths.iter().any(|path| {
        path.output_labels().contains(&3) // Output 3 from fst2
    });
    assert!(
        has_valid_path,
        "Composition should produce path with output 3"
    );
}

/// Test weight preservation in lookahead composition
#[test]
fn test_lookahead_composition_weights() {
    let mut fst1 = VectorFst::<TropicalWeight>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s1, TropicalWeight::new(0.5));
    fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));

    let mut fst2 = VectorFst::<TropicalWeight>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s1, TropicalWeight::new(0.3));
    fst2.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(1.5), s1));

    let filter = LabelLookaheadFilter;
    let result: VectorFst<TropicalWeight> = compose_with_lookahead(&fst1, &fst2, filter).unwrap();

    // Weight should be: arc1.weight * arc2.weight * final1 * final2
    // = 2.0 * 1.5 * 0.5 * 0.3 = 0.45
    let paths: Vec<_> = result.paths_iter().collect();
    assert_eq!(paths.len(), 1);
    // Note: path weight includes arc weights and final weights
    let expected_weight = TropicalWeight::new(2.0 + 1.5 + 0.5 + 0.3); // Tropical: addition
    assert_eq!(*paths[0].weight.value(), *expected_weight.value());
}
