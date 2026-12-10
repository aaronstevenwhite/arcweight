//! Tests for streaming algorithms

use arcweight::algorithms::{StreamingShortestPath, compose_bounded};
use arcweight::prelude::*;

#[test]
fn test_streaming_shortest_path_new() {
    let processor = StreamingShortestPath::<TropicalWeight>::new(None);
    // Just test it can be created
    assert!(processor.max_states.is_none());

    let processor2 = StreamingShortestPath::<TropicalWeight>::new(Some(100));
    assert_eq!(processor2.max_states, Some(100));
}

#[test]
fn test_streaming_shortest_path_with_limit() {
    let processor = StreamingShortestPath::<TropicalWeight>::new(Some(50));
    assert_eq!(processor.max_states, Some(50));
}

/// Two one-arc machines, 1:1 and 1:2, compose to one arc 1:2 between two
/// states, each arc of weight one (tropical 0), so the result is complete
/// under any bound of at least two states.
fn one_arc_pair<W: Semiring>() -> (VectorFst<W>, VectorFst<W>) {
    let mut fst1 = VectorFst::<W>::new();
    let s0 = fst1.add_state();
    let s1 = fst1.add_state();
    fst1.set_start(s0);
    fst1.set_final(s1, W::one());
    fst1.add_arc(s0, Arc::new(1, 1, W::one(), s1));
    let mut fst2 = VectorFst::<W>::new();
    let s0 = fst2.add_state();
    let s1 = fst2.add_state();
    fst2.set_start(s0);
    fst2.set_final(s1, W::one());
    fst2.add_arc(s0, Arc::new(1, 2, W::one(), s1));
    (fst1, fst2)
}

#[test]
fn test_compose_bounded() {
    let (fst1, fst2) = one_arc_pair::<TropicalWeight>();
    let (result, complete): (VectorFst<TropicalWeight>, bool) =
        compose_bounded(&fst1, &fst2, 1000).unwrap();
    assert!(complete);
    assert_eq!(result.num_states(), 2);
    let arcs: Vec<_> = result.arcs(0).collect();
    assert_eq!(arcs, vec![Arc::new(1, 2, TropicalWeight::one(), 1)]);
    assert_eq!(result.final_weight(1), Some(&TropicalWeight::one()));
}

#[test]
fn test_compose_bounded_small_limit() {
    let (fst1, fst2) = one_arc_pair::<TropicalWeight>();
    // A bound of one state keeps the start state and drops the arc into the
    // second state; the result is marked incomplete.
    let (result, complete): (VectorFst<TropicalWeight>, bool) =
        compose_bounded(&fst1, &fst2, 1).unwrap();
    assert!(!complete);
    assert_eq!(result.num_states(), 1);
    assert_eq!(result.num_arcs_total(), 0);
    let (result, complete): (VectorFst<TropicalWeight>, bool) =
        compose_bounded(&fst1, &fst2, 10).unwrap();
    assert!(complete);
    assert_eq!(result.num_states(), 2);
}

#[test]
fn test_compose_bounded_empty_fsts() {
    // Machines without a start state compose to the empty machine (as in
    // OpenFst); 0.3.0 returned an error here instead.
    let fst1 = VectorFst::<TropicalWeight>::new();
    let fst2 = VectorFst::<TropicalWeight>::new();
    let (result, complete): (VectorFst<TropicalWeight>, bool) =
        compose_bounded(&fst1, &fst2, 100).unwrap();
    assert!(complete);
    assert_eq!(result.num_states(), 0);
    assert!(result.start().is_none());
}

#[test]
fn test_compose_bounded_identity() {
    let mut fst = VectorFst::<TropicalWeight>::new();
    let s0 = fst.add_state();
    fst.set_start(s0);
    fst.set_final(s0, TropicalWeight::one());
    let (result, complete): (VectorFst<TropicalWeight>, bool) =
        compose_bounded(&fst, &fst, 100).unwrap();
    assert!(complete);
    assert_eq!(result.num_states(), 1);
    assert_eq!(result.final_weight(0), Some(&TropicalWeight::one()));
}

#[test]
fn test_compose_bounded_different_semirings() {
    let (fst1, fst2) = one_arc_pair::<LogWeight>();
    let (result, complete): (VectorFst<LogWeight>, bool) =
        compose_bounded(&fst1, &fst2, 100).unwrap();
    assert!(complete);
    assert_eq!(result.num_states(), 2);
    assert_eq!(result.num_arcs_total(), 1);
}
