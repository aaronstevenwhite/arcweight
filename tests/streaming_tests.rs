//! Tests for streaming algorithms

use arcweight::algorithms::StreamingShortestPath;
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
