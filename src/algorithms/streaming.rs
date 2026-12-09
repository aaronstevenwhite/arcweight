//! Streaming and real-time optimized algorithms
//!
//! This module provides algorithms optimized for streaming/real-time applications
//! where low latency and bounded memory are important.

use crate::fst::{Fst, StateId};
use crate::semiring::{NaturallyOrderedSemiring, Semiring};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Streaming shortest path algorithm
///
/// This algorithm processes FSTs in a streaming fashion, producing results
/// incrementally as they become available. Uses Dijkstra's algorithm with
/// a priority queue to ensure shortest paths are found correctly.
#[derive(Debug)]
pub struct StreamingShortestPath<W: Semiring> {
    queue: BinaryHeap<PathState<W>>,
    distances: Vec<Option<W>>,
    /// Maximum number of states to process before stopping
    pub max_states: Option<usize>,
    /// Number of states processed so far
    processed_states: usize,
}

/// State in priority queue for shortest path
#[derive(Clone, Debug)]
struct PathState<W: Semiring> {
    state: StateId,
    weight: W,
}

impl<W: NaturallyOrderedSemiring> PartialEq for PathState<W> {
    fn eq(&self, other: &Self) -> bool {
        self.weight == other.weight
    }
}

impl<W: NaturallyOrderedSemiring> Eq for PathState<W> {}

impl<W: NaturallyOrderedSemiring> PartialOrd for PathState<W> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<W: NaturallyOrderedSemiring> Ord for PathState<W> {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap: smaller weights have higher priority
        other.weight.natural_cmp(&self.weight)
    }
}

impl<W: Semiring> StreamingShortestPath<W>
where
    W: Clone + NaturallyOrderedSemiring,
{
    /// Create a new streaming shortest path processor
    pub fn new(max_states: Option<usize>) -> Self {
        Self {
            queue: BinaryHeap::new(),
            distances: Vec::new(),
            max_states,
            processed_states: 0,
        }
    }

    /// Process next state in streaming fashion
    ///
    /// Returns the next state and its shortest distance from the start state,
    /// or `None` if all states have been processed or the limit is reached.
    pub fn process_next<F: Fst<W>>(&mut self, fst: &F) -> Option<(StateId, W)>
    where
        W: crate::semiring::NaturallyOrderedSemiring,
    {
        let start = fst.start()?;

        // Initialize on first call
        if self.distances.is_empty() {
            self.distances.resize(fst.num_states(), None);
            // Don't set distance here - let the algorithm set it when processing
            // This ensures the state is properly processed through the priority queue
            self.queue.push(PathState {
                state: start,
                weight: W::one(),
            });
        }

        // Check state limit (based on processed states, not queue size)
        if let Some(max) = self.max_states {
            if self.processed_states >= max {
                return None;
            }
        }

        // Process next state from priority queue (Dijkstra's algorithm)
        while let Some(PathState {
            state,
            weight: dist,
        }) = self.queue.pop()
        {
            // Skip if we've already found a better path to this state
            // This can happen because we may add the same state multiple times with different weights
            if let Some(ref best_dist) = self.distances[state as usize] {
                if !dist.natural_less(best_dist) {
                    continue;
                }
            }

            // Update distance - we've found the shortest path to this state
            self.distances[state as usize] = Some(dist.clone());

            // Process outgoing arcs
            for arc in fst.arcs(state) {
                let new_dist = dist.clone().times(&arc.weight);
                let next_state = arc.nextstate;

                // Check if this is a better path to next_state
                // For naturally ordered semirings, smaller is better (e.g., tropical semiring)
                let should_update = match &self.distances[next_state as usize] {
                    None => true,
                    Some(old_dist) => new_dist.natural_less(old_dist),
                };

                if should_update {
                    // Update distance and add to priority queue
                    // Note: We may add the same state multiple times, but the priority queue
                    // ensures we process the best path first
                    self.distances[next_state as usize] = Some(new_dist.clone());
                    self.queue.push(PathState {
                        state: next_state,
                        weight: new_dist,
                    });
                }
            }

            // Increment processed states counter
            self.processed_states += 1;

            // Return this state with its shortest distance
            return Some((state, dist));
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_streaming_shortest_path_new() {
        let processor = StreamingShortestPath::<TropicalWeight>::new(None);
        assert!(processor.max_states.is_none());

        let processor2 = StreamingShortestPath::<TropicalWeight>::new(Some(100));
        assert_eq!(processor2.max_states, Some(100));
    }

    #[test]
    fn test_streaming_shortest_path_process_next() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

        let mut processor = StreamingShortestPath::<TropicalWeight>::new(None);
        let result = processor.process_next(&fst);
        assert!(result.is_some());
        let (state, weight) = result.unwrap();
        assert_eq!(state, s0);
        assert_eq!(*weight.value(), 0.0);
    }
}
