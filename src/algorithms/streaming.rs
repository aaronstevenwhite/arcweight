//! Incremental shortest distances from an FST's start state.

use crate::fst::{Fst, StateId};
use crate::semiring::{NaturallyOrderedSemiring, Semiring};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// Yields shortest distances from the start in best-to-worst order.
///
/// Dijkstra's algorithm visits only states reachable through nonzero-weight
/// paths. Extending a path by a nonzero arc must never improve its weight.
/// For example, tropical arcs must have nonnegative costs. The search stores
/// distances only for discovered states, including those still in the queue,
/// so it can traverse an on-demand machine with an unknown number of states.
///
/// # Examples
///
/// ```
/// use arcweight::algorithms::StreamingShortestPath;
/// use arcweight::prelude::*;
///
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let start = fst.add_state();
/// let end = fst.add_state();
/// fst.set_start(start);
/// fst.add_arc(start, Arc::new(1, 1, TropicalWeight::new(3.0), end));
///
/// let mut search = StreamingShortestPath::new(None);
/// assert_eq!(search.process_next(&fst), Some((start, TropicalWeight::one())));
/// assert_eq!(search.process_next(&fst), Some((end, TropicalWeight::new(3.0))));
/// assert_eq!(search.process_next(&fst), None);
/// ```
#[derive(Debug)]
pub struct StreamingShortestPath<W: Semiring> {
    queue: BinaryHeap<PathState<W>>,
    distances: HashMap<StateId, Distance<W>>,
    /// The maximum number of states to yield. Increase it to resume the search.
    pub max_states: Option<usize>,
    /// Number of states processed so far
    processed_states: usize,
}

/// The best candidate known for a state, or a state already yielded.
#[derive(Debug)]
enum Distance<W> {
    Tentative(W),
    Settled,
}

/// A candidate in the priority queue.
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
    /// Creates a search that yields at most `max_states` states, or every
    /// reachable state when the limit is `None`.
    pub fn new(max_states: Option<usize>) -> Self {
        Self {
            queue: BinaryHeap::new(),
            distances: HashMap::new(),
            max_states,
            processed_states: 0,
        }
    }

    /// Yields the next state and its shortest distance from `fst.start()`.
    ///
    /// Call with the same unchanged machine throughout the search. Returns
    /// `None` once all reachable states have been yielded or the state limit
    /// is reached.
    pub fn process_next<F: Fst<W>>(&mut self, fst: &F) -> Option<(StateId, W)> {
        if self
            .max_states
            .is_some_and(|max| self.processed_states >= max)
        {
            return None;
        }

        if self.distances.is_empty() {
            let start = fst.start()?;
            self.distances.insert(start, Distance::Tentative(W::one()));
            self.queue.push(PathState {
                state: start,
                weight: W::one(),
            });
        }

        while let Some(PathState { state, weight }) = self.queue.pop() {
            let Some(Distance::Tentative(best)) = self.distances.get(&state) else {
                continue;
            };
            if weight != *best {
                continue;
            }

            self.distances.insert(state, Distance::Settled);
            for arc in fst.arcs(state) {
                let candidate = weight.clone().times(&arc.weight);
                if Semiring::is_zero(&candidate) {
                    continue;
                }

                let improves = match self.distances.get(&arc.nextstate) {
                    None => true,
                    Some(Distance::Tentative(old)) => candidate.natural_less(old),
                    Some(Distance::Settled) => false,
                };
                if improves {
                    self.distances
                        .insert(arc.nextstate, Distance::Tentative(candidate.clone()));
                    self.queue.push(PathState {
                        state: arc.nextstate,
                        weight: candidate,
                    });
                }
            }

            self.processed_states += 1;
            return Some((state, weight));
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
        assert_eq!(
            processor.process_next(&fst),
            Some((s1, TropicalWeight::one()))
        );
        assert_eq!(processor.process_next(&fst), None);
    }

    #[test]
    fn streaming_yields_the_best_candidate_once_and_resumes_after_its_limit() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        for _ in 0..5 {
            fst.add_state();
        }
        fst.set_start(0);
        for (src, dst, cost) in [
            (0, 1, 8.0),
            (0, 2, 2.0),
            (2, 1, 3.0),
            (1, 3, 1.0),
            (2, 3, 10.0),
            (2, 4, f32::INFINITY),
        ] {
            fst.add_arc(src, Arc::new(1, 1, TropicalWeight::new(cost), dst));
        }

        let mut search = StreamingShortestPath::new(Some(2));
        assert_eq!(search.process_next(&fst), Some((0, TropicalWeight::one())));
        assert_eq!(
            search.process_next(&fst),
            Some((2, TropicalWeight::new(2.0)))
        );
        assert_eq!(search.process_next(&fst), None);

        // the route through 2 beats the direct route to 1; extending it beats
        // the direct arc from 2 to 3. the zero-weight arc to 4 carries no path.
        search.max_states = None;
        assert_eq!(
            search.process_next(&fst),
            Some((1, TropicalWeight::new(5.0)))
        );
        assert_eq!(
            search.process_next(&fst),
            Some((3, TropicalWeight::new(6.0)))
        );
        assert_eq!(search.process_next(&fst), None);
    }

    #[test]
    fn streaming_search_does_not_allocate_by_the_estimated_state_count() {
        use crate::fst::{LazyFstImpl, LazyState};

        let far = 1_000_000_000;
        let fst = LazyFstImpl::new(
            |state| match state {
                0 => Some(LazyState {
                    arcs: vec![Arc::new(1, 1, TropicalWeight::new(2.0), far)],
                    final_weight: None,
                }),
                q if q == far => Some(LazyState {
                    arcs: Vec::new(),
                    final_weight: Some(TropicalWeight::one()),
                }),
                _ => None,
            },
            usize::MAX,
        );

        let mut search = StreamingShortestPath::new(None);
        assert_eq!(search.process_next(&fst), Some((0, TropicalWeight::one())));
        assert_eq!(
            search.process_next(&fst),
            Some((far, TropicalWeight::new(2.0)))
        );
        assert_eq!(search.process_next(&fst), None);
    }
}
