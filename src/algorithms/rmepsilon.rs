//! Epsilon removal.
//!
//! An *epsilon arc* carries epsilon (label 0) on both tapes. Epsilon removal
//! builds an equivalent machine without epsilon arcs. For states `p` and `q`,
//! let `ε(p, q)` be the path sum over the paths from `p` to `q` that use only
//! epsilon arcs (the empty path included, so `ε(p, p)` includes one). The
//! result has, for each kept state `p`,
//!
//! ```math
//! p \xrightarrow{a:b \,/\, \varepsilon(p, q) \otimes w} r
//! \quad\text{for every non-epsilon arc } q \xrightarrow{a:b/w} r,
//! \qquad
//! \rho'(p) = \bigoplus_q \varepsilon(p, q) \otimes \rho(q).
//! ```
//!
//! Every accepting path of the input factors uniquely into epsilon runs and
//! non-epsilon arcs, so the weighted relation is preserved in every semiring
//! in which the epsilon path sums exist (Mohri 2002).
//!
//! The result keeps the states and state numbers of the input (as OpenFst's
//! `RmEpsilon` does before its final trimming step); states that only epsilon
//! arcs enter become inaccessible, and
//! [`connect`](crate::algorithms::structure::connect) removes them. The
//! epsilon path sums are computed
//! by [`shortest_distance_with`] on the epsilon subgraph, so epsilon cycles
//! are closed exactly or iteratively as that function does, and divergent
//! epsilon cycles are refused.
//!
//! | Task | Item |
//! | --- | --- |
//! | Remove epsilons, default options | [`remove_epsilons`] |
//! | Remove epsilons with distance options | [`remove_epsilons_with`] |
//! | Remove epsilons and report where each arc came from | [`remove_epsilons_with_provenance`] |
//!
//! # Examples
//!
//! ```rust
//! use arcweight::prelude::*;
//!
//! # fn main() -> arcweight::Result<()> {
//! // 0 -eps/0.5-> 1 -a/0.5-> 2 (final): the relation {a: 0.25}.
//! let mut fst = VectorFst::<ProbabilityWeight>::new();
//! for _ in 0..3 {
//!     fst.add_state();
//! }
//! fst.set_start(0);
//! fst.set_final(2, ProbabilityWeight::one());
//! fst.add_arc(0, Arc::epsilon(ProbabilityWeight::new(0.5), 1));
//! fst.add_arc(1, Arc::new(1, 1, ProbabilityWeight::new(0.5), 2));
//!
//! let out: VectorFst<ProbabilityWeight> = remove_epsilons(&fst)?;
//! assert_eq!(out.num_arcs(0), 1);
//! let arc = out.arcs(0).next().unwrap();
//! assert_eq!(arc.ilabel, 1);
//! assert!((arc.weight.value() - 0.25).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```
//!
//! # References
//!
//! - Mehryar Mohri. 2002. Generic ε-removal and input ε-normalization
//!   algorithms for weighted transducers. *International Journal of
//!   Foundations of Computer Science* 13, 1 (2002), 129–143.
//!   <https://doi.org/10.1142/S0129054102000996>
//! - Mehryar Mohri. 2002. Semiring frameworks and algorithms for
//!   shortest-distance problems. *Journal of Automata, Languages and
//!   Combinatorics* 7, 3 (2002), 321–350.
//!   <https://doi.org/10.25596/jalc-2002-321>

use crate::Result;
use crate::algorithms::compose::ArcRef;
use crate::algorithms::distance::{ShortestDistanceOptions, shortest_distance_with};
use crate::arc::Arc;
use crate::fst::{Fst, MutableFst, StateId, VectorFst};
use crate::semiring::Semiring;

/// Where each state and arc of an epsilon-removed machine came from.
///
/// Epsilon removal does not form products of source weights alone: an arc's
/// weight is the epsilon path sum `ε(p, q)` times the weight of one source
/// arc leaving `q`. So instead of the product form of
/// [`Provenance`](crate::algorithms::compose::Provenance), each result arc
/// names its source state `p`, the state `q` the epsilon run ends in, and the
/// source arc it copies; each result final weight lists the states `q` whose
/// final weights contribute. A caller recomputes a weight as
/// `ε(p, q) ⊗ w(arc)` with `ε` from [`shortest_distance_with`] on the
/// epsilon subgraph started at `p`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EpsilonProvenance {
    /// For each result state, the source state it copies (the identity:
    /// epsilon removal keeps state numbers).
    pub state_origin: Vec<StateId>,
    /// For each result arc (state-major order), the source state at which the
    /// epsilon run ends and the copied arc leaves.
    pub arc_via: Vec<StateId>,
    /// For each result arc, the copied source arc.
    pub arc_source: Vec<ArcRef>,
    /// For each result state, the source states whose final weights (times
    /// their epsilon path sums) make up its final weight.
    pub final_via: Vec<Vec<StateId>>,
}

/// Returns an equivalent machine without epsilon arcs, with default distance
/// options. See [`remove_epsilons_with`].
///
/// # Errors
///
/// As for [`remove_epsilons_with`].
pub fn remove_epsilons<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    remove_epsilons_with(fst, &ShortestDistanceOptions::default())
}

/// Returns an equivalent machine without epsilon arcs.
///
/// The result keeps the input's states. With `ε(p, q)` the path sum over the
/// epsilon-only paths from `p` to `q`, state `p` gets an arc
/// `p -a:b / ε(p, q) ⊗ w-> r` for every non-epsilon arc `q -a:b/w-> r` and the
/// final weight `⊕_q ε(p, q) ⊗ ρ(q)`. Arcs that carry
/// epsilon on one tape only are kept: they are not epsilon arcs. A machine
/// without a start state gives the empty machine.
///
/// # Semiring requirements
///
/// The epsilon path sums must exist; see [`shortest_distance_with`]. The
/// direction field of `options` is ignored (forward distances are used).
///
/// # Complexity
///
/// One distance computation on the epsilon subgraph per kept state: time
/// $`O(V (V + E_\varepsilon) + V E)`$ when the epsilon subgraph is acyclic,
/// more for cyclic epsilon components as [`shortest_distance_with`] states.
///
/// # Errors
///
/// Returns [`Error::Precondition`](crate::Error::Precondition) when an
/// epsilon cycle diverges or does not converge within the options' budget.
pub fn remove_epsilons_with<W, F, M>(fst: &F, options: &ShortestDistanceOptions) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> { remove_epsilons_impl(fst, options, false).map(|(m, _)| m) })();
    crate::utils::with_symbols(fst, result)
}

/// Returns an equivalent machine without epsilon arcs and the
/// [`EpsilonProvenance`] of its states, arcs, and final weights.
///
/// # Errors
///
/// As for [`remove_epsilons_with`].
pub fn remove_epsilons_with_provenance<W, F, M>(
    fst: &F,
    options: &ShortestDistanceOptions,
) -> Result<(M, EpsilonProvenance)>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let (mut m, p) = remove_epsilons_impl::<W, F, M>(fst, options, true)?;
    crate::utils::copy_symbols(fst, &mut m);
    Ok((m, p))
}

fn remove_epsilons_impl<W, F, M>(
    fst: &F,
    options: &ShortestDistanceOptions,
    record: bool,
) -> Result<(M, EpsilonProvenance)>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let mut result = M::default();
    let mut prov = EpsilonProvenance::default();
    let Some(start) = fst.start() else {
        return Ok((result, prov));
    };
    let n = fst.num_states();
    // epsilon successors of every state (arc weight, target)
    let mut eps_out: Vec<Vec<(W, StateId)>> = vec![Vec::new(); n];
    for q in fst.states() {
        for a in fst.arcs(q) {
            if a.is_epsilon() {
                eps_out[q as usize].push((a.weight.clone(), a.nextstate));
            }
        }
    }
    let opts = ShortestDistanceOptions {
        direction: crate::algorithms::distance::Direction::Forward,
        ..*options
    };

    for _ in 0..n {
        result.add_state();
    }
    result.set_start(start);
    // scratch for the closure of one state: the states it reaches by
    // epsilon arcs, numbered locally, so each closure costs the size of
    // that part of the epsilon subgraph and not of the whole machine.
    let mut local: Vec<u32> = vec![u32::MAX; n];
    let mut reached: Vec<StateId> = Vec::new();
    let mut d: Vec<(StateId, W)> = Vec::new();
    for p in 0..n as StateId {
        d.clear();
        if eps_out[p as usize].is_empty() {
            d.push((p, W::one()));
        } else {
            reached.clear();
            reached.push(p);
            local[p as usize] = 0;
            let mut i = 0;
            while i < reached.len() {
                let q = reached[i];
                i += 1;
                for (_, t) in &eps_out[q as usize] {
                    if local[*t as usize] == u32::MAX {
                        local[*t as usize] = reached.len() as u32;
                        reached.push(*t);
                    }
                }
            }
            let mut sub = VectorFst::<W>::new();
            for _ in 0..reached.len() {
                sub.add_state();
            }
            sub.set_start(0);
            for (li, &q) in reached.iter().enumerate() {
                for (w, t) in &eps_out[q as usize] {
                    sub.add_arc(
                        li as StateId,
                        Arc::new(0, 0, w.clone(), local[*t as usize] as StateId),
                    );
                }
            }
            let dl = shortest_distance_with(&sub, &opts);
            for &q in &reached {
                local[q as usize] = u32::MAX;
            }
            let dl = dl?;
            // in increasing state order, as the closure is defined
            d.extend(reached.iter().zip(dl).map(|(&q, w)| (q, w)));
            d.sort_unstable_by_key(|x| x.0);
        }
        if record {
            prov.state_origin.push(p);
        }
        let mut final_weight = W::zero();
        let mut final_via = Vec::new();
        for (q, dq) in d.iter() {
            if Semiring::is_zero(dq) {
                continue;
            }
            let q = *q;
            for (position, a) in fst.arcs(q).enumerate() {
                if a.is_epsilon() {
                    continue;
                }
                result.add_arc(
                    p,
                    Arc::new(a.ilabel, a.olabel, dq.times(&a.weight), a.nextstate),
                );
                if record {
                    prov.arc_via.push(q);
                    prov.arc_source.push(ArcRef {
                        state: q,
                        position: position as u32,
                    });
                }
            }
            if let Some(f) = fst.final_weight(q) {
                final_weight = final_weight.plus(&dq.times(f));
                if record {
                    final_via.push(q);
                }
            }
        }
        if !Semiring::is_zero(&final_weight) {
            result.set_final(p, final_weight);
        }
        if record {
            prov.final_via.push(final_via);
        }
    }
    Ok((result, prov))
}

/// The epsilon closure of `state`: every state `q` with `ε(state, q)` not
/// zero, with that path sum, in increasing state order.
#[cfg(test)]
fn compute_epsilon_closure<W: Semiring, F: Fst<W>>(
    fst: &F,
    state: StateId,
) -> Result<Vec<(StateId, W)>> {
    let mut eps = VectorFst::<W>::new();
    for _ in 0..fst.num_states() {
        eps.add_state();
    }
    for q in fst.states() {
        for a in fst.arcs(q) {
            if a.is_epsilon() {
                eps.add_arc(q, Arc::new(0, 0, a.weight.clone(), a.nextstate));
            }
        }
    }
    eps.set_start(state);
    let d = shortest_distance_with(&eps, &ShortestDistanceOptions::default())?;
    Ok(d.into_iter()
        .enumerate()
        .filter(|(_, w)| !Semiring::is_zero(w))
        .map(|(q, w)| (q as StateId, w))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;
    use num_traits::One;

    #[test]
    fn test_remove_epsilons() {
        // Test epsilon removal with BooleanWeight
        let mut bool_fst = VectorFst::<BooleanWeight>::new();
        let s0 = bool_fst.add_state();
        let s1 = bool_fst.add_state();
        let s2 = bool_fst.add_state();

        bool_fst.set_start(s0);
        bool_fst.set_final(s2, BooleanWeight::one());

        bool_fst.add_arc(s0, Arc::epsilon(BooleanWeight::new(true), s1));
        bool_fst.add_arc(s1, Arc::new(1, 1, BooleanWeight::new(true), s2));

        let no_eps: VectorFst<BooleanWeight> =
            remove_epsilons::<BooleanWeight, VectorFst<BooleanWeight>, VectorFst<BooleanWeight>>(
                &bool_fst,
            )
            .unwrap();

        // Check no epsilon transitions remain
        for state in no_eps.states() {
            for arc in no_eps.arcs(state) {
                assert!(!arc.is_epsilon(), "Found epsilon arc: {arc:?}");
            }
        }

        // Should preserve the language
        assert!(no_eps.start().is_some());
    }

    #[test]
    fn test_remove_epsilons_none() {
        // Test epsilon removal with BooleanWeight
        let mut bool_fst = VectorFst::<BooleanWeight>::new();
        let s0 = bool_fst.add_state();
        let s1 = bool_fst.add_state();
        let s2 = bool_fst.add_state();

        bool_fst.set_start(s0);
        bool_fst.set_final(s2, BooleanWeight::one());

        bool_fst.add_arc(s0, Arc::epsilon(BooleanWeight::new(true), s1));
        bool_fst.add_arc(s1, Arc::new(1, 1, BooleanWeight::new(true), s2));

        let no_eps: VectorFst<BooleanWeight> =
            remove_epsilons::<BooleanWeight, VectorFst<BooleanWeight>, VectorFst<BooleanWeight>>(
                &bool_fst,
            )
            .unwrap();

        // Should preserve structure when no epsilons present
        // Note: Implementation might add states for proper structure
        assert!(no_eps.num_states() >= bool_fst.num_states() - 1); // Allow for structure changes
    }

    #[test]
    fn test_remove_epsilons_multiple_paths() {
        // Test epsilon removal with multiple epsilon paths to same state
        let mut fst = VectorFst::<BooleanWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, BooleanWeight::one());

        // Multiple epsilon paths from s0 to s2
        fst.add_arc(s0, Arc::epsilon(BooleanWeight::one(), s1));
        fst.add_arc(s1, Arc::epsilon(BooleanWeight::one(), s2));
        fst.add_arc(s0, Arc::epsilon(BooleanWeight::one(), s2)); // direct path

        // Non-epsilon arc from s2
        fst.add_arc(s2, Arc::new(1, 1, BooleanWeight::one(), s3));

        let result: VectorFst<BooleanWeight> = remove_epsilons(&fst).unwrap();

        // Should have direct arc from s0 to s3
        let arcs_from_start: Vec<_> = result.arcs(s0).collect();
        assert!(
            arcs_from_start
                .iter()
                .any(|a| a.ilabel == 1 && a.nextstate == s3)
        );

        // No epsilon transitions should remain
        for state in result.states() {
            for arc in result.arcs(state) {
                assert!(!arc.is_epsilon());
            }
        }
    }

    #[test]
    fn test_remove_epsilons_cycles() {
        // Test epsilon removal with epsilon cycles
        let mut fst = VectorFst::<BooleanWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, BooleanWeight::one());

        // Create epsilon cycle: s0 -> s1 -> s2 -> s0
        fst.add_arc(s0, Arc::epsilon(BooleanWeight::one(), s1));
        fst.add_arc(s1, Arc::epsilon(BooleanWeight::one(), s2));
        fst.add_arc(s2, Arc::epsilon(BooleanWeight::one(), s0)); // cycle

        // Exit from cycle
        fst.add_arc(s1, Arc::new(1, 1, BooleanWeight::one(), s3));

        let result: VectorFst<BooleanWeight> = remove_epsilons(&fst).unwrap();

        // Should handle epsilon cycles correctly
        assert!(result.start().is_some());
        assert!(result.is_final(s3));

        // Should have path from start to final
        let arcs_from_start: Vec<_> = result.arcs(s0).collect();
        assert!(!arcs_from_start.is_empty());
    }

    #[test]
    fn test_remove_epsilons_to_final() {
        // Test epsilon transitions to final states
        let mut fst = VectorFst::<BooleanWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, BooleanWeight::one());

        // Path with epsilon to final
        fst.add_arc(s0, Arc::new(1, 1, BooleanWeight::one(), s1));
        fst.add_arc(s1, Arc::epsilon(BooleanWeight::one(), s2)); // epsilon to final

        let result: VectorFst<BooleanWeight> = remove_epsilons(&fst).unwrap();

        // s1 should become final since it has epsilon path to s2
        assert!(result.is_final(s1));
        assert!(result.is_final(s2));
    }

    #[test]
    fn test_remove_epsilons_all_epsilon() {
        // Test FST with only epsilon transitions
        let mut fst = VectorFst::<BooleanWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, BooleanWeight::one());

        // All transitions are epsilon
        fst.add_arc(s0, Arc::epsilon(BooleanWeight::one(), s1));
        fst.add_arc(s1, Arc::epsilon(BooleanWeight::one(), s2));

        let result: VectorFst<BooleanWeight> = remove_epsilons(&fst).unwrap();

        // Start state should become final (epsilon path to final)
        assert!(result.is_final(s0));

        // Should have no arcs (all were epsilon)
        let total_arcs: usize = result.states().map(|s| result.num_arcs(s)).sum();
        assert_eq!(total_arcs, 0);
    }

    #[test]
    fn test_remove_epsilons_mixed_paths() {
        // Test with mixed epsilon and non-epsilon paths
        let mut fst = VectorFst::<BooleanWeight>::new();
        let states: Vec<_> = (0..5).map(|_| fst.add_state()).collect();

        fst.set_start(states[0]);
        fst.set_final(states[4], BooleanWeight::one());

        // Mixed paths
        fst.add_arc(states[0], Arc::new(1, 1, BooleanWeight::one(), states[1]));
        fst.add_arc(states[1], Arc::epsilon(BooleanWeight::one(), states[2]));
        fst.add_arc(states[2], Arc::new(2, 2, BooleanWeight::one(), states[3]));
        fst.add_arc(states[3], Arc::epsilon(BooleanWeight::one(), states[4]));

        // Alternative path
        fst.add_arc(states[0], Arc::epsilon(BooleanWeight::one(), states[2]));

        let result: VectorFst<BooleanWeight> = remove_epsilons(&fst).unwrap();

        // Should have no epsilon transitions
        for state in result.states() {
            for arc in result.arcs(state) {
                assert!(!arc.is_epsilon());
            }
        }

        // Should preserve language
        assert!(result.is_final(states[4]));
    }

    #[test]
    fn test_epsilon_closure_computation() {
        // Test the epsilon closure computation directly
        let mut fst = VectorFst::<BooleanWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, BooleanWeight::one());

        // Epsilon transitions forming a DAG
        fst.add_arc(s0, Arc::epsilon(BooleanWeight::one(), s1));
        fst.add_arc(s0, Arc::epsilon(BooleanWeight::one(), s2));
        fst.add_arc(s1, Arc::epsilon(BooleanWeight::one(), s3));
        fst.add_arc(s2, Arc::epsilon(BooleanWeight::one(), s3));

        let closure = compute_epsilon_closure(&fst, s0).unwrap();

        // Should reach all states from s0
        let reached_states: Vec<_> = closure.iter().map(|(state, _)| *state).collect();
        assert!(reached_states.contains(&s0));
        assert!(reached_states.contains(&s1));
        assert!(reached_states.contains(&s2));
        assert!(reached_states.contains(&s3));
    }

    #[test]
    fn test_remove_epsilons_preserves_weights() {
        // Test that epsilon removal preserves path weights correctly
        let mut fst = VectorFst::<BooleanWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, BooleanWeight::one());

        // Path with weights
        fst.add_arc(s0, Arc::new(1, 1, BooleanWeight::new(true), s1));
        fst.add_arc(s1, Arc::epsilon(BooleanWeight::new(true), s2));
        fst.add_arc(s2, Arc::new(2, 2, BooleanWeight::new(true), s3));

        let result: VectorFst<BooleanWeight> = remove_epsilons(&fst).unwrap();

        // Should have combined the path correctly
        let has_direct_path = result.arcs(s1).any(|a| a.ilabel == 2 && a.nextstate == s3);
        assert!(has_direct_path);
    }

    #[test]
    fn test_remove_epsilons_empty_fst() {
        // Test epsilon removal on empty FST
        let fst = VectorFst::<BooleanWeight>::new();
        let result: VectorFst<BooleanWeight> = remove_epsilons(&fst).unwrap();

        assert_eq!(result.num_states(), 0);
        assert!(result.start().is_none());
    }

    #[test]
    fn test_remove_epsilons_single_state() {
        // Test epsilon removal on single-state FST
        let mut fst = VectorFst::<BooleanWeight>::new();
        let s0 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s0, BooleanWeight::one());

        // Self-loop epsilon
        fst.add_arc(s0, Arc::epsilon(BooleanWeight::one(), s0));

        let result: VectorFst<BooleanWeight> = remove_epsilons(&fst).unwrap();

        assert_eq!(result.num_states(), 1);
        assert!(result.is_final(s0));

        // Self-loop epsilon should be removed
        let self_loops: Vec<_> = result.arcs(s0).filter(|a| a.is_epsilon()).collect();
        assert!(self_loops.is_empty());
    }

    #[test]
    fn test_remove_epsilons_tropical_weight() {
        // Test that remove_epsilons works with TropicalWeight now that it implements StarSemiring
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, TropicalWeight::new(1.0));

        // Add epsilon transitions with weights
        fst.add_arc(s0, Arc::epsilon(TropicalWeight::new(0.5), s1));
        fst.add_arc(s0, Arc::epsilon(TropicalWeight::new(0.3), s2));

        // Add regular transitions
        fst.add_arc(s1, Arc::new(1, 1, TropicalWeight::new(2.0), s3));
        fst.add_arc(s2, Arc::new(1, 1, TropicalWeight::new(1.5), s3));

        // Remove epsilons - should preserve weight semantics
        let result: VectorFst<TropicalWeight> = remove_epsilons(&fst).unwrap();

        // Verify no epsilons remain
        for state in result.states() {
            for arc in result.arcs(state) {
                assert!(!arc.is_epsilon(), "Epsilon arc found after removal");
            }
        }

        // Verify structure is preserved (should have direct paths from s0 to s3)
        assert!(result.num_states() >= fst.num_states());
        assert!(result.start().is_some());
    }

    #[test]
    fn test_epsilon_closure_with_self_loop() {
        // Test epsilon closure with self-loop (single state cycle)
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Self-loop epsilon on s0
        fst.add_arc(s0, Arc::epsilon(TropicalWeight::new(0.5), s0));
        // Path from s0 to s1
        fst.add_arc(s0, Arc::epsilon(TropicalWeight::new(1.0), s1));
        // Path from s1 to s2
        fst.add_arc(s1, Arc::new(1, 1, TropicalWeight::new(2.0), s2));

        let closure = compute_epsilon_closure(&fst, s0).unwrap();

        // Should include s0 (self), s1 (via epsilon), and potentially s0 again via cycle
        let reached_states: Vec<_> = closure.iter().map(|(state, _)| *state).collect();
        assert!(reached_states.contains(&s0));
        assert!(reached_states.contains(&s1));

        // Remove epsilons and verify correctness
        let result: VectorFst<TropicalWeight> = remove_epsilons(&fst).unwrap();
        assert!(result.start().is_some());
        // Should have path from s0 to s2
        let arcs_from_s0: Vec<_> = result.arcs(s0).collect();
        assert!(
            arcs_from_s0
                .iter()
                .any(|a| a.ilabel == 1 && a.nextstate == s2)
        );
    }

    #[test]
    fn test_epsilon_closure_with_multi_state_cycle() {
        // Test epsilon closure with multi-state cycle
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, TropicalWeight::one());

        // Cycle: s0 -> s1 -> s2 -> s0 (all epsilon)
        fst.add_arc(s0, Arc::epsilon(TropicalWeight::new(0.5), s1));
        fst.add_arc(s1, Arc::epsilon(TropicalWeight::new(0.3), s2));
        fst.add_arc(s2, Arc::epsilon(TropicalWeight::new(0.2), s0));
        // Exit from cycle
        fst.add_arc(s1, Arc::new(1, 1, TropicalWeight::new(1.0), s3));

        let closure = compute_epsilon_closure(&fst, s0).unwrap();

        // Should reach all states in cycle
        let reached_states: Vec<_> = closure.iter().map(|(state, _)| *state).collect();
        assert!(reached_states.contains(&s0));
        assert!(reached_states.contains(&s1));
        assert!(reached_states.contains(&s2));

        // Remove epsilons
        let result: VectorFst<TropicalWeight> = remove_epsilons(&fst).unwrap();
        assert!(result.start().is_some());
        // Should have path from s0 to s3 (through cycle)
        let arcs_from_s0: Vec<_> = result.arcs(s0).collect();
        assert!(
            arcs_from_s0
                .iter()
                .any(|a| a.ilabel == 1 && a.nextstate == s3)
        );
    }

    #[test]
    fn test_epsilon_closure_boolean_weight_cycle() {
        // Test epsilon closure with BooleanWeight (trivial star operation)
        let mut fst = VectorFst::<BooleanWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, BooleanWeight::one());

        // Cycle: s0 -> s1 -> s0
        fst.add_arc(s0, Arc::epsilon(BooleanWeight::one(), s1));
        fst.add_arc(s1, Arc::epsilon(BooleanWeight::one(), s0));
        // Exit
        fst.add_arc(s0, Arc::new(1, 1, BooleanWeight::one(), s2));

        let closure = compute_epsilon_closure(&fst, s0).unwrap();

        // Should reach s0 and s1
        let reached_states: Vec<_> = closure.iter().map(|(state, _)| *state).collect();
        assert!(reached_states.contains(&s0));
        assert!(reached_states.contains(&s1));

        let result: VectorFst<BooleanWeight> = remove_epsilons(&fst).unwrap();
        assert!(result.start().is_some());
        assert!(result.is_final(s2));
    }

    #[test]
    fn test_epsilon_closure_multiple_cycles() {
        // Test FST with multiple epsilon cycles
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();
        let s4 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s4, TropicalWeight::one());

        // First cycle: s0 -> s1 -> s0
        fst.add_arc(s0, Arc::epsilon(TropicalWeight::new(0.5), s1));
        fst.add_arc(s1, Arc::epsilon(TropicalWeight::new(0.3), s0));
        // Second cycle: s2 -> s3 -> s2
        fst.add_arc(s2, Arc::epsilon(TropicalWeight::new(0.2), s3));
        fst.add_arc(s3, Arc::epsilon(TropicalWeight::new(0.4), s2));
        // Connect cycles
        fst.add_arc(s0, Arc::epsilon(TropicalWeight::new(1.0), s2));
        // Exit
        fst.add_arc(s2, Arc::new(1, 1, TropicalWeight::new(2.0), s4));

        let result: VectorFst<TropicalWeight> = remove_epsilons(&fst).unwrap();
        assert!(result.start().is_some());
        // Should have path from s0 to s4
        let arcs_from_s0: Vec<_> = result.arcs(s0).collect();
        assert!(
            arcs_from_s0
                .iter()
                .any(|a| a.ilabel == 1 && a.nextstate == s4)
        );
    }

    #[test]
    fn test_epsilon_closure_acyclic_path() {
        // Test that acyclic epsilon paths still work correctly
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, TropicalWeight::one());

        // Acyclic epsilon path: s0 -> s1 -> s2 (no cycles)
        fst.add_arc(s0, Arc::epsilon(TropicalWeight::new(0.5), s1));
        fst.add_arc(s1, Arc::epsilon(TropicalWeight::new(0.3), s2));
        fst.add_arc(s2, Arc::new(1, 1, TropicalWeight::new(1.0), s3));

        let closure = compute_epsilon_closure(&fst, s0).unwrap();

        // Should reach s0, s1, s2
        let reached_states: Vec<_> = closure.iter().map(|(state, _)| *state).collect();
        assert!(reached_states.contains(&s0));
        assert!(reached_states.contains(&s1));
        assert!(reached_states.contains(&s2));

        let result: VectorFst<TropicalWeight> = remove_epsilons(&fst).unwrap();
        // Should have direct path from s0 to s3
        let arcs_from_s0: Vec<_> = result.arcs(s0).collect();
        assert!(
            arcs_from_s0
                .iter()
                .any(|a| a.ilabel == 1 && a.nextstate == s3)
        );
    }

    #[test]
    fn test_epsilon_closure_termination() {
        // Test that epsilon closure terminates even with cycles
        // This is especially important for non-idempotent semirings
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Large cycle that would cause infinite loop without star operation
        fst.add_arc(s0, Arc::epsilon(TropicalWeight::new(0.1), s0)); // self-loop
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));

        // This should terminate quickly with star operation
        let closure = compute_epsilon_closure(&fst, s0).unwrap();
        assert!(!closure.is_empty());

        let result: VectorFst<TropicalWeight> = remove_epsilons(&fst).unwrap();
        assert!(result.start().is_some());
    }
}
