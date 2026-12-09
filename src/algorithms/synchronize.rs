//! Synchronization of transducers.
//!
//! A transducer is *synchronized* when, on every accepting path, every arc
//! before the last non-epsilon pair carries a non-epsilon label on both
//! tapes, and the arcs after it carry a label on at most one tape. Any
//! transducer with *bounded delay* (on every cycle of its trimmed part, as
//! many input symbols as output symbols are read) has an equivalent
//! synchronized transducer, built here by Mohri's construction as OpenFst's
//! `Synchronize` does.
//!
//! # Algorithm
//!
//! A result state is a triple `(q, x, y)` of a source state and the input and
//! output symbols read but not yet emitted; at most one of `x`, `y` is
//! non-empty. From `(q, x, y)` and a source arc `q -a:b/w-> q'`, let
//! `x' = x a` and `y' = y b` (epsilon contributes nothing). When both are
//! non-empty, the result arc emits their first symbols and moves to
//! `(q', rest of x', rest of y')`; otherwise it emits `eps:eps` and moves to
//! `(q', x', y')`. A final source state with a non-empty buffer continues to
//! a chain of states `(⊥, x, y)` that emit the remaining symbols, the last of
//! which is final with weight one. Weights are carried unchanged, so each
//! path of the source has exactly one path in the result with the same
//! labels (as strings) and the same weight, and the weighted relation is
//! preserved in every semiring.
//!
//! # Complexity
//!
//! On a trimmed transducer with bounded delay the buffers hold at most
//! `|Q| - 1` symbols, so the result has at most `|Q| · (1 + 2 Σ^{|Q|-1})`
//! states; it is linear in the input when the delay is small. Time is linear
//! in the size of the result.
//!
//! # Examples
//!
//! ```rust
//! use arcweight::prelude::*;
//! use arcweight::algorithms::synchronize;
//!
//! // 0 -1:eps-> 1 -eps:2-> 2 (final): the relation {(1, 2)}.
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! for _ in 0..3 {
//!     fst.add_state();
//! }
//! fst.set_start(0);
//! fst.set_final(2, TropicalWeight::one());
//! fst.add_arc(0, Arc::new(1, 0, TropicalWeight::new(1.0), 1));
//! fst.add_arc(1, Arc::new(0, 2, TropicalWeight::new(2.0), 2));
//!
//! let synced: VectorFst<TropicalWeight> = synchronize(&fst)?;
//! // the first arc buffers the input symbol, the second emits the pair.
//! let s = synced.start().unwrap();
//! let first = synced.arcs(s).next().unwrap();
//! assert_eq!((first.ilabel, first.olabel), (0, 0));
//! let second = synced.arcs(first.nextstate).next().unwrap();
//! assert_eq!((second.ilabel, second.olabel), (1, 2));
//! assert!(synced.is_final(second.nextstate));
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! # References
//!
//! - Mehryar Mohri. 2009. Weighted automata algorithms. In *Handbook of
//!   Weighted Automata*, Manfred Droste, Werner Kuich, and Heiko Vogler (Eds.).
//!   Springer, Berlin, Heidelberg, 213–254.
//!   <https://doi.org/10.1007/978-3-642-01492-5_6>
//! - Christiane Frougny and Jacques Sakarovitch. 1993. Synchronized rational
//!   relations of finite and infinite words. *Theoretical Computer Science*
//!   108, 1 (1993), 45–82. <https://doi.org/10.1016/0304-3975(93)90230-Q>

use crate::algorithms::structure::{accessible, coaccessible, components};
use crate::arc::Arc;
use crate::fst::{Fst, Label, MutableFst, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};
use std::collections::{HashMap, VecDeque};

/// Returns a synchronized transducer with the same weighted relation.
///
/// The construction is Mohri's: a result state is a source state with the
/// input or output symbols read but not yet emitted; each arc emits one
/// buffered symbol per tape when both tapes have one, and `eps:eps`
/// otherwise; a final source state with a non-empty buffer continues on a
/// chain that emits the rest. States that are
/// not both accessible and coaccessible are dropped first; they carry no
/// accepting path. A machine without a start state gives the empty machine;
/// one without an accepting path gives a single non-final start state.
///
/// # Semiring requirements
///
/// None: weights are copied, never combined.
///
/// # Preconditions
///
/// The trimmed transducer must have bounded delay. This is checked before
/// the construction, in time linear in the size of the input: every cycle
/// among the live states must read as many input symbols as output symbols.
///
/// # Errors
///
/// Returns [`Error::Precondition`] when the delay is unbounded.
///
/// # Complexity
///
/// Linear in the size of the input (trimming and the delay check) plus the
/// size of the result; see the module documentation for its size.
pub fn synchronize<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        let mut result = M::default();
        let Some(start) = fst.start() else {
            return Ok(result);
        };
        let acc = accessible(fst);
        let coacc = coaccessible(fst);
        let live = |s: StateId| acc[s as usize] && coacc[s as usize];
        if !live(start) {
            // no accepting path: a start state alone, as the construction
            // gives without the dead states
            let s0 = result.add_state();
            result.set_start(s0);
            return Ok(result);
        }
        let bound = acc.iter().zip(&coacc).filter(|(a, c)| **a && **c).count();
        check_bounded_delay(fst, &live)?;

        let mut ids: HashMap<Key, StateId> = HashMap::new();
        let mut queue: VecDeque<Key> = VecDeque::new();
        let intern = |key: Key,
                      result: &mut M,
                      ids: &mut HashMap<Key, StateId>,
                      queue: &mut VecDeque<Key>|
         -> Result<StateId> {
            // With bounded delay the buffer after a path is the difference
            // of its input and output lengths, reached by a simple path, so
            // it is shorter than the number of live states.
            debug_assert!(
                key.1.len() < bound.max(1) && key.2.len() < bound.max(1),
                "a buffer of {} symbols with {bound} live states and bounded delay",
                key.1.len().max(key.2.len())
            );
            if let Some(&id) = ids.get(&key) {
                return Ok(id);
            }
            let id = result.add_state();
            ids.insert(key.clone(), id);
            queue.push_back(key);
            Ok(id)
        };
        let s0 = intern(
            (Some(start), Vec::new(), Vec::new()),
            &mut result,
            &mut ids,
            &mut queue,
        )?;
        result.set_start(s0);

        while let Some(key) = queue.pop_front() {
            let id = ids[&key];
            let (q, x, y) = key;
            match q {
                Some(q) => {
                    for arc in fst.arcs(q) {
                        if !live(arc.nextstate) {
                            continue;
                        }
                        let mut x2 = x.clone();
                        let mut y2 = y.clone();
                        if arc.ilabel != 0 {
                            x2.push(arc.ilabel);
                        }
                        if arc.olabel != 0 {
                            y2.push(arc.olabel);
                        }
                        let (il, ol) = if !x2.is_empty() && !y2.is_empty() {
                            (x2.remove(0), y2.remove(0))
                        } else {
                            (0, 0)
                        };
                        let next = intern(
                            (Some(arc.nextstate), x2, y2),
                            &mut result,
                            &mut ids,
                            &mut queue,
                        )?;
                        result.add_arc(id, Arc::new(il, ol, arc.weight.clone(), next));
                    }
                    if let Some(fw) = fst.final_weight(q) {
                        if x.is_empty() && y.is_empty() {
                            result.set_final(id, fw.clone());
                        } else {
                            let (il, ol, rest) = split_first(&x, &y);
                            let next = intern(rest, &mut result, &mut ids, &mut queue)?;
                            result.add_arc(id, Arc::new(il, ol, fw.clone(), next));
                        }
                    }
                }
                None => {
                    if x.is_empty() && y.is_empty() {
                        result.set_final(id, W::one());
                    } else {
                        let (il, ol, rest) = split_first(&x, &y);
                        let next = intern(rest, &mut result, &mut ids, &mut queue)?;
                        result.add_arc(id, Arc::new(il, ol, W::one(), next));
                    }
                }
            }
        }
        Ok(result)
    })();
    crate::utils::with_symbols(fst, result)
}

/// Refuses a transducer whose live part has unbounded delay, in time linear
/// in its size.
///
/// The delay is bounded exactly when every cycle among live states reads as
/// many input symbols as output symbols. Every cycle lies in one strongly
/// connected component, and the cycles of a component all balance exactly
/// when the component has a potential: a number `d(q)` per state with
/// `d(q') = d(q) + |a| - |b|` on every arc `q -a:b-> q'` inside it (`|a|` is
/// 1 for a symbol, 0 for epsilon). A depth-first search per component
/// assigns `d` along a spanning tree and checks every other arc.
fn check_bounded_delay<W: Semiring, F: Fst<W>>(
    fst: &F,
    live: &impl Fn(StateId) -> bool,
) -> Result<()> {
    let comps = components(fst);
    let n = fst.num_states();
    let mut potential: Vec<Option<i64>> = vec![None; n];
    let step = |a: &Arc<W>| i64::from(a.ilabel != 0) - i64::from(a.olabel != 0);
    for root in 0..n as StateId {
        if !live(root) || potential[root as usize].is_some() {
            continue;
        }
        potential[root as usize] = Some(0);
        let mut stack = vec![root];
        while let Some(q) = stack.pop() {
            let dq = potential[q as usize].unwrap_or_default();
            for a in fst.arcs(q) {
                let t = a.nextstate;
                if comps.component[t as usize] != comps.component[q as usize] || !live(t) {
                    continue;
                }
                let dt = dq + step(&a);
                match potential[t as usize] {
                    None => {
                        potential[t as usize] = Some(dt);
                        stack.push(t);
                    }
                    Some(d) if d == dt => {}
                    Some(_) => {
                        return Err(Error::Precondition {
                            algorithm: "synchronize",
                            message: format!(
                                "unbounded delay: the arc {q} -{}:{}-> {t} lies on a cycle that \
                                 reads different numbers of input and output symbols",
                                a.ilabel, a.olabel
                            ),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// A synchronization state: the source state (none after the end of a source
/// path), the input read but not emitted, and the output read but not emitted.
type Key = (Option<StateId>, Vec<Label>, Vec<Label>);

/// Emits the first buffered symbol of each tape (epsilon when a buffer is
/// empty) and returns the key of the state after the end of the source path.
fn split_first(x: &[Label], y: &[Label]) -> (Label, Label, Key) {
    let il = x.first().copied().unwrap_or(0);
    let ol = y.first().copied().unwrap_or(0);
    let xr = x.get(1..).unwrap_or(&[]).to_vec();
    let yr = y.get(1..).unwrap_or(&[]).to_vec();
    (il, ol, (None, xr, yr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_synchronize_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        let result =
            synchronize::<TropicalWeight, VectorFst<TropicalWeight>, VectorFst<TropicalWeight>>(
                &fst,
            );

        // the empty relation: the empty machine (as OpenFst), not an error
        let result = result.unwrap();
        assert_eq!(result.num_states(), 0);
        assert!(result.start().is_none());
    }

    #[test]
    fn test_synchronize_no_start_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_final(s0, TropicalWeight::one());
        // No start state set: the relation is empty, so is the result

        let result =
            synchronize::<TropicalWeight, VectorFst<TropicalWeight>, VectorFst<TropicalWeight>>(
                &fst,
            )
            .unwrap();
        assert_eq!(result.num_states(), 0);
        assert!(result.start().is_none());
    }

    #[test]
    fn test_synchronize_single_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::new(2.0));

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        assert_eq!(result.num_states(), 1);
        assert_eq!(result.start(), Some(0));
        assert!(result.is_final(0));
        assert_eq!(result.final_weight(0), Some(&TropicalWeight::new(2.0)));
    }

    #[test]
    fn test_synchronize_simple_arc() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Simple arc with same input/output labels
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        // Should maintain basic structure for already synchronized FST
        assert!(result.start().is_some());
        assert!(result.num_states() >= 2);

        // Should have at least one final state
        let final_states: Vec<_> = result.states().filter(|&s| result.is_final(s)).collect();
        assert!(!final_states.is_empty());
    }

    #[test]
    fn test_synchronize_epsilon_transitions() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Epsilon transition (0 means epsilon)
        fst.add_arc(s0, Arc::new(0, 0, TropicalWeight::one(), s1));
        fst.add_arc(s1, Arc::new(1, 1, TropicalWeight::one(), s2));

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }

    #[test]
    fn test_synchronize_unbalanced_labels() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Arc with input but no output (creates buffer state)
        fst.add_arc(s0, Arc::new(1, 0, TropicalWeight::one(), s1)); // Input only
        fst.add_arc(s1, Arc::new(0, 2, TropicalWeight::one(), s2)); // Output only

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        // Should handle unbalanced labels by creating buffer states
        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }

    #[test]
    fn test_synchronize_multiple_arcs() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.set_final(s2, TropicalWeight::one());

        // Multiple arcs from start state
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s2));

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        assert!(result.start().is_some());
        assert!(result.num_states() > 0);

        // Should have multiple final states
        let final_count = result.states().filter(|&s| result.is_final(s)).count();
        assert!(final_count > 0);
    }

    #[test]
    fn test_synchronize_linear_chain() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let states: Vec<_> = (0..4).map(|_| fst.add_state()).collect();

        fst.set_start(states[0]);
        fst.set_final(states[3], TropicalWeight::one());

        // Create linear chain with synchronized labels
        for i in 0..3 {
            fst.add_arc(
                states[i],
                Arc::new(
                    (i + 1) as u32,
                    (i + 1) as u32,
                    TropicalWeight::new(i as f32),
                    states[i + 1],
                ),
            );
        }

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        assert!(result.start().is_some());
        assert!(result.num_states() >= states.len());
    }

    #[test]
    fn test_synchronize_complex_buffering() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, TropicalWeight::one());

        // Complex label sequence requiring buffering
        fst.add_arc(s0, Arc::new(1, 0, TropicalWeight::one(), s1)); // Input 1, no output
        fst.add_arc(s1, Arc::new(2, 0, TropicalWeight::one(), s2)); // Input 2, no output
        fst.add_arc(s2, Arc::new(0, 1, TropicalWeight::one(), s3)); // No input, output 1

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        // Should create additional states for buffering
        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }

    #[test]
    fn test_synchronize_self_loop() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Self-loop with synchronized labels
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s0));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::one(), s1));

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }

    #[test]
    fn test_synchronize_no_final_states() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        // No final states

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        assert!(result.start().is_some());
        assert!(result.num_states() > 0);

        // Should have no final states
        let final_count = result.states().filter(|&s| result.is_final(s)).count();
        assert_eq!(final_count, 0);
    }

    #[test]
    fn test_synchronize_preserves_weights() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::new(3.5));

        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.5), s1));

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        assert!(result.start().is_some());

        // Check that weights are preserved in some form
        let total_weight_orig: f32 = fst
            .states()
            .flat_map(|s| fst.arcs(s))
            .map(|arc| *arc.weight.value())
            .sum();
        let total_weight_sync: f32 = result
            .states()
            .flat_map(|s| result.arcs(s))
            .map(|arc| *arc.weight.value())
            .sum();

        // Weights should be preserved (allowing for synchronization reorganization)
        assert!((total_weight_orig - total_weight_sync).abs() < 1e-6);
    }

    #[test]
    fn test_synchronize_already_synchronized() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Already synchronized: same input/output on each arc
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        // Should handle already synchronized FST efficiently
        assert!(result.start().is_some());
        assert!(result.num_states() > 0);

        let final_states: Vec<_> = result.states().filter(|&s| result.is_final(s)).collect();
        assert!(!final_states.is_empty());
    }

    #[test]
    fn test_synchronize_different_semirings() {
        // Test with TropicalWeight
        let mut tropical_fst = VectorFst::<TropicalWeight>::new();
        let s0 = tropical_fst.add_state();
        let s1 = tropical_fst.add_state();
        tropical_fst.set_start(s0);
        tropical_fst.set_final(s1, TropicalWeight::one());
        tropical_fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));

        let tropical_result: VectorFst<TropicalWeight> = synchronize(&tropical_fst).unwrap();
        assert!(tropical_result.start().is_some());

        // Test with LogWeight
        let mut log_fst = VectorFst::<LogWeight>::new();
        let s0 = log_fst.add_state();
        let s1 = log_fst.add_state();
        log_fst.set_start(s0);
        log_fst.set_final(s1, LogWeight::one());
        log_fst.add_arc(s0, Arc::new(1, 1, LogWeight::new(0.5), s1));

        let log_result: VectorFst<LogWeight> = synchronize(&log_fst).unwrap();
        assert!(log_result.start().is_some());
    }

    #[test]
    fn test_synchronize_large_labels() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Test with large label values
        let large_label = u32::MAX - 1;
        fst.add_arc(
            s0,
            Arc::new(large_label, large_label, TropicalWeight::one(), s1),
        );

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }

    #[test]
    fn test_synchronize_disconnected_components() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state(); // Disconnected

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.set_final(s2, TropicalWeight::new(2.0)); // Unreachable

        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        // s2 is disconnected

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        // Should only process reachable states
        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }

    #[test]
    fn test_synchronize_input_output_mismatch() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, TropicalWeight::one());

        // Sequence that requires buffering: more inputs than outputs initially
        fst.add_arc(s0, Arc::new(1, 0, TropicalWeight::one(), s1)); // Input only
        fst.add_arc(s1, Arc::new(2, 0, TropicalWeight::one(), s2)); // Input only
        fst.add_arc(s2, Arc::new(0, 1, TropicalWeight::one(), s3)); // Output only
        // Missing one output to balance

        let result: VectorFst<TropicalWeight> = synchronize(&fst).unwrap();

        // Should handle mismatched input/output sequences
        assert!(result.start().is_some());
    }
}
