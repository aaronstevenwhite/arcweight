//! Weight pushing and label pushing.
//!
//! *Weight pushing* moves weight toward the start state (or toward the final
//! states) without changing the weighted relation. With potentials
//! `V(q)`, the reverse shortest distance of `q` (the path sum from `q` to the
//! final states), pushing toward the start state reweights
//!
//! ```math
//! w'(p \to q) = V(p)^{-1} \otimes w \otimes V(q), \qquad
//! \rho'(q) = V(q)^{-1} \otimes \rho(q),
//! ```
//!
//! and puts `V(s)` back at the start state `s`, so every accepting path
//! keeps its weight and, in the result, the weights leaving each state other
//! than the start sum to one (the machine is *stochastic*). Pushing toward the
//! final states uses the forward distances `d(q)` the same way with
//! `w' = d(p) ⊗ w ⊗ d(q)^{-1}` and `ρ' = d(q) ⊗ ρ(q)`.
//!
//! *Label pushing* moves output labels toward the start state: with `P(q)`
//! the longest common prefix of the output strings of the paths from `q` to a
//! final state, the arc `p -a:o/w-> q` emits `P(p)^{-1} o P(q)` (a string,
//! spread over a chain of arcs when it is longer than one symbol), and the
//! start state emits `P(s)` first. Each path emits the same output string as
//! before, so the weighted relation is unchanged.
//!
//! | Task | Item |
//! | --- | --- |
//! | Push weights toward the start state | [`push_weights`] |
//! | Push labels toward the start state | [`push_labels`] |
//! | Choose direction, labels, and epsilon removal | [`push`] with [`PushConfig`] |
//! | Reweight by given potentials | [`reweight`](crate::algorithms::reweight()) |
//!
//! # Semiring requirements
//!
//! Weight pushing divides by potentials, so the semiring must be
//! [`DivisibleSemiring`] and commutative (the division of
//! [`DivisibleSemiring`] is on the right). Every state that lies on an
//! accepting path must have a non-zero potential. In a zero-sum-free semiring
//! (tropical, log, probability) this always holds; in the real semiring the
//! path sums from a state can cancel to zero, and pushing is refused there.
//! Label pushing has no semiring requirement.
//!
//! # Examples
//!
//! ```rust
//! use arcweight::prelude::*;
//! use arcweight::algorithms::push_weights;
//!
//! # fn main() -> arcweight::Result<()> {
//! // two paths of probability 0.2 and 0.6 from state 0.
//! let mut fst = VectorFst::<ProbabilityWeight>::new();
//! for _ in 0..2 {
//!     fst.add_state();
//! }
//! fst.set_start(0);
//! fst.set_final(1, ProbabilityWeight::one());
//! fst.add_arc(0, Arc::new(1, 1, ProbabilityWeight::new(0.2), 1));
//! fst.add_arc(0, Arc::new(2, 2, ProbabilityWeight::new(0.6), 1));
//!
//! let pushed: VectorFst<ProbabilityWeight> = push_weights(&fst)?;
//! // the start state keeps the total weight 0.8 on its arcs; the arc weights
//! // are unchanged here because state 1 has potential one.
//! let w: Vec<f64> = pushed.arcs(0).map(|a| *a.weight.value()).collect();
//! assert!((w[0] - 0.2).abs() < 1e-12 && (w[1] - 0.6).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```
//!
//! # References
//!
//! - Mehryar Mohri. 1997. Finite-state transducers in language and speech
//!   processing. *Computational Linguistics* 23, 2 (1997), 269–311.
//! - Mehryar Mohri. 2009. Weighted automata algorithms. In *Handbook of
//!   Weighted Automata*, Manfred Droste, Werner Kuich, and Heiko Vogler (Eds.).
//!   Springer, Berlin, Heidelberg, 213–254.
//!   <https://doi.org/10.1007/978-3-642-01492-5_6>

use crate::algorithms::distance::{Direction, ShortestDistanceOptions, shortest_distance_with};
use crate::algorithms::rmepsilon::remove_epsilons;
use crate::algorithms::structure::{accessible, coaccessible};
use crate::arc::Arc;
use crate::fst::{Fst, Label, MutableFst, StateId};
use crate::semiring::{DivisibleSemiring, Semiring};
use crate::{Error, Result};

/// Configuration of [`push`].
///
/// # Examples
///
/// ```rust
/// use arcweight::algorithms::PushConfig;
///
/// // push weights toward the final states, then labels, then remove epsilons.
/// let config = PushConfig {
///     push_to_initial: false,
///     push_labels: true,
///     remove_epsilon: true,
///     ..Default::default()
/// };
/// assert_eq!(config.delta, 1e-6);
/// ```
#[derive(Debug, Clone)]
pub struct PushConfig {
    /// Push weights toward the start state (`true`) or the final states.
    pub push_to_initial: bool,
    /// The relaxation budget of the potential computation per state of the
    /// machine: the potential computation may perform this many relaxations
    /// times the number of states per strongly connected component (see
    /// [`ShortestDistanceOptions::max_relaxations`]); default 1000.
    pub max_iterations: usize,
    /// The convergence tolerance of the potential computation (see
    /// [`ShortestDistanceOptions::delta`]); default `1e-6`.
    pub delta: f64,
    /// Remove epsilon arcs after pushing, with
    /// [`remove_epsilons`](crate::algorithms::remove_epsilons()).
    pub remove_epsilon: bool,
    /// Push output labels toward the start state after pushing weights.
    pub push_labels: bool,
}

impl Default for PushConfig {
    fn default() -> Self {
        Self {
            push_to_initial: true,
            max_iterations: 1000,
            delta: 1e-6,
            remove_epsilon: false,
            push_labels: false,
        }
    }
}

/// Pushes weights, and optionally labels, as `config` says, preserving the
/// weighted relation.
///
/// See the module documentation of [`push_weights`] and [`push_labels`] for
/// the two constructions. A machine without a start state gives the empty
/// machine.
///
/// # Semiring requirements
///
/// Commutative and [`DivisibleSemiring`]; the potentials must exist (see
/// [`shortest_distance_with`]).
///
/// # Errors
///
/// - [`Error::SemiringRequirement`] for a non-commutative semiring.
/// - [`Error::Precondition`] when a state on an accepting path has potential
///   zero (cancelling path sums in the real semiring), or when the potential
///   computation diverges or does not converge.
///
/// # Complexity
///
/// The cost of one shortest-distance computation plus a pass over the arcs;
/// label pushing adds `O(L (V + E))` for the prefix computation, with `L` the
/// longest output prefix.
pub fn push<W, F, M>(fst: &F, config: PushConfig) -> Result<M>
where
    W: DivisibleSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        let mut result: M = push_weights_impl(fst, &config)?;
        if config.push_labels {
            result = push_labels(&result)?;
        }
        if config.remove_epsilon {
            result = remove_epsilons(&result)?;
        }
        Ok(result)
    })();
    crate::utils::with_symbols(fst, result)
}

/// Pushes weights toward the start state with the default configuration.
///
/// The result has the input's states (plus a new start state when arcs enter
/// the start state) and the same weighted relation; the weights leaving every
/// state other than the start state sum to one.
///
/// # Errors
///
/// As for [`push`].
pub fn push_weights<W, F, M>(fst: &F) -> Result<M>
where
    W: DivisibleSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    push(fst, PushConfig::default())
}

fn push_weights_impl<W, F, M>(fst: &F, config: &PushConfig) -> Result<M>
where
    W: DivisibleSemiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    if !W::properties().commutative {
        return Err(Error::SemiringRequirement {
            algorithm: "push",
            requirement: "commutative",
        });
    }
    let Some(start) = fst.start() else {
        return Ok(M::default());
    };
    let to_initial = config.push_to_initial;
    let options = ShortestDistanceOptions {
        direction: if to_initial {
            Direction::Reverse
        } else {
            Direction::Forward
        },
        delta: config.delta,
        max_relaxations: Some(
            config
                .max_iterations
                .saturating_mul(fst.num_states().max(1)),
        ),
        ..ShortestDistanceOptions::default()
    };
    let v = shortest_distance_with(fst, &options)?;
    let acc = accessible(fst);
    let coacc = coaccessible(fst);
    let live = |q: usize| acc[q] && coacc[q];
    for (q, vq) in v.iter().enumerate() {
        if live(q) && Semiring::is_zero(vq) {
            return Err(Error::Precondition {
                algorithm: "push",
                message: format!(
                    "state {q} lies on an accepting path but its path sums cancel to zero; \
                     weight pushing needs non-zero potentials (a zero-sum-free semiring)"
                ),
            });
        }
    }
    // toward the initial state a weight is the potential of its source
    // times the pushed weight (left division); toward the final states the
    // pushed weight times the potential of its target (right division)
    let divide = |a: &W, b: &W, at: usize, side: crate::semiring::DivideType| {
        a.divide(b, side)?.ok_or_else(|| Error::Precondition {
            algorithm: "push",
            message: format!("the potential of state {at} does not divide its weights"),
        })
    };

    let n = fst.num_states();
    let mut result = M::default();
    for _ in 0..n {
        result.add_state();
    }
    for p in 0..n {
        let ps = p as StateId;
        if !live(p) {
            continue;
        }
        if let Some(f) = fst.final_weight(ps) {
            let fw = if to_initial {
                divide(f, &v[p], p, crate::semiring::DivideType::Left)?
            } else {
                v[p].times(f)
            };
            result.set_final(ps, fw);
        }
        for a in fst.arcs(ps) {
            let q = a.nextstate as usize;
            if !live(q) {
                continue;
            }
            let w = if to_initial {
                divide(
                    &a.weight.times(&v[q]),
                    &v[p],
                    p,
                    crate::semiring::DivideType::Left,
                )?
            } else {
                divide(
                    &v[p].times(&a.weight),
                    &v[q],
                    q,
                    crate::semiring::DivideType::Right,
                )?
            };
            result.add_arc(ps, Arc::new(a.ilabel, a.olabel, w, a.nextstate));
        }
    }
    // the start weight: V(s) toward the start state; toward the final
    // states d(s) is one, so nothing is left over.
    let total = if to_initial {
        v[start as usize].clone()
    } else {
        W::one()
    };
    place_start_weight(&mut result, start, total);
    Ok(result)
}

/// Makes `start` the start state of `result` and multiplies `weight` into
/// every path from it: on its arcs and final weight when no arc enters it,
/// otherwise on an epsilon arc from a new start state.
pub(crate) fn place_start_weight<W: Semiring, M: MutableFst<W>>(
    result: &mut M,
    start: StateId,
    weight: W,
) {
    result.set_start(start);
    if weight == W::one() {
        return;
    }
    let entered = result
        .states()
        .any(|q| result.arcs(q).any(|a| a.nextstate == start));
    if entered {
        let s = result.add_state();
        result.add_arc(s, Arc::new(0, 0, weight, start));
        result.set_start(s);
        return;
    }
    let arcs: Vec<Arc<W>> = result.arcs(start).collect();
    result.delete_arcs(start);
    for a in arcs {
        result.add_arc(
            start,
            Arc::new(a.ilabel, a.olabel, weight.times(&a.weight), a.nextstate),
        );
    }
    if let Some(f) = result.final_weight(start).cloned() {
        result.set_final(start, weight.times(&f));
    }
}

/// Pushes output labels toward the start state.
///
/// With `P(q)` the longest common prefix of the output strings of the
/// accepting paths from `q`, the arc `p -a:o/w-> q` emits the string
/// `P(p)^{-1} o P(q)`; when that string has more than one symbol the arc
/// becomes a chain whose first arc reads `a` with weight `w` and whose other
/// arcs read epsilon with weight one; when it is empty the arc emits epsilon.
/// The start state emits `P(s)` before anything else (on its own arcs when
/// no arc enters it, otherwise on a chain from a new start state). States
/// not on an accepting path are dropped with their arcs. The weighted
/// relation is unchanged.
///
/// # Semiring requirements
///
/// None.
///
/// # Complexity
///
/// The prefixes are computed by relaxation from the final states: each
/// relaxation shortens a prefix or sets it for the first time, so there are
/// at most `L (V + 1)` rounds over the arcs, with `L` the longest prefix set.
///
/// # Errors
///
/// None; the `Result` is kept for uniformity with [`push`].
pub fn push_labels<W, F, M>(fst: &F) -> Result<M>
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
        let n = fst.num_states();
        let acc = accessible(fst);
        let coacc = coaccessible(fst);
        let live = |q: usize| acc[q] && coacc[q];

        // prefixes by relaxation from the final states (none = not yet set)
        let mut prefix: Vec<Option<Vec<Label>>> = vec![None; n];
        for (q, pq) in prefix.iter_mut().enumerate() {
            if live(q) && fst.final_weight(q as StateId).is_some() {
                *pq = Some(Vec::new());
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for p in 0..n {
                if !live(p) {
                    continue;
                }
                for a in fst.arcs(p as StateId) {
                    let q = a.nextstate as usize;
                    let Some(pq) = prefix[q].clone() else {
                        continue;
                    };
                    let mut cand = Vec::with_capacity(pq.len() + 1);
                    if a.olabel != 0 {
                        cand.push(a.olabel);
                    }
                    cand.extend(pq);
                    let next = match &prefix[p] {
                        None => cand,
                        Some(cur) => {
                            let k = cur.iter().zip(&cand).take_while(|(x, y)| x == y).count();
                            cur[..k].to_vec()
                        }
                    };
                    if prefix[p].as_ref() != Some(&next) {
                        prefix[p] = Some(next);
                        changed = true;
                    }
                }
            }
        }

        for _ in 0..n {
            result.add_state();
        }
        let pre = |q: usize| prefix[q].as_deref().unwrap_or(&[]);
        let entered =
            (0..n).any(|p| live(p) && fst.arcs(p as StateId).any(|a| a.nextstate == start));
        let start_prefix = pre(start as usize).to_vec();
        for p in 0..n {
            if !live(p) {
                continue;
            }
            let ps = p as StateId;
            // a final state has an empty prefix, so its final weight needs no
            // output and the start's prefix is empty when the start is final.
            if let Some(f) = fst.final_weight(ps) {
                result.set_final(ps, f.clone());
            }
            for a in fst.arcs(ps) {
                let q = a.nextstate as usize;
                if !live(q) {
                    continue;
                }
                // the emitted string P(p)^{-1} o P(q), after P(s) at an unentered start
                let mut out: Vec<Label> = Vec::new();
                if p == start as usize && !entered {
                    out.extend_from_slice(&start_prefix);
                }
                let mut full: Vec<Label> = Vec::new();
                if a.olabel != 0 {
                    full.push(a.olabel);
                }
                full.extend_from_slice(pre(q));
                let k = pre(p).len();
                debug_assert!(full.starts_with(pre(p)));
                out.extend_from_slice(&full[k..]);
                emit_chain(
                    &mut result,
                    ps,
                    a.ilabel,
                    &out,
                    a.weight.clone(),
                    a.nextstate,
                );
            }
        }
        if entered && !start_prefix.is_empty() {
            let s = result.add_state();
            emit_chain(&mut result, s, 0, &start_prefix, W::one(), start);
            result.set_start(s);
        } else {
            result.set_start(start);
        }
        Ok(result)
    })();
    crate::utils::with_symbols(fst, result)
}

/// Adds a chain of arcs from `from` to `to` that reads `ilabel` and emits
/// `out`: the first arc carries the input label and the weight.
fn emit_chain<W: Semiring, M: MutableFst<W>>(
    result: &mut M,
    from: StateId,
    ilabel: Label,
    out: &[Label],
    weight: W,
    to: StateId,
) {
    if out.len() <= 1 {
        let o = out.first().copied().unwrap_or(0);
        result.add_arc(from, Arc::new(ilabel, o, weight, to));
        return;
    }
    let mut cur = from;
    for (i, &o) in out.iter().enumerate() {
        let (il, w) = if i == 0 {
            (ilabel, weight.clone())
        } else {
            (0, W::one())
        };
        let next = if i + 1 == out.len() {
            to
        } else {
            result.add_state()
        };
        result.add_arc(cur, Arc::new(il, o, w, next));
        cur = next;
    }
}

/// Topological order of an acyclic machine (kept for the unit tests).
#[cfg(test)]
fn topological_sort<W, F>(fst: &F) -> Result<Vec<StateId>>
where
    W: Semiring,
    F: Fst<W>,
{
    crate::algorithms::structure::topological_order(fst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_push_weights_simple() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::new(2.0));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(3.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(4.0), s2));

        let pushed: VectorFst<TropicalWeight> = push_weights(&fst).unwrap();

        // Should preserve structure
        assert_eq!(pushed.num_states(), fst.num_states());
        assert!(pushed.start().is_some());
    }

    #[test]
    fn test_push_config() {
        let config = PushConfig {
            push_to_initial: false,
            max_iterations: 500,
            delta: 1e-8,
            remove_epsilon: true,
            push_labels: true,
        };

        assert!(!config.push_to_initial);
        assert_eq!(config.max_iterations, 500);
        assert_eq!(config.delta, 1e-8);
        assert!(config.remove_epsilon);
        assert!(config.push_labels);
    }

    #[test]
    fn test_push_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        let pushed: VectorFst<TropicalWeight> = push_weights(&fst).unwrap();
        assert_eq!(pushed.num_states(), 0);
    }

    #[test]
    fn test_push_single_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::new(5.0));

        let pushed: VectorFst<TropicalWeight> = push_weights(&fst).unwrap();
        assert_eq!(pushed.num_states(), 1);
        assert!(pushed.is_final(s0));
    }

    #[test]
    fn test_push_with_config() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));

        let config = PushConfig {
            push_to_initial: true,
            ..Default::default()
        };

        let pushed: VectorFst<TropicalWeight> = push(&fst, config).unwrap();
        assert_eq!(pushed.num_states(), fst.num_states());
    }

    #[test]
    fn test_push_labels_simple() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(100, 200, TropicalWeight::one(), s1));

        let pushed: VectorFst<TropicalWeight> = push_labels(&fst).unwrap();
        assert_eq!(pushed.num_states(), fst.num_states());
        assert_eq!(pushed.num_arcs_total(), fst.num_arcs_total());
    }

    #[test]
    fn test_topological_sort_acyclic() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));

        let topo = topological_sort(&fst).unwrap();
        assert_eq!(topo.len(), 3);

        // Verify topological order
        let pos: std::collections::HashMap<_, _> =
            topo.iter().enumerate().map(|(i, &s)| (s, i)).collect();

        // s0 should come before s1, s1 before s2
        assert!(pos[&s0] < pos[&s1]);
        assert!(pos[&s1] < pos[&s2]);
    }

    #[test]
    fn test_backward_push() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::new(3.0));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2));

        let config = PushConfig {
            push_to_initial: false,
            ..Default::default()
        };

        let pushed: VectorFst<TropicalWeight> = push(&fst, config).unwrap();
        assert_eq!(pushed.num_states(), fst.num_states());
    }

    #[test]
    fn test_epsilon_removal() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(0, 0, TropicalWeight::one(), s1)); // epsilon
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1)); // non-epsilon

        let config = PushConfig {
            remove_epsilon: true,
            ..Default::default()
        };

        let pushed: VectorFst<TropicalWeight> = push(&fst, config).unwrap();

        // Should have removed epsilon arc
        let arcs: Vec<_> = pushed.arcs(s0).collect();
        assert!(arcs.iter().all(|a| a.ilabel != 0 || a.olabel != 0));
    }

    #[test]
    fn test_full_push_pipeline() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::new(1.0));
        fst.add_arc(s0, Arc::new(0, 0, TropicalWeight::new(0.5), s1)); // epsilon
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(3.0), s2));

        let config = PushConfig {
            push_to_initial: true,
            push_labels: true,
            remove_epsilon: true,
            ..Default::default()
        };

        let result: VectorFst<TropicalWeight> = push(&fst, config).unwrap();
        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }
}
