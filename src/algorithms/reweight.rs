//! FST reweighting using potential functions.
//!
//! Redistributes weights in an FST according to a potential function on states
//! while maintaining path equivalence. This is the core operation underlying
//! weight pushing algorithms.
//!
//! Given potentials $`V[s]`$ for each state $`s`$, reweighting applies:
//! - **Arc weight:** $`w'(e) = V[p(e)]^{-1} \otimes w(e) \otimes V[n(e)]`$
//! - **Final weight:** $`\rho'[s] = V[s]^{-1} \otimes \rho[s]`$
//!
//! where $`p(e)`$ is the source state and $`n(e)`$ is the destination state of arc $`e`$.
//!
//! and the start state's potential is multiplied back into every path from
//! the start state (on its arcs and final weight when no arc enters it,
//! otherwise on an epsilon arc from a new start state), as OpenFst's
//! `Reweight` does. So every accepting path keeps its weight, whatever the
//! potentials, provided every potential on an accepting path is non-zero.
//! Pushing toward the final states uses
//! $`w'(e) = V[p(e)] \otimes w(e) \otimes V[n(e)]^{-1}`$ and
//! $`\rho'[s] = V[s] \otimes \rho[s]`$, with the start's potential divided
//! back out.
//!
//! # Complexity
//!
//! - **Time:** $`O(|V| + |E|)`$ -- single pass over states and arcs
//! - **Space:** $`O(|V| + |E|)`$ for the output FST
//!
//! # References
//!
//! - Mehryar Mohri and Michael Riley. 2001. A weight pushing algorithm for large
//!   vocabulary speech recognition. In *Proceedings of Eurospeech 2001*, 1603-1606.
//! - Mehryar Mohri. 2009. Weighted automata algorithms. In *Handbook of Weighted
//!   Automata*, Manfred Droste, Werner Kuich, and Heiko Vogler (Eds.). Springer,
//!   Berlin, Heidelberg, 213-254. DOI: <https://doi.org/10.1007/978-3-642-01492-5_6>
//!
//! # Examples
//!
//! ## Basic Reweighting
//!
//! ```rust
//! use arcweight::prelude::*;
//!
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let s0 = fst.add_state();
//! let s1 = fst.add_state();
//! let s2 = fst.add_state();
//! fst.set_start(s0);
//! fst.set_final(s2, TropicalWeight::new(1.0));
//! fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));
//! fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(3.0), s2));
//!
//! // Identity potentials (ones in tropical semiring)
//! let potentials = vec![TropicalWeight::one(); fst.num_states()];
//!
//! let reweighted = reweight(&fst, &potentials, ReweightType::ToInitial)?;
//!
//! // FST structure preserved, weights redistributed
//! assert_eq!(reweighted.num_states(), fst.num_states());
//! # Ok::<(), arcweight::Error>(())
//! ```

use crate::arc::Arc;
use crate::fst::{Fst, MutableFst, StateId, VectorFst};
use crate::semiring::{DivideType, DivisibleSemiring, Semiring};
use crate::{Error, Result};

/// Specifies the direction of reweighting.
///
/// The direction affects how potentials are applied to maintain path equivalence.
///
/// # Variants
///
/// - [`ToInitial`](Self::ToInitial) - Push weights toward the initial state
/// - [`ToFinal`](Self::ToFinal) - Push weights toward final states
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReweightType {
    /// Reweight toward the initial state (backward pushing).
    ///
    /// Applies the formula:
    /// - Arc: $`w'(e) = V[p(e)]^{-1} \otimes w(e) \otimes V[n(e)]`$
    /// - Final: $`\rho'[s] = V[s]^{-1} \otimes \rho[s]`$
    ToInitial,

    /// Reweight toward final states (forward pushing).
    ///
    /// Applies the formula:
    /// - Arc: $`w'(e) = V[n(e)]^{-1} \otimes w(e) \otimes V[p(e)]`$
    /// - Final: $`\rho'[s] = V[s] \otimes \rho[s]`$
    ToFinal,
}

/// Reweights an FST using a potential function on states.
///
/// Given potentials $`V[s]`$ for each state $`s`$, reweights arcs and final
/// weights to maintain path equivalence while redistributing weight
/// according to the potential function. This is the core operation for
/// weight pushing algorithms.
///
/// # Arguments
///
/// * `fst` - The input FST to reweight
/// * `potentials` - Potential values for each state; length must equal `fst.num_states()`
/// * `reweight_type` - Direction of reweighting (toward initial or final states)
///
/// # Type Parameters
///
/// * `W` - Weight type implementing [`Semiring`] and [`DivisibleSemiring`]
/// * `F` - Input FST type implementing [`Fst<W>`]
///
/// # Returns
///
/// A new [`VectorFst<W>`] with reweighted arcs and final weights.
///
/// # Errors
///
/// - [`Error::InvalidOperation`] if the potentials vector length differs
///   from the number of states, or a weight is not divisible by a potential.
/// - [`Error::SemiringRequirement`] for a non-commutative semiring: the
///   division of [`DivisibleSemiring`] is on the right, and the formulas need
///   it on both sides.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
///
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// fst.set_start(s0);
/// fst.set_final(s1, TropicalWeight::new(2.0));
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(3.0), s1));
///
/// // Identity potentials
/// let potentials = vec![TropicalWeight::one(); fst.num_states()];
///
/// let reweighted = reweight(&fst, &potentials, ReweightType::ToInitial)?;
///
/// assert_eq!(reweighted.num_states(), fst.num_states());
/// # Ok::<(), arcweight::Error>(())
/// ```
///
/// # References
///
/// - Mehryar Mohri and Michael Riley. 2001. A weight pushing algorithm for large
///   vocabulary speech recognition. In *Proceedings of Eurospeech 2001*, 1603-1606.
///
/// [`Semiring`]: crate::semiring::Semiring
/// [`DivisibleSemiring`]: crate::semiring::DivisibleSemiring
/// [`VectorFst<W>`]: crate::fst::VectorFst
pub fn reweight<W, F>(
    fst: &F,
    potentials: &[W],
    reweight_type: ReweightType,
) -> Result<VectorFst<W>>
where
    W: Semiring + DivisibleSemiring,
    F: Fst<W>,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<VectorFst<W>> {
        if potentials.len() != fst.num_states() {
            return Err(Error::InvalidOperation(format!(
                "Potentials length {} doesn't match FST states {}",
                potentials.len(),
                fst.num_states()
            )));
        }
        if !W::properties().commutative {
            return Err(Error::SemiringRequirement {
                algorithm: "reweight",
                requirement: "commutative",
            });
        }
        // toward the initial state the potential of the source is divided
        // out on the left, toward the final states that of the target on the
        // right (the semiring is commutative, so the sides agree)
        let divide = |a: &W, b: &W, at: StateId, side: DivideType| {
            a.divide(b, side)?.ok_or_else(|| {
                Error::InvalidOperation(format!("Cannot divide by the potential of state {at}"))
            })
        };
        let to_initial = reweight_type == ReweightType::ToInitial;
        let mut result = VectorFst::<W>::new();
        for _ in 0..fst.num_states() {
            result.add_state();
        }
        for p in fst.states() {
            let vp = &potentials[p as usize];
            let zero_p = Semiring::is_zero(vp);
            // as OpenFst: a state of potential zero keeps its weights
            if let Some(f) = fst.final_weight(p) {
                let fw = if zero_p {
                    f.clone()
                } else if to_initial {
                    divide(f, vp, p, DivideType::Left)?
                } else {
                    vp.times(f)
                };
                result.set_final(p, fw);
            }
            for arc in fst.arcs(p) {
                let vq = &potentials[arc.nextstate as usize];
                let w = if zero_p || Semiring::is_zero(vq) {
                    arc.weight.clone()
                } else if to_initial {
                    divide(&arc.weight.times(vq), vp, p, DivideType::Left)?
                } else {
                    divide(&vp.times(&arc.weight), vq, arc.nextstate, DivideType::Right)?
                };
                result.add_arc(p, Arc::new(arc.ilabel, arc.olabel, w, arc.nextstate));
            }
        }
        if let Some(start) = fst.start() {
            let vs = &potentials[start as usize];
            let w = if Semiring::is_zero(vs) {
                W::one()
            } else if to_initial {
                vs.clone()
            } else {
                // the start weight λ with λ ⊗ V(s) = 1
                divide(&W::one(), vs, start, DivideType::Right)?
            };
            crate::algorithms::push::place_start_weight(&mut result, start, w);
        }
        Ok(result)
    })();
    crate::utils::with_symbols(fst, result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_reweight_identity_potentials() {
        // Identity potentials should leave FST unchanged
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::new(1.0));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));

        let potentials = vec![TropicalWeight::one(); fst.num_states()];

        let result = reweight(&fst, &potentials, ReweightType::ToInitial).unwrap();

        assert_eq!(result.num_states(), 2);
        assert_eq!(result.start(), Some(0));
        assert_eq!(result.final_weight(1), Some(&TropicalWeight::new(1.0)));

        let arcs: Vec<_> = result.arcs(0).collect();
        assert_eq!(arcs.len(), 1);
        assert_eq!(arcs[0].weight, TropicalWeight::new(2.0));
    }

    #[test]
    fn test_reweight_to_initial_simple() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::new(5.0));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(3.0), s1));

        let potentials = vec![TropicalWeight::new(0.0), TropicalWeight::new(2.0)];

        let result = reweight(&fst, &potentials, ReweightType::ToInitial).unwrap();

        assert_eq!(result.num_states(), 2);
        assert_eq!(result.start(), Some(0));

        // Check that structure is preserved
        let arcs: Vec<_> = result.arcs(0).collect();
        assert_eq!(arcs.len(), 1);
        assert_eq!(arcs[0].ilabel, 1);
        assert_eq!(arcs[0].olabel, 1);
        assert_eq!(arcs[0].nextstate, 1);
    }

    #[test]
    fn test_reweight_to_final_simple() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::new(5.0));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(3.0), s1));

        let potentials = vec![TropicalWeight::new(1.0), TropicalWeight::new(0.0)];

        let result = reweight(&fst, &potentials, ReweightType::ToFinal).unwrap();

        assert_eq!(result.num_states(), 2);
        assert_eq!(result.start(), Some(0));

        // Check structure preservation
        let arcs: Vec<_> = result.arcs(0).collect();
        assert_eq!(arcs.len(), 1);
    }

    #[test]
    fn test_reweight_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        let potentials = vec![];

        let result = reweight(&fst, &potentials, ReweightType::ToInitial).unwrap();

        assert_eq!(result.num_states(), 0);
        assert_eq!(result.start(), None);
    }

    #[test]
    fn test_reweight_single_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::new(3.0));

        let potentials = vec![TropicalWeight::new(1.0)];

        let result = reweight(&fst, &potentials, ReweightType::ToInitial).unwrap();

        assert_eq!(result.num_states(), 1);
        assert_eq!(result.start(), Some(0));
        assert!(result.final_weight(0).is_some());
    }

    #[test]
    fn test_reweight_multiple_arcs() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::new(1.0));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(3.0), s2));
        fst.add_arc(s1, Arc::new(3, 3, TropicalWeight::new(4.0), s2));

        let potentials = vec![
            TropicalWeight::new(0.0),
            TropicalWeight::new(1.0),
            TropicalWeight::new(2.0),
        ];

        let result = reweight(&fst, &potentials, ReweightType::ToInitial).unwrap();

        assert_eq!(result.num_states(), 3);
        let arcs_s0: Vec<_> = result.arcs(0).collect();
        assert_eq!(arcs_s0.len(), 2);
        let arcs_s1: Vec<_> = result.arcs(1).collect();
        assert_eq!(arcs_s1.len(), 1);
    }

    #[test]
    fn test_reweight_preserves_labels() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(5, 10, TropicalWeight::new(1.0), s1));

        let potentials = vec![TropicalWeight::new(0.5), TropicalWeight::new(0.3)];

        let result = reweight(&fst, &potentials, ReweightType::ToInitial).unwrap();

        let arcs: Vec<_> = result.arcs(0).collect();
        assert_eq!(arcs[0].ilabel, 5);
        assert_eq!(arcs[0].olabel, 10);
        assert_eq!(arcs[0].nextstate, 1);
    }

    #[test]
    fn test_reweight_invalid_potentials_length() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        fst.add_state();
        fst.add_state();

        let potentials = vec![TropicalWeight::new(1.0)]; // Wrong length

        let result = reweight(&fst, &potentials, ReweightType::ToInitial);
        assert!(result.is_err());
    }

    #[test]
    fn test_reweight_with_log_weight() {
        let mut fst = VectorFst::<LogWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, LogWeight::new(1.0));
        fst.add_arc(s0, Arc::new(1, 1, LogWeight::new(2.0), s1));

        let potentials = vec![LogWeight::one(); fst.num_states()];

        let result = reweight(&fst, &potentials, ReweightType::ToInitial).unwrap();

        assert_eq!(result.num_states(), 2);
        assert_eq!(result.start(), Some(0));
    }

    #[test]
    fn test_reweight_preserves_structure() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s3, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));
        fst.add_arc(s2, Arc::new(3, 3, TropicalWeight::new(3.0), s3));

        let potentials = vec![
            TropicalWeight::new(0.0),
            TropicalWeight::new(0.5),
            TropicalWeight::new(1.0),
            TropicalWeight::new(1.5),
        ];

        let result = reweight(&fst, &potentials, ReweightType::ToFinal).unwrap();

        // Verify structure preserved
        assert_eq!(result.num_states(), 4);
        assert_eq!(result.arcs(0).count(), 1);
        assert_eq!(result.arcs(1).count(), 1);
        assert_eq!(result.arcs(2).count(), 1);
        assert_eq!(result.arcs(3).count(), 0);
    }

    #[test]
    fn test_reweight_no_final_states() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));

        let potentials = vec![TropicalWeight::one(); fst.num_states()];

        let result = reweight(&fst, &potentials, ReweightType::ToInitial).unwrap();

        assert_eq!(result.num_states(), 2);
        assert!(result.final_weight(0).is_none());
        assert!(result.final_weight(1).is_none());
    }

    #[test]
    fn test_reweight_cyclic_fst() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s0)); // Cycle

        let potentials = vec![TropicalWeight::new(0.5), TropicalWeight::new(1.5)];

        let result = reweight(&fst, &potentials, ReweightType::ToInitial).unwrap();

        // an arc enters the start state, so the start potential 0.5 goes on an
        // epsilon arc from a new start state 2 (as OpenFst). Then
        // w'(0->1) = 1 + 1.5 - 0.5 = 2, w'(1->0) = 2 + 0.5 - 1.5 = 1,
        // rho'(1) = 0 - 1.5 = -1.5: the path 0->1 keeps 0.5 + 2 - 1.5 = 1 and
        // the cycle keeps 2 + 1 = 3, as in the input.
        assert_eq!(result.num_states(), 3);
        assert_eq!(result.start(), Some(2));
        let e: Vec<_> = result.arcs(2).collect();
        assert_eq!(
            (e.len(), e[0].nextstate, e[0].weight),
            (1, 0, TropicalWeight::new(0.5))
        );
        assert_eq!(
            result.arcs(0).next().unwrap().weight,
            TropicalWeight::new(2.0)
        );
        assert_eq!(
            result.arcs(1).next().unwrap().weight,
            TropicalWeight::new(1.0)
        );
        assert_eq!(result.final_weight(1), Some(&TropicalWeight::new(-1.5)));
    }
}
