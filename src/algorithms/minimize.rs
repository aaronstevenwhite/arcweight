//! State minimization for weighted finite-state transducers.
//!
//! This module implements FST minimization using Brzozowski's double-reversal algorithm,
//! producing the unique canonical minimal automaton for a given weighted language.
//!
//! # Overview
//!
//! Minimization finds the smallest FST that recognizes the same weighted language:
//!
//! ```text
//! minimize(A) = A_min where |Q_min| is minimal and L(A_min) = L(A)
//! ```
//!
//! # Complexity
//!
//! | Case | Time | Space |
//! |------|------|-------|
//! | Worst | $`O(2^V)`$ | $`O(2^V)`$ |
//! | Typical | $`O(V + E)`$ | $`O(V + E)`$ |
//!
//! The exponential case occurs when reversal creates extensive nondeterminism,
//! which is rare for FSTs from practical applications.
//!
//! # Algorithm
//!
//! Brzozowski's minimization (1962):
//!
//! ```text
//! minimize(A) = det(rev(det(rev(A))))
//! ```
//!
//! 1. **Remove epsilons**
//! 2. **Reverse:** reverse all arcs; the final states, with their final
//!    weights, become the initial states with initial weights
//! 3. **Determinize** from that weighted initial subset
//! 4. **Reverse** again, the determinized machine's initial weight becoming a
//!    final weight
//! 5. **Determinize** from the weighted subset of its initial states
//! 6. **Connect:** Remove unreachable and non-coaccessible states
//!
//! Determinizing a reversed machine merges the states with the same
//! reversed future, so the second determinization gives the minimal
//! deterministic machine (Bonchi et al. 2014 prove it for weighted
//! automata over a field, where the result is minimal; over the tropical
//! and log semirings the weighted subset construction plays the same role
//! where it terminates). The determinizations start from the subset of all
//! initial states, not from a new state with epsilon arcs to them, so the
//! start subset can recur and the start state is merged with a state it is
//! equivalent to. Subsets are identified after rounding their weights to a
//! grid of step $`10^{-6}`$ ([`Semiring::quantize`](crate::semiring::Semiring::quantize)),
//! the tolerance [`minimize_hopcroft`] uses, so that the two minimizations
//! agree on which weights are equal.
//!
//! # Alternative: Hopcroft's Algorithm
//!
//! For guaranteed $`O(n \log n)`$ performance, see [`minimize_hopcroft`].
//! Brzozowski's algorithm is often faster in practice but has worse worst-case
//! complexity.
//!
//! # Applications
//!
//! - **Memory optimization:** Reduce FST size before deployment
//! - **Compilation:** Final optimization step in FST construction
//! - **Composition:** Smaller FSTs compose more efficiently
//! - **Comparison:** Minimal FSTs enable canonical comparison
//!
//! # Example
//!
//! ```rust
//! use arcweight::prelude::*;
//!
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let s0 = fst.add_state();
//! let s1 = fst.add_state();
//! let s2 = fst.add_state();
//! fst.set_start(s0);
//! fst.set_final(s2, TropicalWeight::one());
//! fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
//! fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));
//!
//! let minimized: VectorFst<TropicalWeight> = minimize(&fst)?;
//! println!("Reduced from {} to {} states", fst.num_states(), minimized.num_states());
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! # References
//!
//! \[1\] Brzozowski, J. A. 1962. Canonical regular expressions and minimal state
//!     graphs for definite events. In *Proceedings of the Symposium on Mathematical
//!     Theory of Automata*, Vol. 12. Polytechnic Press, Brooklyn, NY, 529-561.
//!
//! \[2\] Mohri, M. 2009. Weighted automata algorithms. In *Handbook of Weighted
//!     Automata*, M. Droste, W. Kuich, and H. Vogler, Eds. Springer, 213-254.
//!     <https://doi.org/10.1007/978-3-642-01492-5_6>
//!
//! \[3\] Bonchi, F., Bonsangue, M. M., Hansen, H. H., Panangaden, P., Rutten, J. J. M. M.,
//!     and Silva, A. 2014. Algebra-coalgebra duality in Brzozowski's minimization
//!     algorithm. *ACM Transactions on Computational Logic* 15(1), 1-29.
//!     <https://doi.org/10.1145/2490818>
//!
//! \[4\] Watson, B. W. 1995. *Taxonomies and Toolkits of Regular Language Algorithms*.
//!     Ph.D. thesis, Eindhoven University of Technology.
//!
//! [`minimize_hopcroft`]: crate::algorithms::minimize_hopcroft()

use crate::Result;
use crate::algorithms::determinize::determinize_from;
use crate::algorithms::minimize_hopcroft::{MINIMIZE_DELTA, put_initial_weight};
use crate::algorithms::{connect, remove_epsilons};
use crate::arc::Arc;
use crate::fst::{Fst, MutableFst, StateId, VectorFst};
use crate::semiring::DivisibleSemiring;
use core::hash::Hash;

/// Minimize a deterministic FST to canonical minimal form
///
/// Reduces the FST to the minimum number of states while preserving the accepted
/// weighted language. Uses Brzozowski's algorithm which is guaranteed to produce
/// the unique canonical minimal FST for any regular language.
///
/// Requires [`DivisibleSemiring`] for weight normalization during internal determinization.
/// Works on both deterministic and nondeterministic FSTs (non-deterministic inputs are
/// determinized as part of the algorithm).
///
/// # Complexity
///
/// - **Time:** O(2^V) worst case, O(V + E) typical case
///   - V = number of states in input FST
///   - E = number of arcs in input FST
///   - Dominated by four determinization steps
///   - Worst case: exponential subset construction (rare in practice)
///   - Typical case: near-linear with sparse nondeterminism
/// - **Space:** O(2^V) for subset storage during determinization
///   - Temporary FSTs created at each step
///   - Peak memory: largest intermediate determinized FST
///
/// # Algorithm
///
/// Brzozowski's minimization (1962), $`\det(\mathrm{rev}(\det(\mathrm{rev}(A))))`$:
/// 1. **Remove epsilons**
/// 2. **Reverse:** reverse every arc; each final state, with its final weight,
///    becomes an initial state with that initial weight
/// 3. **Determinize** from the weighted subset of those initial states
/// 4. **Reverse** again: the determinized machine's initial weight (the
///    residual of normalizing its start subset) becomes a final weight
/// 5. **Determinize** from the weighted subset of the new initial states
/// 6. **Connect:** Remove unreachable and non-coaccessible states
///
/// The determinizations start from the subset of all initial states, as the
/// construction requires, so the start subset can recur: a minimal machine
/// that re-enters its start state (such as the one for $`a^*`$) is found.
/// The initial weight of the result is put into every path: on the arcs and
/// final weight of its start state, or, when an arc enters the start state,
/// on every final weight in a commutative semiring (and on an epsilon arc
/// from a new start state in another). Subsets are
/// identified after rounding their weights to a grid of step $`10^{-6}`$
/// ([`Semiring::quantize`](crate::semiring::Semiring::quantize)), as OpenFst's
/// determinization compares them within its delta and as
/// [`minimize_hopcroft`] compares weights, so that the two minimizations
/// return as many states.
///
/// # Performance Notes
///
/// - **Deterministic input:** Much faster when input is already deterministic
/// - **Size reduction:** Effectiveness depends on redundancy in original FST
/// - **Memory usage:** Creates four intermediate FSTs (reverse, det, reverse, det)
/// - **Alternative algorithms:** Direct minimization (Hopcroft, Moore) may be faster for special cases
/// - **Preprocessing:** Consider [`connect`] before minimization to remove dead states
/// - **Best for:** FSTs with significant redundancy (post-union, post-concatenation)
///
/// # Examples
///
/// ## Basic Minimization
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Create an FST with redundant states that accept "ab"
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// let s2 = fst.add_state();
/// let s3 = fst.add_state(); // Redundant state
/// let s4 = fst.add_state(); // Redundant state
///
/// fst.set_start(s0);
/// fst.set_final(s2, TropicalWeight::one());
/// fst.set_final(s4, TropicalWeight::one()); // Same language as s2
///
/// // Create redundant paths
/// fst.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::one(), s1));
/// fst.add_arc(s1, Arc::new('b' as u32, 'b' as u32, TropicalWeight::one(), s2));
///
/// // Redundant path with same language
/// fst.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::one(), s3));
/// fst.add_arc(s3, Arc::new('b' as u32, 'b' as u32, TropicalWeight::one(), s4));
///
/// // Minimize merges equivalent states
/// let minimized: VectorFst<TropicalWeight> = minimize(&fst)?;
///
/// println!("Original: {} states, Minimized: {} states",
///          fst.num_states(), minimized.num_states());
/// assert!(minimized.num_states() <= fst.num_states());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ## Optimization Pipeline
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Demonstrates a typical FST optimization pipeline with separate functions
/// // Note: No single semiring in ArcWeight implements all required traits simultaneously
///
/// // For DivisibleSemiring operations (determinization, minimization)
/// fn optimize_divisible_fst<W: DivisibleSemiring + std::hash::Hash + Eq + Ord + arcweight::semiring::Reversible<Reverse = W>>(
///     fst: &VectorFst<W>
/// ) -> Result<VectorFst<W>> {
///     let connected: VectorFst<W> = connect(fst)?;
///     // Note: remove_epsilons requires StarSemiring, skipped for DivisibleSemiring-only
///     let deterministic: VectorFst<W> = determinize(&connected)?;
///     minimize(&deterministic)
/// }
///
/// // For StarSemiring operations (closure, epsilon handling)
/// fn optimize_star_fst<W: StarSemiring + std::hash::Hash + Eq + Ord>(
///     fst: &VectorFst<W>
/// ) -> Result<VectorFst<W>> {
///     let connected: VectorFst<W> = connect(fst)?;
///     let no_eps: VectorFst<W> = remove_epsilons(&connected)?;
///     // Note: Cannot minimize star semirings without divisibility
///     Ok(no_eps)
/// }
///
/// // Example with TropicalWeight (DivisibleSemiring + Hash + Eq + Ord)
/// let mut tropical_fst = VectorFst::<TropicalWeight>::new();
/// let s0 = tropical_fst.add_state();
/// let s1 = tropical_fst.add_state();
/// tropical_fst.set_start(s0);
/// tropical_fst.set_final(s1, TropicalWeight::one());
/// tropical_fst.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::one(), s1));
///
/// let optimized_tropical = optimize_divisible_fst(&tropical_fst).unwrap();
/// assert!(optimized_tropical.num_states() > 0);
///
/// // Example with BooleanWeight (StarSemiring + Hash + Eq + Ord)
/// let mut boolean_fst = VectorFst::<BooleanWeight>::new();
/// let s0 = boolean_fst.add_state();
/// let s1 = boolean_fst.add_state();
/// boolean_fst.set_start(s0);
/// boolean_fst.set_final(s1, BooleanWeight::one());
/// boolean_fst.add_arc(s0, Arc::new('a' as u32, 'a' as u32, BooleanWeight::one(), s1));
///
/// let optimized_boolean = optimize_star_fst(&boolean_fst).unwrap();
/// assert!(optimized_boolean.num_states() > 0);
/// ```
///
/// ## Dictionary Optimization
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Simple dictionary FST minimization
/// let mut dict = VectorFst::<TropicalWeight>::new();
/// let s0 = dict.add_state();
/// let s1 = dict.add_state();
/// dict.set_start(s0);
/// dict.set_final(s1, TropicalWeight::one());
/// dict.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::one(), s1));
///
/// // Minimize the dictionary FST
/// let minimized: VectorFst<TropicalWeight> = minimize(&dict).unwrap();
/// println!("Original: {} states, Minimized: {} states",
///          dict.num_states(), minimized.num_states());
/// ```
///
/// # Errors
///
/// Returns [`Error::Algorithm`](crate::Error::Algorithm) if:
/// - The input FST is invalid, corrupted, or has no start state
/// - Memory allocation fails during any intermediate step
/// - The semiring doesn't support required division operations
/// - Reversal, determinization, or connection operations fail
/// - Intermediate FSTs become too large to process
///
/// # References
///
/// \[1\] Brzozowski, J. A. 1962. Canonical regular expressions and minimal state
///     graphs for definite events. *Mathematical Theory of Automata* 12, 529-561.
///
/// \[2\] Bonchi, F., Bonsangue, M. M., Hansen, H. H., Panangaden, P., Rutten, J. J. M. M.,
///     and Silva, A. 2014. Algebra-coalgebra duality in Brzozowski's minimization
///     algorithm. *ACM Transactions on Computational Logic* 15(1), 1-29.
///     <https://doi.org/10.1145/2490818>
///
/// \[3\] Mohri, M. 2009. Weighted automata algorithms. In *Handbook of Weighted
///     Automata*, Springer, 213-254. <https://doi.org/10.1007/978-3-642-01492-5_6>
///
/// # See Also
///
/// - [`minimize_hopcroft`] - $`O(n \log n)`$ alternative using partition refinement
/// - [`determinize`] - Core operation used internally (applied twice)
/// - [`reverse`] - Reversal operation used internally (applied twice)
/// - [`connect`] - Final cleanup step to remove unreachable states
/// - [`DivisibleSemiring`] - Required trait for weight normalization
/// - [`TropicalWeight`] - Compatible semiring for shortest-path problems
/// - [`LogWeight`] - Compatible semiring for probabilistic computations
/// - [`compose`] - Often benefits from minimization preprocessing
///
/// [`minimize_hopcroft`]: crate::algorithms::minimize_hopcroft()
/// [`determinize`]: crate::algorithms::determinize::determinize
/// [`reverse`]: fn@crate::algorithms::reverse
/// [`connect`]: fn@crate::algorithms::connect
/// [`compose`]: crate::algorithms::compose::compose
/// [`TropicalWeight`]: crate::semiring::TropicalWeight
/// [`LogWeight`]: crate::semiring::LogWeight
pub fn minimize<W, F, M>(fst: &F) -> Result<M>
where
    W: DivisibleSemiring + Hash + Eq + Ord + crate::semiring::Reversible<Reverse = W>,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    brzozowski(fst, determinize_from)
}

/// Options of [`minimize_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MinimizeOptions {
    /// Whether the two determinizations run as
    /// [`determinize_parallel`](crate::algorithms::parallel::determinize_parallel),
    /// which expands each breadth-first level of subsets on the rayon pool.
    /// The result is the machine [`minimize`] returns, state for state and
    /// weight for weight, for any number of threads. Default `false`.
    pub parallel: bool,
}

/// Minimizes `fst` as [`minimize`] does, under `options`.
///
/// Brzozowski's construction has six steps: remove epsilons, reverse,
/// determinize, reverse, determinize, and then a trim ([`connect`]). With
/// [`MinimizeOptions::parallel`], the two determinizations, which dominate
/// the cost, expand each breadth-first level of subsets in parallel; the
/// epsilon removal, the reversals, and the trim run on the calling
/// thread. Without the `parallel` feature the determinizations run
/// sequentially, with the same result.
///
/// # Semiring requirements
///
/// As for [`minimize`], and `Send + Sync` weights.
///
/// # Complexity
///
/// As for [`minimize`]; with `parallel`, the span of each determinization
/// is the number of its breadth-first levels times the largest expansion of
/// one subset.
///
/// # Errors
///
/// As for [`minimize`].
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::{minimize_with, MinimizeOptions};
///
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let (s0, s1, s2) = (fst.add_state(), fst.add_state(), fst.add_state());
/// fst.set_start(s0);
/// fst.set_final(s1, TropicalWeight::one());
/// fst.set_final(s2, TropicalWeight::one());
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
/// fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(1.0), s2));
///
/// let options = MinimizeOptions { parallel: true };
/// let parallel: VectorFst<TropicalWeight> = minimize_with(&fst, &options)?;
/// let sequential: VectorFst<TropicalWeight> = minimize(&fst)?;
/// // States 1 and 2 merge, in both forms.
/// assert_eq!(parallel.num_states(), 2);
/// for q in sequential.states() {
///     assert_eq!(parallel.final_weight(q), sequential.final_weight(q));
///     assert!(parallel.arcs(q).eq(sequential.arcs(q)));
/// }
/// # Ok::<(), arcweight::Error>(())
/// ```
pub fn minimize_with<W, F, M>(fst: &F, options: &MinimizeOptions) -> Result<M>
where
    W: DivisibleSemiring + Hash + Eq + Ord + crate::semiring::Reversible<Reverse = W> + Send + Sync,
    F: Fst<W>,
    M: MutableFst<W> + Default + Send + Sync,
{
    if options.parallel {
        brzozowski(fst, crate::algorithms::parallel::determinize_parallel_from)
    } else {
        minimize(fst)
    }
}

/// A determinization from a weighted initial subset with subsets
/// identified after quantizing by a delta: the machine and its initial
/// weight, or `None` when every initial weight is zero.
type DeterminizeFrom<W> =
    fn(&VectorFst<W>, Vec<(StateId, W)>, Option<f64>) -> Result<Option<(VectorFst<W>, W)>>;

/// Brzozowski's construction with `det` as the determinization.
fn brzozowski<W, F, M>(fst: &F, det: DeterminizeFrom<W>) -> Result<M>
where
    W: DivisibleSemiring + Hash + Eq + Ord + crate::semiring::Reversible<Reverse = W>,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        let delta = Some(MINIMIZE_DELTA);
        let a: VectorFst<W> = remove_epsilons(fst)?;
        let Some(start) = a.start() else {
            return Ok(M::default());
        };
        let (r1, i1) = reversed(&a, start, W::one());
        let Some((d1, l1)) = det(&r1, i1, delta)? else {
            return Ok(M::default());
        };
        let s1 = d1
            .start()
            .expect("a determinized machine has a start state");
        let (r2, i2) = reversed(&d1, s1, l1);
        let Some((mut d2, l2)) = det(&r2, i2, delta)? else {
            return Ok(M::default());
        };
        put_initial_weight(&mut d2, l2);
        connect(&d2)
    })();
    crate::utils::with_symbols(fst, result)
}

/// The reverse of `m` with the initial state `start` of initial weight
/// `weight`: every arc reversed, with its weight reversed; `start` the only
/// final state, with `weight` reversed as its final weight; and the
/// initial states of the reverse, each final state of `m` with its final
/// weight reversed. No state is added, so a determinization can start from
/// the subset of the initial states.
fn reversed<W>(m: &VectorFst<W>, start: StateId, weight: W) -> (VectorFst<W>, Vec<(StateId, W)>)
where
    W: crate::semiring::Reversible<Reverse = W>,
{
    let mut r = VectorFst::<W>::new();
    for _ in 0..m.num_states() {
        r.add_state();
    }
    let mut initial = Vec::new();
    for q in m.states() {
        if let Some(f) = m.final_weight(q) {
            initial.push((q, f.reverse()));
        }
        for a in m.arcs(q) {
            r.add_arc(
                a.nextstate,
                Arc::new(a.ilabel, a.olabel, a.weight.reverse(), q),
            );
        }
    }
    r.set_final(start, weight.reverse());
    (r, initial)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_minimize_simple_fst() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));

        let minimized: VectorFst<TropicalWeight> = minimize(&fst).unwrap();

        // Basic structure should be preserved
        assert!(minimized.start().is_some());
        assert!(minimized.num_states() > 0);
    }

    #[test]
    fn test_minimize_redundant_states() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state(); // Redundant final state

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());
        fst.set_final(s3, TropicalWeight::one()); // Same final weight

        // Two paths that should merge in minimization
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s3));

        let minimized: VectorFst<TropicalWeight> = minimize(&fst).unwrap();

        // Should successfully minimize (exact reduction depends on algorithm)
        assert!(minimized.start().is_some());
    }

    #[test]
    fn test_minimize_already_minimal() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

        let minimized: VectorFst<TropicalWeight> = minimize(&fst).unwrap();

        // Should successfully minimize
        assert!(minimized.start().is_some());
    }

    #[test]
    fn test_minimize_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        let minimized: VectorFst<TropicalWeight> = minimize(&fst).unwrap();

        assert_eq!(minimized.num_states(), 0);
        assert!(minimized.is_empty());
    }

    #[test]
    fn test_minimize_single_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::one());

        let minimized: VectorFst<TropicalWeight> = minimize(&fst).unwrap();

        // Minimization may change state count but should preserve structure
        assert!(minimized.num_states() > 0);
        assert!(minimized.start().is_some());
    }

    /// The machine of `1*` re-enters its start state: one state, where a
    /// determinization from a new start state keeps the start apart.
    #[test]
    fn a_minimal_machine_that_re_enters_its_start_state() {
        let mut f = VectorFst::<BooleanWeight>::new();
        let (p, q) = (f.add_state(), f.add_state());
        f.set_start(p);
        f.set_final(p, BooleanWeight::one());
        f.set_final(q, BooleanWeight::one());
        f.add_arc(p, Arc::new(1, 1, BooleanWeight::one(), q));
        f.add_arc(q, Arc::new(1, 1, BooleanWeight::one(), q));
        let m: VectorFst<BooleanWeight> = minimize(&f).unwrap();
        assert_eq!(m.num_states(), 1);
        let s = m.start().unwrap();
        assert!(m.final_weight(s).is_some());
        assert_eq!(m.arcs(s).map(|a| a.nextstate).collect::<Vec<_>>(), vec![s]);
    }

    /// The weighted machine of `(1/2)*` with final weight 3 at every state:
    /// one looping state carries the relation. Pushed, the start state has
    /// total weight 3 and an arc enters it, so the 3 goes on the final
    /// weight rather than on a new start state. Hopcroft's minimization
    /// gives the same machine.
    #[test]
    fn the_initial_weight_of_a_re_entered_start_state() {
        let w = TropicalWeight::new;
        let mut f = VectorFst::<TropicalWeight>::new();
        let (p, q) = (f.add_state(), f.add_state());
        f.set_start(p);
        f.set_final(p, w(3.0));
        f.set_final(q, w(3.0));
        f.add_arc(p, Arc::new(1, 1, w(2.0), q));
        f.add_arc(q, Arc::new(1, 1, w(2.0), q));
        let m: VectorFst<TropicalWeight> = minimize(&f).unwrap();
        let h: VectorFst<TropicalWeight> = crate::algorithms::minimize_hopcroft(&f).unwrap();
        for x in [&m, &h] {
            assert_eq!(x.num_states(), 1);
            let s = x.start().unwrap();
            assert_eq!(x.final_weight(s), Some(&w(3.0)));
            let a: Vec<_> = x.arcs(s).collect();
            assert_eq!(
                (a.len(), a[0].ilabel, a[0].weight, a[0].nextstate),
                (1, 1, w(2.0), s)
            );
        }
    }

    /// In a non-commutative semiring (Gallic weights over min, whose labels
    /// form strings) the minimal machine of `a^n ↦ (zx)^n z` is one state
    /// that re-enters itself with `z` as its final weight: `minimize`
    /// returns it with the relation kept for every `n`. The residual
    /// initial weight is one here, so no weight is moved across the cycle
    /// (`z (xz)^n` is the same string, formed differently).
    #[test]
    fn a_noncommutative_minimal_machine_re_enters_its_start() {
        use crate::semiring::gallic::{GallicWeight, MinGallic};
        type G = GallicWeight<TropicalWeight, MinGallic>;
        let g = |labels: &[Label], w: f32| G::from_labels(labels, TropicalWeight::new(w));
        assert!(!G::properties().commutative);
        let (z, x) = (7, 8);
        let mut f = VectorFst::<G>::new();
        let p = f.add_state();
        f.set_start(p);
        f.set_final(p, g(&[z], 1.0));
        f.add_arc(p, Arc::new(1, 1, g(&[z, x], 2.0), p));
        let m: VectorFst<G> = minimize(&f).unwrap();
        // the weight of the string 1^n: the sum over its paths, epsilon arcs
        // included, of the product along the path in order
        fn weight(m: &VectorFst<G>, n: usize) -> G {
            let mut total = G::zero();
            let mut stack = vec![(m.start().unwrap(), 0usize, G::one())];
            while let Some((q, read, w)) = stack.pop() {
                if read == n {
                    if let Some(fw) = m.final_weight(q) {
                        total = total.plus(&w.times(fw));
                    }
                }
                for a in m.arcs(q) {
                    match a.ilabel {
                        0 => stack.push((a.nextstate, read, w.times(&a.weight))),
                        _ if read < n => stack.push((a.nextstate, read + 1, w.times(&a.weight))),
                        _ => {}
                    }
                }
            }
            total
        }
        for n in 0..5 {
            let mut labels = Vec::new();
            for _ in 0..n {
                labels.extend([z, x]);
            }
            labels.push(z);
            let expected = g(&labels, 2.0 * n as f32 + 1.0);
            assert_eq!(weight(&f, n), expected, "n = {n}");
            assert_eq!(weight(&m, n), expected, "n = {n}: {m:?}");
        }
        assert_eq!(m.num_states(), 1);
        let s = m.start().unwrap();
        assert_eq!(m.final_weight(s), Some(&g(&[z], 1.0)));
        let a: Vec<_> = m.arcs(s).collect();
        assert_eq!((a.len(), a[0].nextstate), (1, s));
        assert_eq!(a[0].weight, g(&[z, x], 2.0));
    }
}
