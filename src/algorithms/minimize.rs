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
//! 1. **Reverse:** Swap initial/final states, reverse all arcs
//! 2. **Determinize:** Merge states with identical suffix languages
//! 3. **Reverse:** Swap initial/final states again
//! 4. **Determinize:** Merge states with identical prefix languages
//! 5. **Connect:** Remove unreachable and non-coaccessible states
//!
//! The key insight is that determinization of a reversed automaton merges
//! states that are equivalent with respect to suffix languages, and the
//! double application achieves canonical minimization.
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
//! \[3\] Watson, B. W. 1995. *Taxonomies and Toolkits of Regular Language Algorithms*.
//!     Ph.D. thesis, Eindhoven University of Technology.
//!
//! [`minimize_hopcroft`]: crate::algorithms::minimize_hopcroft()

use crate::Result;
use crate::algorithms::{connect, determinize, remove_epsilons, reverse};
use crate::fst::{Fst, MutableFst};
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
/// Brzozowski's minimization (1962):
/// 1. **Reverse:** Swap initial and final states, reverse all arcs
/// 2. **Determinize:** Merge states with identical suffixes
/// 3. **Reverse:** Swap initial and final states again
/// 4. **Determinize:** Merge states with identical prefixes
/// 5. **Connect:** Remove unreachable and non-coaccessible states
///
/// **Key insight:** Double reversal + determinization merges all equivalent states,
/// producing the unique minimal automaton.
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
/// \[2\] Mohri, M. 2009. Weighted automata algorithms. In *Handbook of Weighted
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
    brzozowski(fst, |m: &M| determinize(m))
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
/// Brzozowski's construction has six steps: reverse, remove epsilons,
/// determinize, reverse, remove epsilons, determinize, and then a trim
/// ([`connect`]). With [`MinimizeOptions::parallel`], the two
/// determinizations, which dominate the cost, expand each breadth-first
/// level of subsets in parallel; the reversals, the epsilon removals, and
/// the trim are linear in the size of their input and run on the calling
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
        brzozowski(fst, |m: &M| {
            crate::algorithms::parallel::determinize_parallel(m)
        })
    } else {
        minimize(fst)
    }
}

/// Brzozowski's construction with `det` as the determinization.
fn brzozowski<W, F, M>(fst: &F, det: impl Fn(&M) -> Result<M>) -> Result<M>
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
        // reversal adds a start state with epsilon arcs to the old final
        // states; determinization treats epsilon as a symbol, so those arcs are
        // removed before each determinization (Brzozowski's construction is on
        // epsilon-free reversed machines)
        let rev1: M = reverse(fst)?;
        let rev1: M = remove_epsilons(&rev1)?;
        let det1: M = det(&rev1)?;
        let rev2: M = reverse(&det1)?;
        let rev2: M = remove_epsilons(&rev2)?;
        let det2: M = det(&rev2)?;
        connect(&det2)
    })();
    crate::utils::with_symbols(fst, result)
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
}
