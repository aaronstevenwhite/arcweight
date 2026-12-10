//! Weighted determinization via subset construction.
//!
//! This module implements determinization of weighted finite-state transducers using
//! the weighted subset construction algorithm. Determinization ensures each state has
//! at most one outgoing arc per input label, enabling efficient $`O(|x|)`$ lookup.
//!
//! # Mathematical Definition
//!
//! A weighted automaton $`A = (Q, \Sigma, E, i, F, \lambda, \rho)`$ is deterministic if:
//! - There is exactly one initial state
//! - For each state $`q`$ and label $`a`$, at most one transition $`(q, a, w, q')`$ exists
//!
//! Determinization constructs an equivalent deterministic automaton by tracking
//! subsets of states with accumulated weights.
//!
//! # Complexity
//!
//! | Case | Time | Space |
//! |------|------|-------|
//! | Worst | $`O(2^V)`$ | $`O(2^V)`$ |
//! | Typical | $`O(V + E)`$ | $`O(V + E)`$ |
//!
//! The exponential worst case is rare in practice; most FSTs from speech/NLP
//! applications have polynomial blowup.
//!
//! # Semiring Requirements
//!
//! The weights form a [`DivisibleSemiring`] with left division and a total
//! order. Each subset is normalized by a residual, divided out of its weights
//! on the left (see [`determinize`] for the rule):
//!
//! | Semiring | Residual of a subset |
//! |----------|----------------------|
//! | [`TropicalWeight`], [`LogWeight`], [`ProbabilityWeight`], [`BooleanWeight`] | the sum of its weights |
//! | [`GallicWeight`] over a zero-sum-free semiring | the sum of its weights |
//! | [`RealWeight`] | its least non-zero weight |
//!
//! A residual that does not left-divide a weight of its subset is an error,
//! [`Error::Precondition`](crate::Error::Precondition).
//!
//! # Termination and the twins property
//!
//! The construction ends when the normalized subsets it reaches are finitely
//! many. Every acyclic machine meets this, and so does every machine over a
//! semiring with finitely many weights, such as the Boolean one. A cyclic
//! tropical machine meets it when it has the twins property \[1, 3\]: when two
//! states are reached by one input and each has a cycle reading one string,
//! the two cycles weigh the same. Without it (a state with a cycle reading
//! `a` at cost 1 and a state with one reading `a` at cost 2, both reached by
//! `a`) the residual weights of the subsets grow without bound, and
//! determinization does not end. The property is not tested first, and
//! epsilon removal can break it in a machine that had it.
//!
//! # Algorithm
//!
//! Weighted subset construction (Mohri, 1997):
//!
//! 1. **Initialize:** Create start subset $`\{(q_0, \bar{1})\}`$
//! 2. **Expand:** For each subset $`S`$:
//!    - Group arcs by $`(\text{ilabel}, \text{olabel})`$
//!    - For each label pair, compute destination subset
//!    - **Normalize:** Divide the weights on the left by the subset's residual
//!    - Create arc with the residual as its weight
//! 3. **Terminate:** When all subsets processed
//!
//! # Transducer Support
//!
//! Arcs are grouped by $`(\text{ilabel}, \text{olabel})`$ pairs, so a
//! transducer is determinized as an acceptor over label pairs. Its relation is
//! kept whether or not it is functional, and the result has at most one arc
//! per label pair at each state; it is deterministic on its input tape only
//! when no two arcs of a subset read one input label with different outputs.
//! To determinize a functional transducer on its input tape, carry its output
//! strings in [`GallicWeight`]s over left Gallic weights, whose residuals
//! always divide on a functional machine.
//!
//! # Example
//!
//! ```rust
//! use arcweight::prelude::*;
//!
//! // Nondeterministic FST
//! let mut nfst = VectorFst::<TropicalWeight>::new();
//! let s0 = nfst.add_state();
//! let s1 = nfst.add_state();
//! let s2 = nfst.add_state();
//! nfst.set_start(s0);
//! nfst.set_final(s1, TropicalWeight::one());
//! nfst.set_final(s2, TropicalWeight::one());
//!
//! // Two arcs with same input label (nondeterminism)
//! nfst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
//! nfst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.7), s2));
//!
//! // Determinize
//! let dfst: VectorFst<TropicalWeight> = determinize(&nfst)?;
//!
//! // Result has one arc per input label from each state
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! # References
//!
//! \[1\] Mohri, M. 1997. Finite-state transducers in language and speech processing.
//!     *Computational Linguistics* 23, 2 (June 1997), 269-311.
//!
//! \[2\] Mohri, M. 2009. Weighted automata algorithms. In *Handbook of Weighted
//!     Automata*, M. Droste, W. Kuich, and H. Vogler, Eds. Springer, 213-254.
//!     <https://doi.org/10.1007/978-3-642-01492-5_6>
//!
//! \[3\] Allauzen, C. and Mohri, M. 2003. Efficient algorithms for testing the twins
//!     property. *Journal of Automata, Languages and Combinatorics* 8, 2, 117-144.
//!
//! [`DivisibleSemiring`]: crate::semiring::DivisibleSemiring
//! [`TropicalWeight`]: crate::semiring::TropicalWeight
//! [`LogWeight`]: crate::semiring::LogWeight
//! [`ProbabilityWeight`]: crate::semiring::ProbabilityWeight
//! [`BooleanWeight`]: crate::semiring::BooleanWeight
//! [`RealWeight`]: crate::semiring::RealWeight
//! [`GallicWeight`]: crate::semiring::gallic::GallicWeight

use crate::arc::Arc;
use crate::fst::{Fst, Label, MutableFst, StateId};
use crate::semiring::{DivideType, DivisibleSemiring, Semiring};
use crate::{Error, Result};
use core::hash::Hash;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, VecDeque};

/// Weighted subset (determinization state)
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WeightedSubset<W: Semiring> {
    /// States with their weights
    states: BTreeMap<StateId, W>,
}

impl<W: Semiring> Eq for WeightedSubset<W> where W: Eq {}

impl<W: Semiring> std::hash::Hash for WeightedSubset<W>
where
    W: std::hash::Hash,
{
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.states.hash(state);
    }
}

impl<W: Semiring> WeightedSubset<W> {
    /// The subset `{(start, 1)}` a determinization starts from.
    pub(crate) fn start(state: StateId) -> Self {
        let mut s = Self::new();
        s.insert(state, W::one());
        s
    }

    fn new() -> Self {
        Self {
            states: BTreeMap::new(),
        }
    }

    /// Returns the states of the subset with their residual weights, in
    /// state order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (StateId, &W)> {
        self.states.iter().map(|(&q, w)| (q, w))
    }

    fn insert(&mut self, state: StateId, weight: W) {
        self.states
            .entry(state)
            .and_modify(|w| w.plus_assign(&weight))
            .or_insert(weight);
    }

    /// Divides every weight of the subset on the left by its residual and
    /// returns the residual; `Ok(None)` when no weight is left (every one is
    /// zero).
    ///
    /// The residual depends on one declared property of the semiring,
    /// [`SemiringProperties::zero_sum_free`](crate::semiring::SemiringProperties::zero_sum_free):
    ///
    /// - zero-sum-free (tropical, log, probability, Boolean, strings, Gallic
    ///   weights over such a semiring): the sum of the subset's weights, the
    ///   residual of weighted determinization over a weakly left-divisible
    ///   semiring (Mohri 1997), which is never zero for a non-empty subset;
    /// - otherwise (real, integer and other signed weights): the least
    ///   non-zero weight under [`Ord`]. A non-empty subset can sum to zero
    ///   there (entries 1 and −1), so the sum is no residual; any non-zero
    ///   common left divisor keeps the relation, and the least weight is
    ///   one.
    ///
    /// The residual divides each weight on the left
    /// ([`DivideType::Left`]): the subset state's weight is the residual
    /// times its normalized weight, as the arc into it reads first.
    ///
    /// # Errors
    ///
    /// [`Error::Precondition`] naming `determinize` when the residual does
    /// not left-divide a weight of the subset (the semiring is not weakly
    /// left-divisible there, as Gallic weights over min are not), and
    /// [`Error::SemiringRequirement`] when the semiring has no left
    /// division. A transition is never dropped silently.
    fn normalize(&mut self) -> Result<Option<W>>
    where
        W: DivisibleSemiring + Ord,
    {
        // entries whose weights cancelled to zero (possible in the real
        // semiring) carry no path: drop them before choosing the residual
        self.states.retain(|_, w| !Semiring::is_zero(w));
        let mut weights = self.states.values();
        let Some(first) = weights.next() else {
            return Ok(None);
        };
        let residual = if W::properties().zero_sum_free {
            weights.fold(first.clone(), |acc, w| acc.plus(w))
        } else {
            self.states
                .values()
                .min()
                .expect("the subset is not empty")
                .clone()
        };
        for (&q, weight) in self.states.iter_mut() {
            *weight =
                weight
                    .divide(&residual, DivideType::Left)?
                    .ok_or_else(|| Error::Precondition {
                        algorithm: "determinize",
                        message: format!(
                            "the residual {residual:?} of a subset does not left-divide the \
                         weight {weight:?} of its state {q}; weighted determinization \
                         needs a weakly left-divisible semiring"
                        ),
                    })?;
        }
        Ok(Some(residual))
    }
}

/// One transition of a subset: the label pair, the normalized destination
/// subset, and the residual weight of the arc.
pub(crate) type SubsetTransition<W> = ((Label, Label), WeightedSubset<W>, W);

/// Expands one subset: its final weight (`None` when it is zero) and its
/// transitions, one per `(ilabel, olabel)` pair whose destination is not
/// empty, sorted by label pair.
///
/// This is the single step of the weighted subset construction shared by
/// [`determinize`] and
/// [`determinize_parallel`](crate::algorithms::parallel::determinize_parallel).
///
/// # Errors
///
/// The errors of normalizing a destination subset.
pub(crate) fn expand_subset<W, F>(
    fst: &F,
    subset: &WeightedSubset<W>,
) -> Result<(Option<W>, Vec<SubsetTransition<W>>)>
where
    W: DivisibleSemiring + Ord,
    F: Fst<W>,
{
    let mut transitions: FxHashMap<(Label, Label), WeightedSubset<W>> = FxHashMap::default();
    let mut final_weight = W::zero();
    for (&state, weight) in &subset.states {
        if let Some(fw) = fst.final_weight(state) {
            final_weight.plus_assign(&weight.times(fw));
        }
        // arcs are grouped by (ilabel, olabel) pair, so transducers keep
        // their output labels
        for arc in fst.arcs(state) {
            let next_weight = weight.times(&arc.weight);
            transitions
                .entry((arc.ilabel, arc.olabel))
                .or_insert_with(WeightedSubset::new)
                .insert(arc.nextstate, next_weight);
        }
    }
    let mut out: Vec<SubsetTransition<W>> = Vec::with_capacity(transitions.len());
    for (labels, mut next) in transitions {
        if let Some(w) = next.normalize()? {
            out.push((labels, next, w));
        }
    }
    out.sort_unstable_by_key(|t| t.0);
    let final_weight = (!Semiring::is_zero(&final_weight)).then_some(final_weight);
    Ok((final_weight, out))
}

impl<W: Semiring> WeightedSubset<W> {
    /// The normalized subset of the states `initial` with their initial
    /// weights (summed where a state repeats), and the residual of the
    /// normalization; `Ok(None)` when every weight is zero.
    ///
    /// # Errors
    ///
    /// The errors of [`normalize`](Self::normalize).
    pub(crate) fn initial(
        initial: impl IntoIterator<Item = (StateId, W)>,
    ) -> Result<Option<(Self, W)>>
    where
        W: DivisibleSemiring + Ord,
    {
        let mut subset = Self::new();
        for (q, w) in initial {
            subset.insert(q, w);
        }
        Ok(subset.normalize()?.map(|residual| (subset, residual)))
    }

    /// The subset with its weights rounded to the grid of step `delta`
    /// ([`Semiring::quantize`]): the key under which subsets that differ only
    /// by rounding are the same state.
    pub(crate) fn quantized(&self, delta: f64) -> Self {
        Self {
            states: self
                .states
                .iter()
                .map(|(&q, w)| (q, w.quantize(delta)))
                .collect(),
        }
    }
}

/// Determinizes `fst` from the weighted initial subset `initial` (states
/// with their initial weights, summed where a state repeats), as Mohri's
/// weighted subset construction does for a machine with initial weights.
///
/// Returns the deterministic machine, whose start state is the normalized
/// initial subset, and the residual of the normalization, the initial
/// weight of that machine; or `None` when every initial weight is zero.
/// Fails as [`WeightedSubset::normalize`] does. With `delta`, subsets are identified after rounding their weights to the
/// grid of step `delta` ([`Semiring::quantize`]), as OpenFst's
/// determinization compares them within its delta; each state is expanded
/// from the first subset that reached it in breadth-first order, which the
/// sequential and the parallel forms share. States are numbered in the
/// order a depth-first expansion discovers them, as [`determinize`] numbers
/// them.
pub(crate) fn determinize_from<W, F, M>(
    fst: &F,
    initial: impl IntoIterator<Item = (StateId, W)>,
    delta: Option<f64>,
) -> Result<Option<(M, W)>>
where
    W: DivisibleSemiring + Hash + Eq + Ord,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let Some((start_subset, residual)) = WeightedSubset::initial(initial)? else {
        return Ok(None);
    };
    let key = |s: &WeightedSubset<W>| match delta {
        Some(d) => s.quantized(d),
        None => s.clone(),
    };
    // exact subsets are expanded depth first, which numbers the states as
    // `determinize` does; quantized ones breadth first, as the parallel form
    // expands them, so that both expand the same subset of those identified
    // after quantization, and then renumbered depth first
    let mut result = M::default();
    let mut subset_map = FxHashMap::default();
    let start_new = result.add_state();
    result.set_start(start_new);
    subset_map.insert(key(&start_subset), start_new);
    let mut queue = VecDeque::from([(start_subset, start_new)]);
    let next = |queue: &mut VecDeque<_>| match delta {
        Some(_) => queue.pop_front(),
        None => queue.pop_back(),
    };
    while let Some((subset, current_state)) = next(&mut queue) {
        let (final_weight, transitions) = expand_subset(fst, &subset)?;
        if let Some(w) = final_weight {
            result.set_final(current_state, w);
        }
        for ((ilabel, olabel), next_subset, norm_weight) in transitions {
            let k = key(&next_subset);
            let next_state = match subset_map.get(&k) {
                Some(&state) => state,
                None => {
                    let state = result.add_state();
                    subset_map.insert(k, state);
                    queue.push_back((next_subset, state));
                    state
                }
            };
            result.add_arc(
                current_state,
                Arc::new(ilabel, olabel, norm_weight, next_state),
            );
        }
    }
    let result = match delta {
        Some(_) => numbered_as_determinize(&result),
        None => result,
    };
    Ok(Some((result, residual)))
}

/// Returns `m`, a machine built by the subset construction in breadth-first
/// level order, with its states numbered as the sequential
/// [`determinize`](crate::algorithms::determinize()) numbers them: in the
/// order a depth-first expansion discovers them, popping the most recently
/// discovered state and discovering a state's targets in arc order. Both
/// constructions give every state its arcs in the same order (the order of
/// the subset step's label pairs), so this is the sequential machine, state
/// for state.
pub(crate) fn numbered_as_determinize<W: Semiring, M: MutableFst<W> + Default>(m: &M) -> M {
    let mut out = M::default();
    let Some(start) = m.start() else {
        return out;
    };
    let mut id = vec![StateId::MAX; m.num_states()];
    let mut order = vec![start];
    id[start as usize] = 0;
    let mut stack = vec![start];
    while let Some(p) = stack.pop() {
        for a in m.arcs(p) {
            let t = a.nextstate as usize;
            if id[t] == StateId::MAX {
                id[t] = order.len() as StateId;
                order.push(a.nextstate);
                stack.push(a.nextstate);
            }
        }
    }
    for _ in 0..order.len() {
        out.add_state();
    }
    out.set_start(0);
    for (i, &p) in order.iter().enumerate() {
        let q = i as StateId;
        if let Some(w) = m.final_weight(p) {
            out.set_final(q, w.clone());
        }
        for a in m.arcs(p) {
            out.add_arc(
                q,
                Arc::new(a.ilabel, a.olabel, a.weight, id[a.nextstate as usize]),
            );
        }
    }
    out
}

/// Determinize a weighted FST using subset construction
///
/// Converts a nondeterministic FST into a deterministic one that accepts the same
/// weighted language. Ensures each state has at most one outgoing arc per input label,
/// combining paths via semiring addition (⊕) and preserving weights through normalization.
///
/// Requires [`DivisibleSemiring`] with left division for weight normalization
/// during subset construction.
///
/// On a cyclic machine it ends only when the normalized subsets are finitely
/// many: always over finitely many weights (Boolean), and over tropical
/// weights when the machine has the twins property \[1, 3\]; it does not
/// test the property. A transducer is determinized over label pairs: the
/// result keeps its relation, functional or not, and has at most one arc per
/// label pair at each state.
///
/// # Complexity
///
/// - **Time:** O(2^V) worst case, O(V + E) typical case
///   - V = number of states in input FST
///   - E = number of arcs in input FST
///   - Worst case: exponential blowup (rare, requires extensive nondeterminism)
///   - Typical case: linear or near-linear with sparse nondeterminism
/// - **Space:** O(2^V) for subset storage (FxHashMap of subsets)
///   - Each unique subset becomes one state in result
///   - Memory dominated by subset representation
///
/// # Algorithm
///
/// Weighted subset construction with normalization (Mohri, 1997):
/// 1. Initialize: Create start state from {start_state: 1̄}
/// 2. Process queue of (subset, state) pairs:
///    - Compute final weight: w_f = ⊕_{s ∈ subset} w_s ⊗ final_weight(s)
///    - Group arcs by input label: for each label ℓ
///      * Compute destination subset: {(next_s, w_s ⊗ arc.weight) | arc with label ℓ}
///      * Normalize: divide all weights on the left by the subset's residual
///      * Create/lookup state for normalized subset
///      * Add arc with label ℓ and normalization weight
/// 3. Return deterministic FST with same weighted language
///
/// # Performance Notes
///
/// - **Subset explosion:** Rare but possible with extensive nondeterminism
/// - **Early stopping:** Consider weight pruning for very large FSTs
/// - **Normalization overhead:** Division per subset, critical for correctness
/// - **Label sparsity:** Fewer labels per state improves performance
/// - **Preprocessing:** Remove epsilon arcs before determinization for best results
/// - **Memory pattern:** FxHashMap lookups dominate; good cache locality with BTreeMap subsets
///
/// [`DivisibleSemiring`]: crate::semiring::DivisibleSemiring
/// [`TropicalWeight`]: crate::semiring::TropicalWeight
/// [`LogWeight`]: crate::semiring::LogWeight
///
/// # Examples
///
/// ## Basic Determinization
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Create nondeterministic FST with ambiguous paths
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// let s2 = fst.add_state();
///
/// fst.set_start(s0);
/// fst.set_final(s1, TropicalWeight::new(0.5));
/// fst.set_final(s2, TropicalWeight::new(0.3));
///
/// // Two arcs with same input label - creates nondeterminism
/// fst.add_arc(s0, Arc::new('a' as u32, 'x' as u32, TropicalWeight::new(0.2), s1));
/// fst.add_arc(s0, Arc::new('a' as u32, 'y' as u32, TropicalWeight::new(0.4), s2));
///
/// // Determinize resolves nondeterminism
/// let det_fst: VectorFst<TropicalWeight> = determinize(&fst).unwrap();
///
/// // Determinization may create more or fewer states
/// assert!(det_fst.num_states() > 0);
/// ```
///
/// ## Real-World Application: Speech Recognition
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Determinize pronunciation dictionary for efficient lookup
/// fn optimize_pronunciation_dict(
///     dict: &VectorFst<TropicalWeight>
/// ) -> std::result::Result<VectorFst<TropicalWeight>, Box<dyn std::error::Error>> {
///     
///     // Step 1: Determinize to resolve pronunciation ambiguities
///     let det_dict: VectorFst<TropicalWeight> = determinize(dict)?;
///     
///     // Step 2: Minimize to reduce memory footprint
///     let min_dict: VectorFst<TropicalWeight> = minimize(&det_dict)?;
///     
///     println!("Original: {} states, Optimized: {} states",
///              dict.num_states(), min_dict.num_states());
///     
///     Ok(min_dict)
/// }
/// ```
///
/// ## Checking Determinism
///
/// ```rust
/// use arcweight::prelude::*;
///
/// fn ensure_deterministic<W: DivisibleSemiring + Ord + std::hash::Hash + Eq>(
///     fst: &VectorFst<W>
/// ) -> std::result::Result<VectorFst<W>, Box<dyn std::error::Error>> {
///     
///     // Simple example: always determinize for demonstration
///     println!("Determinizing FST...");
///     let det_fst: VectorFst<W> = determinize(fst)?;
///     println!("Original: {} states, Determinized: {} states",
///              fst.num_states(), det_fst.num_states());
///     
///     Ok(det_fst)
/// }
/// ```
///
/// # Residuals
///
/// Each subset is normalized by a residual, which becomes the weight of the
/// arc into it, and its weights are divided by the residual on the left
/// ([`DivideType::Left`]). The residual follows one declared property of the
/// semiring, [`SemiringProperties::zero_sum_free`](crate::semiring::SemiringProperties::zero_sum_free):
///
/// - in a zero-sum-free semiring (tropical, log, probability, Boolean,
///   strings, and Gallic weights over these), the sum of the subset's
///   weights. This is the residual of Mohri's construction, defined over
///   weakly left-divisible semirings, which are zero-sum-free \[1\];
/// - otherwise (real, integer and other signed weights), the least non-zero
///   weight of the subset in [`Ord`]. A subset of non-zero weights can sum
///   to zero there, so its sum is no residual; any non-zero common left
///   divisor keeps the relation, and the least weight is one.
///
/// # Errors
///
/// - [`Error::Algorithm`] when the input has no start state.
/// - [`Error::Precondition`] naming `determinize` when a subset's residual
///   does not left-divide one of its weights: the semiring is not weakly
///   left-divisible on that subset (Gallic weights over min, whose sum is one
///   of the summands, are not). No transition is dropped instead.
/// - [`Error::SemiringRequirement`] when the semiring has no left division.
///
/// # References
///
/// \[1\] Mohri, M. 1997. Finite-state transducers in language and speech processing.
///     *Computational Linguistics* 23, 2, 269-311. <https://aclanthology.org/J97-2003/>
///
/// \[2\] Mohri, M. 2009. Weighted automata algorithms. In *Handbook of Weighted
///     Automata*, Springer, 213-254. <https://doi.org/10.1007/978-3-642-01492-5_6>
///
/// \[3\] Allauzen, C. and Mohri, M. 2003. Efficient algorithms for testing the twins
///     property. *Journal of Automata, Languages and Combinatorics* 8, 2, 117-144.
///
/// # See Also
///
/// - [`minimize`] - Reduce deterministic FST size (often applied after determinization)
/// - [`DivisibleSemiring`] - Required trait for weight normalization
/// - [`TropicalWeight`] - Compatible semiring (min-plus algebra)
/// - [`LogWeight`] - Compatible semiring (log-space probabilities)
/// - [`compose`] - Often combined with determinization in FST pipelines
/// - [Semiring trait](crate::semiring::Semiring) - Mathematical foundation
///
/// [`minimize`]: crate::algorithms::minimize::minimize
/// [`compose`]: crate::algorithms::compose::compose
pub fn determinize<W, F, M>(fst: &F) -> Result<M>
where
    W: DivisibleSemiring + Hash + Eq + Ord,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        let start = fst
            .start()
            .ok_or_else(|| Error::Algorithm("FST has no start state".into()))?;
        let (result, _) = determinize_from(fst, [(start, W::one())], None)?
            .expect("the initial weight one is not zero");
        Ok(result)
    })();
    crate::utils::with_symbols(fst, result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;
    use num_traits::One;

    /// The distinct normalized subsets met reading `a` again and again
    /// (at most 40) from a start state with `a`-arcs of cost zero to `p` and
    /// `q`, where `p` has an `a`-cycle of cost 1 and `q` one of cost
    /// `second`.
    fn subsets_reading_a(second: f32) -> usize {
        let mut f = VectorFst::<TropicalWeight>::new();
        let (s, p, q) = (f.add_state(), f.add_state(), f.add_state());
        f.set_start(s);
        f.set_final(p, TropicalWeight::one());
        f.set_final(q, TropicalWeight::one());
        f.add_arc(s, Arc::new(1, 1, TropicalWeight::one(), p));
        f.add_arc(s, Arc::new(1, 1, TropicalWeight::one(), q));
        f.add_arc(p, Arc::new(1, 1, TropicalWeight::new(1.0), p));
        f.add_arc(q, Arc::new(1, 1, TropicalWeight::new(second), q));
        let mut seen = std::collections::HashSet::new();
        let mut subset = WeightedSubset::start(s);
        while seen.len() < 40 && seen.insert(subset.clone()) {
            let (_, next) = expand_subset(&f, &subset).unwrap();
            subset = next.into_iter().next().expect("an arc reads a").1;
        }
        seen.len()
    }

    /// With the twins property (both cycles cost 1) the subsets close after
    /// one step, `{s}` and `{p: 0, q: 0}`; without it (costs 1 and 2) the
    /// subset after `n` steps is `{p: 0, q: n - 1}`, a new one each time,
    /// and the construction would not end.
    #[test]
    fn subsets_close_exactly_with_the_twins_property() {
        assert_eq!(subsets_reading_a(1.0), 2);
        assert_eq!(subsets_reading_a(2.0), 40);
    }

    #[test]
    fn test_determinize_simple() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Non-deterministic: two arcs with same input label
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s2));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2));

        let det: VectorFst<TropicalWeight> = determinize(&fst).unwrap();

        // Check determinism: no state should have multiple arcs with same input label
        for state in det.states() {
            let mut seen_labels = std::collections::HashSet::new();
            for arc in det.arcs(state) {
                assert!(
                    seen_labels.insert(arc.ilabel),
                    "Found duplicate input label {} from state {}",
                    arc.ilabel,
                    state
                );
            }
        }

        // Should preserve language
        assert!(det.start().is_some());
        assert!(det.num_states() > 0);
    }

    #[test]
    fn test_determinize_already_deterministic() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));

        let det: VectorFst<TropicalWeight> = determinize(&fst).unwrap();

        // Should be similar to original
        assert_eq!(det.num_states(), fst.num_states());
        assert!(det.start().is_some());

        for state in det.states() {
            let mut seen_labels = std::collections::HashSet::new();
            for arc in det.arcs(state) {
                assert!(seen_labels.insert(arc.ilabel));
            }
        }
    }

    #[test]
    fn test_determinize_normalization_all_infinity() {
        // Test normalization when all weights are infinity (zero element)
        let mut subset = WeightedSubset::<TropicalWeight>::new();
        let zero = TropicalWeight::zero(); // infinity
        subset.insert(0, zero);
        subset.insert(1, zero);
        subset.insert(2, zero);

        // Normalization should return None when all weights are infinity
        let result = subset.normalize().unwrap();
        assert!(
            result.is_none(),
            "Normalization should return None for all-infinity weights"
        );
    }

    #[test]
    fn test_determinize_normalization_mixed_weights() {
        // Test normalization with mixed infinity and finite weights
        let mut subset = WeightedSubset::<TropicalWeight>::new();
        subset.insert(0, TropicalWeight::new(5.0));
        subset.insert(1, TropicalWeight::new(3.0));
        subset.insert(2, TropicalWeight::zero()); // infinity

        // Normalization should work (min is 3.0, not infinity)
        let result = subset.normalize().unwrap();
        assert!(
            result.is_some(),
            "Normalization should work with finite minimum"
        );

        if let Some(norm_weight) = result {
            // Normalized weights: 5.0-3.0=2.0, 3.0-3.0=0.0, infinity stays infinity
            // But actually, infinity divided by 3.0 is still infinity
            // So subset should have: 2.0, 0.0, infinity
            assert_eq!(norm_weight, TropicalWeight::new(3.0));
        }
    }

    #[test]
    fn test_determinize_normalization_empty_subset() {
        // Test normalization on empty subset
        let mut subset = WeightedSubset::<TropicalWeight>::new();
        let result = subset.normalize().unwrap();
        assert!(
            result.is_none(),
            "Normalization should return None for empty subset"
        );
    }

    #[test]
    fn test_determinize_with_infinity_weights() {
        // Test determinization when FST has infinity weights
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Add arcs with some infinity weights
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::zero(), s2)); // infinity weight

        // Determinization should handle this correctly
        let det: VectorFst<TropicalWeight> = determinize(&fst).unwrap();
        assert!(det.start().is_some());
        // Should still produce deterministic result
        for state in det.states() {
            let mut seen_labels = std::collections::HashSet::new();
            for arc in det.arcs(state) {
                assert!(
                    seen_labels.insert(arc.ilabel),
                    "Found duplicate input label"
                );
            }
        }
    }

    #[test]
    fn test_determinize_transducer() {
        // Test determinization with a transducer (ilabel != olabel)
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s3, TropicalWeight::one());

        // Same input label 'a' but different output labels 'x' and 'y'
        fst.add_arc(
            s0,
            Arc::new(b'a' as u32, b'x' as u32, TropicalWeight::new(1.0), s1),
        );
        fst.add_arc(
            s0,
            Arc::new(b'a' as u32, b'y' as u32, TropicalWeight::new(2.0), s2),
        );
        fst.add_arc(
            s1,
            Arc::new(b'b' as u32, b'z' as u32, TropicalWeight::one(), s3),
        );
        fst.add_arc(
            s2,
            Arc::new(b'b' as u32, b'z' as u32, TropicalWeight::one(), s3),
        );

        let det: VectorFst<TropicalWeight> = determinize(&fst).unwrap();

        // Verify both output labels are preserved
        if let Some(start) = det.start() {
            let arcs: Vec<_> = det.arcs(start).collect();
            // Should have two arcs from start (one for each (ilabel, olabel) pair)
            assert_eq!(arcs.len(), 2, "Should preserve both output labels");

            // Check that we have arcs with different output labels
            let olabels: std::collections::HashSet<_> = arcs.iter().map(|a| a.olabel).collect();
            assert!(
                olabels.contains(&(b'x' as u32)),
                "Should preserve output label 'x'"
            );
            assert!(
                olabels.contains(&(b'y' as u32)),
                "Should preserve output label 'y'"
            );

            // All arcs should have same input label
            for arc in &arcs {
                assert_eq!(arc.ilabel, b'a' as u32);
            }
        }
    }
}
