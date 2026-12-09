//! Weight conversion algorithm for semiring transformations.
//!
//! Converts FSTs between different semiring types, enabling interoperability
//! and optimization across different weight domains and applications.
//!
//! # Overview
//!
//! Weight conversion transforms an FST from one semiring to another by applying
//! a user-provided conversion function to all weights (both arc weights and
//! final state weights). The structural topology of the FST remains unchanged.
//!
//! # Algorithm
//!
//! The conversion algorithm performs:
//! 1. Copy all states from the source FST
//! 2. Preserve start state designation
//! 3. For each state, apply the converter to final weights
//! 4. For each arc, apply the converter to arc weights
//! 5. Copy arc labels and connectivity unchanged
//!
//! # Complexity
//!
//! - **Time:** $`O(|V| + |E|)`$ for linear traversal and conversion
//! - **Space:** $`O(|V| + |E|)`$ for the result FST
//!
//! # Mathematical Foundation
//!
//! Weight conversion implements a semiring mapping $`\phi: S_1 \rightarrow S_2`$:
//! - The mapping need not be a semiring homomorphism; when it is, every
//!   path sum of the result is the image of the input's path sum
//! - States, arcs and labels are copied unchanged; a path whose weight maps
//!   to zero is no longer an accepting path of the relation
//! - [`ConvertWeight`] provides the conversions between the crate's
//!   semirings, each stating whether it preserves sums, and
//!   [`convert_semiring`] applies one
//!
//! # Use Cases
//!
//! - **Semiring Migration:** Move FSTs between different weight systems
//! - **Numerical Stability:** Convert to log-space for better numerical properties
//! - **Threshold Operations:** Convert to Boolean weights based on thresholds
//! - **Normalization:** Apply probability normalization or scaling
//! - **Interoperability:** Bridge between different FST libraries or formats
//!
//! # Common Conversions
//!
//! | Source | Target | Typical Converter |
//! |--------|--------|-------------------|
//! | Tropical | Log | Direct value copy |
//! | Tropical | Boolean | Threshold comparison |
//! | Log | Probability | Exponentiation |
//! | Probability | Log | Logarithm |
//! | Real | Tropical | Direct value copy |
//!
//! # Examples
//!
//! ```rust
//! use arcweight::prelude::*;
//! use arcweight::algorithms::weight_convert;
//!
//! // Create FST with TropicalWeight
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let s0 = fst.add_state();
//! let s1 = fst.add_state();
//! fst.set_start(s0);
//! fst.set_final(s1, TropicalWeight::new(2.0));
//! fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.5), s1));
//!
//! // Convert to BooleanWeight using threshold
//! let boolean_fst: VectorFst<BooleanWeight> = weight_convert(&fst, |w| {
//!     if *w.value() < 2.0 {
//!         BooleanWeight::one()  // Accept
//!     } else {
//!         BooleanWeight::zero() // Reject
//!     }
//! })?;
//!
//! assert_eq!(boolean_fst.num_states(), fst.num_states());
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! # Converter Function Requirements
//!
//! The converter function `C: &W1 -> W2` should:
//! - Produce valid weights in the target semiring
//! - Be deterministic (same input produces same output)
//! - Handle special values (zero, one, infinity) appropriately
//!
//! # References
//!
//! - Mohri, M. (2009). Weighted automata algorithms. In *Handbook of Weighted
//!   Automata* (pp. 213-254). Springer. <https://doi.org/10.1007/978-3-642-01492-5_6>
//! - Kuich, W., and Salomaa, A. (1986). *Semirings, Automata, Languages*.
//!   Springer-Verlag. <https://doi.org/10.1007/978-3-642-69959-7>

use crate::Result;
use crate::arc::Arc;
use crate::fst::{Fst, MutableFst};
use crate::semiring::{
    BooleanWeight, IntegerWeight, LogWeight, Max64Weight, MaxWeight, Min64Weight, MinWeight,
    ProbabilityWeight, RealWeight, Semiring, Tropical64Weight, TropicalWeight,
};
use num_traits::{One, Zero};

/// Convert FST between different semiring weight types
///
/// Transforms an FST from one semiring to another using a provided conversion
/// function, enabling interoperability between different weight domains and
/// optimization for specific applications or mathematical properties.
///
/// # Algorithm Details
///
/// - **Weight Transformation:** Apply converter function to all arc and final weights
/// - **Structure Preservation:** Maintain all states, arcs, and connectivity
/// - **Time Complexity:** O(|V| + |E|) for linear traversal and conversion
/// - **Space Complexity:** O(|V| + |E|) for result FST construction
/// - **Language Preservation:** L(convert(T)) = L(T) exactly (structure unchanged)
///
/// # Mathematical Foundation
///
/// Weight conversion implements semiring homomorphism:
/// - **Semiring Mapping:** φ: S₁ → S₂ between semiring types
/// - **Operation Preservation:** May or may not preserve semiring operations
/// - **Weight Domain Change:** Transform weight interpretation and semantics
/// - **Structural Invariance:** FST topology remains completely unchanged
///
/// # Examples
///
/// ## Basic Weight Conversion
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::algorithms::weight_convert;
///
/// // Original FST with TropicalWeight
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// fst.set_start(s0);
/// fst.set_final(s1, TropicalWeight::new(2.5));
/// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.2), s1));
///
/// // Convert to BooleanWeight using threshold
/// let converted: VectorFst<BooleanWeight> = weight_convert(&fst, |w| {
///     if *w.value() < 2.0 { BooleanWeight::one() } else { BooleanWeight::zero() }
/// })?;
///
/// // Result has same structure with Boolean weights
/// assert_eq!(converted.num_states(), fst.num_states());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Use Cases
///
/// ## Semiring Optimization
/// - **Performance Optimization:** Convert to more efficient semiring types
/// - **Numerical Stability:** Switch to more stable weight representations
/// - **Application Adaptation:** Adapt weights for specific use cases
/// - **Compatibility:** Enable interoperability between different systems
///
/// ## Mathematical Transformations
/// - **Log to Linear Space:** Convert between logarithmic and linear domains
/// - **Probability Normalization:** Transform to normalized probability weights
/// - **Threshold Operations:** Convert to Boolean based on weight thresholds
/// - **Precision Control:** Adjust numerical precision for specific requirements
///
/// # Performance Characteristics
///
/// - **Time Complexity:** O(|V| + |E|) linear in FST size
/// - **Space Complexity:** O(|V| + |E|) for result FST
/// - **Conversion Cost:** Depends on complexity of converter function
/// - **Memory Efficiency:** Minimal overhead beyond result storage
/// - **Scalability:** Excellent scalability for large FSTs
///
/// # Mathematical Properties
///
/// Weight conversion preserves structural properties (the weighted relation
/// is preserved only when the converter is a semiring homomorphism, and the
/// set of accepted pairs only when it maps no non-zero weight to zero):
/// - **Topological Invariance:** All state and arc relationships unchanged
/// - **Determinism:** Deterministic FSTs remain deterministic
/// - **Connectivity:** Reachability and coaccessibility preserved
/// - **Label Structure:** Input/output labels completely unchanged
///
/// # Converter Function Requirements
///
/// The converter function should:
/// - **Well-Defined:** Produce valid weights in target semiring
/// - **Consistent:** Provide consistent mapping for repeated calls
/// - **Type-Safe:** Ensure proper type conversion between semirings
/// - **Performance:** Be efficient for large-scale conversion
///
/// # Common Conversion Patterns
///
/// - **Tropical to Boolean:** Threshold-based conversion for binary decisions
/// - **Log to Probability:** Exponential conversion for probability interpretation
/// - **Real to Tropical:** Logarithmic conversion for optimization
/// - **Precision Adjustment:** Convert between different floating-point precisions
///
/// # Errors
///
/// None: the converter is infallible, and the result is always `Ok`. Use
/// [`try_weight_convert`] for a converter that can refuse a weight, and
/// [`convert_semiring`] for the conversions between the crate's semirings.
pub fn weight_convert<W1, W2, F, M, C>(fst: &F, converter: C) -> Result<M>
where
    W1: Semiring,
    W2: Semiring,
    F: Fst<W1>,
    M: MutableFst<W2> + Default,
    C: Fn(&W1) -> W2,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        let mut result = M::default();

        // copy states
        for _ in 0..fst.num_states() {
            result.add_state();
        }

        // set start
        if let Some(start) = fst.start() {
            result.set_start(start);
        }

        // convert weights
        for state in fst.states() {
            // final weight
            if let Some(weight) = fst.final_weight(state) {
                result.set_final(state, converter(weight));
            }

            // arcs
            for arc in fst.arcs(state) {
                result.add_arc(
                    state,
                    Arc::new(
                        arc.ilabel,
                        arc.olabel,
                        converter(&arc.weight),
                        arc.nextstate,
                    ),
                );
            }
        }

        Ok(result)
    })();
    crate::utils::with_symbols(fst, result)
}

/// Converts every weight of `fst` with a converter that may refuse a weight;
/// otherwise as [`weight_convert`].
///
/// # Errors
///
/// The first error the converter returns, in state order (final weight
/// first, then arcs in order).
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::try_weight_convert;
///
/// let mut fst = VectorFst::<RealWeight>::new();
/// let s = fst.add_state();
/// fst.set_start(s);
/// fst.set_final(s, RealWeight::new(-1.0));
/// // a negative value is not a probability
/// let r: arcweight::Result<VectorFst<ProbabilityWeight>> = try_weight_convert(&fst, |w| {
///     if *w.value() >= 0.0 {
///         Ok(ProbabilityWeight::new(*w.value()))
///     } else {
///         Err(arcweight::Error::InvalidOperation("negative".into()))
///     }
/// });
/// assert!(r.is_err());
/// ```
pub fn try_weight_convert<W1, W2, F, M, C>(fst: &F, mut converter: C) -> Result<M>
where
    W1: Semiring,
    W2: Semiring,
    F: Fst<W1>,
    M: MutableFst<W2> + Default,
    C: FnMut(&W1) -> Result<W2>,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        let mut result = M::default();
        for _ in 0..fst.num_states() {
            result.add_state();
        }
        if let Some(start) = fst.start() {
            result.set_start(start);
        }
        for state in fst.states() {
            if let Some(weight) = fst.final_weight(state) {
                result.set_final(state, converter(weight)?);
            }
            for arc in fst.arcs(state) {
                let w = converter(&arc.weight)?;
                result.add_arc(state, Arc::new(arc.ilabel, arc.olabel, w, arc.nextstate));
            }
        }
        Ok(result)
    })();
    crate::utils::with_symbols(fst, result)
}

/// A conversion of weights into the semiring `T` that maps each weight to
/// the weight of the same value under `T`'s convention.
///
/// [`LogWeight`], [`TropicalWeight`] and [`Tropical64Weight`] hold costs `c`
/// (the mass is $`e^{-c}`$); [`ProbabilityWeight`], [`RealWeight`] and [`IntegerWeight`]
/// hold the mass; [`BooleanWeight`] holds whether the weight is non-zero.
/// The provided conversions are:
///
/// | From | To | Preserves path sums | Refuses |
/// | --- | --- | --- | --- |
/// | log | probability, real | yes (isomorphism, embedding) | a cost of $`-\infty`$ (an infinite mass) |
/// | probability | log | yes | an infinite or NaN mass |
/// | probability | real | yes (embedding) | nothing |
/// | real | probability | yes, where defined | a negative or NaN value |
/// | real | log | yes, where defined | a negative, infinite or NaN value |
/// | integer | real, probability, log | yes, where defined | a magnitude above $`2^{53}`$; a negative value into probability or log |
/// | real, probability | integer | yes, where defined | a value that is not an integer of magnitude at most $`2^{53}`$ |
/// | tropical, tropical64 | log | products only (the tropical semiring is the Viterbi approximation of the log semiring) | nothing |
/// | log | tropical | products only, rounded to the nearest `f32` | nothing |
/// | log | tropical64 | products only (exact: both hold `f64` costs) | nothing |
/// | tropical | tropical64 | each weight exactly; a path cost becomes the exact sum of its costs, where `f32` rounded it | nothing |
/// | tropical64 | tropical | sums exactly (rounding is monotone), products up to rounding each cost to the nearest `f32` | nothing |
/// | min, max | min64, max64, and back | yes (exact one way; back, rounding to the nearest `f32` is monotone, so it commutes with min and max) | nothing |
/// | Boolean | integer, real, probability, log, tropical, tropical64 | products only (zero to zero, one to one) | nothing |
/// | integer, real, probability, log, tropical, tropical64 | Boolean | products and supports where no sum cancels (zero to zero, every other weight to one) | nothing |
///
/// "Preserves path sums" means the conversion is a semiring homomorphism on
/// the weights it accepts, so the path sum of every pair in the converted
/// machine's relation is the converted path sum of the input (up to
/// floating-point rounding); "products only" means the weight of every
/// path is converted exactly but sums over paths are not.
pub trait ConvertWeight<T: Semiring>: Semiring {
    /// Returns the weight of `T` with the same value as `self`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) for a
    /// weight `T` cannot hold (see the table on [`ConvertWeight`]).
    fn convert_weight(&self) -> Result<T>;
}

/// Converts `fst` into the semiring `W2` by [`ConvertWeight`].
///
/// # Errors
///
/// The refusal of the first weight `W2` cannot hold.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::convert_semiring;
///
/// # fn main() -> arcweight::Result<()> {
/// let mut fst = VectorFst::<LogWeight>::new();
/// let (s, t) = (fst.add_state(), fst.add_state());
/// fst.set_start(s);
/// fst.set_final(t, LogWeight::new(0.0));
/// fst.add_arc(s, Arc::new(1, 1, LogWeight::new(2f64.ln()), t));
/// // cost ln 2 is probability 1/2
/// let p: VectorFst<ProbabilityWeight> = convert_semiring(&fst)?;
/// assert!((p.arcs(s).next().unwrap().weight.value() - 0.5).abs() < 1e-15);
/// # Ok(())
/// # }
/// ```
pub fn convert_semiring<W1, W2, F, M>(fst: &F) -> Result<M>
where
    W1: ConvertWeight<W2>,
    W2: Semiring,
    F: Fst<W1>,
    M: MutableFst<W2> + Default,
{
    try_weight_convert(fst, |w: &W1| w.convert_weight())
}

fn refuse<T>(what: &str, from: &str, to: &str, v: impl std::fmt::Display) -> Result<T> {
    Err(crate::Error::InvalidOperation(format!(
        "cannot convert the {from} weight {v} to {to}: {what}"
    )))
}

/// The largest magnitude an `f64` holds every integer up to.
const EXACT_INT: f64 = 9_007_199_254_740_992.0;

fn mass_of_cost(from: &str, to: &str, c: f64) -> Result<f64> {
    if c == f64::NEG_INFINITY || c.is_nan() {
        return refuse("an infinite or undefined mass", from, to, c);
    }
    Ok((-c).exp())
}

fn cost_of_mass(from: &str, to: &str, m: f64) -> Result<f64> {
    if m.is_nan() || m < 0.0 || m == f64::INFINITY {
        return refuse("not a finite non-negative mass", from, to, m);
    }
    Ok(-m.ln())
}

fn integral(from: &str, m: f64) -> Result<i64> {
    if m.fract() != 0.0 || m.abs() > EXACT_INT || m.is_nan() {
        return refuse(
            "not an integer of magnitude at most 2^53",
            from,
            "integer",
            m,
        );
    }
    Ok(m as i64)
}

fn from_integer(to: &str, v: i64, nonnegative: bool) -> Result<f64> {
    if (v as f64).abs() > EXACT_INT || v.unsigned_abs() > EXACT_INT as u64 {
        return refuse("magnitude above 2^53", "integer", to, v);
    }
    if nonnegative && v < 0 {
        return refuse("a negative mass", "integer", to, v);
    }
    Ok(v as f64)
}

macro_rules! convert {
    ($from:ty => $to:ty, |$w:ident| $body:expr) => {
        impl ConvertWeight<$to> for $from {
            fn convert_weight(&self) -> Result<$to> {
                let $w = self;
                $body
            }
        }
    };
}

convert!(LogWeight => ProbabilityWeight, |w| Ok(ProbabilityWeight::new(mass_of_cost("log", "probability", *w.value())?)));
convert!(LogWeight => RealWeight, |w| Ok(RealWeight::new(mass_of_cost("log", "real", *w.value())?)));
convert!(ProbabilityWeight => LogWeight, |w| Ok(LogWeight::new(cost_of_mass("probability", "log", *w.value())?)));
convert!(ProbabilityWeight => RealWeight, |w| Ok(RealWeight::new(*w.value())));
convert!(RealWeight => ProbabilityWeight, |w| {
    let v = *w.value();
    if v.is_nan() || v < 0.0 {
        return refuse("a negative or undefined mass", "real", "probability", v);
    }
    Ok(ProbabilityWeight::new(v))
});
convert!(RealWeight => LogWeight, |w| Ok(LogWeight::new(cost_of_mass("real", "log", *w.value())?)));
convert!(IntegerWeight => RealWeight, |w| Ok(RealWeight::new(from_integer("real", *w.value(), false)?)));
convert!(IntegerWeight => ProbabilityWeight, |w| Ok(ProbabilityWeight::new(from_integer("probability", *w.value(), true)?)));
convert!(IntegerWeight => LogWeight, |w| Ok(LogWeight::new(-from_integer("log", *w.value(), true)?.ln())));
convert!(RealWeight => IntegerWeight, |w| Ok(IntegerWeight::new(integral("real", *w.value())?)));
convert!(ProbabilityWeight => IntegerWeight, |w| Ok(IntegerWeight::new(integral("probability", *w.value())?)));
convert!(TropicalWeight => LogWeight, |w| Ok(LogWeight::new(f64::from(*w.value()))));
convert!(LogWeight => TropicalWeight, |w| Ok(TropicalWeight::new(*w.value() as f32)));
convert!(Tropical64Weight => LogWeight, |w| Ok(LogWeight::new(*w.value())));
convert!(LogWeight => Tropical64Weight, |w| Ok(Tropical64Weight::new(*w.value())));
convert!(TropicalWeight => Tropical64Weight, |w| Ok(Tropical64Weight::new(f64::from(*w.value()))));
convert!(Tropical64Weight => TropicalWeight, |w| Ok(TropicalWeight::new(*w.value() as f32)));
convert!(MinWeight => Min64Weight, |w| Ok(Min64Weight::new(f64::from(*w.value()))));
convert!(Min64Weight => MinWeight, |w| Ok(MinWeight::new(*w.value() as f32)));
convert!(MaxWeight => Max64Weight, |w| Ok(Max64Weight::new(f64::from(*w.value()))));
convert!(Max64Weight => MaxWeight, |w| Ok(MaxWeight::new(*w.value() as f32)));

macro_rules! from_boolean {
    ($($to:ty),*) => {$(
        impl ConvertWeight<$to> for BooleanWeight {
            fn convert_weight(&self) -> Result<$to> {
                Ok(if num_traits::Zero::is_zero(self) { <$to as num_traits::Zero>::zero() } else { <$to as num_traits::One>::one() })
            }
        }
        impl ConvertWeight<BooleanWeight> for $to {
            fn convert_weight(&self) -> Result<BooleanWeight> {
                Ok(if num_traits::Zero::is_zero(self) { BooleanWeight::zero() } else { BooleanWeight::one() })
            }
        }
    )*};
}

from_boolean!(
    IntegerWeight,
    RealWeight,
    ProbabilityWeight,
    LogWeight,
    TropicalWeight,
    Tropical64Weight
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_weight_convert_tropical_to_boolean_threshold() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::new(1.5));

        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1)); // Below threshold
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.5), s2)); // Above threshold

        // Convert using threshold at 2.0
        let converted: VectorFst<BooleanWeight> = weight_convert(&fst, |w| {
            if *w.value() < 2.0 {
                BooleanWeight::one()
            } else {
                BooleanWeight::zero()
            }
        })
        .unwrap();

        // Structure should be preserved
        assert_eq!(converted.num_states(), fst.num_states());
        assert_eq!(converted.start(), fst.start());
        assert!(converted.is_final(s2));

        // Check converted weights
        let arcs: Vec<_> = converted.arcs(s0).collect();
        assert_eq!(arcs.len(), 1);
        assert_eq!(arcs[0].weight, BooleanWeight::one()); // 0.5 < 2.0

        let arcs: Vec<_> = converted.arcs(s1).collect();
        assert_eq!(arcs.len(), 1);
        assert_eq!(arcs[0].weight, BooleanWeight::zero()); // 2.5 >= 2.0
    }

    #[test]
    fn test_weight_convert_tropical_to_log() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::new(1.0));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(2.0), s1));

        // Convert Tropical to Log (direct value transfer)
        let converted: VectorFst<LogWeight> =
            weight_convert(&fst, |w| LogWeight::new((*w.value()) as f64)).unwrap();

        assert_eq!(converted.num_states(), fst.num_states());
        assert_eq!(converted.start(), fst.start());
        assert_eq!(converted.final_weight(s1), Some(&LogWeight::new(1.0)));

        let arcs: Vec<_> = converted.arcs(s0).collect();
        assert_eq!(arcs.len(), 1);
        assert_eq!(arcs[0].weight, LogWeight::new(2.0));
    }

    #[test]
    fn test_weight_convert_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        let converted: VectorFst<BooleanWeight> =
            weight_convert(&fst, |_| BooleanWeight::one()).unwrap();

        assert_eq!(converted.num_states(), 0);
        assert!(converted.is_empty());
        assert!(converted.start().is_none());
    }

    #[test]
    fn test_weight_convert_single_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::new(3.5));

        let converted: VectorFst<BooleanWeight> =
            weight_convert(&fst, |_| BooleanWeight::one()).unwrap();

        assert_eq!(converted.num_states(), 1);
        assert_eq!(converted.start(), Some(s0));
        assert!(converted.is_final(s0));
        assert_eq!(converted.final_weight(s0), Some(&BooleanWeight::one()));
        assert_eq!(converted.num_arcs_total(), 0);
    }

    #[test]
    fn test_weight_convert_no_start_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_final(s0, TropicalWeight::one());
        // No start state set

        let converted: VectorFst<BooleanWeight> =
            weight_convert(&fst, |_| BooleanWeight::one()).unwrap();

        assert_eq!(converted.num_states(), 1);
        assert!(converted.start().is_none());
        assert!(converted.is_final(s0));
    }

    #[test]
    fn test_weight_convert_multiple_arcs() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.set_final(s2, TropicalWeight::one());

        // Multiple arcs from same state
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s2));
        fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(3.0), s1));

        // Convert with weight doubling
        let converted: VectorFst<TropicalWeight> =
            weight_convert(&fst, |w| TropicalWeight::new(*w.value() * 2.0)).unwrap();

        assert_eq!(converted.num_states(), fst.num_states());
        assert_eq!(converted.num_arcs_total(), fst.num_arcs_total());

        let arcs: Vec<_> = converted.arcs(s0).collect();
        assert_eq!(arcs.len(), 3);

        // Check that weights were doubled
        let weights: Vec<f32> = arcs.iter().map(|arc| *arc.weight.value()).collect();
        assert!(weights.contains(&2.0)); // 1.0 * 2
        assert!(weights.contains(&4.0)); // 2.0 * 2
        assert!(weights.contains(&6.0)); // 3.0 * 2
    }

    #[test]
    fn test_weight_convert_self_loops() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Self-loop and regular arc
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.5), s0));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.5), s1));

        // Convert to Boolean with threshold
        let converted: VectorFst<BooleanWeight> = weight_convert(&fst, |w| {
            if *w.value() < 2.0 {
                BooleanWeight::one()
            } else {
                BooleanWeight::zero()
            }
        })
        .unwrap();

        assert_eq!(converted.num_states(), 2);
        assert_eq!(converted.num_arcs_total(), 2);

        let arcs: Vec<_> = converted.arcs(s0).collect();
        assert_eq!(arcs.len(), 2);

        // Find self-loop and regular arc
        let self_loop = arcs.iter().find(|arc| arc.nextstate == s0).unwrap();
        let regular_arc = arcs.iter().find(|arc| arc.nextstate == s1).unwrap();

        assert_eq!(self_loop.weight, BooleanWeight::one()); // 1.5 < 2.0
        assert_eq!(regular_arc.weight, BooleanWeight::zero()); // 2.5 >= 2.0
    }

    #[test]
    fn test_weight_convert_linear_chain() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let states: Vec<_> = (0..4).map(|_| fst.add_state()).collect();

        fst.set_start(states[0]);
        fst.set_final(states[3], TropicalWeight::new(4.0));

        // Create linear chain
        for i in 0..3 {
            fst.add_arc(
                states[i],
                Arc::new(
                    (i + 1) as u32,
                    (i + 1) as u32,
                    TropicalWeight::new((i + 1) as f32),
                    states[i + 1],
                ),
            );
        }

        // Convert to LogWeight
        let converted: VectorFst<LogWeight> =
            weight_convert(&fst, |w| LogWeight::new((*w.value()) as f64)).unwrap();

        assert_eq!(converted.num_states(), 4);
        assert_eq!(converted.num_arcs_total(), 3);
        assert_eq!(
            converted.final_weight(states[3]),
            Some(&LogWeight::new(4.0))
        );

        // Check arc weights preserved
        for (i, &state) in states[..3].iter().enumerate() {
            let arcs: Vec<_> = converted.arcs(state).collect();
            assert_eq!(arcs.len(), 1);
            assert_eq!(*arcs[0].weight.value(), (i + 1) as f64);
        }
    }

    #[test]
    fn test_weight_convert_complex_converter() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::new(5.0));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(3.0), s1));

        // Complex converter: log transformation with offset
        let converted: VectorFst<LogWeight> = weight_convert(&fst, |w| {
            let value = *w.value();
            if value > 0.0 {
                LogWeight::new((value + 1.0).ln() as f64)
            } else {
                LogWeight::zero()
            }
        })
        .unwrap();

        assert_eq!(converted.num_states(), 2);

        // Check transformed weights: ln(3+1) = ln(4), ln(5+1) = ln(6)
        let arcs: Vec<_> = converted.arcs(s0).collect();
        assert_eq!(arcs.len(), 1);
        assert!((*arcs[0].weight.value() - 4.0_f64.ln()).abs() < 1e-6);

        let final_weight = converted.final_weight(s1).unwrap();
        assert!((*final_weight.value() - 6.0_f64.ln()).abs() < 1e-6);
    }

    #[test]
    fn test_weight_convert_preserves_labels() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Arc with specific input/output labels
        fst.add_arc(s0, Arc::new(100, 200, TropicalWeight::new(1.5), s1));

        let converted: VectorFst<BooleanWeight> =
            weight_convert(&fst, |_| BooleanWeight::zero()).unwrap();

        let arcs: Vec<_> = converted.arcs(s0).collect();
        assert_eq!(arcs.len(), 1);
        assert_eq!(arcs[0].ilabel, 100);
        assert_eq!(arcs[0].olabel, 200);
        assert_eq!(arcs[0].nextstate, s1);
        assert_eq!(arcs[0].weight, BooleanWeight::zero());
    }

    #[test]
    fn test_weight_convert_epsilon_arcs() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Epsilon transition (label 0)
        fst.add_arc(s0, Arc::new(0, 0, TropicalWeight::new(0.1), s1));
        fst.add_arc(s1, Arc::new(1, 1, TropicalWeight::new(0.2), s2));

        let converted: VectorFst<BooleanWeight> =
            weight_convert(&fst, |_| BooleanWeight::one()).unwrap();

        assert_eq!(converted.num_states(), 3);
        assert_eq!(converted.num_arcs_total(), 2);

        // Check epsilon arc preserved
        let epsilon_arcs: Vec<_> = converted.arcs(s0).collect();
        assert_eq!(epsilon_arcs.len(), 1);
        assert_eq!(epsilon_arcs[0].ilabel, 0);
        assert_eq!(epsilon_arcs[0].olabel, 0);
        assert_eq!(epsilon_arcs[0].weight, BooleanWeight::one());
    }

    #[test]
    fn test_weight_convert_no_final_states() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        // No final states

        let converted: VectorFst<BooleanWeight> =
            weight_convert(&fst, |_| BooleanWeight::one()).unwrap();

        assert_eq!(converted.num_states(), 2);
        assert!(converted.start().is_some());

        // No final states in result
        let final_count = converted
            .states()
            .filter(|&s| converted.is_final(s))
            .count();
        assert_eq!(final_count, 0);

        // Arc should still be converted
        assert_eq!(converted.num_arcs_total(), 1);
    }

    #[test]
    fn test_weight_convert_identity_transformation() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::new(2.5));
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.5), s1));

        // Identity conversion (same type)
        let converted: VectorFst<TropicalWeight> = weight_convert(&fst, |w| *w).unwrap();

        assert_eq!(converted.num_states(), fst.num_states());
        assert_eq!(converted.start(), fst.start());
        assert_eq!(converted.num_arcs_total(), fst.num_arcs_total());

        // Weights should be identical
        assert_eq!(converted.final_weight(s1), fst.final_weight(s1));

        let orig_arcs: Vec<_> = fst.arcs(s0).collect();
        let conv_arcs: Vec<_> = converted.arcs(s0).collect();
        assert_eq!(orig_arcs.len(), conv_arcs.len());
        assert_eq!(orig_arcs[0].weight, conv_arcs[0].weight);
    }
}
