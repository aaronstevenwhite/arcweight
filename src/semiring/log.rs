//! Log semiring implementation.
//!
//! The log semiring provides numerically stable computation over probabilities by
//! working in the logarithmic domain, avoiding underflow issues with very small
//! probabilities.
//!
//! # References
//!
//! - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
//!   *Journal of Automata, Languages and Combinatorics*, 7(3), 321–350.
//!
//! - Mohri, M., Pereira, F., & Riley, M. (2002). Weighted finite-state transducers in
//!   speech recognition. *Computer Speech & Language*, 16(1), 69–88.

use super::traits::*;
use core::fmt;
use core::ops::{Add, Mul};
use num_traits::{One, Zero};
use ordered_float::OrderedFloat;

/// Log weight for numerically stable probability computation.
///
/// The **log semiring** addresses numerical stability issues inherent in probability
/// computation by working in the negative log domain. This enables handling of very
/// small probabilities (e.g., $`10^{-100}`$) that would underflow in linear probability
/// space, while maintaining mathematically equivalent probabilistic semantics.
///
/// # Mathematical Definition
///
/// The log semiring is defined as $`(\mathbb{R} \cup \{+\infty\}, \oplus_{\log}, +, +\infty, 0)`$:
///
/// | Operation | Definition | Interpretation |
/// |-----------|------------|----------------|
/// | $`a \oplus b`$ | $`-\log(e^{-a} + e^{-b})`$ | Combine probabilities |
/// | $`a \otimes b`$ | $`a + b`$ | Multiply probabilities |
/// | $`\bar{0}`$ | $`+\infty`$ | Impossible event ($`p = 0`$) |
/// | $`\bar{1}`$ | $`0`$ | Certain event ($`p = 1`$) |
///
/// # Relationship to Probability Semiring
///
/// The log semiring is isomorphic to the probability semiring through the transformation
/// $`w = -\log p`$ where $`p`$ is a probability:
///
/// - If $`p, q`$ are probabilities: $`-\log p \oplus -\log q = -\log(p + q)`$
/// - If $`p, q`$ are probabilities: $`-\log p \otimes -\log q = -\log(p \times q)`$
///
/// This preserves probabilistic semantics while providing numerical stability.
///
/// # Use Cases
///
/// ## Large-Vocabulary Speech Recognition
/// ```rust
/// use arcweight::prelude::*;
///
/// // Acoustic model probabilities (very small values)
/// let acoustic_prob = LogWeight::from_probability(1e-50);  // Converts to log space
/// let language_prob = LogWeight::from_probability(0.001);
///
/// // Combine probabilities safely
/// let combined = acoustic_prob.times(&language_prob);  // Multiplication in log space
///
/// // Convert back to probability if needed
/// let final_prob = combined.to_probability();
/// println!("Final probability: {:.2e}", final_prob);  // ~1e-53
/// ```
///
/// ## Machine Translation with Large Models
/// ```rust
/// use arcweight::prelude::*;
///
/// // Translation model scores (often very small probabilities)
/// let phrase_prob = LogWeight::from_probability(1e-20);
/// let alignment_prob = LogWeight::from_probability(1e-15);
/// let reordering_prob = LogWeight::from_probability(0.1);
///
/// // Combine all model scores
/// let translation_score = phrase_prob
///     .times(&alignment_prob)
///     .times(&reordering_prob);
///
/// // Alternative translations (add probabilities)
/// let alternative1 = LogWeight::from_probability(1e-35);
/// let alternative2 = LogWeight::from_probability(2e-35);
/// let combined_alternatives = alternative1.plus(&alternative2);  // LogSumExp
/// ```
///
/// ## Neural Language Model Integration
/// ```rust
/// use arcweight::prelude::*;
///
/// // Softmax probabilities from neural networks
/// let word_probs = vec![
///     LogWeight::from_probability(0.4),   // Most likely word
///     LogWeight::from_probability(0.3),   // Second choice
///     LogWeight::from_probability(0.2),   // Third choice
///     LogWeight::from_probability(0.1),   // Least likely
/// ];
///
/// // Compute probability of any of these words
/// let any_word_prob = word_probs.into_iter()
///     .fold(LogWeight::zero(), |acc, prob| acc.plus(&prob));
///
/// // Should be close to 1.0 (sum of probabilities)
/// assert!((any_word_prob.to_probability() - 1.0).abs() < 1e-10);
/// ```
///
/// ## Sequence Analysis in Bioinformatics
/// ```rust
/// use arcweight::prelude::*;
///
/// // DNA sequence alignment with very long sequences
/// let base_prob = LogWeight::from_probability(0.25);  // Each base equally likely
/// let sequence_length = 1000;
///
/// // Probability of specific sequence (would underflow in linear space)
/// let mut sequence_prob = LogWeight::one();
/// for _ in 0..sequence_length {
///     sequence_prob = sequence_prob.times(&base_prob);
/// }
///
/// // Convert to scientific notation for display
/// println!("Sequence probability: {:.2e}", sequence_prob.to_probability());
/// ```
///
/// # Working with FSTs
///
/// ```rust
/// use arcweight::prelude::*;
///
/// let log_p1 = LogWeight::from_probability(0.5);   // Convert from probability
/// let log_p2 = LogWeight::from_probability(0.25);  // Convert from probability
///
/// // Addition performs log-sum-exp (combines probabilities)
/// let sum = log_p1 + log_p2;  // -log(0.5 + 0.25) = -log(0.75)
/// assert!((sum.to_probability() - 0.75).abs() < 1e-6);
///
/// // Multiplication is addition in log space (multiplies probabilities)
/// let product = log_p1 * log_p2;  // -log(0.5 × 0.25) = -log(0.125)
/// assert!((product.to_probability() - 0.125).abs() < 1e-10);
///
/// // Identity elements
/// assert_eq!(LogWeight::zero(), LogWeight::INFINITY);  // Impossible event
/// assert_eq!(LogWeight::one(), LogWeight::new(0.0));   // Certain event
/// ```
///
/// # Numerical Stability Implementation
///
/// The log semiring implements numerically stable log-sum-exp operation:
/// ```text
/// -log(e^(-a) + e^(-b)) = -max(a,b) - log(1 + e^(-|a-b|))
/// ```
///
/// This formulation prevents overflow/underflow by:
/// - Working with the larger magnitude value first
/// - Computing the difference in a stable manner
/// - Using the identity: `log(1 + x) ≈ x` for small `x`
///
/// # Performance Characteristics
///
/// - **Arithmetic:** Addition is expensive (log-sum-exp), multiplication is O(1)
/// - **Memory:** 8 bytes per weight (single f64)
/// - **Precision:** Double precision for high-accuracy probability computation
/// - **Conversion:** Efficient probability ↔ log conversions available
/// - **Range:** Handles probabilities from ~10^-308 to 1.0
///
/// # Conversion Utilities
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Convert from probability to log weight
/// let prob = 0.001;
/// let log_weight = LogWeight::from_probability(prob);
/// assert_eq!(log_weight.value(), &(-prob.ln()));
///
/// // Convert back to probability
/// let recovered_prob = log_weight.to_probability();
/// assert!((recovered_prob - prob).abs() < 1e-15);
///
/// // Handle edge cases
/// let zero_prob = LogWeight::from_probability(0.0);
/// assert!(<LogWeight as num_traits::Zero>::is_zero(&zero_prob));
/// assert_eq!(zero_prob.to_probability(), 0.0);
/// ```
///
/// # Advanced Usage
///
/// ## Normalization in Log Space
/// ```rust
/// use arcweight::prelude::*;
///
/// // Normalize a probability distribution in log space
/// let log_probs = vec![
///     LogWeight::new(1.0),  // Unnormalized log probabilities
///     LogWeight::new(2.0),
///     LogWeight::new(0.5),
/// ];
///
/// // Compute log partition function (log of sum of probabilities)
/// let log_z = log_probs.iter()
///     .fold(LogWeight::zero(), |acc, &p| acc.plus(&p));
///
/// // Normalize each probability
/// let normalized: Vec<_> = log_probs.iter()
///     .map(|&p| p.divide(&log_z, DivideType::Any).unwrap().unwrap())
///     .collect();
///
/// // Verify normalization (sum should be 1.0)
/// let sum = normalized.iter()
///     .fold(LogWeight::zero(), |acc, &p| acc.plus(&p));
/// assert!((sum.to_probability() - 1.0).abs() < 1e-10);
/// ```
///
/// # Integration with FST Algorithms
///
/// Log weights work with all FST algorithms while providing numerical stability:
/// - **Shortest Path:** Finds maximum probability paths
/// - **Forward-Backward:** Stable computation of path probabilities
/// - **Composition:** Combines probabilistic models
/// - **Determinization:** Maintains probability distributions
///
/// # Algebraic Properties
///
/// - **Commutative:** Both $`\oplus`$ and $`\otimes`$ are commutative
/// - **Not idempotent:** $`a \oplus a \neq a`$ in general
/// - **No path property:** $`a \oplus b \notin \{a, b\}`$ in general
/// - **Divisible:** Division is subtraction: $`a \oslash b = a - b`$
///
/// # See Also
///
/// - [`ProbabilityWeight`](crate::semiring::ProbabilityWeight) for simple probability computation
/// - [`TropicalWeight`](crate::semiring::TropicalWeight) for optimization problems
///
/// # References
///
/// - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
///   *Journal of Automata, Languages and Combinatorics*, 7(3), 321–350.
///
/// - Mohri, M., Pereira, F., & Riley, M. (2002). Weighted finite-state transducers in
///   speech recognition. *Computer Speech & Language*, 16(1), 69–88.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Eq, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogWeight(OrderedFloat<f64>);

impl LogWeight {
    /// Positive infinity (zero element)
    pub const INFINITY: Self = Self(OrderedFloat(f64::INFINITY));

    /// Create a new log weight
    pub fn new(value: f64) -> Self {
        Self(OrderedFloat(value))
    }

    /// Convert from probability
    pub fn from_probability(p: f64) -> Self {
        if p == 0.0 {
            Self::INFINITY
        } else {
            Self::new(-p.ln())
        }
    }

    /// Convert to probability
    pub fn to_probability(&self) -> f64 {
        if self.0.is_infinite() {
            0.0
        } else {
            (-*self.0).exp()
        }
    }
}

impl StarSemiring for LogWeight {
    /// Returns `a* = -ln(1 / (1 - e^{-a}))`, the closure when `a > 0`
    /// (probability below one), and `-∞` (probability `+∞`, the value of the
    /// divergent series) otherwise; [`Semiring::closure`] reports the
    /// divergence instead.
    fn star(&self) -> Self {
        match self.closure() {
            Closure::Converges(s) => s,
            _ => Self::new(f64::NEG_INFINITY),
        }
    }
}

impl core::str::FromStr for LogWeight {
    type Err = core::num::ParseFloatError;

    /// Parses a value written by `Display`, or by OpenFst (`Infinity`).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        super::normalize_float_text(s).parse::<f64>().map(Self::new)
    }
}

impl fmt::Display for LogWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_infinite() {
            // `-∞` is a divergent cost, not the zero `∞`
            write!(f, "{}∞", if self.0.is_sign_negative() { "-" } else { "" })
        } else {
            let value = self.0;
            write!(f, "{value}")
        }
    }
}

impl Zero for LogWeight {
    fn zero() -> Self {
        Self::INFINITY
    }

    fn is_zero(&self) -> bool {
        // zero is the cost +inf; a cost of -inf is an infinite mass (a
        // divergent closure), not zero.
        *self.0 == f64::INFINITY
    }
}

impl One for LogWeight {
    fn one() -> Self {
        Self::new(0.0)
    }
}

impl Add for LogWeight {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        if <Self as num_traits::Zero>::is_zero(&self) {
            rhs
        } else if <Self as num_traits::Zero>::is_zero(&rhs) {
            self
        } else {
            let a = -*self.0;
            let b = -*rhs.0;
            Self::new(-(a.max(b) + (1.0 + (-(a - b).abs()).exp()).ln()))
        }
    }
}

impl Mul for LogWeight {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        if <Self as num_traits::Zero>::is_zero(&self) || <Self as num_traits::Zero>::is_zero(&rhs) {
            Self::zero()
        } else {
            Self(self.0 + rhs.0)
        }
    }
}

impl Semiring for LogWeight {
    fn sampling_mass(&self) -> Option<f64> {
        Some((-*self.value()).exp())
    }

    type Value = f64;

    fn new(value: Self::Value) -> Self {
        Self::new(value)
    }

    fn value(&self) -> &Self::Value {
        &self.0
    }

    fn closure(&self) -> Closure<Self> {
        // a* = 1 / (1 - p) with p = exp(-v); converges iff p < 1, that is v > 0.
        let v = *self.value();
        if v > 0.0 {
            Closure::Converges(Self::new((-(-v).exp_m1()).ln()))
        } else {
            Closure::Diverges
        }
    }

    fn properties() -> SemiringProperties {
        SemiringProperties {
            left_semiring: true,
            right_semiring: true,
            commutative: true,
            idempotent: false,
            path: false,
            zero_sum_free: true,
        }
    }

    fn approx_eq(&self, other: &Self, epsilon: f64) -> bool {
        if <Self as num_traits::Zero>::is_zero(self) && <Self as num_traits::Zero>::is_zero(other) {
            true
        } else {
            (self.0 - other.0).abs() < epsilon
        }
    }

    fn quantize(&self, delta: f64) -> Self {
        Self(OrderedFloat(super::quantize_value(self.0.0, delta)))
    }
}

/// By value: a smaller negated logarithm is more mass.
impl RankedSemiring for LogWeight {
    fn rank_cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl DivisibleSemiring for LogWeight {
    /// Commutative: every side divides alike (subtraction in log space).
    fn divide(&self, other: &Self, _side: DivideType) -> crate::Result<Option<Self>> {
        Ok(if <Self as num_traits::Zero>::is_zero(other) {
            None
        } else if <Self as num_traits::Zero>::is_zero(self) {
            Some(Self::zero())
        } else {
            Some(Self(self.0 - other.0))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::{One, Zero};

    #[test]
    fn test_log_weight_creation() {
        let w = LogWeight::new(2.0);
        assert_eq!(*w.value(), 2.0);
    }

    #[test]
    fn test_log_zero_one() {
        let zero = LogWeight::zero();
        let one = LogWeight::one();

        assert!(Semiring::is_zero(&zero));
        assert!(Semiring::is_one(&one));
        assert!(zero.value().is_infinite());
        assert_eq!(*one.value(), 0.0);
    }

    #[test]
    fn test_log_addition() {
        let w1 = LogWeight::new(1.0);
        let w2 = LogWeight::new(2.0);
        let result = w1.plus(&w2);

        // -log(exp(-1) + exp(-2)) ≈ 0.687
        assert!(result.approx_eq(&LogWeight::new(0.6867), 0.001));
    }

    #[test]
    fn test_log_multiplication() {
        let w1 = LogWeight::new(1.0);
        let w2 = LogWeight::new(2.0);
        let result = w1.times(&w2);

        assert_eq!(*result.value(), 3.0); // addition in log space
    }

    #[test]
    fn test_log_zero_operations() {
        let w = LogWeight::new(2.0);
        let zero = LogWeight::zero();

        // Adding zero returns the other weight
        assert_eq!(w.plus(&zero), w);
        assert_eq!(zero.plus(&w), w);

        // Multiplying by zero returns zero
        assert!(Semiring::is_zero(&w.times(&zero)));
        assert!(Semiring::is_zero(&zero.times(&w)));
    }

    #[test]
    fn test_log_one_operations() {
        let w = LogWeight::new(2.0);
        let one = LogWeight::one();

        let mul_result = w.times(&one);
        assert_eq!(mul_result, w);
    }

    #[test]
    fn test_log_display() {
        let w = LogWeight::new(2.5);
        let zero = LogWeight::zero();

        assert_eq!(format!("{w}"), "2.5");
        assert_eq!(format!("{zero}"), "∞");
    }

    #[test]
    fn test_log_division() {
        let w1 = LogWeight::new(5.0);
        let w2 = LogWeight::new(3.0);

        let result = w1.divide(&w2, DivideType::Any).unwrap().unwrap();
        assert_eq!(*result.value(), 2.0);

        // Division by zero should return None
        let zero = LogWeight::zero();
        assert!(w1.divide(&zero, DivideType::Any).unwrap().is_none());
    }

    #[test]
    fn test_log_from_to_probability() {
        // Test normal probability conversion
        let prob = 0.5;
        let log_weight = LogWeight::from_probability(prob);
        assert!((log_weight.value() - (-prob.ln())).abs() < 1e-10);
        assert!((log_weight.to_probability() - prob).abs() < 1e-10);

        // Test zero probability
        let zero_log = LogWeight::from_probability(0.0);
        assert!(Semiring::is_zero(&zero_log));
        assert_eq!(zero_log.to_probability(), 0.0);

        // Test very small probability
        let small_prob = 1e-100;
        let small_log = LogWeight::from_probability(small_prob);
        assert!((small_log.to_probability() - small_prob).abs() < small_prob * 1e-10);
    }

    #[test]
    fn test_log_properties() {
        let props = LogWeight::properties();
        assert!(props.left_semiring);
        assert!(props.right_semiring);
        assert!(props.commutative);
        assert!(!props.idempotent);
        assert!(!props.path);
    }

    #[test]
    fn test_log_approx_eq() {
        let w1 = LogWeight::new(2.000_001);
        let w2 = LogWeight::new(2.0);

        assert!(w1.approx_eq(&w2, 0.001));
        assert!(!w1.approx_eq(&w2, 0.000_000_1));
    }

    #[test]
    fn test_log_operator_overloads() {
        let w1 = LogWeight::new(1.0);
        let w2 = LogWeight::new(2.0);

        // Test + operator (log-sum-exp)
        let sum = w1 + w2;
        assert!(sum.approx_eq(&LogWeight::new(0.6867), 0.001));

        // Test * operator (addition in log space)
        assert_eq!(w1 * w2, LogWeight::new(3.0));
    }

    #[test]
    fn test_log_identity_laws() {
        let w = LogWeight::new(2.0);
        let zero = LogWeight::zero();
        let one = LogWeight::one();

        // Additive identity
        assert_eq!(w + zero, w);
        assert_eq!(zero + w, w);

        // Multiplicative identity
        assert_eq!(w * one, w);
        assert_eq!(one * w, w);

        // Annihilation by zero
        assert!(Semiring::is_zero(&(w * zero)));
        assert!(Semiring::is_zero(&(zero * w)));
    }

    #[test]
    fn test_log_semiring_axioms() {
        let a = LogWeight::new(1.0);
        let b = LogWeight::new(2.0);
        let c = LogWeight::new(3.0);
        let tolerance = 1e-10;

        // Associativity of addition
        assert!(((a + b) + c).approx_eq(&(a + (b + c)), tolerance));

        // Associativity of multiplication
        assert_eq!((a * b) * c, a * (b * c));

        // Commutativity of addition
        assert_eq!(a + b, b + a);

        // Commutativity of multiplication
        assert_eq!(a * b, b * a);

        // Distributivity (approximate due to log-sum-exp)
        assert!(((a + b) * c).approx_eq(&((a * c) + (b * c)), tolerance));
    }
}
