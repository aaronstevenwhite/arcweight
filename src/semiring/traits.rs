//! Core semiring traits for weight types.
//!
//! This module defines the fundamental algebraic abstractions for FST weight systems.
//! The traits here form the foundation for all semiring implementations and enable
//! generic algorithms that work across different weight types.
//!
//! # Overview
//!
//! The core traits are:
//!
//! - [`Semiring`]: Base trait for all weight types with $`\oplus`$ and $`\otimes`$ operations
//! - [`SemiringProperties`]: Characterizes algebraic properties for algorithm optimization
//! - [`DivisibleSemiring`]: Adds division operation for weight pushing
//! - [`StarSemiring`]: Adds Kleene closure for epsilon removal
//! - [`NaturallyOrderedSemiring`]: Provides compatible ordering
//! - [`InvertibleSemiring`]: Provides multiplicative inverses
//!
//! # References
//!
//! - Kuich, W., & Salomaa, A. (1986). *Semirings, Automata, Languages*. EATCS Monographs
//!   on Theoretical Computer Science, Vol. 5. Springer-Verlag.
//!
//! - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
//!   *Journal of Automata, Languages and Combinatorics*, 7(3), 321–350.

use core::fmt::{Debug, Display};
use core::ops::{Add, Mul};
use num_traits::{One, Zero};

/// The result of [`Semiring::closure`].
#[derive(Debug, Clone, PartialEq)]
pub enum Closure<W> {
    /// The series converges to this weight.
    Converges(W),
    /// The series does not converge.
    Diverges,
    /// The semiring does not say.
    Unknown,
}

/// Core semiring trait defining algebraic operations for weights.
///
/// A **semiring** is an algebraic structure $`(K, \oplus, \otimes, \bar{0}, \bar{1})`$ that
/// generalizes arithmetic while relaxing some requirements. In the context of weighted
/// FSTs, semirings provide the mathematical framework for combining weights along paths
/// and across alternative paths.
///
/// # Mathematical Definition
///
/// A semiring consists of:
/// - A set $`K`$ of elements (weights)
/// - Binary operation $`\oplus : K \times K \to K`$ (addition, combining alternatives)
/// - Binary operation $`\otimes : K \times K \to K`$ (multiplication, extending paths)
/// - Additive identity $`\bar{0} \in K`$ (represents impossibility or "no path")
/// - Multiplicative identity $`\bar{1} \in K`$ (represents free/zero-cost transition)
///
/// # Semiring Axioms
///
/// For all $`a, b, c \in K`$:
///
/// 1. **$(K, \oplus, \bar{0})$ is a commutative monoid:**
///    - Associativity: $`(a \oplus b) \oplus c = a \oplus (b \oplus c)`$
///    - Commutativity: $`a \oplus b = b \oplus a`$
///    - Identity: $`a \oplus \bar{0} = \bar{0} \oplus a = a`$
///
/// 2. **$(K, \otimes, \bar{1})$ is a monoid:**
///    - Associativity: $`(a \otimes b) \otimes c = a \otimes (b \otimes c)`$
///    - Identity: $`a \otimes \bar{1} = \bar{1} \otimes a = a`$
///
/// 3. **$\otimes$ distributes over $\oplus$:**
///    - Left: $`a \otimes (b \oplus c) = (a \otimes b) \oplus (a \otimes c)`$
///    - Right: $`(a \oplus b) \otimes c = (a \otimes c) \oplus (b \otimes c)`$
///
/// 4. **$\bar{0}$ is an annihilator for $\otimes$:**
///    - $`a \otimes \bar{0} = \bar{0} \otimes a = \bar{0}`$
///
/// # Implementation Guidelines
///
/// When implementing a custom semiring:
///
/// 1. **Verify all semiring axioms** are satisfied (associativity, commutativity of $`\oplus`$,
///    distributivity, identity elements, annihilation)
/// 2. **Use efficient implementations** for `plus()` and `times()` as they are called frequently
/// 3. **Override `approx_eq()`** for floating-point weights to handle numerical precision
/// 4. **Set appropriate `SemiringProperties`** to enable algorithm optimizations
/// 5. **Consider numerical stability** for probabilistic semirings (use log domain when needed)
///
/// # Examples
///
/// ## Using Existing Semirings
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Tropical semiring for shortest path
/// let w1 = TropicalWeight::new(2.5);
/// let w2 = TropicalWeight::new(1.8);
/// let sum = w1.plus(&w2);      // min(2.5, 1.8) = 1.8
/// let product = w1.times(&w2); // 2.5 + 1.8 = 4.3
///
/// // Boolean semiring for recognition
/// let b1 = BooleanWeight::one();  // true
/// let b2 = BooleanWeight::zero(); // false
/// let or_result = b1.plus(&b2);   // true OR false = true
/// let and_result = b1.times(&b2); // true AND false = false
/// ```
///
/// ## Custom Semiring Implementation
///
/// ```rust
/// use arcweight::prelude::*;
/// use num_traits::{Zero, One};
/// use std::ops::{Add, Mul};
/// use std::fmt;
///
/// // Lexicographic semiring (primary_cost, secondary_count)
/// #[derive(Debug, Clone, PartialEq, PartialOrd, Eq, Ord, Hash)]
/// pub struct LexWeight {
///     cost: u32,  // Using u32 for total ordering
///     count: u32,
/// }
///
/// impl fmt::Display for LexWeight {
///     fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
///         write!(f, "({}, {})", self.cost, self.count)
///     }
/// }
///
/// impl Add for LexWeight {
///     type Output = Self;
///     fn add(self, other: Self) -> Self {
///         self.plus(&other)
///     }
/// }
///
/// impl Mul for LexWeight {
///     type Output = Self;
///     fn mul(self, other: Self) -> Self {
///         self.times(&other)
///     }
/// }
///
/// impl Zero for LexWeight {
///     fn zero() -> Self {
///         Self { cost: u32::MAX, count: 0 }  // Infinite cost for zero
///     }
///     
///     fn is_zero(&self) -> bool {
///         self.cost == u32::MAX
///     }
/// }
///
/// impl One for LexWeight {
///     fn one() -> Self {
///         Self { cost: 0, count: 0 }  // Zero cost for identity
///     }
/// }
///
/// impl Semiring for LexWeight {
///     type Value = (u32, u32);
///     
///     fn new(value: Self::Value) -> Self {
///         Self { cost: value.0, count: value.1 }
///     }
///     
///     fn value(&self) -> &Self::Value {
///         // In practice this would store a tuple field
///         unimplemented!("Would need tuple storage for this")
///     }
///     
///     fn plus(&self, other: &Self) -> Self {
///         // Lexicographic minimum
///         if self.cost < other.cost ||
///            (self.cost == other.cost && self.count <= other.count) {
///             self.clone()
///         } else {
///             other.clone()
///         }
///     }
///     
///     fn times(&self, other: &Self) -> Self {
///         Self {
///             cost: self.cost + other.cost,
///             count: self.count + other.count,
///         }
///     }
///     
///     fn properties() -> SemiringProperties {
///         SemiringProperties {
///             left_semiring: true,
///             right_semiring: true,
///             commutative: true,
///             idempotent: false,
///             path: false,
///             zero_sum_free: false,
///         }
///     }
///     
///     fn approx_eq(&self, other: &Self, _epsilon: f64) -> bool {
///         self == other
///     }
/// }
///
/// // Example usage
/// let w1 = LexWeight { cost: 5, count: 2 };
/// let w2 = LexWeight { cost: 3, count: 1 };
/// let sum = w1.plus(&w2);  // (3, 1) - lexicographically smaller
/// let product = w1.times(&w2);  // (8, 3) - costs and counts add
/// assert_eq!(sum, w2);
/// assert_eq!(product.cost, 8);
/// ```
///
/// # Common Semirings
///
/// - **[`TropicalWeight`]:** Min-plus algebra for shortest paths
/// - **[`LogWeight`]:** Log semiring for probabilistic computations  
/// - **[`BooleanWeight`]:** Boolean algebra for recognition
/// - **[`ProbabilityWeight`]:** Standard probability semiring
///
/// # Performance Considerations
///
/// - **In-place operations:** Use `plus_assign()` and `times_assign()` when possible
/// - **Numerical stability:** Use [`LogWeight`] instead of [`ProbabilityWeight`] for small probabilities
/// - **Custom semirings:** Profile addition and multiplication operations as they're called frequently
///
/// # See Also
///
/// - [`DivisibleSemiring`] for semirings supporting division
/// - [`StarSemiring`] for semirings supporting Kleene closure
/// - [`NaturallyOrderedSemiring`] for semirings with compatible ordering
/// - [`InvertibleSemiring`] for semirings with multiplicative inverses
///
/// # References
///
/// - Kuich, W., & Salomaa, A. (1986). *Semirings, Automata, Languages*. EATCS Monographs
///   on Theoretical Computer Science, Vol. 5. Springer-Verlag.
///
/// - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
///   *Journal of Automata, Languages and Combinatorics*, 7(3), 321–350.
///
/// [`TropicalWeight`]: crate::semiring::TropicalWeight
/// [`LogWeight`]: crate::semiring::LogWeight
/// [`BooleanWeight`]: crate::semiring::BooleanWeight
/// [`ProbabilityWeight`]: crate::semiring::ProbabilityWeight
pub trait Semiring:
    Clone
    + Debug
    + Display
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + Mul<Output = Self>
    + Zero
    + One
    + Send
    + Sync
    + 'static
{
    /// Type of the underlying value
    type Value: Clone + Debug + PartialEq + PartialOrd;

    /// Create a new weight from a value
    fn new(value: Self::Value) -> Self;

    /// Get the underlying value
    fn value(&self) -> &Self::Value;

    /// Semiring addition (⊕)
    fn plus(&self, other: &Self) -> Self {
        self.clone() + other.clone()
    }

    /// Semiring multiplication (⊗)
    fn times(&self, other: &Self) -> Self {
        self.clone() * other.clone()
    }

    /// In-place semiring addition
    fn plus_assign(&mut self, other: &Self) {
        *self = self.plus(other);
    }

    /// In-place semiring multiplication  
    fn times_assign(&mut self, other: &Self) {
        *self = self.times(other);
    }

    /// Check if weight is zero (additive identity)
    fn is_zero(&self) -> bool {
        self == &Self::zero()
    }

    /// Check if weight is one (multiplicative identity)
    fn is_one(&self) -> bool {
        self == &Self::one()
    }

    /// Semiring properties
    fn properties() -> SemiringProperties {
        SemiringProperties::default()
    }

    /// Approximate equality for floating-point weights
    fn approx_eq(&self, other: &Self, _epsilon: f64) -> bool {
        self == other
    }

    /// Returns the weight rounded to a grid of step `delta`, as OpenFst's
    /// `Quantize`: each real value `v` becomes $`\lfloor v / \delta + 1/2
    /// \rfloor \delta`$, and infinities are kept. Weights that differ by
    /// floating-point rounding then compare equal, unless they lie on either
    /// side of a rounding boundary. The default returns the weight
    /// unchanged, which is right for weights without real values.
    fn quantize(&self, _delta: f64) -> Self {
        self.clone()
    }

    /// Returns the closure (Kleene star) of the weight,
    /// $`a^* = \bigoplus_{n \ge 0} a^n`$, when it is known to exist.
    ///
    /// The default is [`Closure::Unknown`]. Implementations return
    /// [`Closure::Converges`] with the star when the series converges in the
    /// semiring (exactly, or in the limit for real-valued semirings) and
    /// [`Closure::Diverges`] when it does not. Shortest distance uses it to
    /// close cycles exactly and to refuse divergent ones.
    fn closure(&self) -> Closure<Self> {
        Closure::Unknown
    }

    /// Returns the weight read as a non-negative sampling mass, when the
    /// semiring has such a reading.
    ///
    /// Weighted random generation
    /// ([`randgen`](crate::algorithms::randgen())) samples arcs in proportion
    /// to it. The probability and real semirings return the value (`None` for
    /// a negative real), the log and tropical semirings `e^{-v}` (their values
    /// are negated logarithms, as in OpenFst's log-probability arc selector),
    /// the Boolean semiring 1 or 0, and the integer semiring its value when
    /// non-negative. The default is `None`.
    fn sampling_mass(&self) -> Option<f64> {
        None
    }
}

/// Properties of a semiring that determine algorithmic optimizations and guarantees.
///
/// These properties characterize the mathematical structure of a semiring and enable
/// algorithm implementers to choose appropriate optimizations, select efficient data
/// structures, and guarantee correctness of iterative procedures.
///
/// # Mathematical Properties
///
/// ## Distributivity Properties
///
/// - **Left semiring:** Multiplication distributes from the left:
///   $`c \otimes (a \oplus b) = (c \otimes a) \oplus (c \otimes b)`$
/// - **Right semiring:** Multiplication distributes from the right:
///   $`(a \oplus b) \otimes c = (a \otimes c) \oplus (b \otimes c)`$
///
/// These are OpenFst's `kLeftSemiring` and `kRightSemiring`.
///
/// Most practical semirings are both left and right semirings (true semirings).
///
/// ## Optimization Properties
///
/// - **Commutative:** Multiplication order doesn't matter: $`a \otimes b = b \otimes a`$
/// - **Idempotent:** Addition is idempotent: $`a \oplus a = a`$
/// - **Path property:** Addition selects one operand: $`a \oplus b \in \{a, b\}`$
///
/// # Algorithmic Implications
///
/// ## Idempotent Semirings
/// Enable optimization in shortest-path algorithms:
/// - **Convergence:** Guarantee that iterative algorithms terminate
/// - **Memoization:** Safe to cache intermediate results
/// - **Pruning:** Can eliminate dominated alternatives early
///
/// ## Path Property
/// Ensures that algorithms find actual optimal solutions:
/// - **Single path:** Addition selects rather than combines
/// - **Optimization:** Enables shortest-path semantics
/// - **Determinism:** Reproducible results with consistent tie-breaking
///
/// ## Zero-sum-freeness
/// No two non-zero weights sum to zero, as in the tropical, log,
/// probability and Boolean semirings and not in the real or integer ones.
/// Weighted determinization takes a subset's sum as its residual exactly
/// when this holds.
///
/// ## Commutativity
/// Allows reordering optimizations:
/// - **Parallel computation:** Operations can be reordered safely
/// - **Memory layout:** Can optimize for cache locality
/// - **Batch processing:** Can group operations efficiently
///
/// # Examples by Semiring Type
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Tropical: idempotent, path property, commutative
/// let props = TropicalWeight::properties();
/// assert!(props.idempotent);  // min(a, a) = a
/// assert!(props.path);        // min(a, b) ∈ {a, b}
/// assert!(props.commutative); // a + b = b + a
///
/// // Boolean: idempotent, path property, commutative  
/// let props = BooleanWeight::properties();
/// assert!(props.idempotent);  // a ∨ a = a
/// assert!(props.path);        // a ∨ b ∈ {a, b}
/// assert!(props.commutative); // a ∧ b = b ∧ a
///
/// // Probability: NOT idempotent, NOT path property, commutative
/// let props = ProbabilityWeight::properties();
/// assert!(!props.idempotent); // p + p ≠ p (usually)
/// assert!(!props.path);       // p + q ∉ {p, q} (usually)
/// assert!(props.commutative); // p × q = q × p
/// ```
///
/// # Performance Optimization Guidelines
///
/// ## For Idempotent Semirings
/// - Use hash-based duplicate elimination
/// - Implement early termination in iterative algorithms
/// - Cache results of expensive computations
///
/// ## For Path Property Semirings  
/// - Implement efficient priority queues for shortest-path algorithms
/// - Use deterministic tie-breaking for reproducible results
/// - Optimize for single-path extraction rather than path enumeration
///
/// ## For Commutative Semirings
/// - Reorder operations for numerical stability
/// - Use SIMD instructions for batch operations
/// - Optimize memory access patterns
///
/// # See Also
///
/// - [`Semiring::properties`] method for querying these properties
/// - FST algorithms that leverage these properties for optimization
///
/// # References
///
/// - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
///   *Journal of Automata, Languages and Combinatorics*, 7(3), 321–350.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemiringProperties {
    /// Left semiring: product distributes over sum on the left,
    /// c ⊗ (a ⊕ b) = (c ⊗ a) ⊕ (c ⊗ b) (OpenFst's `kLeftSemiring`)
    pub left_semiring: bool,
    /// Right semiring: product distributes over sum on the right,
    /// (a ⊕ b) ⊗ c = (a ⊗ c) ⊕ (b ⊗ c) (OpenFst's `kRightSemiring`)
    pub right_semiring: bool,
    /// Commutative: a ⊗ b = b ⊗ a
    pub commutative: bool,
    /// Idempotent: a ⊕ a = a
    pub idempotent: bool,
    /// Path property: a ⊕ b ∈ {a, b}
    pub path: bool,
    /// Zero-sum-free: a ⊕ b = 0̄ only when a = b = 0̄. Weighted
    /// determinization normalizes a subset by the sum of its weights where
    /// this holds; where it does not (signed weights), a subset of non-zero
    /// weights can sum to zero, and it is normalized by its least non-zero
    /// weight instead.
    pub zero_sum_free: bool,
}

impl Default for SemiringProperties {
    fn default() -> Self {
        Self {
            left_semiring: true,
            right_semiring: true,
            commutative: false,
            idempotent: false,
            path: false,
            zero_sum_free: false,
        }
    }
}

/// The side of a product a division undoes, as OpenFst's `DivideType`.
///
/// For $`c = a \otimes b`$, left division by $`a`$ recovers $`b`$ and right
/// division by $`b`$ recovers $`a`$. In a commutative semiring the two
/// coincide and [`DivideType::Any`] names either; a non-commutative
/// semiring refuses [`DivideType::Any`], since the side decides the
/// quotient there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DivideType {
    /// Left division: `c.divide(a, Left)` is a $`b`$ with
    /// $`a \otimes b = c`$ (OpenFst's `DIVIDE_LEFT`).
    Left,
    /// Right division: `c.divide(b, Right)` is an $`a`$ with
    /// $`a \otimes b = c`$ (OpenFst's `DIVIDE_RIGHT`).
    Right,
    /// Division in a commutative semiring, where left and right division
    /// coincide (OpenFst's `DIVIDE_ANY`).
    Any,
}

impl DivideType {
    /// The requirement a semiring that refuses this side names, for
    /// [`Error::SemiringRequirement`](crate::Error::SemiringRequirement).
    pub fn requirement(self) -> &'static str {
        match self {
            DivideType::Left => "left division",
            DivideType::Right => "right division",
            DivideType::Any => "division on either side (a commutative semiring)",
        }
    }

    /// The error with which a semiring refuses division on this side.
    pub fn refused(self) -> crate::Error {
        crate::Error::SemiringRequirement {
            algorithm: "divide",
            requirement: self.requirement(),
        }
    }
}

/// Trait for weights that can be divided.
///
/// A **divisible semiring** supports a division operation, the partial
/// inverse of multiplication, enabling algorithms such as weighted
/// determinization, weight pushing and minimization. In a non-commutative
/// semiring division has a side ([`DivideType`]); each algorithm states the
/// side it needs.
///
/// # Contract
///
/// For $`c = a \otimes b`$:
///
/// - `c.divide(&a, DivideType::Left)` is `Ok(Some(q))` with
///   $`a \otimes q = c`$, when such a $`q`$ exists;
/// - `c.divide(&b, DivideType::Right)` is `Ok(Some(q))` with
///   $`q \otimes b = c`$, when such a $`q`$ exists;
/// - `c.divide(&x, DivideType::Any)` is either, in a commutative semiring,
///   where they coincide.
///
/// The result is `Ok(None)` when no quotient exists, for instance when
/// dividing by zero ($`\bar{0}`$), or, for strings, when the divisor's
/// string is not a prefix (left) or suffix (right) of the dividend's. A
/// semiring that does not implement a side refuses it with
/// [`Error::SemiringRequirement`](crate::Error::SemiringRequirement) naming
/// the side ([`DivideType::refused`]); every non-commutative semiring
/// refuses [`DivideType::Any`].
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Tropical semiring supports division
/// let a = TropicalWeight::new(5.0);
/// let b = TropicalWeight::new(2.0);
/// let c = a.times(&b); // 5.0 + 2.0 = 7.0
///
/// // Division: c / b = a, on either side (the semiring is commutative)
/// assert_eq!(c.divide(&b, DivideType::Any)?, Some(a)); // 7.0 - 2.0 = 5.0
/// assert_eq!(c.divide(&b, DivideType::Left)?, Some(a));
/// # Ok::<(), arcweight::Error>(())
/// ```
///
/// # See Also
///
/// - [`TropicalWeight`] implements this trait (division is subtraction)
/// - [`LogWeight`] implements this trait (division is subtraction in log space)
/// - [`ProbabilityWeight`] implements this trait (standard division)
/// - [`BooleanWeight`] implements this trait (`a / true = a`; division by
///   `false`, the zero, is undefined)
/// - [`GallicWeight`] implements left division (its divisor's string removed
///   from the front) and right division (from the end), and refuses
///   [`DivideType::Any`]
///
/// # References
///
/// - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
///   *Journal of Automata, Languages and Combinatorics*, 7(3), 321–350.
///
/// [`TropicalWeight`]: crate::semiring::TropicalWeight
/// [`LogWeight`]: crate::semiring::LogWeight
/// [`ProbabilityWeight`]: crate::semiring::ProbabilityWeight
/// [`BooleanWeight`]: crate::semiring::BooleanWeight
/// [`GallicWeight`]: crate::semiring::gallic::GallicWeight
pub trait DivisibleSemiring: Semiring {
    /// Divides `self` by `other` on the side `side`: `Ok(None)` when no
    /// quotient exists, and an error naming the side when the semiring does
    /// not implement it.
    ///
    /// # Errors
    ///
    /// [`Error::SemiringRequirement`](crate::Error::SemiringRequirement)
    /// when the semiring does not divide on `side`.
    fn divide(&self, other: &Self, side: DivideType) -> crate::Result<Option<Self>>;
}

/// Trait for weights that support star operation (Kleene closure).
///
/// `star` is the total form of [`Semiring::closure`], which is the one
/// definition of the closure in the crate (shortest distance, epsilon
/// removal and the exact closure of cyclic components use `closure`):
///
/// - when `closure()` is [`Closure::Converges`]`(x)`, `star()` is `x`;
/// - when `closure()` is [`Closure::Diverges`], `star()` is the limit of the
///   divergent series in the type: `-∞` for [`TropicalWeight`] and
///   [`LogWeight`] (an infinitely good cost, an infinite mass), `+∞` for
///   [`ProbabilityWeight`];
/// - `closure()` is never [`Closure::Unknown`] for a type implementing this
///   trait.
///
/// These laws, and the fixed point `a* = 1 ⊕ a ⊗ a*` wherever the closure
/// converges, are checked for every implementation by property tests
/// (`tests/kernel/semiring_laws.rs`).
///
/// The **star semiring** enables Kleene closure operations, which compute the infinite
/// sum representing all possible path repetitions. This is essential for epsilon
/// removal algorithms and cyclic path analysis in FSTs.
///
/// # Mathematical Definition
///
/// The **Kleene star** (or closure) of a weight $`w`$ is defined as:
///
/// $`w^* = \bigoplus_{i=0}^{\infty} w^i = \bar{1} \oplus w \oplus w^2 \oplus w^3 \oplus \cdots`$
///
/// For this to be well-defined, the semiring must be **k-closed**, meaning the
/// infinite sum converges (either finitely or to a limit).
///
/// ## Convergence Conditions
///
/// Different semirings have different convergence properties:
///
/// - **Tropical:** $`w^* = \bar{1}`$ for $`w \geq 0`$ (converges immediately);
///   $`-\infty`$ for $`w < 0`$
/// - **Boolean:** $`w^* = \bar{1}`$ for all $`w`$ (always converges)
/// - **Probability:** $`w^* = \frac{1}{1-w}`$ for $`w < 1`$ (geometric series)
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
///
/// use arcweight::semiring::Closure;
///
/// // Boolean semiring: w* = true for every w
/// assert_eq!(BooleanWeight::zero().star(), BooleanWeight::one());
///
/// // tropical: 0 for a non-negative cost, -inf (divergent) for a negative one
/// assert_eq!(TropicalWeight::new(2.0).star(), TropicalWeight::one());
/// assert_eq!(*TropicalWeight::new(-1.0).star().value(), f32::NEG_INFINITY);
/// assert_eq!(TropicalWeight::new(-1.0).closure(), Closure::Diverges);
///
/// // probability: the geometric series
/// assert_eq!(ProbabilityWeight::new(0.5).star(), ProbabilityWeight::new(2.0));
/// ```
///
/// # Applications
///
/// - **Closure algorithms:** Computing transitive closure of FSTs
/// - **Cycle analysis:** Finding optimal paths through cycles
/// - **Regular expression:** Implementing Kleene star operator
///
/// # See Also
///
/// - [`BooleanWeight`] implements this trait
/// - [`TropicalWeight`] implements this trait
/// - [`ProbabilityWeight`] implements this trait
///
/// # References
///
/// - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
///   *Journal of Automata, Languages and Combinatorics*, 7(3), 321–350.
///
/// - Kuich, W., & Salomaa, A. (1986). *Semirings, Automata, Languages*. Chapter 4:
///   "The algebraic theory of regular expressions." Springer-Verlag.
///
/// [`BooleanWeight`]: crate::semiring::BooleanWeight
/// [`TropicalWeight`]: crate::semiring::TropicalWeight
/// [`ProbabilityWeight`]: crate::semiring::ProbabilityWeight
/// [`LogWeight`]: crate::semiring::LogWeight
pub trait StarSemiring: Semiring {
    /// Star operation: w* = 1 ⊕ w ⊕ w² ⊕ ...
    fn star(&self) -> Self;
}

/// A selective semiring compared in its natural order.
///
/// The *natural order* of an idempotent semiring is `a ≤ b` if and only if
/// `a ⊕ b = a`: `a` is at least as good as `b`. In a selective semiring
/// (`a ⊕ b` is always `a` or `b`, the path property) it is a total order, and
/// the path sum of a set of paths is the weight of its least path, so
/// shortest-path and pruning algorithms may search paths in natural order.
///
/// [`natural_cmp`](Self::natural_cmp) gives that order. It is not the order of
/// the [`Ord`] supertrait, which is a storage order (for maps and sorting) and
/// can run the other way: [`MaxWeight`](crate::semiring::MaxWeight) is ordered
/// by value, while its natural order puts the larger value first.
///
/// # Laws
///
/// For all `a`, `b`, `c`:
///
/// - `natural_cmp` is a total order, and `a.natural_cmp(&b)` is `Less` or
///   `Equal` exactly when `a.plus(&b) == a`;
/// - it is monotone: `a ≤ b` implies `a ⊗ c ≤ b ⊗ c` and `c ⊗ a ≤ c ⊗ b`;
/// - the semiring zero is the greatest element.
///
/// The tropical, min, max, and Boolean semirings implement it. The real,
/// probability, log, and product semirings do not: they are not idempotent, or
/// (product) not selective, so they have no total natural order.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use std::cmp::Ordering;
///
/// // in the max semiring, plus is max, so the larger value is better.
/// let (a, b) = (MaxWeight::new(3.0), MaxWeight::new(1.0));
/// assert_eq!(a.natural_cmp(&b), Ordering::Less);
/// assert_eq!(a.plus(&b), a);
/// ```
///
/// # References
///
/// - Mehryar Mohri. 2002. Semiring frameworks and algorithms for
///   shortest-distance problems. *Journal of Automata, Languages and
///   Combinatorics* 7, 3 (2002), 321–350.
///   <https://doi.org/10.25596/jalc-2002-321>
pub trait NaturallyOrderedSemiring: Semiring + Ord {
    /// Compares two weights in the natural order: `Less` means better.
    fn natural_cmp(&self, other: &Self) -> core::cmp::Ordering;

    /// Returns whether `self` is strictly better than `other`.
    fn natural_less(&self, other: &Self) -> bool {
        self.natural_cmp(other) == core::cmp::Ordering::Less
    }
}

/// A semiring with a total order in which a sum is at least as good as each
/// of its summands, used to rank strings by their weights.
///
/// [`n_best_strings`](crate::algorithms::n_best_strings) emits strings in
/// this order. The weight of a string is the ⊕ of the weights of its paths,
/// so in the tropical semiring a string ranks by its best path and in the log
/// and probability semirings by its total mass. A best-first search may stop
/// at a string when it is better than the ⊕ of every string still unexplored,
/// because by the second law that ⊕ is at least as good as each of them.
///
/// # Laws
///
/// For all `a`, `b`:
///
/// - `rank_cmp` is a total order, and `Less` means better;
/// - `a ⊕ b` is at least as good as `a` (and so as `b`);
/// - the semiring zero is the worst element.
///
/// The tropical weights rank by value (smaller is better), the log weight by
/// value (a negated logarithm: smaller is more mass), and the probability
/// weight by value (larger is better). The real and integer semirings have no
/// such order, because adding a negative weight makes a sum worse than its
/// summand; the min, max, and Boolean semirings have one (their natural
/// order) but are not divisible, so strings cannot be ranked by
/// determinization over them.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use std::cmp::Ordering;
///
/// // 0.5 + 0.25 has more mass than 0.5
/// let (a, b) = (LogWeight::new(0.5f64.ln().abs()), LogWeight::new(0.25f64.ln().abs()));
/// assert_eq!(a.plus(&b).rank_cmp(&a), Ordering::Less);
/// ```
pub trait RankedSemiring: Semiring {
    /// Compares two weights: `Less` means `self` is better.
    fn rank_cmp(&self, other: &Self) -> core::cmp::Ordering;
}

/// Trait for semirings that support multiplicative inverse operations.
///
/// An **invertible semiring** provides multiplicative inverses for non-zero elements,
/// enabling division-like operations and supporting algorithms that require
/// "undoing" multiplication operations. This is particularly useful for weight
/// pushing, normalization, and certain optimization procedures.
///
/// # Mathematical Definition
///
/// For an invertible semiring, each non-zero element $`a`$ has a multiplicative
/// inverse $`a^{-1}`$ such that:
///
/// $`a \otimes a^{-1} = a^{-1} \otimes a = \bar{1}`$
///
/// The zero element $`\bar{0}`$ typically has no inverse (division by zero is undefined).
///
/// # Relationship to Divisible Semirings
///
/// Invertible semirings are stronger than divisible semirings:
/// - **Divisible:** Can divide when the result exists  
/// - **Invertible:** Every element has an inverse (multiplicative group structure)
///
/// Many practical semirings are divisible but not invertible (e.g., tropical semiring).
///
/// # Applications
///
/// Invertible semirings enable specialized algorithms:
/// - **Weight pushing:** Redistributing weights for normalization
/// - **Matrix operations:** Implementing linear algebra over semirings
/// - **Formal series:** Manipulating power series with semiring coefficients
/// - **Constraint solving:** Solving systems of semiring equations
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // RealWeight implements InvertibleSemiring for real number arithmetic
/// let a = RealWeight::new(2.0);
/// let b = RealWeight::new(0.5);
///
/// // Multiplicative inverses exist for non-zero elements
/// if let Some(inv_a) = a.inverse() {
///     // inv_a is 0.5, since 2.0 * 0.5 = 1.0
///     let identity = a.times(&inv_a);
///     assert_eq!(identity, RealWeight::one());
/// }
///
/// if let Some(inv_b) = b.inverse() {
///     // inv_b is 2.0, since 0.5 * 2.0 = 1.0
///     let identity = b.times(&inv_b);
///     assert_eq!(identity, RealWeight::one());
/// }
///
/// // Zero element has no inverse
/// let zero = RealWeight::zero();
/// assert_eq!(zero.inverse(), None);
/// ```
///
/// # Implementation Considerations
///
/// When implementing this trait:
/// 1. **Numerical stability:** Handle floating-point precision issues
/// 2. **Zero handling:** Return `None` for zero elements  
/// 3. **Overflow protection:** Guard against division by very small numbers
/// 4. **Performance:** Optimize for common cases (powers of 2, etc.)
///
/// # Mathematical Properties
///
/// Invertible semirings often have additional structure:
/// - **Group property:** Non-zero elements form a multiplicative group
/// - **Field-like:** May approach field semantics with additive inverses
/// - **Unique factorization:** Enable canonical decompositions
///
/// # See Also
///
/// - [`DivisibleSemiring`] for weaker division operations
/// - [`RealWeight`] implements this trait
///
/// # References
///
/// - Kuich, W., & Salomaa, A. (1986). *Semirings, Automata, Languages*. Chapter 1:
///   "Semirings and formal power series." Springer-Verlag.
///
/// [`RealWeight`]: crate::semiring::RealWeight
pub trait InvertibleSemiring: Semiring {
    /// Compute multiplicative inverse
    ///
    /// Returns `Some(inverse)` if the inverse exists, `None` for zero element
    /// or if the inverse cannot be computed (e.g., numerical instability).
    ///
    /// # Mathematical Property
    ///
    /// If `Some(inv) = a.inverse()`, then `a.times(&inv)` should equal `Self::one()`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use arcweight::prelude::*;
    ///
    /// // RealWeight provides full InvertibleSemiring functionality
    /// let a = RealWeight::new(2.0);
    /// let b = RealWeight::new(0.5);
    ///
    /// // Multiplicative inverses exist for non-zero elements
    /// if let Some(inv_a) = a.inverse() {
    ///     // inv_a is 0.5, since 2.0 * 0.5 = 1.0
    ///     let identity = a.times(&inv_a);
    ///     assert_eq!(identity, RealWeight::one());
    /// }
    ///
    /// if let Some(inv_b) = b.inverse() {
    ///     // inv_b is 2.0, since 0.5 * 2.0 = 1.0
    ///     let identity = b.times(&inv_b);
    ///     assert_eq!(identity, RealWeight::one());
    /// }
    ///
    /// // Zero element has no inverse
    /// let zero = RealWeight::zero();
    /// assert_eq!(zero.inverse(), None);
    ///
    /// // Applications: weight normalization
    /// let weights = vec![
    ///     RealWeight::new(4.0),
    ///     RealWeight::new(2.0),
    ///     RealWeight::new(8.0),
    /// ];
    ///
    /// // Normalize by dividing by total (using inverses)
    /// let total = weights.iter().fold(RealWeight::zero(), |acc, w| acc.plus(w));
    /// if let Some(inv_total) = total.inverse() {
    ///     let normalized: Vec<_> = weights.iter()
    ///         .map(|w| w.times(&inv_total))
    ///         .collect();
    ///     
    ///     // Verify normalization: sum should equal 1.0
    ///     let sum = normalized.iter().fold(RealWeight::zero(), |acc, w| acc.plus(w));
    ///     assert!((sum.as_f64() - 1.0).abs() < 1e-10);
    /// }
    /// ```
    fn inverse(&self) -> Option<Self>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_semiring_properties_default() {
        let props = SemiringProperties::default();
        assert!(props.left_semiring);
        assert!(props.right_semiring);
        assert!(!props.commutative);
        assert!(!props.idempotent);
        assert!(!props.path);
    }

    #[test]
    fn test_tropical_weight_semiring() {
        let w1 = TropicalWeight::new(2.0);
        let w2 = TropicalWeight::new(3.0);
        let _w3 = TropicalWeight::new(1.0);

        // Test semiring addition (min operation)
        let sum = w1.plus(&w2);
        assert_eq!(sum, w1); // min(2.0, 3.0) = 2.0

        // Test semiring multiplication (addition operation)
        let product = w1.times(&w2);
        assert_eq!(product, TropicalWeight::new(5.0)); // 2.0 + 3.0 = 5.0

        // Test zero element
        let zero = TropicalWeight::zero();
        assert!(Semiring::is_zero(&zero));
        assert_eq!(w1.plus(&zero), w1);
        assert_eq!(w1.times(&zero), zero);

        // Test one element
        let one = TropicalWeight::one();
        assert!(Semiring::is_one(&one));
        assert_eq!(w1.times(&one), w1);

        // Test properties
        let props = TropicalWeight::properties();
        assert!(props.idempotent);
        assert!(props.path);
        assert!(props.commutative);
    }

    #[test]
    fn test_boolean_weight_semiring() {
        let true_w = BooleanWeight::one();
        let false_w = BooleanWeight::zero();

        // Test semiring addition (OR operation)
        assert_eq!(true_w.plus(&false_w), true_w);
        assert_eq!(false_w.plus(&false_w), false_w);
        assert_eq!(true_w.plus(&true_w), true_w);

        // Test semiring multiplication (AND operation)
        assert_eq!(true_w.times(&false_w), false_w);
        assert_eq!(true_w.times(&true_w), true_w);
        assert_eq!(false_w.times(&false_w), false_w);

        // Test zero and one
        assert!(Semiring::is_zero(&false_w));
        assert!(Semiring::is_one(&true_w));

        // Test properties
        let props = BooleanWeight::properties();
        assert!(props.idempotent);
        assert!(props.path);
        assert!(props.commutative);
    }

    #[test]
    fn test_semiring_axioms_tropical() {
        let a = TropicalWeight::new(1.0);
        let b = TropicalWeight::new(2.0);
        let c = TropicalWeight::new(3.0);
        let zero = TropicalWeight::zero();
        let one = TropicalWeight::one();

        // Test associativity of addition: (a + b) + c = a + (b + c)
        let left = a.plus(&b).plus(&c);
        let right = a.plus(&b.plus(&c));
        assert_eq!(left, right);

        // Test commutativity of addition: a + b = b + a
        assert_eq!(a.plus(&b), b.plus(&a));

        // Test additive identity: a + 0 = a
        assert_eq!(a.plus(&zero), a);

        // Test associativity of multiplication: (a * b) * c = a * (b * c)
        let left = a.times(&b).times(&c);
        let right = a.times(&b.times(&c));
        assert_eq!(left, right);

        // Test multiplicative identity: a * 1 = a
        assert_eq!(a.times(&one), a);

        // Test annihilation: a * 0 = 0
        assert_eq!(a.times(&zero), zero);
    }

    #[test]
    fn test_in_place_operations() {
        let mut w = TropicalWeight::new(5.0);
        let other = TropicalWeight::new(3.0);

        // Test plus_assign
        w.plus_assign(&other);
        assert_eq!(w, TropicalWeight::new(3.0)); // min(5.0, 3.0) = 3.0

        // Test times_assign
        w.times_assign(&other);
        assert_eq!(w, TropicalWeight::new(6.0)); // 3.0 + 3.0 = 6.0
    }

    #[test]
    fn test_approx_eq() {
        let w1 = TropicalWeight::new(1.0);
        let w2 = TropicalWeight::new(1.0);
        let w3 = TropicalWeight::new(2.0);

        // Test exact equality (same values)
        assert!(w1.approx_eq(&w2, f64::EPSILON));
        assert!(!w1.approx_eq(&w3, 0.0));

        // Default implementation just uses regular equality
        assert!(w1.approx_eq(&w2, 1e-6));
        assert!(!w1.approx_eq(&w3, 1e-6));
    }

    #[test]
    fn test_divisible_semiring_tropical() {
        let a = TropicalWeight::new(5.0);
        let b = TropicalWeight::new(2.0);
        let c = a.times(&b); // 5.0 + 2.0 = 7.0

        // Test division: c / b should equal a, on every side
        for side in [DivideType::Left, DivideType::Right, DivideType::Any] {
            assert_eq!(c.divide(&b, side).unwrap(), Some(a)); // 7.0 - 2.0 = 5.0
        }

        // Test division by zero should return None
        let zero = TropicalWeight::zero();
        assert!(c.divide(&zero, DivideType::Any).unwrap().is_none());
    }

    #[test]
    fn test_star_semiring_boolean() {
        let true_w = BooleanWeight::one();
        let false_w = BooleanWeight::zero();

        // Star of true should be true (can reach in 0 or more steps)
        assert_eq!(true_w.star(), true_w);

        // Star of false should be true (can reach in 0 steps via identity)
        assert_eq!(false_w.star(), true_w);
    }
}
