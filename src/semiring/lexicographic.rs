//! The lexicographic semiring over two naturally ordered semirings.

use super::{Closure, NaturallyOrderedSemiring, Reversible, Semiring, SemiringProperties};
use core::cmp::Ordering;
use core::fmt;
use core::ops::{Add, Mul};
use num_traits::{One, Zero};
use std::sync::OnceLock;

/// A pair of weights ordered lexicographically: the sum of two pairs is the
/// one that is better in the [natural order](NaturallyOrderedSemiring) of the
/// first component, ties broken by the natural order of the second; the
/// product is componentwise.
///
/// With $`\le_1`$ and $`\le_2`$ the natural orders of the components,
///
/// $$`
/// (a_1, a_2) \oplus (b_1, b_2) =
/// \begin{cases}
/// (a_1, a_2) & \text{if } a_1 <_1 b_1, \text{ or } a_1 = b_1 \text{ and } a_2 \le_2 b_2, \\
/// (b_1, b_2) & \text{otherwise,}
/// \end{cases}
/// \qquad
/// (a_1, a_2) \otimes (b_1, b_2) = (a_1 \otimes_1 b_1,\ a_2 \otimes_2 b_2).
/// `$$
///
/// Zero is $`(\bar 0_1, \bar 0_2)`$ and one is $`(\bar 1_1, \bar 1_2)`$. The
/// sum is selective, so the semiring has the path property and a total
/// natural order, and [`shortest_path`](crate::algorithms::shortest_path())
/// over it returns the paths whose weight is least in the first component
/// and, among those, least in the second. It is OpenFst's
/// `LexicographicWeight`.
///
/// The semiring laws hold on the weights whose components are both zero or
/// both non-zero. A pair with exactly one zero component is accepted (as
/// OpenFst accepts it), but distributivity can fail for it: with tropical
/// components, $`(1, 5) \oplus (2, 1) = (1, 5)`$, while multiplying both by
/// $`(\infty, 0)`$ gives $`(\infty, 5)`$ and $`(\infty, 1)`$, whose sum is
/// $`(\infty, 1)`$.
///
/// [`ProductWeight`](super::ProductWeight) holds the same pairs with the
/// componentwise sum; [`From`] converts between the two without loss, and
/// [`lexicographic_shortest_path`](crate::algorithms::lexicographic_shortest_path)
/// runs a shortest-path search over a product-weighted machine in this order.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
///
/// let a = LexicographicWeight::new(TropicalWeight::new(1.0), TropicalWeight::new(5.0));
/// let b = LexicographicWeight::new(TropicalWeight::new(1.0), TropicalWeight::new(2.0));
/// let c = LexicographicWeight::new(TropicalWeight::new(0.5), TropicalWeight::new(9.0));
/// // equal first components: the second decides.
/// assert_eq!(a.plus(&b), b);
/// // the first component decides before the second is looked at.
/// assert_eq!(b.plus(&c), c);
/// assert_eq!(
///     a.times(&c),
///     LexicographicWeight::new(TropicalWeight::new(1.5), TropicalWeight::new(14.0))
/// );
/// ```
///
/// # References
///
/// - Cyril Allauzen, Michael Riley, Johan Schalkwyk, Wojciech Skut, and
///   Mehryar Mohri. 2007. OpenFst: A general and efficient weighted
///   finite-state transducer library. In *Implementation and Application of
///   Automata (CIAA 2007)*, LNCS 4783, Springer, 11–23.
///   <https://doi.org/10.1007/978-3-540-76336-9_3>
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LexicographicWeight<W1: Semiring, W2: Semiring> {
    /// The first component, compared first.
    pub w1: W1,
    /// The second component, compared when the first components are equal.
    pub w2: W2,
    #[cfg_attr(feature = "serde", serde(skip))]
    cached_value: OnceLock<(W1::Value, W2::Value)>,
}

impl<W1: Semiring, W2: Semiring> LexicographicWeight<W1, W2> {
    /// Returns the pair `(w1, w2)`.
    pub fn new(w1: W1, w2: W2) -> Self {
        Self {
            w1,
            w2,
            cached_value: OnceLock::new(),
        }
    }
}

impl<W1, W2> LexicographicWeight<W1, W2>
where
    W1: NaturallyOrderedSemiring,
    W2: NaturallyOrderedSemiring,
{
    fn lex_cmp(&self, other: &Self) -> Ordering {
        self.w1
            .natural_cmp(&other.w1)
            .then_with(|| self.w2.natural_cmp(&other.w2))
    }
}

impl<W1: Semiring, W2: Semiring> fmt::Display for LexicographicWeight<W1, W2> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.w1, self.w2)
    }
}

impl<W1: Semiring, W2: Semiring> PartialEq for LexicographicWeight<W1, W2> {
    fn eq(&self, other: &Self) -> bool {
        self.w1 == other.w1 && self.w2 == other.w2
    }
}

impl<W1: Semiring + Eq, W2: Semiring + Eq> Eq for LexicographicWeight<W1, W2> {}

impl<W1: Semiring, W2: Semiring> PartialOrd for LexicographicWeight<W1, W2> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match self.w1.partial_cmp(&other.w1) {
            Some(Ordering::Equal) => self.w2.partial_cmp(&other.w2),
            o => o,
        }
    }
}

impl<W1: Semiring + Ord, W2: Semiring + Ord> Ord for LexicographicWeight<W1, W2> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.w1.cmp(&other.w1).then_with(|| self.w2.cmp(&other.w2))
    }
}

impl<W1, W2> std::hash::Hash for LexicographicWeight<W1, W2>
where
    W1: Semiring + std::hash::Hash,
    W2: Semiring + std::hash::Hash,
{
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.w1.hash(state);
        self.w2.hash(state);
    }
}

impl<W1, W2> Zero for LexicographicWeight<W1, W2>
where
    W1: NaturallyOrderedSemiring,
    W2: NaturallyOrderedSemiring,
{
    fn zero() -> Self {
        Self::new(W1::zero(), W2::zero())
    }
    fn is_zero(&self) -> bool {
        Semiring::is_zero(&self.w1) && Semiring::is_zero(&self.w2)
    }
}

impl<W1, W2> One for LexicographicWeight<W1, W2>
where
    W1: NaturallyOrderedSemiring,
    W2: NaturallyOrderedSemiring,
{
    fn one() -> Self {
        Self::new(W1::one(), W2::one())
    }
}

impl<W1, W2> Add for LexicographicWeight<W1, W2>
where
    W1: NaturallyOrderedSemiring,
    W2: NaturallyOrderedSemiring,
{
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if self.lex_cmp(&rhs) == Ordering::Greater {
            rhs
        } else {
            self
        }
    }
}

impl<W1, W2> Mul for LexicographicWeight<W1, W2>
where
    W1: NaturallyOrderedSemiring,
    W2: NaturallyOrderedSemiring,
{
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.w1.times(&rhs.w1), self.w2.times(&rhs.w2))
    }
}

impl<W1, W2> Semiring for LexicographicWeight<W1, W2>
where
    W1: NaturallyOrderedSemiring,
    W2: NaturallyOrderedSemiring,
    W1::Value: Send + Sync,
    W2::Value: Send + Sync,
{
    type Value = (W1::Value, W2::Value);

    fn new(value: Self::Value) -> Self {
        Self::new(W1::new(value.0), W2::new(value.1))
    }

    fn value(&self) -> &Self::Value {
        self.cached_value
            .get_or_init(|| (self.w1.value().clone(), self.w2.value().clone()))
    }

    fn plus(&self, other: &Self) -> Self {
        if self.lex_cmp(other) == Ordering::Greater {
            other.clone()
        } else {
            self.clone()
        }
    }

    fn times(&self, other: &Self) -> Self {
        Self::new(self.w1.times(&other.w1), self.w2.times(&other.w2))
    }

    fn plus_assign(&mut self, other: &Self) {
        if self.lex_cmp(other) == Ordering::Greater {
            *self = other.clone();
        }
    }

    fn times_assign(&mut self, other: &Self) {
        *self = self.times(other);
    }

    fn properties() -> SemiringProperties {
        let p1 = W1::properties();
        let p2 = W2::properties();
        SemiringProperties {
            left_semiring: true,
            right_semiring: true,
            commutative: p1.commutative && p2.commutative,
            idempotent: true,
            path: true,
            zero_sum_free: true,
        }
    }

    fn approx_eq(&self, other: &Self, epsilon: f64) -> bool {
        self.w1.approx_eq(&other.w1, epsilon) && self.w2.approx_eq(&other.w2, epsilon)
    }

    // in an idempotent semiring with a total natural order whose one is the
    // best element below a, a* = 1 ⊕ a ⊕ a² ⊕ ... = 1 ⊕ a when a is not
    // better than one; otherwise the powers keep improving and the sum
    // does not exist.
    fn closure(&self) -> Closure<Self> {
        let one = <Self as One>::one();
        if self.lex_cmp(&one) == Ordering::Less {
            Closure::Diverges
        } else {
            Closure::Converges(one)
        }
    }
}

impl<W1, W2> NaturallyOrderedSemiring for LexicographicWeight<W1, W2>
where
    W1: NaturallyOrderedSemiring,
    W2: NaturallyOrderedSemiring,
    W1::Value: Send + Sync,
    W2::Value: Send + Sync,
{
    fn natural_cmp(&self, other: &Self) -> Ordering {
        self.lex_cmp(other)
    }
}

impl<W1, W2> Reversible for LexicographicWeight<W1, W2>
where
    W1: NaturallyOrderedSemiring + Reversible<Reverse = W1>,
    W2: NaturallyOrderedSemiring + Reversible<Reverse = W2>,
    W1::Value: Send + Sync,
    W2::Value: Send + Sync,
{
    type Reverse = Self;
    fn reverse(&self) -> Self {
        self.clone()
    }
}

impl<W1: Semiring, W2: Semiring> From<super::ProductWeight<W1, W2>>
    for LexicographicWeight<W1, W2>
{
    fn from(p: super::ProductWeight<W1, W2>) -> Self {
        Self::new(p.w1, p.w2)
    }
}

impl<W1: Semiring, W2: Semiring> From<LexicographicWeight<W1, W2>>
    for super::ProductWeight<W1, W2>
{
    fn from(l: LexicographicWeight<W1, W2>) -> Self {
        super::ProductWeight::new(l.w1, l.w2)
    }
}

impl<W1, W2> Default for LexicographicWeight<W1, W2>
where
    W1: NaturallyOrderedSemiring,
    W2: NaturallyOrderedSemiring,
{
    fn default() -> Self {
        <Self as Zero>::zero()
    }
}
