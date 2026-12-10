//! The union Gallic weight: finite sets of (label string, weight) pairs.

use super::weight::GallicWeight;
use crate::fst::Label;
use crate::semiring::traits::{Closure, Semiring, SemiringProperties};
use core::cmp::Ordering;
use core::fmt;
use core::ops::{Add, Mul};
use num_traits::{One, Zero};

/// Selects the union form of [`GallicWeight`]: a finite set of (string,
/// weight) pairs, at most one per string (OpenFst's `GALLIC`).
///
/// Sum is the union of the sets, with the weights of pairs that have the
/// same string added in `W`; product is the set of pairwise products
/// (strings concatenated, weights multiplied), merged the same way. Zero is
/// the empty set and one is $`\{(\varepsilon, \bar 1)\}`$. Pairs with a zero
/// weight are dropped and the pairs are kept in the military order of their
/// strings (shorter first, then by labels), so each value has one
/// representation and [`GallicWeight::pairs`] lists the pairs in the order
/// OpenFst's `GallicUnionWeightOptions::Compare` puts them.
///
/// This is the Gallic weight that can represent the output of a
/// non-functional transducer: the one-pair variants either merge different
/// strings into one ([`LeftGallic`](super::LeftGallic),
/// [`RightGallic`](super::RightGallic)), keep one of them
/// ([`MinGallic`](super::MinGallic)), or have no sum for them
/// ([`RestrictGallic`](super::RestrictGallic)).
///
/// # Laws
///
/// When `W` is a semiring with commutative sum: sum is associative and
/// commutative, idempotent exactly when `W`'s sum is; product is associative
/// (not commutative: strings concatenate); product distributes over sum on
/// the left when `W`'s does and on the right when `W`'s does; zero is the
/// identity of sum and annihilates in products; one is the identity of
/// product. Checked by `tests/kernel/semiring_laws.rs` over the counting and
/// tropical semirings, together with the sum of every string against a map
/// from strings to weights built in the test.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::semiring::gallic::UnionGallicWeight;
///
/// let a = UnionGallicWeight::<TropicalWeight>::singleton(vec![1], TropicalWeight::new(1.0));
/// let b = UnionGallicWeight::<TropicalWeight>::singleton(vec![2], TropicalWeight::new(2.0));
/// let c = UnionGallicWeight::<TropicalWeight>::singleton(vec![1], TropicalWeight::new(0.5));
/// let s = a.plus(&b).plus(&c);
/// // two strings; the weights of string [1] are added (tropical: the minimum)
/// assert_eq!(s.pairs(), &[(vec![1], TropicalWeight::new(0.5)), (vec![2], TropicalWeight::new(2.0))]);
/// let p = s.times(&UnionGallicWeight::singleton(vec![3], TropicalWeight::new(1.0)));
/// assert_eq!(p.pairs()[0], (vec![1, 3], TropicalWeight::new(1.5)));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SetGallic;

/// The union Gallic weight over `W`: [`GallicWeight`] with [`SetGallic`].
pub type UnionGallicWeight<W> = GallicWeight<W, SetGallic>;

/// Compares strings in the military order: shorter first, then by labels.
fn military(a: &[Label], b: &[Label]) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| a.cmp(b))
}

impl<W: Semiring> GallicWeight<W, SetGallic> {
    /// Returns the set holding one pair (the empty set when `weight` is
    /// zero).
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::semiring::gallic::UnionGallicWeight;
    ///
    /// let w = UnionGallicWeight::<TropicalWeight>::singleton(vec![1, 2], TropicalWeight::new(2.0));
    /// assert_eq!(w.num_pairs(), 1);
    /// assert!(Semiring::is_zero(&UnionGallicWeight::singleton(vec![1], TropicalWeight::zero())));
    /// ```
    pub fn singleton(labels: Vec<Label>, weight: W) -> Self {
        Self::from_pairs(vec![(labels, weight)])
    }

    /// Returns the set of the given pairs, with the weights of pairs that
    /// share a string added and zero weights dropped.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::UnionGallicWeight;
    /// use arcweight::semiring::IntegerWeight;
    ///
    /// let w = UnionGallicWeight::<IntegerWeight>::from_pairs(vec![
    ///     (vec![2, 1], IntegerWeight::new(1)),
    ///     (vec![3], IntegerWeight::new(2)),
    ///     (vec![2, 1], IntegerWeight::new(4)),
    ///     (vec![5], IntegerWeight::new(0)),
    /// ]);
    /// // military order: [3] before [2, 1]; the two [2, 1] pairs are added
    /// assert_eq!(w.pairs(), &[(vec![3], IntegerWeight::new(2)), (vec![2, 1], IntegerWeight::new(5))]);
    /// ```
    pub fn from_pairs(mut pairs: Vec<(Vec<Label>, W)>) -> Self {
        pairs.sort_by(|a, b| military(&a.0, &b.0));
        let mut out: Vec<(Vec<Label>, W)> = Vec::with_capacity(pairs.len());
        for (l, w) in pairs {
            match out.last_mut() {
                Some((pl, pw)) if *pl == l => *pw = pw.plus(&w),
                _ => out.push((l, w)),
            }
        }
        out.retain(|(_, w)| !Semiring::is_zero(w));
        Self::from_raw(out)
    }

    /// Returns the pairs, in the military order of their strings.
    pub fn pairs(&self) -> &[(Vec<Label>, W)] {
        &self.pairs
    }

    /// Returns the number of pairs (zero for the semiring's zero).
    pub fn num_pairs(&self) -> usize {
        self.pairs.len()
    }
}

impl<W: Semiring> fmt::Display for GallicWeight<W, SetGallic> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{{")?;
        for (i, (l, w)) in self.pairs.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{l:?}/{w}")?;
        }
        write!(f, "}}")
    }
}

impl<W: Semiring> Zero for GallicWeight<W, SetGallic>
where
    W::Value: Send + Sync,
{
    fn zero() -> Self {
        Self::from_raw(Vec::new())
    }

    fn is_zero(&self) -> bool {
        self.pairs.is_empty()
    }
}

impl<W: Semiring> One for GallicWeight<W, SetGallic>
where
    W::Value: Send + Sync,
{
    fn one() -> Self {
        Self::singleton(Vec::new(), W::one())
    }
}

impl<W: Semiring> Add for GallicWeight<W, SetGallic>
where
    W::Value: Send + Sync,
{
    type Output = Self;

    /// Returns the sum ([`Semiring::plus`]).
    fn add(self, rhs: Self) -> Self {
        let mut pairs = self.pairs;
        pairs.extend(rhs.pairs);
        Self::from_pairs(pairs)
    }
}

impl<W: Semiring> Mul for GallicWeight<W, SetGallic>
where
    W::Value: Send + Sync,
{
    type Output = Self;

    /// Returns the product ([`Semiring::times`]).
    fn mul(self, rhs: Self) -> Self {
        let mut pairs = Vec::with_capacity(self.pairs.len() * rhs.pairs.len());
        for (l1, w1) in &self.pairs {
            for (l2, w2) in &rhs.pairs {
                let mut l = l1.clone();
                l.extend_from_slice(l2);
                pairs.push((l, w1.times(w2)));
            }
        }
        Self::from_pairs(pairs)
    }
}

impl<W: Semiring> Semiring for GallicWeight<W, SetGallic>
where
    W::Value: Send + Sync,
{
    type Value = Vec<(Vec<Label>, W)>;

    /// Returns the set of the given pairs (see [`GallicWeight::from_pairs`]).
    fn new(value: Self::Value) -> Self {
        Self::from_pairs(value)
    }

    fn value(&self) -> &Self::Value {
        &self.pairs
    }

    fn plus(&self, other: &Self) -> Self {
        self.clone() + other.clone()
    }

    fn times(&self, other: &Self) -> Self {
        self.clone() * other.clone()
    }

    /// Left distributive when `W` is, right distributive when `W` is,
    /// idempotent when `W` is; never commutative (strings concatenate) and
    /// never a path semiring (a sum of two strings is neither summand).
    fn properties() -> SemiringProperties {
        let w = W::properties();
        SemiringProperties {
            left_semiring: w.left_semiring,
            right_semiring: w.right_semiring,
            commutative: false,
            idempotent: w.idempotent,
            path: false,
            zero_sum_free: w.zero_sum_free,
        }
    }

    fn approx_eq(&self, other: &Self, epsilon: f64) -> bool {
        self.pairs.len() == other.pairs.len()
            && self
                .pairs
                .iter()
                .zip(&other.pairs)
                .all(|((l1, w1), (l2, w2))| l1 == l2 && w1.approx_eq(w2, epsilon))
    }

    fn closure(&self) -> Closure<Self> {
        // a* = one when the set is empty; a set of empty-string pairs is one
        // pair, closed as W closes its weight; a non-empty string repeats
        // without end, so the sum has infinitely many strings.
        if self.pairs.is_empty() {
            return Closure::Converges(Self::one());
        }
        if self.pairs.iter().all(|(l, _)| l.is_empty()) {
            return match self.pairs[0].1.closure() {
                Closure::Converges(s) => Closure::Converges(Self::singleton(Vec::new(), s)),
                Closure::Diverges => Closure::Diverges,
                Closure::Unknown => Closure::Unknown,
            };
        }
        Closure::Diverges
    }
}

impl<W> crate::semiring::Reversible for GallicWeight<W, SetGallic>
where
    W: Semiring + crate::semiring::Reversible<Reverse = W>,
    W::Value: Send + Sync,
{
    type Reverse = GallicWeight<W, SetGallic>;

    /// Reverses every string and weight: `(a ⊗ b)` reversed is `b` reversed
    /// times `a` reversed, since the strings concatenate in the other order.
    fn reverse(&self) -> Self::Reverse {
        Self::from_pairs(
            self.pairs
                .iter()
                .map(|(l, w)| (l.iter().rev().copied().collect(), w.reverse()))
                .collect(),
        )
    }
}
