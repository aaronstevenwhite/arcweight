//! The union Gallic weight: finite sets of (label string, weight) pairs.

use crate::fst::Label;
use crate::semiring::traits::{Closure, Semiring, SemiringProperties};
use core::fmt;
use core::ops::{Add, Mul};
use num_traits::{One, Zero};

/// OpenFst's union Gallic weight (`GALLIC`): a finite set of pairs of a label
/// string and a weight of `W`, at most one pair per string.
///
/// Sum is the union of the sets, with the weights of pairs that have the
/// same string added in `W`; product is the set of pairwise products
/// (strings concatenated, weights multiplied), merged the same way. Zero is
/// the empty set and one the set holding the empty string with `W`'s one.
/// Pairs with a zero weight are dropped, so each value has one
/// representation: pairs sorted by string, no two with the same string, no
/// zero weight.
///
/// This is the weight OpenFst uses to determinize non-functional
/// transducers: unlike the restricted and left Gallic weights, whose sum is
/// only defined on equal strings or keeps the longest common prefix, the
/// union keeps every output string with its own weight.
///
/// # Laws
///
/// When `W` is a commutative semiring: sum is associative, commutative, and
/// idempotent exactly when `W`'s is; product is associative (not
/// commutative: strings concatenate) and distributes over sum on both sides;
/// zero annihilates. The kernel tests check these on random sets over the
/// counting semiring.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::semiring::gallic::UnionGallicWeight;
///
/// let a = UnionGallicWeight::singleton(vec![1], TropicalWeight::new(1.0));
/// let b = UnionGallicWeight::singleton(vec![2], TropicalWeight::new(2.0));
/// let c = UnionGallicWeight::singleton(vec![1], TropicalWeight::new(0.5));
/// let s = a.plus(&b).plus(&c);
/// // two strings; the weights of string [1] are added (tropical min)
/// assert_eq!(s.pairs(), &[(vec![1], TropicalWeight::new(0.5)), (vec![2], TropicalWeight::new(2.0))]);
/// let p = s.times(&UnionGallicWeight::singleton(vec![3], TropicalWeight::new(1.0)));
/// assert_eq!(p.pairs()[0], (vec![1, 3], TropicalWeight::new(1.5)));
/// ```
#[derive(Clone, Debug, PartialEq, PartialOrd)]
pub struct UnionGallicWeight<W: Semiring> {
    pairs: Vec<(Vec<Label>, W)>,
}

impl<W: Semiring> UnionGallicWeight<W> {
    /// Returns the set holding one pair (the empty set when `weight` is
    /// zero).
    pub fn singleton(labels: Vec<Label>, weight: W) -> Self {
        Self::from_pairs(vec![(labels, weight)])
    }

    /// Returns the set of the given pairs, with the weights of pairs that
    /// share a string added and zero weights dropped.
    pub fn from_pairs(mut pairs: Vec<(Vec<Label>, W)>) -> Self {
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        let mut out: Vec<(Vec<Label>, W)> = Vec::with_capacity(pairs.len());
        for (l, w) in pairs {
            match out.last_mut() {
                Some((pl, pw)) if *pl == l => *pw = pw.plus(&w),
                _ => out.push((l, w)),
            }
        }
        out.retain(|(_, w)| !Semiring::is_zero(w));
        UnionGallicWeight { pairs: out }
    }

    /// Returns the pairs, sorted by string.
    pub fn pairs(&self) -> &[(Vec<Label>, W)] {
        &self.pairs
    }
}

impl<W: Semiring> fmt::Display for UnionGallicWeight<W> {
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

impl<W: Semiring> Zero for UnionGallicWeight<W> {
    fn zero() -> Self {
        UnionGallicWeight { pairs: Vec::new() }
    }

    fn is_zero(&self) -> bool {
        self.pairs.is_empty()
    }
}

impl<W: Semiring> One for UnionGallicWeight<W> {
    fn one() -> Self {
        Self::singleton(Vec::new(), W::one())
    }
}

impl<W: Semiring> Add for UnionGallicWeight<W> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let mut pairs = self.pairs;
        pairs.extend(rhs.pairs);
        Self::from_pairs(pairs)
    }
}

impl<W: Semiring> Mul for UnionGallicWeight<W> {
    type Output = Self;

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

impl<W: Semiring> Semiring for UnionGallicWeight<W> {
    type Value = Vec<(Vec<Label>, W)>;

    /// Returns the set of the given pairs (see [`Self::from_pairs`]).
    fn new(value: Self::Value) -> Self {
        Self::from_pairs(value)
    }

    fn value(&self) -> &Self::Value {
        &self.pairs
    }

    fn properties() -> SemiringProperties {
        let w = W::properties();
        SemiringProperties {
            left_semiring: w.left_semiring,
            right_semiring: w.right_semiring,
            commutative: false,
            idempotent: w.idempotent,
            path: false,
        }
    }

    fn closure(&self) -> Closure<Self> {
        // a* = one when the set is empty; otherwise a non-empty string repeats
        // without end, and a set of empty-string pairs closes as W does.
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

impl<W> crate::semiring::Reversible for UnionGallicWeight<W>
where
    W: Semiring + crate::semiring::Reversible<Reverse = W>,
{
    type Reverse = UnionGallicWeight<W>;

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
