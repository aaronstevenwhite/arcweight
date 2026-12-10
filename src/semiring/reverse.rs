//! Reverse semirings, for reversing machines.
//!
//! The reverse of a machine reads every path backwards. Its path weight is
//! the product of the reversed path's arc weights in reverse order, which
//! equals the original path weight only in a commutative semiring. In
//! general the reverse machine is weighted in the *reverse semiring*: the
//! semiring with the same sum and the opposite product, $`a \otimes_R b =
//! b \otimes a`$. [`Reversible`] maps each weight to an isomorphic weight of
//! a semiring that represents the reverse semiring (as OpenFst's
//! `ReverseWeight`):
//!
//! | Semiring | Reverse | Map |
//! | --- | --- | --- |
//! | every commutative semiring in this crate | itself | identity |
//! | [`ProductWeight<A, B>`] | `ProductWeight<A::Reverse, B::Reverse>` | componentwise |
//! | [`StringWeight`] (left string semiring: sum is the longest common prefix) | [`RightStringWeight`] (sum is the longest common suffix) | reverse the string |
//! | [`GallicWeight`] with [`LeftGallic`] | with [`RightGallic`] | reverse the labels, reverse the weight |
//! | [`GallicWeight`] with [`RightGallic`] | with [`LeftGallic`] | the same |
//! | [`GallicWeight`] with [`RestrictGallic`] or [`MinGallic`] | same variant | the same |
//!
//! # Laws
//!
//! For weights `a`, `b`: `(a ⊕ b).reverse() == a.reverse() ⊕ b.reverse()`,
//! `(a ⊗ b).reverse() == b.reverse() ⊗ a.reverse()`, zero and one map to
//! zero and one, and `a.reverse().reverse() == a`. The kernel tests check
//! them on random weights.

use super::gallic::{GallicWeight, LeftGallic, MinGallic, RestrictGallic, RightGallic};
use super::{
    BooleanWeight, IntegerWeight, LogWeight, Max64Weight, MaxWeight, Min64Weight, MinWeight,
    ProbabilityWeight, ProductWeight, RealWeight, Semiring, SemiringProperties, StringWeight,
    Tropical64Weight, TropicalWeight,
};
use core::fmt;
use core::ops::{Add, Mul};
use num_traits::{One, Zero};

/// A semiring with a reverse semiring (see the [module documentation](self)).
pub trait Reversible: Semiring {
    /// The semiring that represents this one's reverse.
    type Reverse: Reversible<Reverse = Self>;

    /// Returns the weight's image in the reverse semiring.
    fn reverse(&self) -> Self::Reverse;
}

macro_rules! self_reverse {
    ($($t:ty),*) => {$(
        impl Reversible for $t {
            type Reverse = $t;
            fn reverse(&self) -> $t {
                self.clone()
            }
        }
    )*};
}

self_reverse!(
    TropicalWeight,
    LogWeight,
    ProbabilityWeight,
    RealWeight,
    BooleanWeight,
    IntegerWeight,
    MinWeight,
    MaxWeight,
    Tropical64Weight,
    Min64Weight,
    Max64Weight
);

impl<A, B> Reversible for ProductWeight<A, B>
where
    A: Reversible,
    B: Reversible,
    A::Value: Send + Sync,
    B::Value: Send + Sync,
    <A::Reverse as Semiring>::Value: Send + Sync,
    <B::Reverse as Semiring>::Value: Send + Sync,
{
    type Reverse = ProductWeight<A::Reverse, B::Reverse>;
    fn reverse(&self) -> Self::Reverse {
        ProductWeight::new(self.w1.reverse(), self.w2.reverse())
    }
}

/// The right string semiring over bytes: the sum of two strings is their
/// longest common suffix, the product is concatenation, zero is a distinct
/// element absorbing for the product and neutral for the sum, and one is
/// the empty string. It is the reverse of [`StringWeight`].
///
/// The value is `None` for zero and `Some(bytes)` otherwise.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RightStringWeight(Option<Vec<u8>>);

impl RightStringWeight {
    /// Returns the weight of the string `bytes`.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        RightStringWeight(Some(bytes))
    }

    /// Returns the string, or `None` for zero.
    pub fn as_bytes(&self) -> Option<&[u8]> {
        self.0.as_deref()
    }
}

impl fmt::Display for RightStringWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            None => write!(f, "zero"),
            Some(b) => match core::str::from_utf8(b) {
                Ok(s) => write!(f, "\"{s}\""),
                Err(_) => write!(f, "{b:?}"),
            },
        }
    }
}

impl Zero for RightStringWeight {
    fn zero() -> Self {
        RightStringWeight(None)
    }
    fn is_zero(&self) -> bool {
        self.0.is_none()
    }
}

impl One for RightStringWeight {
    fn one() -> Self {
        RightStringWeight(Some(Vec::new()))
    }
}

impl Add for RightStringWeight {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        match (self.0, rhs.0) {
            (None, x) | (x, None) => RightStringWeight(x),
            (Some(a), Some(b)) => {
                let n = a
                    .iter()
                    .rev()
                    .zip(b.iter().rev())
                    .take_while(|(x, y)| x == y)
                    .count();
                RightStringWeight(Some(suffix(&a, n)))
            }
        }
    }
}

/// Returns the last `n` bytes of `a`.
fn suffix(a: &[u8], n: usize) -> Vec<u8> {
    a[a.len().saturating_sub(n)..].to_vec()
}

impl Mul for RightStringWeight {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        match (self.0, rhs.0) {
            (Some(mut a), Some(b)) => {
                a.extend_from_slice(&b);
                RightStringWeight(Some(a))
            }
            _ => RightStringWeight(None),
        }
    }
}

impl Semiring for RightStringWeight {
    type Value = Option<Vec<u8>>;

    fn new(value: Self::Value) -> Self {
        RightStringWeight(value)
    }

    fn value(&self) -> &Self::Value {
        &self.0
    }

    fn properties() -> SemiringProperties {
        SemiringProperties {
            left_semiring: true,
            right_semiring: true,
            commutative: false,
            idempotent: true,
            path: false,
            zero_sum_free: true,
        }
    }
}

impl Reversible for StringWeight {
    type Reverse = RightStringWeight;
    fn reverse(&self) -> RightStringWeight {
        if Semiring::is_zero(self) {
            RightStringWeight(None)
        } else {
            RightStringWeight(Some(self.as_bytes().iter().rev().copied().collect()))
        }
    }
}

impl Reversible for RightStringWeight {
    type Reverse = StringWeight;
    fn reverse(&self) -> StringWeight {
        match &self.0 {
            None => <StringWeight as Zero>::zero(),
            Some(b) => StringWeight::from_bytes(b.iter().rev().copied().collect()),
        }
    }
}

macro_rules! gallic_reverse {
    ($from:ty => $to:ty) => {
        impl<W> Reversible for GallicWeight<W, $from>
        where
            W: Reversible,
            W::Value: Clone + Send + Sync,
            <W::Reverse as Semiring>::Value: Clone + Send + Sync,
        {
            type Reverse = GallicWeight<W::Reverse, $to>;
            fn reverse(&self) -> Self::Reverse {
                let labels: Vec<_> = self.labels().iter().rev().copied().collect();
                GallicWeight::<W::Reverse, $to>::from_labels(&labels, self.weight().reverse())
            }
        }
    };
}

gallic_reverse!(LeftGallic => RightGallic);
gallic_reverse!(RightGallic => LeftGallic);
gallic_reverse!(RestrictGallic => RestrictGallic);
gallic_reverse!(MinGallic => MinGallic);
