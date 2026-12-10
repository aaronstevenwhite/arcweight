//! Semiring trait implementations for GallicWeight.
//!
//! This module provides the core semiring trait implementations for `GallicWeight`,
//! enabling it to be used with all FST algorithms that operate on semiring weights.
//!
//! # Mathematical Properties
//!
//! The Gallic semiring satisfies all semiring axioms:
//! - **Associativity:** $`(a \oplus b) \oplus c = a \oplus (b \oplus c)`$
//! - **Commutativity:** Depends on variant and underlying semiring
//! - **Identity:** $`a \oplus \bar{0} = a`$ and $`a \otimes \bar{1} = a`$
//! - **Annihilation:** $`a \otimes \bar{0} = \bar{0}`$
//!
//! # References
//!
//! - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
//!   *Journal of Automata, Languages and Combinatorics*, 7(3), 321-350.

use super::variant::GallicVariant;
use super::weight::GallicWeight;
use crate::fst::Label;
use crate::semiring::{DivideType, DivisibleSemiring, Semiring, SemiringProperties};

// === Semiring Trait ===

impl<W, V> Semiring for GallicWeight<W, V>
where
    W: Semiring,
    V: GallicVariant,
    W::Value: Clone + Send + Sync,
{
    type Value = (Vec<Label>, W::Value);

    fn new(value: Self::Value) -> Self {
        Self::new(value.0, W::new(value.1))
    }

    /// Returns `(labels, weight value)`, built on first call and cached.
    fn value(&self) -> &Self::Value {
        self.cached_value
            .get_or_init(|| (self.labels().to_vec(), self.weight().value().clone()))
    }

    /// Returns the variant's sum; zero is the identity whatever the variant
    /// computes for it.
    fn plus(&self, other: &Self) -> Self {
        if Semiring::is_zero(self.weight()) {
            return other.clone();
        }
        if Semiring::is_zero(other.weight()) {
            return self.clone();
        }
        let (labels, weight) =
            V::plus(self.labels(), self.weight(), other.labels(), other.weight());
        Self::new(labels, weight)
    }

    /// Concatenates the strings and multiplies the weights; a zero factor
    /// gives the canonical zero.
    fn times(&self, other: &Self) -> Self {
        if Semiring::is_zero(self.weight()) || Semiring::is_zero(other.weight()) {
            return <Self as num_traits::Zero>::zero();
        }
        let mut labels = self.labels().to_vec();
        labels.extend_from_slice(other.labels());
        Self::new(labels, self.weight().times(other.weight()))
    }

    fn plus_assign(&mut self, other: &Self) {
        *self = Semiring::plus(self, other);
    }

    fn times_assign(&mut self, other: &Self) {
        *self = Semiring::times(self, other);
    }

    fn properties() -> SemiringProperties {
        V::properties::<W>()
    }

    fn approx_eq(&self, other: &Self, epsilon: f64) -> bool {
        self.labels() == other.labels() && self.weight().approx_eq(other.weight(), epsilon)
    }
}

// === DivisibleSemiring ===

impl<W, V> DivisibleSemiring for GallicWeight<W, V>
where
    W: DivisibleSemiring,
    V: GallicVariant,
    W::Value: Clone + Send + Sync,
{
    /// Left division removes `other`'s string from the front of `self`'s,
    /// right division from the end, and both divide the weights on the same
    /// side; `None` when `other`'s string is not a prefix (left) or suffix
    /// (right) of `self`'s, or the weights do not divide. Strings do not
    /// commute, so [`DivideType::Any`] is refused.
    ///
    /// # Errors
    ///
    /// [`Error::SemiringRequirement`](crate::Error::SemiringRequirement) for
    /// [`DivideType::Any`], and the errors of dividing the weights.
    fn divide(&self, other: &Self, side: DivideType) -> crate::Result<Option<Self>> {
        let (sl, ol) = (self.labels(), other.labels());
        if sl.len() < ol.len() {
            return Ok(None);
        }
        let rest = match side {
            DivideType::Left if sl.starts_with(ol) => sl[ol.len()..].to_vec(),
            DivideType::Right if sl.ends_with(ol) => sl[..sl.len() - ol.len()].to_vec(),
            DivideType::Left | DivideType::Right => return Ok(None),
            DivideType::Any => return Err(side.refused()),
        };
        Ok(self
            .weight()
            .divide(other.weight(), side)?
            .map(|w| Self::new(rest, w)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semiring::gallic::variants::{LeftGallic, MinGallic, RestrictGallic};
    use crate::semiring::{ProbabilityWeight, TropicalWeight};
    use num_traits::{One, Zero};

    #[test]
    fn test_gallic_zero_one() {
        type GW = GallicWeight<TropicalWeight, LeftGallic>;

        let zero = GW::zero();
        let one = GW::one();

        assert!(zero.labels().is_empty());
        assert!(Semiring::is_zero(&zero));
        assert!(Semiring::is_zero(zero.weight()));

        assert!(one.labels().is_empty());
        assert!(Semiring::is_one(one.weight()));
    }

    #[test]
    fn test_gallic_plus_left_variant() {
        type GW = GallicWeight<TropicalWeight, LeftGallic>;

        let w1 = GW::from_labels(&[1, 2, 3], TropicalWeight::new(1.0));
        let w2 = GW::from_labels(&[1, 2, 4], TropicalWeight::new(2.0));

        let result = w1.plus(&w2);
        assert_eq!(result.labels(), &[1, 2]); // LCP
        assert_eq!(*result.weight().value(), 1.0); // min(1.0, 2.0)
    }

    #[test]
    fn test_gallic_plus_min_variant() {
        type GW = GallicWeight<TropicalWeight, MinGallic>;

        let w1 = GW::from_labels(&[1, 2, 3], TropicalWeight::new(5.0));
        let w2 = GW::from_labels(&[4, 5, 6], TropicalWeight::new(3.0));

        let result = w1.plus(&w2);
        assert_eq!(result.labels(), &[4, 5, 6]); // Min weight labels
        assert_eq!(*result.weight().value(), 3.0);
    }

    #[test]
    fn test_gallic_plus_restrict_variant() {
        type GW = GallicWeight<TropicalWeight, RestrictGallic>;

        // Matching labels
        let w1 = GW::from_labels(&[1, 2, 3], TropicalWeight::new(1.0));
        let w2 = GW::from_labels(&[1, 2, 3], TropicalWeight::new(2.0));
        let result = w1.plus(&w2);
        assert_eq!(result.labels(), &[1, 2, 3]);
        assert_eq!(*result.weight().value(), 1.0);

        // Non-matching labels
        let w3 = GW::from_labels(&[1, 2, 4], TropicalWeight::new(1.0));
        let result_invalid = w1.plus(&w3);
        assert!(Semiring::is_zero(result_invalid.weight())); // Signals violation
    }

    #[test]
    fn test_gallic_times() {
        type GW = GallicWeight<TropicalWeight, LeftGallic>;

        let w1 = GW::from_labels(&[1, 2], TropicalWeight::new(1.0));
        let w2 = GW::from_labels(&[3, 4], TropicalWeight::new(2.0));

        let result = w1.times(&w2);
        assert_eq!(result.labels(), &[1, 2, 3, 4]); // Concatenated
        assert_eq!(*result.weight().value(), 3.0); // 1.0 + 2.0 (tropical)
    }

    #[test]
    fn test_gallic_operator_overloads() {
        type GW = GallicWeight<TropicalWeight, MinGallic>;

        let w1 = GW::from_labels(&[1, 2], TropicalWeight::new(5.0));
        let w2 = GW::from_labels(&[3, 4], TropicalWeight::new(3.0));

        // Test + operator (min selection)
        let sum = w1.clone() + w2.clone();
        assert_eq!(sum.labels(), &[3, 4]);

        // Test * operator (concatenation)
        let product = w1 * w2;
        assert_eq!(product.labels(), &[1, 2, 3, 4]);
    }

    #[test]
    fn test_gallic_identity_laws() {
        type GW = GallicWeight<TropicalWeight, LeftGallic>;

        let w = GW::from_labels(&[1, 2, 3], TropicalWeight::new(2.0));
        let zero = GW::zero();
        let one = GW::one();

        // Additive identity
        let w_plus_zero = w.clone().plus(&zero);
        assert_eq!(w_plus_zero.labels(), w.labels());
        // Weight: min(2.0, ∞) = 2.0

        // Multiplicative identity
        let w_times_one = w.clone().times(&one);
        assert_eq!(w_times_one.labels(), w.labels());
        assert_eq!(w_times_one.weight(), w.weight());

        // Annihilation by zero
        let w_times_zero = w.times(&zero);
        assert!(Semiring::is_zero(w_times_zero.weight()));
    }

    #[test]
    fn test_gallic_associativity() {
        type GW = GallicWeight<TropicalWeight, LeftGallic>;

        let a = GW::from_labels(&[1], TropicalWeight::new(1.0));
        let b = GW::from_labels(&[2], TropicalWeight::new(2.0));
        let c = GW::from_labels(&[3], TropicalWeight::new(3.0));

        // Multiplication associativity
        let left = a.clone().times(&b.clone()).times(&c.clone());
        let right = a.times(&b.times(&c));
        assert_eq!(left.labels(), right.labels());
        assert_eq!(left.weight(), right.weight());
    }

    #[test]
    fn test_gallic_division() {
        type GW = GallicWeight<TropicalWeight, LeftGallic>;

        let w1 = GW::from_labels(&[1, 2, 3, 4], TropicalWeight::new(7.0));
        let w2 = GW::from_labels(&[3, 4], TropicalWeight::new(2.0));

        // right division removes a suffix: w1 / w2 gives ([1, 2], 5.0)
        let result = w1.divide(&w2, DivideType::Right).unwrap().unwrap();
        assert_eq!(result.labels(), &[1, 2]);
        assert_eq!(*result.weight().value(), 5.0); // 7.0 - 2.0 in tropical
        assert_eq!(result.times(&w2), w1);
        // [3, 4] is no prefix of [1, 2, 3, 4]: no left quotient
        assert!(w1.divide(&w2, DivideType::Left).unwrap().is_none());

        // left division removes a prefix: w4 \ w1 gives ([3, 4], 4.0)
        let w4 = GW::from_labels(&[1, 2], TropicalWeight::new(3.0));
        let left = w1.divide(&w4, DivideType::Left).unwrap().unwrap();
        assert_eq!(left.labels(), &[3, 4]);
        assert_eq!(*left.weight().value(), 4.0);
        assert_eq!(w4.times(&left), w1);
        assert!(w1.divide(&w4, DivideType::Right).unwrap().is_none());

        // Division with incompatible labels
        let w3 = GW::from_labels(&[5, 6], TropicalWeight::new(1.0));
        assert!(w1.divide(&w3, DivideType::Right).unwrap().is_none());
        assert!(w1.divide(&w3, DivideType::Left).unwrap().is_none());

        // strings do not commute: no side is no division
        assert!(matches!(
            w1.divide(&w2, DivideType::Any),
            Err(crate::Error::SemiringRequirement {
                algorithm: "divide",
                requirement: "division on either side (a commutative semiring)"
            })
        ));
    }

    #[test]
    fn test_gallic_properties() {
        // LeftGallic properties
        let props_left = GallicWeight::<TropicalWeight, LeftGallic>::properties();
        assert!(props_left.left_semiring);
        // left distributive only (witness in the LeftGallic tests)
        assert!(!props_left.right_semiring);
        assert!(!props_left.commutative);

        // MinGallic properties
        let props_min = GallicWeight::<TropicalWeight, MinGallic>::properties();
        assert!(props_min.path); // Min has path property
        assert!(props_min.idempotent);

        // RestrictGallic properties
        let props_restrict = GallicWeight::<TropicalWeight, RestrictGallic>::properties();
        // strings concatenate, so no Gallic product is commutative
        // (0.3.0 inherited the flag from tropical; witness in the RestrictGallic tests)
        assert!(!props_restrict.commutative);
    }

    #[test]
    fn test_gallic_with_probability_weight() {
        type GW = GallicWeight<ProbabilityWeight, MinGallic>;

        let w1 = GW::from_labels(&[1, 2], ProbabilityWeight::new(0.8));
        let w2 = GW::from_labels(&[3, 4], ProbabilityWeight::new(0.3));

        // MinGallic with probability: selects lower numerical value
        let result = w1.plus(&w2);
        assert_eq!(result.labels(), &[3, 4]);
        assert_eq!(*result.weight().value(), 0.3);
    }

    #[test]
    fn test_gallic_approx_eq() {
        type GW = GallicWeight<TropicalWeight, LeftGallic>;

        let w1 = GW::from_labels(&[1, 2], TropicalWeight::new(1.0001));
        let w2 = GW::from_labels(&[1, 2], TropicalWeight::new(1.0));

        assert!(w1.approx_eq(&w2, 0.001));
        assert!(!w1.approx_eq(&w2, 0.00001));

        // Different labels - not equal even with tolerance
        let w3 = GW::from_labels(&[1, 3], TropicalWeight::new(1.0));
        assert!(!w1.approx_eq(&w3, 0.01));
    }

    #[test]
    fn test_gallic_plus_assign() {
        type GW = GallicWeight<TropicalWeight, LeftGallic>;

        let mut w1 = GW::from_labels(&[1, 2, 3], TropicalWeight::new(5.0));
        let w2 = GW::from_labels(&[1, 2, 4], TropicalWeight::new(3.0));

        w1.plus_assign(&w2);
        assert_eq!(w1.labels(), &[1, 2]);
        assert_eq!(*w1.weight().value(), 3.0);
    }

    #[test]
    fn test_gallic_times_assign() {
        type GW = GallicWeight<TropicalWeight, LeftGallic>;

        let mut w1 = GW::from_labels(&[1, 2], TropicalWeight::new(2.0));
        let w2 = GW::from_labels(&[3, 4], TropicalWeight::new(3.0));

        w1.times_assign(&w2);
        assert_eq!(w1.labels(), &[1, 2, 3, 4]);
        assert_eq!(*w1.weight().value(), 5.0);
    }
}
