//! The min Gallic variant: the sum keeps the pair with the better weight.

use crate::fst::Label;
use crate::semiring::gallic::variant::GallicVariant;
use crate::semiring::{Semiring, SemiringProperties};
use core::cmp::Ordering;

/// Selects the one-pair [`GallicWeight`](crate::semiring::gallic::GallicWeight)
/// whose sum keeps the pair with the better weight (OpenFst's `GALLIC_MIN`).
///
/// "Better" is the natural order of `W` ($`a \le b`$ iff $`a \oplus b = a`$,
/// so the tropical minimum and the maximum of
/// [`MaxWeight`](crate::semiring::MaxWeight)); pairs whose weights are equal
/// are ordered by the military order of their strings (shorter first, then
/// by labels), so the sum is the minimum of a total order on pairs and does
/// not depend on the order of its operands:
///
/// ```math
/// (s_1, w_1) \oplus (s_2, w_2) = \begin{cases}
///   (s_1, w_1) & \text{if } w_1 < w_2, \text{ or } w_1 = w_2 \text{ and } s_1 \preceq s_2 \\
///   (s_2, w_2) & \text{otherwise}
/// \end{cases}
/// ```
///
/// When the sum of `W` selects neither operand (`W` has no path property,
/// for example [`ProbabilityWeight`](crate::semiring::ProbabilityWeight)),
/// there is no natural order and the pair with the smaller value in `W`'s
/// [`PartialOrd`] is kept, ties again by string; such a sum is not a semiring
/// sum of `W`, and OpenFst refuses `GALLIC_MIN` over it.
///
/// # Laws
///
/// When `W` has the path property: the sum is associative, commutative,
/// idempotent, and selects one operand. Both distributive laws hold when
/// `W`'s product is strictly monotone in the natural order on non-zero
/// weights (tropical and log weights with finite values): the military
/// order is kept by concatenation on either side. Checked by
/// `tests/kernel/semiring_laws.rs` over tropical weights.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::semiring::gallic::{GallicWeight, MinGallic};
///
/// type Best = GallicWeight<TropicalWeight, MinGallic>;
/// let a = Best::from_labels(&[1, 2], TropicalWeight::new(5.0));
/// let b = Best::from_labels(&[3, 4], TropicalWeight::new(3.0));
/// assert_eq!(a.plus(&b).labels(), &[3, 4]);
///
/// // a tie keeps the string first in the military order, whichever operand it is
/// let c = Best::from_labels(&[9], TropicalWeight::new(3.0));
/// assert_eq!(b.plus(&c).labels(), &[9]);
/// assert_eq!(c.plus(&b).labels(), &[9]);
///
/// // max weights: the natural order prefers the larger value
/// type BestMax = GallicWeight<MaxWeight, MinGallic>;
/// let x = BestMax::from_labels(&[1], MaxWeight::new(2.0));
/// let y = BestMax::from_labels(&[2], MaxWeight::new(7.0));
/// assert_eq!(x.plus(&y).labels(), &[2]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MinGallic;

impl GallicVariant for MinGallic {
    fn plus<W: Semiring>(
        labels1: &[Label],
        weight1: &W,
        labels2: &[Label],
        weight2: &W,
    ) -> (Vec<Label>, W) {
        let sum = weight1.plus(weight2);
        let (first_le, second_le) = (sum == *weight1, sum == *weight2);
        let order = match (first_le, second_le) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (true, true) => Ordering::Equal,
            // no natural order: the value order, as for weights without the path property
            (false, false) => weight1.partial_cmp(weight2).unwrap_or(Ordering::Equal),
        };
        let order = order.then_with(|| {
            labels1
                .len()
                .cmp(&labels2.len())
                .then_with(|| labels1.cmp(labels2))
        });
        if order == Ordering::Greater {
            (labels2.to_vec(), weight2.clone())
        } else {
            (labels1.to_vec(), weight1.clone())
        }
    }

    fn variant_name() -> &'static str {
        "Min"
    }

    /// Left and right distributive as `W` is (see the laws above);
    /// idempotent and a path semiring (the sum keeps one operand); not
    /// commutative (strings concatenate).
    fn properties<W: Semiring>() -> SemiringProperties {
        let w = W::properties();
        SemiringProperties {
            left_semiring: w.left_semiring,
            right_semiring: w.right_semiring,
            commutative: false,
            idempotent: true,
            path: true,
            zero_sum_free: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semiring::{ProbabilityWeight, TropicalWeight};

    #[test]
    fn test_min_gallic_plus_first_smaller() {
        let labels1 = vec![1, 2, 3];
        let labels2 = vec![4, 5, 6];
        let w1 = TropicalWeight::new(1.0); // Smaller
        let w2 = TropicalWeight::new(2.0);

        let (result_labels, result_weight) = MinGallic::plus(&labels1, &w1, &labels2, &w2);

        assert_eq!(result_labels, vec![1, 2, 3]); // First selected
        assert_eq!(*result_weight.value(), 1.0);
    }

    #[test]
    fn test_min_gallic_plus_second_smaller() {
        let labels1 = vec![1, 2, 3];
        let labels2 = vec![4, 5, 6];
        let w1 = TropicalWeight::new(5.0);
        let w2 = TropicalWeight::new(2.0); // Smaller

        let (result_labels, result_weight) = MinGallic::plus(&labels1, &w1, &labels2, &w2);

        assert_eq!(result_labels, vec![4, 5, 6]); // Second selected
        assert_eq!(*result_weight.value(), 2.0);
    }

    #[test]
    fn test_min_gallic_plus_equal_weights() {
        let labels1 = vec![1, 2];
        let labels2 = vec![3, 4];
        let w1 = TropicalWeight::new(5.0);
        let w2 = TropicalWeight::new(5.0); // Equal

        let (result_labels, result_weight) = MinGallic::plus(&labels1, &w1, &labels2, &w2);

        // Tie-breaking: choose first
        assert_eq!(result_labels, vec![1, 2]);
        assert_eq!(*result_weight.value(), 5.0);
    }

    #[test]
    fn test_min_gallic_plus_with_probability() {
        let labels1 = vec![10, 20];
        let labels2 = vec![30, 40];
        let w1 = ProbabilityWeight::new(0.8); // Higher probability
        let w2 = ProbabilityWeight::new(0.3);

        let (result_labels, _result_weight) = MinGallic::plus(&labels1, &w1, &labels2, &w2);

        // For probability semiring, "smaller" weight is less preferred
        // ProbabilityWeight uses standard comparison (0.3 < 0.8)
        assert_eq!(result_labels, vec![30, 40]); // Smaller value selected
    }

    #[test]
    fn test_min_gallic_plus_empty_labels() {
        let labels1: Vec<Label> = vec![];
        let labels2 = vec![1, 2];
        let w1 = TropicalWeight::new(1.0); // Smaller
        let w2 = TropicalWeight::new(3.0);

        let (result_labels, result_weight) = MinGallic::plus(&labels1, &w1, &labels2, &w2);

        assert_eq!(result_labels, Vec::<Label>::new());
        assert_eq!(*result_weight.value(), 1.0);
    }

    #[test]
    fn test_min_gallic_idempotent() {
        let labels = vec![5, 6, 7];
        let w = TropicalWeight::new(2.0);

        let (result_labels, result_weight) = MinGallic::plus(&labels, &w, &labels, &w);

        // min(a, a) = a (idempotent)
        assert_eq!(result_labels, vec![5, 6, 7]);
        assert_eq!(*result_weight.value(), 2.0);
    }

    #[test]
    fn test_min_gallic_variant_name() {
        assert_eq!(MinGallic::variant_name(), "Min");
    }

    #[test]
    fn test_min_gallic_properties() {
        let props = MinGallic::properties::<TropicalWeight>();

        assert!(props.left_semiring);
        assert!(props.right_semiring);
        // 0.3.0 claimed a commutative product; strings concatenate:
        // ([1], 1) times ([2], 1) reads 1 2, the other order 2 1
        assert!(!props.commutative);
        type G = crate::semiring::gallic::GallicWeight<TropicalWeight, MinGallic>;
        let (a, b) = (
            G::from_label(1, TropicalWeight::new(1.0)),
            G::from_label(2, TropicalWeight::new(1.0)),
        );
        assert_ne!(a.times(&b), b.times(&a));
        assert!(props.idempotent); // Min is idempotent
        assert!(props.path); // Selects one operand
    }

    #[test]
    fn test_min_gallic_path_property() {
        // Demonstrate path property: result is one of the inputs
        let labels1 = vec![1, 2, 3];
        let labels2 = vec![4, 5, 6];
        let w1 = TropicalWeight::new(2.0);
        let w2 = TropicalWeight::new(3.0);

        let (result_labels, _) = MinGallic::plus(&labels1, &w1, &labels2, &w2);

        // Result must be either labels1 or labels2
        assert!(result_labels == labels1 || result_labels == labels2);
    }

    #[test]
    fn test_min_gallic_deterministic_tie_breaking() {
        let labels1 = vec![1];
        let labels2 = vec![2];
        let w = TropicalWeight::new(5.0);

        // Multiple calls with same input should give same result
        let (result1, _) = MinGallic::plus(&labels1, &w, &labels2, &w);
        let (result2, _) = MinGallic::plus(&labels1, &w, &labels2, &w);
        let (result3, _) = MinGallic::plus(&labels1, &w, &labels2, &w);

        assert_eq!(result1, result2);
        assert_eq!(result2, result3);
        assert_eq!(result1, vec![1]); // Always chooses first
    }

    #[test]
    fn test_min_gallic_not_functional() {
        assert!(!MinGallic::is_functional());
    }
}
