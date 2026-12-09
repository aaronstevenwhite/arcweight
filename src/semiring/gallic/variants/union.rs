//! The 0.3.0 name of the longest-common-prefix Gallic variant.

/// The 0.3.0 name of [`LeftGallic`](super::LeftGallic).
///
/// In 0.3.0 `UnionGallic` was the default variant of
/// [`GallicWeight`](crate::semiring::gallic::GallicWeight); its sum kept the
/// longest common prefix of the two strings and added the weights, exactly
/// as [`LeftGallic`](super::LeftGallic) does, so the two were one variant
/// under two names. [`LeftGallic`](super::LeftGallic) is the default
/// variant, and the variant whose sum is the union of sets of pairs
/// (OpenFst's `GALLIC`) is [`SetGallic`](crate::semiring::gallic::SetGallic).
/// `GallicWeight<W, UnionGallic>` keeps the 0.3.0 values and the 0.3.0
/// serialized layout; write `GallicWeight<W>` or `GallicWeight<W, LeftGallic>`.
#[deprecated(
    since = "0.4.0",
    note = "UnionGallic summed by longest common prefix; that variant is LeftGallic, \
            the default of GallicWeight<W>. The union of sets of pairs is SetGallic."
)]
pub type UnionGallic = super::LeftGallic;

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;
    use crate::fst::Label;
    use crate::semiring::gallic::variant::GallicVariant;
    use crate::semiring::{ProbabilityWeight, Semiring, TropicalWeight};

    #[test]
    fn test_union_gallic_plus_identical_labels() {
        let labels1 = vec![1, 2, 3];
        let labels2 = vec![1, 2, 3];
        let w1 = TropicalWeight::new(1.0);
        let w2 = TropicalWeight::new(2.0);

        let (result_labels, result_weight) = UnionGallic::plus(&labels1, &w1, &labels2, &w2);

        assert_eq!(result_labels, vec![1, 2, 3]);
        assert_eq!(*result_weight.value(), 1.0); // min(1.0, 2.0)
    }

    #[test]
    fn test_union_gallic_plus_partial_overlap() {
        let labels1 = vec![1, 2, 3, 4];
        let labels2 = vec![1, 2, 5, 6];
        let w1 = TropicalWeight::new(3.0);
        let w2 = TropicalWeight::new(1.5);

        let (result_labels, result_weight) = UnionGallic::plus(&labels1, &w1, &labels2, &w2);

        assert_eq!(result_labels, vec![1, 2]); // Common prefix
        assert_eq!(*result_weight.value(), 1.5);
    }

    #[test]
    fn test_union_gallic_plus_no_overlap() {
        let labels1 = vec![1, 2];
        let labels2 = vec![3, 4];
        let w1 = TropicalWeight::new(2.0);
        let w2 = TropicalWeight::new(3.0);

        let (result_labels, result_weight) = UnionGallic::plus(&labels1, &w1, &labels2, &w2);

        assert_eq!(result_labels, Vec::<Label>::new());
        assert_eq!(*result_weight.value(), 2.0);
    }

    #[test]
    fn test_union_gallic_plus_empty_labels() {
        let labels1: Vec<Label> = vec![];
        let labels2 = vec![1, 2];
        let w1 = TropicalWeight::new(1.0);
        let w2 = TropicalWeight::new(2.0);

        let (result_labels, result_weight) = UnionGallic::plus(&labels1, &w1, &labels2, &w2);

        assert_eq!(result_labels, Vec::<Label>::new());
        assert_eq!(*result_weight.value(), 1.0);
    }

    #[test]
    fn test_union_gallic_plus_with_probability() {
        let labels1 = vec![5, 6, 7];
        let labels2 = vec![5, 6, 8];
        let w1 = ProbabilityWeight::new(0.3);
        let w2 = ProbabilityWeight::new(0.5);

        let (result_labels, result_weight) = UnionGallic::plus(&labels1, &w1, &labels2, &w2);

        assert_eq!(result_labels, vec![5, 6]);
        assert_eq!(*result_weight.value(), 0.8); // 0.3 + 0.5
    }

    #[test]
    fn test_union_gallic_general_flexibility() {
        // Demonstrate that UnionGallic handles diverse scenarios
        let scenarios = vec![
            (vec![1, 2, 3], vec![1, 2, 3], vec![1, 2, 3]), // Identical
            (vec![1, 2, 3], vec![1, 2, 4], vec![1, 2]),    // Partial
            (vec![1, 2], vec![3, 4], vec![]),              // No overlap
            (vec![1], vec![1, 2, 3], vec![1]),             // Prefix
        ];

        for (labels1, labels2, expected) in scenarios {
            let w1 = TropicalWeight::new(1.0);
            let w2 = TropicalWeight::new(2.0);

            let (result_labels, _) = UnionGallic::plus(&labels1, &w1, &labels2, &w2);
            assert_eq!(result_labels, expected);
        }
    }

    #[test]
    fn test_union_gallic_variant_name() {
        // one variant under two names: the alias reports the variant's name
        assert_eq!(UnionGallic::variant_name(), "Left");
    }

    #[test]
    fn test_union_gallic_properties() {
        let props = UnionGallic::properties::<TropicalWeight>();

        // the properties of LeftGallic (see its tests for the witnesses):
        // left distributive only, idempotent over tropical weights
        assert!(props.left_semiring);
        assert!(!props.right_semiring);
        assert!(!props.commutative);
        assert!(props.idempotent);
        assert!(!props.path);
    }

    #[test]
    fn test_union_gallic_not_functional() {
        assert!(!UnionGallic::is_functional());
    }

    #[test]
    fn test_union_gallic_similarity_to_left() {
        // UnionGallic is equivalent to LeftGallic in behavior (LCP + weight combine)
        let labels1 = vec![10, 20, 30];
        let labels2 = vec![10, 20, 40];
        let w1 = TropicalWeight::new(5.0);
        let w2 = TropicalWeight::new(3.0);

        let (result_labels, result_weight) = UnionGallic::plus(&labels1, &w1, &labels2, &w2);

        // Same behavior as LeftGallic
        assert_eq!(result_labels, vec![10, 20]);
        assert_eq!(*result_weight.value(), 3.0);
    }

    #[test]
    fn test_union_gallic_default_use_case() {
        // Demonstrate typical usage as default variant
        let labels1 = vec![1, 2];
        let labels2 = vec![1, 3];
        let w1 = TropicalWeight::new(2.0);
        let w2 = TropicalWeight::new(4.0);

        let (result_labels, result_weight) = UnionGallic::plus(&labels1, &w1, &labels2, &w2);

        assert_eq!(result_labels, vec![1]); // Common prefix
        assert_eq!(*result_weight.value(), 2.0); // min(2.0, 4.0)
    }
}
