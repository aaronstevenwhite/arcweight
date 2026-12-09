//! The closure laws: `StarSemiring::star` is the total form of
//! `Semiring::closure`, and the closure is the fixed point
//! `a* = 1 ⊕ a ⊗ a*` wherever it converges.

use arcweight::prelude::*;
use arcweight::semiring::Closure;
use proptest::prelude::*;

/// Checks the laws for one weight; `limit` is the type's value of a
/// divergent series and `close` an approximate equality.
fn laws<W: StarSemiring>(
    a: &W,
    limit: &W,
    close: impl Fn(&W, &W) -> bool,
) -> std::result::Result<(), String> {
    let star = a.star();
    match a.closure() {
        Closure::Converges(x) => {
            if !close(&star, &x) {
                return Err(format!("{a:?}: star {star:?} but closure {x:?}"));
            }
            // a* = 1 + a a* and a* = 1 + a* a
            let right = W::one().plus(&a.times(&x));
            let left = W::one().plus(&x.times(a));
            if !close(&right, &x) || !close(&left, &x) {
                return Err(format!(
                    "{a:?}: {x:?} is not a fixed point ({right:?}, {left:?})"
                ));
            }
        }
        Closure::Diverges => {
            if star != *limit {
                return Err(format!(
                    "{a:?}: diverges but star is {star:?}, not {limit:?}"
                ));
            }
        }
        Closure::Unknown => return Err(format!("{a:?}: closure unknown for a star semiring")),
    }
    // the series starts with the identity: 0* = 1
    if W::zero().star() != W::one() {
        return Err("0* is not 1".into());
    }
    Ok(())
}

fn rel(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn special() -> impl Strategy<Value = f64> {
    prop_oneof![
        -50.0f64..50.0,
        Just(0.0),
        Just(f64::INFINITY),
        Just(f64::NEG_INFINITY),
        0.0f64..1.0,
        1.0f64..3.0,
    ]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    #[test]
    fn star_is_the_total_form_of_closure(v in special(), b in any::<bool>(), u in special()) {
        laws(&TropicalWeight::new(v as f32), &TropicalWeight::new(f32::NEG_INFINITY), |x, y| {
            rel(f64::from(*x.value()), f64::from(*y.value()))
        })
        .map_err(TestCaseError::fail)?;
        laws(&LogWeight::new(v), &LogWeight::new(f64::NEG_INFINITY), |x, y| rel(*x.value(), *y.value()))
            .map_err(TestCaseError::fail)?;
        laws(&ProbabilityWeight::new(v.abs()), &ProbabilityWeight::new(f64::INFINITY), |x, y| {
            rel(*x.value(), *y.value())
        })
        .map_err(TestCaseError::fail)?;
        laws(&BooleanWeight::new(b), &BooleanWeight::one(), |x, y| x == y).map_err(TestCaseError::fail)?;
        // products: componentwise
        let p = ProductWeight::new(TropicalWeight::new(v as f32), ProbabilityWeight::new(u.abs()));
        let s = p.star();
        prop_assert_eq!(s.w1, TropicalWeight::new(v as f32).star());
        prop_assert_eq!(s.w2, ProbabilityWeight::new(u.abs()).star());
        if let Closure::Converges(x) = p.closure() {
            prop_assert_eq!(x, s);
        }
    }
}

/// D28: the tropical star of a negative cost was the cost itself (the
/// series min(0, w, 2w, ...) is unbounded below), and the star of the
/// semiring zero was zero (the series starts with the identity).
#[test]
fn d28_tropical_star_follows_the_series() {
    assert_eq!(*TropicalWeight::new(-1.0).star().value(), f32::NEG_INFINITY);
    assert_eq!(TropicalWeight::zero().star(), TropicalWeight::one());
    assert_eq!(TropicalWeight::new(3.0).star(), TropicalWeight::one());
}

// === Gallic weights: the laws of each variant, by property tests ===
//
// Definitions (OpenFst string-weight.h, union-weight.h): a one-pair Gallic
// weight multiplies by concatenating strings and multiplying weights; its
// sum is the longest common prefix (left), the longest common suffix
// (right), defined only on equal strings (restrict), or the better pair
// (min). The set (union) form sums by union, adding the weights of equal
// strings, and keeps the pairs in the military order of their strings.
// Weights are small integers, exact in both the counting and the tropical
// semiring, so every comparison is exact.

mod gallic {
    use arcweight::fst::Label;
    use arcweight::prelude::*;
    use arcweight::semiring::Reversible;
    use arcweight::semiring::gallic::{
        GallicWeight, LeftGallic, MinGallic, RestrictGallic, RightGallic, SetGallic,
    };
    use proptest::prelude::*;
    use proptest::test_runner::TestCaseError;
    use std::collections::BTreeMap;

    type R = std::result::Result<(), TestCaseError>;

    fn string() -> impl Strategy<Value = Vec<Label>> {
        prop::collection::vec(1u32..3, 0..4)
    }

    fn int() -> impl Strategy<Value = IntegerWeight> {
        (0i64..4).prop_map(IntegerWeight::new)
    }

    fn trop() -> impl Strategy<Value = TropicalWeight> {
        prop_oneof![
            6 => (0u8..5).prop_map(|x| TropicalWeight::new(f32::from(x))),
            1 => Just(TropicalWeight::zero()),
        ]
    }

    fn pair<W, V>(w: impl Strategy<Value = W>) -> impl Strategy<Value = GallicWeight<W, V>>
    where
        W: Semiring + 'static,
        V: arcweight::semiring::gallic::GallicVariant,
        W::Value: Send + Sync,
    {
        (string(), w).prop_map(|(l, w)| GallicWeight::<W, V>::new(l, w))
    }

    fn set<W>(w: impl Strategy<Value = W>) -> impl Strategy<Value = GallicWeight<W, SetGallic>>
    where
        W: Semiring + 'static,
        W::Value: Send + Sync,
    {
        prop::collection::vec((string(), w), 0..4)
            .prop_map(GallicWeight::<W, SetGallic>::from_pairs)
    }

    /// The laws every variant has: sum associative and commutative with
    /// identity zero, product associative with identity one, zero
    /// annihilating on both sides (as an equal value, not only a zero
    /// weight), and the operators equal to the methods.
    fn common<G: Semiring>(a: &G, b: &G, c: &G) -> R {
        let (z, o) = (G::zero(), G::one());
        prop_assert_eq!(a.plus(b).plus(c), a.plus(&b.plus(c)));
        prop_assert_eq!(a.plus(b), b.plus(a));
        prop_assert_eq!(a.plus(&z), a.clone());
        prop_assert_eq!(z.plus(a), a.clone());
        prop_assert_eq!(a.times(b).times(c), a.times(&b.times(c)));
        prop_assert_eq!(a.times(&o), a.clone());
        prop_assert_eq!(o.times(a), a.clone());
        prop_assert_eq!(a.times(&z), z.clone());
        prop_assert_eq!(z.times(a), z.clone());
        prop_assert_eq!(a.clone() + b.clone(), a.plus(b));
        prop_assert_eq!(a.clone() * b.clone(), a.times(b));
        let mut x = a.clone();
        x.plus_assign(b);
        prop_assert_eq!(x, a.plus(b));
        let mut x = a.clone();
        x.times_assign(b);
        prop_assert_eq!(x, a.times(b));
        Ok(())
    }

    fn left_distributive<G: Semiring>(a: &G, b: &G, c: &G) -> R {
        prop_assert_eq!(c.times(&a.plus(b)), c.times(a).plus(&c.times(b)));
        Ok(())
    }

    fn right_distributive<G: Semiring>(a: &G, b: &G, c: &G) -> R {
        prop_assert_eq!(a.plus(b).times(c), a.times(c).plus(&b.times(c)));
        Ok(())
    }

    fn lcp(a: &[Label], b: &[Label]) -> Vec<Label> {
        a.iter()
            .zip(b)
            .take_while(|(x, y)| x == y)
            .map(|(x, _)| *x)
            .collect()
    }

    fn lcs(a: &[Label], b: &[Label]) -> Vec<Label> {
        let n = a
            .iter()
            .rev()
            .zip(b.iter().rev())
            .take_while(|(x, y)| x == y)
            .count();
        a[a.len() - n..].to_vec()
    }

    fn military(a: &[Label], b: &[Label]) -> std::cmp::Ordering {
        a.len().cmp(&b.len()).then_with(|| a.cmp(b))
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

        #[test]
        fn left_gallic_is_a_left_semiring(
            a in pair::<IntegerWeight, LeftGallic>(int()), b in pair::<IntegerWeight, LeftGallic>(int()),
            c in pair::<IntegerWeight, LeftGallic>(int()),
            ta in pair::<TropicalWeight, LeftGallic>(trop()), tb in pair::<TropicalWeight, LeftGallic>(trop()),
            tc in pair::<TropicalWeight, LeftGallic>(trop()),
        ) {
            common(&a, &b, &c)?;
            left_distributive(&a, &b, &c)?;
            common(&ta, &tb, &tc)?;
            left_distributive(&ta, &tb, &tc)?;
            prop_assert_eq!(ta.plus(&ta), ta.clone());
            // the definition of the sum of two non-zero pairs
            if !Semiring::is_zero(&a) && !Semiring::is_zero(&b) {
                let s = a.plus(&b);
                let w = a.weight().plus(b.weight());
                if Semiring::is_zero(&w) {
                    prop_assert!(Semiring::is_zero(&s));
                } else {
                    prop_assert_eq!(s.labels().to_vec(), lcp(a.labels(), b.labels()));
                    prop_assert_eq!(s.weight(), &w);
                }
            }
            // reversal maps left to right Gallic weights: an anti-homomorphism
            // of products, a homomorphism of sums, an involution
            prop_assert_eq!(a.times(&b).reverse(), b.reverse().times(&a.reverse()));
            prop_assert_eq!(a.plus(&b).reverse(), a.reverse().plus(&b.reverse()));
            prop_assert_eq!(a.reverse().reverse(), a.clone());
        }

        #[test]
        fn right_gallic_is_a_right_semiring(
            a in pair::<IntegerWeight, RightGallic>(int()), b in pair::<IntegerWeight, RightGallic>(int()),
            c in pair::<IntegerWeight, RightGallic>(int()),
            ta in pair::<TropicalWeight, RightGallic>(trop()), tb in pair::<TropicalWeight, RightGallic>(trop()),
            tc in pair::<TropicalWeight, RightGallic>(trop()),
        ) {
            common(&a, &b, &c)?;
            right_distributive(&a, &b, &c)?;
            common(&ta, &tb, &tc)?;
            right_distributive(&ta, &tb, &tc)?;
            prop_assert_eq!(ta.plus(&ta), ta.clone());
            if !Semiring::is_zero(&a) && !Semiring::is_zero(&b) {
                let s = a.plus(&b);
                let w = a.weight().plus(b.weight());
                if !Semiring::is_zero(&w) {
                    prop_assert_eq!(s.labels().to_vec(), lcs(a.labels(), b.labels()));
                    prop_assert_eq!(s.weight(), &w);
                }
            }
            prop_assert_eq!(a.times(&b).reverse(), b.reverse().times(&a.reverse()));
            prop_assert_eq!(a.reverse().reverse(), a.clone());
        }

        #[test]
        fn restrict_gallic_laws_hold_on_equal_strings(
            s in string(), t in string(),
            w in prop::collection::vec(int(), 3), v in prop::collection::vec(trop(), 3),
        ) {
            // the domain: summands share a string (or are zero); the third
            // factor of the distributive laws is any pair
            type I = GallicWeight<IntegerWeight, RestrictGallic>;
            type T = GallicWeight<TropicalWeight, RestrictGallic>;
            let (a, b, c) = (I::new(s.clone(), w[0]), I::new(s.clone(), w[1]), I::new(t.clone(), w[2]));
            common(&a, &b, &I::new(s.clone(), w[2]))?;
            left_distributive(&a, &b, &c)?;
            right_distributive(&a, &b, &c)?;
            let (ta, tb, tc) = (T::new(s.clone(), v[0]), T::new(s.clone(), v[1]), T::new(t.clone(), v[2]));
            common(&ta, &tb, &T::new(s.clone(), v[2]))?;
            left_distributive(&ta, &tb, &tc)?;
            right_distributive(&ta, &tb, &tc)?;
            prop_assert_eq!(ta.plus(&ta), ta.clone());
            // outside the domain the sum is zero (OpenFst: no weight)
            let (p, q) = (I::new(s.clone(), IntegerWeight::new(1)), I::new(t.clone(), IntegerWeight::new(1)));
            if s != t {
                prop_assert!(Semiring::is_zero(&p.plus(&q)));
            }
        }

        #[test]
        fn min_gallic_is_the_minimum_of_a_total_order(
            a in pair::<TropicalWeight, MinGallic>(trop()), b in pair::<TropicalWeight, MinGallic>(trop()),
            c in pair::<TropicalWeight, MinGallic>(trop()),
        ) {
            common(&a, &b, &c)?;
            left_distributive(&a, &b, &c)?;
            right_distributive(&a, &b, &c)?;
            let s = a.plus(&b);
            prop_assert!(s == a || s == b);
            prop_assert_eq!(a.plus(&a), a.clone());
            // the definition: the better weight, ties by the military order of strings
            if !Semiring::is_zero(&a) && !Semiring::is_zero(&b) {
                let first = match a.weight().value().partial_cmp(b.weight().value()).unwrap() {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => military(a.labels(), b.labels()).is_le(),
                };
                prop_assert_eq!(&s, if first { &a } else { &b });
            }
            prop_assert_eq!(a.times(&b).reverse(), b.reverse().times(&a.reverse()));
        }

        #[test]
        fn min_gallic_uses_the_natural_order(x in 0u8..9, y in 0u8..9, s in string(), t in string()) {
            // max weights: the natural order prefers the larger value
            type M = GallicWeight<MaxWeight, MinGallic>;
            let (a, b) = (M::new(s.clone(), MaxWeight::new(f32::from(x))), M::new(t.clone(), MaxWeight::new(f32::from(y))));
            let best = match x.cmp(&y) {
                std::cmp::Ordering::Greater => &a,
                std::cmp::Ordering::Less => &b,
                std::cmp::Ordering::Equal => if military(&s, &t).is_le() { &a } else { &b },
            };
            prop_assert_eq!(&a.plus(&b), best);
            prop_assert_eq!(&b.plus(&a), best);
        }

        #[test]
        fn set_gallic_is_a_semiring_with_union_as_sum(
            a in set(int()), b in set(int()), c in set(int()),
            ta in set(trop()), tb in set(trop()), tc in set(trop()),
        ) {
            common(&a, &b, &c)?;
            left_distributive(&a, &b, &c)?;
            right_distributive(&a, &b, &c)?;
            common(&ta, &tb, &tc)?;
            left_distributive(&ta, &tb, &tc)?;
            right_distributive(&ta, &tb, &tc)?;
            prop_assert_eq!(ta.plus(&ta), ta.clone());
            // the definition: a map from strings to weights, summed per string
            // and multiplied over all pairs of strings, zero weights absent
            let map = |x: &GallicWeight<IntegerWeight, SetGallic>| -> BTreeMap<Vec<Label>, i64> {
                x.pairs().iter().map(|(l, w)| (l.clone(), *w.value())).collect()
            };
            let mut sum = map(&a);
            for (l, w) in map(&b) {
                *sum.entry(l).or_insert(0) += w;
            }
            sum.retain(|_, w| *w != 0);
            prop_assert_eq!(map(&a.plus(&b)), sum);
            let mut product = BTreeMap::new();
            for (l1, w1) in map(&a) {
                for (l2, w2) in map(&b) {
                    let l: Vec<Label> = l1.iter().chain(&l2).copied().collect();
                    *product.entry(l).or_insert(0) += w1 * w2;
                }
            }
            product.retain(|_, w| *w != 0);
            prop_assert_eq!(map(&a.times(&b)), product);
            // the order OpenFst's GallicUnionWeightOptions::Compare gives
            let p = a.times(&b).plus(&c);
            prop_assert!(p.pairs().windows(2).all(|x| military(&x[0].0, &x[1].0).is_lt()));
            prop_assert!(p.pairs().iter().all(|(_, w)| !Semiring::is_zero(w)));
            prop_assert_eq!(a.times(&b).reverse(), b.reverse().times(&a.reverse()));
            prop_assert_eq!(a.reverse().reverse(), a.clone());
            // a one-pair value lifted into a set is the singleton
            let one = GallicWeight::<IntegerWeight, LeftGallic>::new(vec![1, 2], IntegerWeight::new(3));
            prop_assert_eq!(
                one.into_union(),
                GallicWeight::<IntegerWeight, SetGallic>::singleton(vec![1, 2], IntegerWeight::new(3))
            );
        }
    }

    #[test]
    fn gallic_properties_follow_the_definitions() {
        use arcweight::semiring::IntegerWeight as I;
        use arcweight::semiring::TropicalWeight as T;
        let p = GallicWeight::<T, LeftGallic>::properties();
        assert!(p.left_semiring && !p.right_semiring && !p.commutative && p.idempotent && !p.path);
        let p = GallicWeight::<I, LeftGallic>::properties();
        assert!(!p.idempotent);
        let p = GallicWeight::<T, RightGallic>::properties();
        assert!(!p.left_semiring && p.right_semiring && !p.commutative && p.idempotent);
        let p = GallicWeight::<T, RestrictGallic>::properties();
        assert!(p.left_semiring && p.right_semiring && !p.commutative && p.idempotent && p.path);
        let p = GallicWeight::<T, MinGallic>::properties();
        assert!(p.left_semiring && p.right_semiring && !p.commutative && p.idempotent && p.path);
        let p = GallicWeight::<T, SetGallic>::properties();
        assert!(p.left_semiring && p.right_semiring && !p.commutative && p.idempotent && !p.path);
        let p = GallicWeight::<I, SetGallic>::properties();
        assert!(!p.idempotent);
        // the default variant is left, so it has left's properties
        assert_eq!(
            GallicWeight::<T>::properties(),
            GallicWeight::<T, LeftGallic>::properties()
        );
        assert_eq!(
            GallicWeight::<I>::properties(),
            GallicWeight::<I, LeftGallic>::properties()
        );
    }

    #[test]
    #[allow(deprecated)]
    fn the_0_3_0_names_keep_their_0_3_0_values() {
        use arcweight::semiring::TropicalWeight as T;
        use arcweight::semiring::gallic::{StandardGallicWeight, UnionGallic};
        // 0.3.0's default summed by longest common prefix; so do its names
        let a = GallicWeight::<T, UnionGallic>::from_labels(&[1, 2], T::new(1.0));
        let b = GallicWeight::<T, UnionGallic>::from_labels(&[1, 3], T::new(2.0));
        assert_eq!(a.plus(&b).labels(), &[1]);
        let a = StandardGallicWeight::<T>::from_labels(&[1, 2], T::new(1.0));
        let b: GallicWeight<T, LeftGallic> = GallicWeight::from_labels(&[1, 3], T::new(2.0));
        assert_eq!(a.plus(&b).labels(), &[1]);
        let a = StandardGallicWeight::<T>::from_labels(&[1, 2], T::new(1.0));
        let b = GallicWeight::<T>::from_labels(&[1, 3], T::new(2.0));
        assert_eq!(a.plus(&b).labels(), &[1]);
        // the union is the set variant
        let a = GallicWeight::<T, SetGallic>::singleton(vec![1, 2], T::new(1.0));
        let b = GallicWeight::<T, SetGallic>::singleton(vec![1, 3], T::new(2.0));
        assert_eq!(a.plus(&b).num_pairs(), 2);
    }

    /// The default variant is `LeftGallic`, as OpenFst's `GallicWeight`
    /// template defaults to `GALLIC_LEFT` (`string-weight.h`): the default
    /// type, `StandardGallicWeight` and `LeftGallicWeight` are one type, and
    /// the default's sum is the longest common prefix with the weights added:
    /// `([1, 2], 1) ⊕ ([1, 3], 2) = ([1], min(1, 2)) = ([1], 1)` (tropical).
    #[test]
    fn the_default_variant_is_left() {
        use arcweight::semiring::TropicalWeight as T;
        use arcweight::semiring::gallic::{LeftGallicWeight, StandardGallicWeight};
        use std::any::TypeId;
        assert_eq!(
            TypeId::of::<GallicWeight<T>>(),
            TypeId::of::<GallicWeight<T, LeftGallic>>()
        );
        assert_eq!(
            TypeId::of::<StandardGallicWeight<T>>(),
            TypeId::of::<LeftGallicWeight<T>>()
        );
        assert_ne!(
            TypeId::of::<GallicWeight<T>>(),
            TypeId::of::<GallicWeight<T, SetGallic>>()
        );
        let s = GallicWeight::<T>::from_labels(&[1, 2], T::new(1.0))
            .plus(&GallicWeight::from_labels(&[1, 3], T::new(2.0)));
        assert_eq!(s.labels(), &[1]);
        assert_eq!(s.weight(), &T::new(1.0));
    }
}
