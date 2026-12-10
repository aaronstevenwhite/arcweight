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

    pub(super) type R = std::result::Result<(), TestCaseError>;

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
    pub(super) fn common<G: Semiring>(a: &G, b: &G, c: &G) -> R {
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

    pub(super) fn left_distributive<G: Semiring>(a: &G, b: &G, c: &G) -> R {
        prop_assert_eq!(c.times(&a.plus(b)), c.times(a).plus(&c.times(b)));
        Ok(())
    }

    pub(super) fn right_distributive<G: Semiring>(a: &G, b: &G, c: &G) -> R {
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

// === The 64-bit tropical, min and max weights ===
//
// `Tropical64Weight`, `Min64Weight` and `Max64Weight` are the semirings of
// `TropicalWeight`, `MinWeight` and `MaxWeight` over `f64`. Their laws are
// checked on values that are integers of small magnitude (exact in both
// widths, so every equality is exact), plus the infinities; their
// operations agree with the 32-bit types on those values; and they keep
// what `f32` rounds away.

mod float64 {
    use arcweight::prelude::*;
    use arcweight::semiring::{Max64Weight, Min64Weight, Reversible, Tropical64Weight};
    use proptest::prelude::*;
    use proptest::test_runner::TestCaseError;

    type R = std::result::Result<(), TestCaseError>;

    /// Integers of magnitude at most 2^20 and the two infinities: every
    /// sum of three of them is exact in `f32` and in `f64`.
    fn value() -> impl Strategy<Value = f64> {
        prop_oneof![
            8 => (-(1i32 << 20)..=(1 << 20)).prop_map(f64::from),
            1 => Just(f64::INFINITY),
            1 => Just(f64::NEG_INFINITY),
        ]
    }

    /// The semiring laws, exactly: associativity and commutativity of both
    /// operations, distributivity on both sides, the identities, the
    /// annihilating zero, idempotence and the path property.
    fn semiring<W: Semiring>(a: &W, b: &W, c: &W) -> R {
        prop_assert_eq!(a.plus(b).plus(c), a.plus(&b.plus(c)));
        prop_assert_eq!(a.times(b).times(c), a.times(&b.times(c)));
        prop_assert_eq!(a.plus(b), b.plus(a));
        prop_assert_eq!(a.times(b), b.times(a));
        prop_assert_eq!(a.times(&b.plus(c)), a.times(b).plus(&a.times(c)));
        prop_assert_eq!(b.plus(c).times(a), b.times(a).plus(&c.times(a)));
        prop_assert_eq!(a.plus(&W::zero()), a.clone());
        prop_assert_eq!(a.times(&W::one()), a.clone());
        prop_assert_eq!(W::one().times(a), a.clone());
        prop_assert_eq!(a.times(&W::zero()), W::zero());
        prop_assert_eq!(W::zero().times(a), W::zero());
        prop_assert_eq!(a.plus(a), a.clone());
        let s = a.plus(b);
        prop_assert!(s == *a || s == *b);
        prop_assert!(W::properties().commutative && W::properties().idempotent);
        prop_assert!(W::properties().path);
        Ok(())
    }

    /// `natural_cmp` puts the sum first: `a + b` is the smaller of the two.
    fn natural<W: NaturallyOrderedSemiring>(a: &W, b: &W) -> R {
        let s = a.plus(b);
        let first = if a.natural_cmp(b) == std::cmp::Ordering::Greater {
            b
        } else {
            a
        };
        prop_assert_eq!(&s, first);
        Ok(())
    }

    /// Text round trip through `Display` and `FromStr`, and OpenFst's
    /// spelling of the infinities.
    fn text<W>(w: &W) -> R
    where
        W: Semiring + std::fmt::Display + std::str::FromStr,
        <W as std::str::FromStr>::Err: std::fmt::Debug,
    {
        let back: W = w
            .to_string()
            .parse()
            .map_err(|e| TestCaseError::fail(format!("{e:?}")))?;
        prop_assert_eq!(&back, w);
        Ok(())
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 1024, ..ProptestConfig::default() })]

        #[test]
        fn tropical64_is_a_semiring_and_agrees_with_tropical(
            x in value(), y in value(), z in value()
        ) {
            // the zero +inf annihilates, so -inf times +inf is +inf
            let (a, b, c) = (Tropical64Weight::new(x), Tropical64Weight::new(y), Tropical64Weight::new(z));
            semiring(&a, &b, &c)?;
            natural(&a, &b)?;
            text(&a)?;
            prop_assert_eq!(a.reverse(), a);
            let narrow = |w: Tropical64Weight| f64::from(*TropicalWeight::new(*w.value() as f32).value());
            let (n, m) = (TropicalWeight::new(x as f32), TropicalWeight::new(y as f32));
            prop_assert_eq!(*a.plus(&b).value(), f64::from(*n.plus(&m).value()));
            prop_assert_eq!(*a.times(&b).value(), f64::from(*n.times(&m).value()));
            prop_assert_eq!(narrow(a), x);
            // star: 1 when a >= 0 (zero included), -inf (divergent) otherwise
            let star = *a.star().value();
            prop_assert_eq!(star, if x >= 0.0 { 0.0 } else { f64::NEG_INFINITY });
            prop_assert_eq!(f64::from(*n.star().value()), star);
            // division is subtraction; dividing by zero is refused
            match (a.divide(&b, DivideType::Any).unwrap(), n.divide(&m, DivideType::Any).unwrap()) {
                (Some(q), Some(r)) => {
                    prop_assert!(q.value().is_nan() && r.value().is_nan() || *q.value() == f64::from(*r.value()));
                }
                (None, None) => prop_assert!(Semiring::is_zero(&b)),
                (q, r) => prop_assert!(false, "{q:?} vs {r:?}"),
            }
            prop_assert_eq!(a.sampling_mass().map(f64::to_bits), Some((-x).exp().to_bits()));
        }

        #[test]
        fn min64_is_a_semiring_and_agrees_with_min(x in value(), y in value(), z in value()) {
            let (a, b, c) = (Min64Weight::new(x), Min64Weight::new(y), Min64Weight::new(z));
            semiring(&a, &b, &c)?;
            natural(&a, &b)?;
            text(&a)?;
            prop_assert_eq!(a.reverse(), a);
            let (n, m) = (MinWeight::new(x as f32), MinWeight::new(y as f32));
            prop_assert_eq!(*a.plus(&b).value(), f64::from(*n.plus(&m).value()));
            prop_assert_eq!(*a.times(&b).value(), f64::from(*n.times(&m).value()));
            prop_assert!(matches!(a.closure(), arcweight::semiring::Closure::Converges(s) if s == Min64Weight::one()));
            prop_assert_eq!(*Min64Weight::one().value(), f64::NEG_INFINITY);
            prop_assert_eq!(*Min64Weight::zero().value(), f64::INFINITY);
        }

        #[test]
        fn max64_is_a_semiring_and_agrees_with_max(x in value(), y in value(), z in value()) {
            let (a, b, c) = (Max64Weight::new(x), Max64Weight::new(y), Max64Weight::new(z));
            semiring(&a, &b, &c)?;
            natural(&a, &b)?;
            text(&a)?;
            prop_assert_eq!(a.reverse(), a);
            let (n, m) = (MaxWeight::new(x as f32), MaxWeight::new(y as f32));
            prop_assert_eq!(*a.plus(&b).value(), f64::from(*n.plus(&m).value()));
            prop_assert_eq!(*a.times(&b).value(), f64::from(*n.times(&m).value()));
            prop_assert!(matches!(a.closure(), arcweight::semiring::Closure::Converges(s) if s == Max64Weight::one()));
            prop_assert_eq!(*Max64Weight::one().value(), f64::INFINITY);
            prop_assert_eq!(*Max64Weight::zero().value(), f64::NEG_INFINITY);
        }
    }

    /// The closure laws of `super::laws` hold for the 64-bit tropical
    /// weight on the same values as for the 32-bit one.
    #[test]
    fn tropical64_star_is_the_total_form_of_closure() {
        for v in [
            -50.0,
            -1.0,
            -1e-300,
            0.0,
            1e-300,
            0.5,
            2.0,
            50.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            super::laws(
                &Tropical64Weight::new(v),
                &Tropical64Weight::new(f64::NEG_INFINITY),
                |x, y| super::rel(*x.value(), *y.value()),
            )
            .unwrap();
        }
    }

    /// A cost of 1e-9 added to 1e3 is below the `f32` resolution there
    /// (half an ulp of 1e3 in `f32` is 2^-15, about 3.05e-5) and well above
    /// the `f64` one (2^-44, about 5.7e-14): the 64-bit product keeps it, the
    /// 32-bit product rounds it away, and so a 64-bit sum still tells the
    /// two paths apart.
    #[test]
    fn a_cost_below_the_f32_resolution_survives_in_64_bits() {
        let (big, tiny) = (1e3, 1e-9);
        let wide = Tropical64Weight::new(big).times(&Tropical64Weight::new(tiny));
        assert_eq!(*wide.value(), big + tiny);
        assert_ne!(*wide.value(), big);
        assert_eq!(
            Tropical64Weight::new(big).plus(&wide),
            Tropical64Weight::new(big)
        );
        let narrow = TropicalWeight::new(big as f32).times(&TropicalWeight::new(tiny as f32));
        assert_eq!(*narrow.value(), big as f32);
        // the same for min and max, whose products keep one operand
        assert_eq!(
            *Min64Weight::new(big + tiny)
                .plus(&Min64Weight::new(big))
                .value(),
            big
        );
        assert_eq!(
            *Max64Weight::new(big + tiny)
                .plus(&Max64Weight::new(big))
                .value(),
            big + tiny
        );
        assert_eq!((big + tiny) as f32, big as f32);
    }

    /// `approx_eq` compares in `f64`: a difference of 1e-12 is within an
    /// epsilon of 1e-11 and outside one of 1e-13, which `f32` cannot see.
    #[test]
    fn approximate_equality_is_in_64_bits() {
        let (a, b) = (
            Tropical64Weight::new(1.0),
            Tropical64Weight::new(1.0 + 1e-12),
        );
        assert!(a.approx_eq(&b, 1e-11));
        assert!(!a.approx_eq(&b, 1e-13));
        assert!(Tropical64Weight::zero().approx_eq(&Tropical64Weight::zero(), 0.0));
        assert_eq!(Tropical64Weight::INFINITY, Tropical64Weight::zero());
        assert_eq!(Min64Weight::NEG_INFINITY, Min64Weight::one());
        assert_eq!(Max64Weight::INFINITY, Max64Weight::one());
    }

    /// Widening to 64 bits is exact and narrowing rounds to the nearest
    /// `f32`, for each of the three semirings; tropical64 and log hold the
    /// same `f64` costs, so that conversion is exact both ways.
    #[test]
    fn conversions_widen_exactly_and_narrow_to_the_nearest_f32() {
        use arcweight::algorithms::ConvertWeight;
        let fine = 1e3 + 1e-9;
        let t: Tropical64Weight = TropicalWeight::new(0.1).convert_weight().unwrap();
        assert_eq!(*t.value(), f64::from(0.1f32));
        let n: TropicalWeight = Tropical64Weight::new(fine).convert_weight().unwrap();
        assert_eq!(*n.value(), 1e3f32);
        let n: TropicalWeight = Tropical64Weight::new(0.1).convert_weight().unwrap();
        assert_eq!(*n.value(), 0.1f32);
        let l: LogWeight = Tropical64Weight::new(fine).convert_weight().unwrap();
        assert_eq!(*l.value(), fine);
        let back: Tropical64Weight = l.convert_weight().unwrap();
        assert_eq!(*back.value(), fine);
        let m: MinWeight = Min64Weight::new(fine).convert_weight().unwrap();
        assert_eq!(*m.value(), 1e3f32);
        let m: Min64Weight = MinWeight::new(0.1).convert_weight().unwrap();
        assert_eq!(*m.value(), f64::from(0.1f32));
        let x: MaxWeight = Max64Weight::new(fine).convert_weight().unwrap();
        assert_eq!(*x.value(), 1e3f32);
        let x: Max64Weight = MaxWeight::new(f32::NEG_INFINITY).convert_weight().unwrap();
        assert_eq!(x, Max64Weight::zero());
        let b: BooleanWeight = Tropical64Weight::zero().convert_weight().unwrap();
        assert_eq!(b, BooleanWeight::zero());
        let w: Tropical64Weight = BooleanWeight::one().convert_weight().unwrap();
        assert_eq!(w, Tropical64Weight::one());
    }

    /// OpenFst writes the infinities as `Infinity` and `-Infinity`.
    #[test]
    fn openfst_infinity_spellings_parse() {
        assert_eq!(
            "Infinity".parse::<Tropical64Weight>().unwrap(),
            Tropical64Weight::zero()
        );
        assert_eq!(
            "-Infinity".parse::<Min64Weight>().unwrap(),
            Min64Weight::one()
        );
        assert_eq!(
            "Infinity".parse::<Max64Weight>().unwrap(),
            Max64Weight::one()
        );
        assert_eq!(
            "0.1".parse::<Tropical64Weight>().unwrap(),
            Tropical64Weight::new(0.1)
        );
    }
}

/// Whether some two weights of `samples`, not both zero, sum to zero: a
/// witness that the semiring is not zero-sum-free.
fn zero_sum_witness<W: Semiring>(samples: &[W]) -> Option<(W, W)> {
    for a in samples {
        for b in samples {
            if Semiring::is_zero(&a.plus(b)) && !(Semiring::is_zero(a) && Semiring::is_zero(b)) {
                return Some((a.clone(), b.clone()));
            }
        }
    }
    None
}

/// Requires the declared `zero_sum_free` of `W` to match a search over
/// `samples`: a declared zero-sum-free semiring has no two weights, not both
/// zero, that sum to zero among them; any other has a witness among them.
fn check_zero_sum_free<W: Semiring>(name: &str, samples: &[W]) {
    let witness = zero_sum_witness(samples);
    assert_eq!(
        W::properties().zero_sum_free,
        witness.is_none(),
        "{name}: declared zero_sum_free = {}, witness {witness:?}",
        W::properties().zero_sum_free
    );
}

/// Every semiring's declared zero-sum-freeness, which picks the residual of
/// weighted determinization, matches a brute-force search over sample
/// weights: signed values, zero, one, and the infinities where they are
/// weights.
#[test]
fn declared_zero_sum_freeness_matches_a_search() {
    use arcweight::semiring::gallic::{
        GallicWeight, LeftGallic, MinGallic, RestrictGallic, RightGallic, UnionGallicWeight,
    };
    use arcweight::semiring::{ExpectationWeight, RightStringWeight, SecondOrderExpectationWeight};
    let signed = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0];
    let unsigned = [0.0, 0.25, 0.5, 1.0, 2.0, 7.5];
    let costs = [f64::NEG_INFINITY, -2.0, -1.0, 0.0, 1.0, 2.0, f64::INFINITY];
    let with_ends = |w: Vec<f64>| w;

    check_zero_sum_free("tropical", &costs.map(|x| TropicalWeight::new(x as f32)));
    check_zero_sum_free("tropical64", &costs.map(Tropical64Weight::new));
    check_zero_sum_free(
        "log",
        &with_ends(costs.to_vec())
            .into_iter()
            .map(LogWeight::new)
            .collect::<Vec<_>>(),
    );
    check_zero_sum_free("probability", &unsigned.map(ProbabilityWeight::new));
    check_zero_sum_free("real", &signed.map(RealWeight::new));
    check_zero_sum_free(
        "boolean",
        &[BooleanWeight::new(false), BooleanWeight::new(true)],
    );
    check_zero_sum_free("integer", &[-3i64, -1, 0, 1, 2].map(IntegerWeight::new));
    check_zero_sum_free("min", &costs.map(|x| MinWeight::new(x as f32)));
    check_zero_sum_free("max", &costs.map(|x| MaxWeight::new(x as f32)));
    check_zero_sum_free("min64", &costs.map(Min64Weight::new));
    check_zero_sum_free("max64", &costs.map(Max64Weight::new));
    let strings = ["", "a", "ab", "b", "ba"];
    let mut sw: Vec<StringWeight> = strings
        .iter()
        .map(|s| StringWeight::from_string(s))
        .collect();
    sw.push(StringWeight::zero());
    check_zero_sum_free("string", &sw);
    let mut rsw: Vec<RightStringWeight> = strings
        .iter()
        .map(|s| RightStringWeight::new(Some(s.as_bytes().to_vec())))
        .collect();
    rsw.push(RightStringWeight::zero());
    check_zero_sum_free("right string", &rsw);
    let pairs: Vec<(f64, f64)> = signed
        .iter()
        .flat_map(|&p| signed.iter().map(move |&r| (p, r)))
        .collect();
    check_zero_sum_free(
        "expectation",
        &pairs
            .iter()
            .map(|&(p, r)| ExpectationWeight::from_parts(p, r))
            .collect::<Vec<_>>(),
    );
    check_zero_sum_free(
        "second-order expectation",
        &pairs
            .iter()
            .map(|&(p, r)| SecondOrderExpectationWeight::from_parts(p, r, r, p))
            .collect::<Vec<_>>(),
    );
    let lex: Vec<LexicographicWeight<TropicalWeight, TropicalWeight>> = costs
        .iter()
        .flat_map(|&x| {
            costs.iter().map(move |&y| {
                LexicographicWeight::new(
                    TropicalWeight::new(x as f32),
                    TropicalWeight::new(y as f32),
                )
            })
        })
        .collect();
    check_zero_sum_free("lexicographic", &lex);
    let tropical_log: Vec<ProductWeight<TropicalWeight, LogWeight>> = costs
        .iter()
        .flat_map(|&x| {
            costs
                .iter()
                .map(move |&y| ProductWeight::new(TropicalWeight::new(x as f32), LogWeight::new(y)))
        })
        .collect();
    check_zero_sum_free("product of tropical and log", &tropical_log);
    let real_tropical: Vec<ProductWeight<RealWeight, TropicalWeight>> = signed
        .iter()
        .flat_map(|&x| {
            costs.iter().map(move |&y| {
                ProductWeight::new(RealWeight::new(x), TropicalWeight::new(y as f32))
            })
        })
        .collect();
    check_zero_sum_free("product of real and tropical", &real_tropical);

    // Gallic weights: strings with tropical or real weights
    let labels: [&[u32]; 4] = [&[], &[1], &[1, 2], &[2]];
    macro_rules! gallic {
        ($name:expr, $ty:ty, $w:expr, $values:expr) => {
            gallic!($name, $ty, $w, $values, |l: &[u32], w| <$ty>::from_labels(
                l, w
            ))
        };
        ($name:expr, $ty:ty, $w:expr, $values:expr, $make:expr) => {{
            let mut v: Vec<$ty> = Vec::new();
            for l in labels {
                for &x in $values.iter() {
                    v.push($make(l, $w(x)));
                }
            }
            v.push(<$ty>::zero());
            check_zero_sum_free($name, &v);
        }};
    }
    let trop = |x: f64| TropicalWeight::new(x as f32);
    gallic!("left gallic over tropical", GallicWeight<TropicalWeight, LeftGallic>, trop, costs);
    gallic!("right gallic over tropical", GallicWeight<TropicalWeight, RightGallic>, trop, costs);
    gallic!("restrict gallic over tropical", GallicWeight<TropicalWeight, RestrictGallic>, trop, costs);
    gallic!("min gallic over tropical", GallicWeight<TropicalWeight, MinGallic>, trop, costs);
    gallic!(
        "union gallic over tropical",
        UnionGallicWeight<TropicalWeight>,
        trop,
        costs,
        |l: &[u32], w| UnionGallicWeight::singleton(l.to_vec(), w)
    );
    gallic!("left gallic over real", GallicWeight<RealWeight, LeftGallic>, RealWeight::new, signed);
    gallic!(
        "union gallic over real",
        UnionGallicWeight<RealWeight>,
        RealWeight::new,
        signed,
        |l: &[u32], w| UnionGallicWeight::singleton(l.to_vec(), w)
    );
}

// === Product and lexicographic weights: the laws, by property tests ===
//
// A product weight sums and multiplies componentwise; a lexicographic weight
// multiplies componentwise and sums by taking the better weight in the order
// of its first component, then its second. Components are small integers,
// exact in every component semiring used, so every comparison is exact.

mod composite {
    use super::gallic::{R, common, left_distributive, right_distributive};
    use arcweight::prelude::*;
    use proptest::prelude::*;

    fn trop() -> impl Strategy<Value = TropicalWeight> {
        prop_oneof![
            6 => (0u8..5).prop_map(|x| TropicalWeight::new(f32::from(x))),
            1 => Just(TropicalWeight::zero()),
        ]
    }

    fn prob() -> impl Strategy<Value = ProbabilityWeight> {
        (0u8..4).prop_map(|x| ProbabilityWeight::new(f64::from(x)))
    }

    fn int() -> impl Strategy<Value = IntegerWeight> {
        (0i64..4).prop_map(IntegerWeight::new)
    }

    fn boolean() -> impl Strategy<Value = BooleanWeight> {
        any::<bool>().prop_map(BooleanWeight::new)
    }

    /// Requires the declared commutativity, idempotence and selectivity
    /// (`path`) of `G` to hold on `a` and `b`.
    fn declared<G: Semiring>(a: &G, b: &G) -> R {
        let p = G::properties();
        if p.commutative {
            prop_assert_eq!(a.times(b), b.times(a), "declared commutative");
        }
        if p.idempotent {
            prop_assert_eq!(a.plus(a), a.clone(), "declared idempotent");
        }
        if p.path {
            let s = a.plus(b);
            prop_assert!(
                s == *a || s == *b,
                "declared selective: {:?} + {:?} = {:?}",
                a,
                b,
                s
            );
        }
        Ok(())
    }

    fn semiring<G: Semiring>(a: &G, b: &G, c: &G) -> R {
        common(a, b, c)?;
        left_distributive(a, b, c)?;
        right_distributive(a, b, c)?;
        declared(a, b)
    }

    type Lex = LexicographicWeight<TropicalWeight, TropicalWeight>;

    /// A lexicographic weight: zero, or a pair of finite costs (a pair with
    /// one zero component is not a weight of the semiring, as in OpenFst).
    fn lex() -> impl Strategy<Value = Lex> {
        prop_oneof![
            6 => (0u8..4, 0u8..4).prop_map(|(x, y)| Lex::new(
                TropicalWeight::new(f32::from(x)),
                TropicalWeight::new(f32::from(y))
            )),
            1 => Just(Lex::zero()),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

        /// Products of tropical and probability, integer and Boolean, and a
        /// nested product: the semiring laws, both distributive laws, and the
        /// declared properties.
        #[test]
        fn product_weights_are_semirings(
            (t, p) in (prop::collection::vec(trop(), 3), prop::collection::vec(prob(), 3)),
            (i, b) in (prop::collection::vec(int(), 3), prop::collection::vec(boolean(), 3)),
        ) {
            let tp: Vec<_> = (0..3).map(|k| ProductWeight::new(t[k], p[k])).collect();
            semiring(&tp[0], &tp[1], &tp[2])?;
            let ib: Vec<_> = (0..3).map(|k| ProductWeight::new(i[k], b[k])).collect();
            semiring(&ib[0], &ib[1], &ib[2])?;
            let nested: Vec<_> = (0..3)
                .map(|k| ProductWeight::new(t[k], ProductWeight::new(i[k], b[k])))
                .collect();
            semiring(&nested[0], &nested[1], &nested[2])?;
            // componentwise, the sum and product are the components'
            let (x, y) = (&tp[0], &tp[1]);
            prop_assert_eq!(x.plus(y), ProductWeight::new(t[0].plus(&t[1]), p[0].plus(&p[1])));
            prop_assert_eq!(x.times(y), ProductWeight::new(t[0].times(&t[1]), p[0].times(&p[1])));
        }

        /// Lexicographic tropical pairs: the semiring laws, both distributive
        /// laws, the declared properties (commutative, idempotent,
        /// selective), and the sum as the better pair in lexicographic order.
        #[test]
        fn lexicographic_weights_are_semirings(a in lex(), b in lex(), c in lex()) {
            semiring(&a, &b, &c)?;
            let key = |w: &Lex| (*w.w1.value(), *w.w2.value());
            let better = if key(&a) <= key(&b) { a.clone() } else { b.clone() };
            prop_assert_eq!(a.plus(&b), better);
        }
    }
}
