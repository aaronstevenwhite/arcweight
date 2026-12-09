//! `SimdOps` computes the semiring's own operations, on every platform and
//! at every instruction-set level the CPU selects: plus and times element by
//! element, `simd_min` as the semiring sum of all the weights, `simd_max` as
//! their largest value, and the zero for an empty slice. The inputs include
//! both infinities, so that the zero's annihilation (`+inf` times `-inf` is
//! `+inf`) is checked in every lane, and lengths that are not multiples of
//! any lane count, so that every remainder path runs.

use arcweight::optimization::SimdOps;
use arcweight::prelude::*;
use proptest::prelude::*;

fn special(v: f64) -> impl Strategy<Value = f64> {
    prop_oneof![
        6 => -v..v,
        1 => Just(f64::INFINITY),
        1 => Just(f64::NEG_INFINITY),
        1 => Just(0.0),
    ]
}

/// Checks the four operations on `l` and `r` against the scalar ones.
fn check<W>(l: &[W], r: &[W]) -> std::result::Result<(), TestCaseError>
where
    W: Semiring + SimdOps<W> + Ord + Copy,
{
    let mut out = vec![W::zero(); l.len()];
    W::simd_plus(l, r, &mut out);
    let plus: Vec<W> = l.iter().zip(r).map(|(a, b)| a.plus(b)).collect();
    prop_assert_eq!(&out, &plus, "plus");
    W::simd_times(l, r, &mut out);
    let times: Vec<W> = l.iter().zip(r).map(|(a, b)| a.times(b)).collect();
    prop_assert_eq!(&out, &times, "times");
    prop_assert_eq!(
        W::simd_min(l),
        l.iter().fold(W::zero(), |a, b| a.plus(b)),
        "min"
    );
    prop_assert_eq!(
        W::simd_max(l),
        l.iter().copied().max().unwrap_or_else(W::zero),
        "max"
    );
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    #[test]
    fn tropical_simd_is_the_semiring(
        (l, r) in (0usize..70).prop_flat_map(|n| (
            proptest::collection::vec(special(1e6), n),
            proptest::collection::vec(special(1e6), n),
        ))
    ) {
        let wide = |v: &Vec<f64>| v.iter().map(|&x| Tropical64Weight::new(x)).collect::<Vec<_>>();
        let narrow = |v: &Vec<f64>| v.iter().map(|&x| TropicalWeight::new(x as f32)).collect::<Vec<_>>();
        check(&wide(&l), &wide(&r))?;
        check(&narrow(&l), &narrow(&r))?;
    }
}

/// The zero for an empty slice, for every weight type with `SimdOps`.
#[test]
fn an_empty_slice_reduces_to_zero() {
    assert_eq!(TropicalWeight::simd_min(&[]), TropicalWeight::zero());
    assert_eq!(TropicalWeight::simd_max(&[]), TropicalWeight::zero());
    assert_eq!(Tropical64Weight::simd_min(&[]), Tropical64Weight::zero());
    assert_eq!(Tropical64Weight::simd_max(&[]), Tropical64Weight::zero());
    assert_eq!(LogWeight::simd_min(&[]), LogWeight::zero());
    assert_eq!(LogWeight::simd_max(&[]), LogWeight::zero());
}

/// The 64-bit tropical lanes keep a cost `f32` rounds away: `1e3 + 1e-9`
/// times one is itself, and the minimum of it and `1e3` is `1e3`.
#[test]
fn tropical64_lanes_keep_64_bit_costs() {
    let fine = Tropical64Weight::new(1e3 + 1e-9);
    let l = vec![fine; 9];
    let r = vec![Tropical64Weight::one(); 9];
    let mut out = vec![Tropical64Weight::zero(); 9];
    Tropical64Weight::simd_times(&l, &r, &mut out);
    assert!(out.iter().all(|w| *w == fine));
    let mut both = l.clone();
    both.push(Tropical64Weight::new(1e3));
    assert_eq!(*Tropical64Weight::simd_min(&both).value(), 1e3);
    assert_eq!(Tropical64Weight::simd_max(&both), fine);
}
