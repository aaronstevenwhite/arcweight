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

// === CsrFst's arc search ===
//
// `CsrFst::find_arcs`, `best_arc`, `arc_weight_sum` and `arc_weight_product`
// read the parallel arrays eight at a time on x86_64 with AVX2; here they
// must agree with the machine's arcs as `arcs` yields them, through the
// semiring's own operations. The AVX2 forms are compared with the scalar
// forms in `fst::csr_fst`'s unit tests.

fn cost() -> impl Strategy<Value = f32> {
    prop_oneof![
        4 => (-8i8..9).prop_map(f32::from),
        2 => -1.0e3f32..1.0e3,
        1 => Just(0.0f32),
        1 => Just(-0.0f32),
        1 => Just(f32::INFINITY),
        1 => Just(f32::NEG_INFINITY),
        1 => Just(f32::NAN),
    ]
}

/// A machine whose states have up to 40 arcs with labels 0 to 3.
fn wide_rows() -> impl Strategy<Value = VectorFst<TropicalWeight>> {
    prop::collection::vec(prop::collection::vec((0u32..4, cost()), 0..41), 1..5).prop_map(|rows| {
        let mut f = VectorFst::<TropicalWeight>::new();
        for _ in &rows {
            f.add_state();
        }
        f.set_start(0);
        for (q, row) in rows.iter().enumerate() {
            for &(label, c) in row {
                f.add_arc(q as StateId, Arc::new(label, 1, TropicalWeight::new(c), 0));
            }
        }
        f
    })
}

fn same_cost(a: &TropicalWeight, b: &TropicalWeight) -> bool {
    a.value().to_bits() == b.value().to_bits() || (a.value().is_nan() && b.value().is_nan())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    #[test]
    fn csr_arc_search_agrees_with_the_arcs(f in wide_rows(), label in 0u32..5) {
        let csr = arcweight::fst::CsrFst::from_fst(&f).unwrap();
        for q in f.states() {
            let arcs: Vec<_> = f.arcs(q).collect();
            let want: Vec<usize> =
                (0..arcs.len()).filter(|&p| arcs[p].ilabel == label).collect();
            prop_assert_eq!(csr.find_arcs(q, label), want, "find_arcs({})", q);

            let sum = arcs.iter().fold(TropicalWeight::zero(), |a, arc| a.plus(&arc.weight));
            let got = csr.arc_weight_sum(q);
            prop_assert_eq!(got.value().to_bits(), sum.value().to_bits(), "sum({})", q);
            match csr.best_arc(q) {
                Some(p) => {
                    prop_assert_eq!(arcs[p].weight.value().to_bits(), sum.value().to_bits());
                    // the first arc that carries the sum
                    prop_assert!(arcs[..p].iter().all(|a| a.weight.value().is_nan() || a.weight > sum));
                }
                None => prop_assert!(arcs.iter().all(|a| a.weight.value().is_nan())),
            }

            let product = arcs.iter().fold(TropicalWeight::one(), |a, arc| a.times(&arc.weight));
            let got = csr.arc_weight_product(q);
            let exact = arcs.iter().all(|a| {
                let c = *a.weight.value();
                c.fract() == 0.0 && c.abs() <= 8.0
            });
            if arcs.len() < 8 || exact {
                // left to right, or exact sums: the fixed order cannot show
                prop_assert!(same_cost(&got, &product), "product({}): {} vs {}", q, got, product);
            }
            if arcs.iter().any(|a| Semiring::is_zero(&a.weight)) {
                prop_assert!(Semiring::is_zero(&got), "product({}) with a zero: {}", q, got);
            }
        }
    }
}
