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
