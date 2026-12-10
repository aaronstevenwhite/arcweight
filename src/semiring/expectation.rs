//! The first- and second-order expectation semirings.
//!
//! The first-order expectation semiring (Eisner 2002) has pairs
//! $`(p, r)`$ of reals with
//!
//! ```math
//! (p_1, r_1) \oplus (p_2, r_2) = (p_1 + p_2,\ r_1 + r_2), \qquad
//! (p_1, r_1) \otimes (p_2, r_2) = (p_1 p_2,\ p_1 r_2 + r_1 p_2),
//! ```
//!
//! zero $`(0, 0)`$ and one $`(1, 0)`$. If every arc has weight
//! $`(p_e, p_e x_e)`$, the path sum of a set of paths is
//! $`(\sum_\pi p(\pi),\ \sum_\pi p(\pi)\, x(\pi))`$ where $`x(\pi)`$ is the
//! sum of the $`x_e`$ along $`\pi`$: an unnormalized expectation of an
//! additive path quantity.
//!
//! The second-order expectation semiring (Li and Eisner 2009) has
//! quadruples $`(p, r, s, t)`$ with componentwise sum and
//!
//! ```math
//! (p_1, r_1, s_1, t_1) \otimes (p_2, r_2, s_2, t_2) =
//! (p_1 p_2,\ p_1 r_2 + r_1 p_2,\ p_1 s_2 + s_1 p_2,\
//!  p_1 t_2 + r_1 s_2 + s_1 r_2 + t_1 p_2).
//! ```
//!
//! With arc weights $`(p_e, p_e x_e, p_e y_e, p_e x_e y_e)`$ the path sum's
//! last component is $`\sum_\pi p(\pi)\, x(\pi)\, y(\pi)`$, so second moments
//! and covariances of additive path quantities follow.
//!
//! Both are commutative and are their own reverse. Values are `f64`.
//!
//! # References
//!
//! \[1\] Eisner, J. 2002. Parameter estimation for probabilistic finite-state
//!     transducers. In *Proceedings of the 40th Annual Meeting of the
//!     Association for Computational Linguistics* (Philadelphia, PA, July
//!     2002). ACL, 1–8. <https://doi.org/10.3115/1073083.1073085>
//!
//! \[2\] Li, Z. and Eisner, J. 2009. First- and second-order expectation
//!     semirings with applications to minimum-risk training on translation
//!     forests. In *Proceedings of the 2009 Conference on Empirical Methods in
//!     Natural Language Processing* (Singapore, August 2009). ACL, 40–51.
//!     <https://aclanthology.org/D09-1005/>

use super::reverse::Reversible;
use super::traits::{Closure, Semiring, SemiringProperties};
use core::fmt;
use core::ops::{Add, Mul};
use num_traits::{One, Zero};

/// A weight of the first-order expectation semiring: `(p, r)`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default)]
pub struct ExpectationWeight {
    value: (f64, f64),
}

impl ExpectationWeight {
    /// Returns the weight `(p, r)`.
    pub fn from_parts(p: f64, r: f64) -> Self {
        ExpectationWeight { value: (p, r) }
    }

    /// Returns `p`.
    pub fn p(&self) -> f64 {
        self.value.0
    }

    /// Returns `r`.
    pub fn r(&self) -> f64 {
        self.value.1
    }
}

impl fmt::Display for ExpectationWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.value.0, self.value.1)
    }
}

impl Zero for ExpectationWeight {
    fn zero() -> Self {
        Self::from_parts(0.0, 0.0)
    }
    fn is_zero(&self) -> bool {
        self.value == (0.0, 0.0)
    }
}

impl One for ExpectationWeight {
    fn one() -> Self {
        Self::from_parts(1.0, 0.0)
    }
}

impl Add for ExpectationWeight {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::from_parts(self.p() + o.p(), self.r() + o.r())
    }
}

impl Mul for ExpectationWeight {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::from_parts(self.p() * o.p(), self.p() * o.r() + self.r() * o.p())
    }
}

impl Semiring for ExpectationWeight {
    type Value = (f64, f64);

    fn new(value: (f64, f64)) -> Self {
        ExpectationWeight { value }
    }

    fn value(&self) -> &(f64, f64) {
        &self.value
    }

    fn approx_eq(&self, other: &Self, epsilon: f64) -> bool {
        (self.p() - other.p()).abs() < epsilon && (self.r() - other.r()).abs() < epsilon
    }

    fn closure(&self) -> Closure<Self> {
        // (P, R) = (1, 0) + (p, r)(P, R): P = 1 / (1 - p), R = r P^2.
        let p = self.p();
        if p.abs() < 1.0 {
            let pp = 1.0 / (1.0 - p);
            Closure::Converges(Self::from_parts(pp, self.r() * pp * pp))
        } else {
            Closure::Diverges
        }
    }

    fn properties() -> SemiringProperties {
        SemiringProperties {
            left_semiring: true,
            right_semiring: true,
            commutative: true,
            idempotent: false,
            path: false,
            zero_sum_free: false,
        }
    }
}

impl Reversible for ExpectationWeight {
    type Reverse = ExpectationWeight;
    fn reverse(&self) -> Self {
        *self
    }
}

/// A weight of the second-order expectation semiring: `(p, r, s, t)`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default)]
pub struct SecondOrderExpectationWeight {
    value: (f64, f64, f64, f64),
}

impl SecondOrderExpectationWeight {
    /// Returns the weight `(p, r, s, t)`.
    pub fn from_parts(p: f64, r: f64, s: f64, t: f64) -> Self {
        SecondOrderExpectationWeight {
            value: (p, r, s, t),
        }
    }
}

impl fmt::Display for SecondOrderExpectationWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (p, r, s, t) = self.value;
        write!(f, "({p}, {r}, {s}, {t})")
    }
}

impl Zero for SecondOrderExpectationWeight {
    fn zero() -> Self {
        Self::from_parts(0.0, 0.0, 0.0, 0.0)
    }
    fn is_zero(&self) -> bool {
        self.value == (0.0, 0.0, 0.0, 0.0)
    }
}

impl One for SecondOrderExpectationWeight {
    fn one() -> Self {
        Self::from_parts(1.0, 0.0, 0.0, 0.0)
    }
}

impl Add for SecondOrderExpectationWeight {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        let (a, b) = (self.value, o.value);
        Self::from_parts(a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
    }
}

impl Mul for SecondOrderExpectationWeight {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let ((p1, r1, s1, t1), (p2, r2, s2, t2)) = (self.value, o.value);
        Self::from_parts(
            p1 * p2,
            p1 * r2 + r1 * p2,
            p1 * s2 + s1 * p2,
            p1 * t2 + r1 * s2 + s1 * r2 + t1 * p2,
        )
    }
}

impl Semiring for SecondOrderExpectationWeight {
    type Value = (f64, f64, f64, f64);

    fn new(value: Self::Value) -> Self {
        SecondOrderExpectationWeight { value }
    }

    fn value(&self) -> &Self::Value {
        &self.value
    }

    fn approx_eq(&self, other: &Self, epsilon: f64) -> bool {
        let (a, b) = (self.value, other.value);
        (a.0 - b.0).abs() < epsilon
            && (a.1 - b.1).abs() < epsilon
            && (a.2 - b.2).abs() < epsilon
            && (a.3 - b.3).abs() < epsilon
    }

    fn closure(&self) -> Closure<Self> {
        // x* = 1 + x x*: P = 1/(1-p), R = r P^2, S = s P^2,
        // T = t P^2 + 2 r s P^3.
        let (p, r, s, t) = self.value;
        if p.abs() < 1.0 {
            let pp = 1.0 / (1.0 - p);
            let p2 = pp * pp;
            Closure::Converges(Self::from_parts(
                pp,
                r * p2,
                s * p2,
                t * p2 + 2.0 * r * s * p2 * pp,
            ))
        } else {
            Closure::Diverges
        }
    }

    fn properties() -> SemiringProperties {
        SemiringProperties {
            left_semiring: true,
            right_semiring: true,
            commutative: true,
            idempotent: false,
            path: false,
            zero_sum_free: false,
        }
    }
}

impl Reversible for SecondOrderExpectationWeight {
    type Reverse = SecondOrderExpectationWeight;
    fn reverse(&self) -> Self {
        *self
    }
}
