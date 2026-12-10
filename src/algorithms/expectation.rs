//! Posterior and expectation computations over the path distribution.
//!
//! A machine whose weights are probabilities (or negated log
//! probabilities, or non-negative reals) defines a distribution over its
//! accepting paths: $`P(\pi) = w(\pi) / Z`$ with $`Z`$ the path sum of all
//! accepting paths, $`w(\pi)`$ including the final weight. The functions
//! here compute, from forward and reverse
//! [shortest distances](crate::algorithms::distance) in `f64`:
//!
//! | Quantity | Item |
//! | --- | --- |
//! | The normalizer $`Z`$ | [`total_weight`] |
//! | The posterior probability of every arc, $`\sum_\pi P(\pi)\, c_e(\pi)`$ | [`arc_posteriors`] |
//! | The entropy of the path distribution, in nats | [`entropy`] |
//! | The expectation and variance of an additive path quantity | [`expectation`], [`variance`] |
//!
//! Here $`c_e(\pi)`$ is the number of times $`\pi`$ uses arc $`e`$, so a
//! posterior exceeds one when paths revisit an arc. Arcs are numbered in
//! state-major order, as in [`interchange`](crate::interchange).
//!
//! # Semiring requirements
//!
//! The machine's weights must be [`ArrayWeight`]s whose encoding is
//! [`Probability`](WeightEncoding::Probability),
//! [`Real`](WeightEncoding::Real) (values must be non-negative), or
//! [`NegativeLog`](WeightEncoding::NegativeLog). Other encodings are
//! refused: the tropical semiring, for example, defines no distribution.
//!
//! # Examples
//!
//! ```
//! use arcweight::prelude::*;
//! use arcweight::algorithms::expectation::{arc_posteriors, entropy};
//!
//! # fn main() -> arcweight::Result<()> {
//! // Two paths of probability 1/4 and 3/4.
//! let mut f = VectorFst::<ProbabilityWeight>::new();
//! let s = f.add_state();
//! let t = f.add_state();
//! f.set_start(s);
//! f.set_final(t, ProbabilityWeight::one());
//! f.add_arc(s, Arc::new(1, 1, ProbabilityWeight::new(0.25), t));
//! f.add_arc(s, Arc::new(2, 2, ProbabilityWeight::new(0.75), t));
//! let post = arc_posteriors(&f)?;
//! assert!((post[0] - 0.25).abs() < 1e-12 && (post[1] - 0.75).abs() < 1e-12);
//! let h = entropy(&f)?;
//! let expected = -(0.25f64 * 0.25f64.ln() + 0.75 * 0.75f64.ln());
//! assert!((h - expected).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```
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

use crate::algorithms::distance::{Direction, ShortestDistanceOptions, shortest_distance_with};
use crate::arc::Arc;
use crate::fst::{ExpandedFst, Fst, MutableFst, VectorFst};
use crate::interchange::{ArrayWeight, WeightEncoding};
use crate::semiring::{ExpectationWeight, RealWeight, SecondOrderExpectationWeight, Semiring};
use crate::{Error, Result};

/// Refuses semirings whose weights are not probability-like, whatever the
/// machine (an empty machine included).
fn require_probability<W: ArrayWeight>(what: &'static str) -> Result<()> {
    match W::ENCODING {
        WeightEncoding::Probability | WeightEncoding::Real | WeightEncoding::NegativeLog => Ok(()),
        e => Err(Error::SemiringRequirement {
            algorithm: what,
            requirement: match e {
                WeightEncoding::Tropical => "probability-valued (not tropical)",
                _ => "probability-valued",
            },
        }),
    }
}

/// Converts a weight to a probability-like non-negative real.
fn to_prob<W: ArrayWeight>(w: &W, what: &'static str) -> Result<f64> {
    require_probability::<W>(what)?;
    let v = w.to_f64();
    let p = match W::ENCODING {
        WeightEncoding::NegativeLog => (-v).exp(),
        _ => v,
    };
    if p < 0.0 || p.is_nan() {
        return Err(Error::Precondition {
            algorithm: what,
            message: format!("weight {p} is not a non-negative real"),
        });
    }
    Ok(p)
}

/// Copies the machine into a semiring `V` with arc and final weights mapped
/// from their probability-like values.
fn map_machine<W, F, V>(
    fst: &F,
    what: &'static str,
    arc: impl Fn(usize, f64) -> V,
    fin: impl Fn(f64) -> V,
) -> Result<VectorFst<V>>
where
    W: ArrayWeight,
    F: ExpandedFst<W>,
    V: Semiring,
{
    require_probability::<W>(what)?;
    let mut out = VectorFst::<V>::new();
    for _ in 0..fst.num_states() {
        out.add_state();
    }
    if let Some(s) = fst.start() {
        out.set_start(s);
    }
    let mut i = 0usize;
    for q in fst.states() {
        if let Some(f) = fst.final_weight(q) {
            out.set_final(q, fin(to_prob(f, what)?));
        }
        for a in fst.arcs_slice(q) {
            out.add_arc(
                q,
                Arc::new(
                    a.ilabel,
                    a.olabel,
                    arc(i, to_prob(&a.weight, what)?),
                    a.nextstate,
                ),
            );
            i += 1;
        }
    }
    Ok(out)
}

fn total<V: Semiring>(m: &VectorFst<V>) -> Result<V> {
    let Some(s) = m.start() else {
        return Ok(V::zero());
    };
    let beta = shortest_distance_with(
        m,
        &ShortestDistanceOptions {
            direction: Direction::Reverse,
            delta: 1e-12,
            ..ShortestDistanceOptions::default()
        },
    )?;
    Ok(beta[s as usize].clone())
}

/// Returns the path sum $`Z`$ of all accepting paths as a real number.
///
/// # Errors
///
/// Returns [`Error::SemiringRequirement`] for an encoding that is not
/// probability-like, [`Error::Precondition`] for a negative weight or a
/// divergent path sum.
pub fn total_weight<W: ArrayWeight, F: ExpandedFst<W>>(fst: &F) -> Result<f64> {
    let m = map_machine(
        fst,
        "total weight",
        |_, p| RealWeight::new(p),
        RealWeight::new,
    )?;
    Ok(*total(&m)?.value())
}

/// Returns the posterior of every arc: the expected number of times an
/// accepting path drawn from the path distribution uses it,
/// $`\alpha(p)\, w_e\, \beta(q) / Z`$ for an arc from `p` to `q`, in
/// state-major order.
///
/// # Complexity
///
/// Two shortest-distance computations plus $`O(E)`$.
///
/// # Errors
///
/// As for [`total_weight`], and [`Error::Precondition`] when $`Z = 0`$
/// (no accepting path).
pub fn arc_posteriors<W: ArrayWeight, F: ExpandedFst<W>>(fst: &F) -> Result<Vec<f64>> {
    let what = "arc posteriors";
    let m = map_machine(fst, what, |_, p| RealWeight::new(p), RealWeight::new)?;
    let opts = ShortestDistanceOptions {
        delta: 1e-12,
        ..ShortestDistanceOptions::default()
    };
    let alpha = shortest_distance_with(&m, &opts)?;
    let beta = shortest_distance_with(
        &m,
        &ShortestDistanceOptions {
            direction: Direction::Reverse,
            ..opts
        },
    )?;
    let z = match m.start() {
        Some(s) => *beta[s as usize].value(),
        None => 0.0,
    };
    if z <= 0.0 {
        return Err(Error::Precondition {
            algorithm: what,
            message: "the machine has no accepting path of non-zero weight".into(),
        });
    }
    let mut out = Vec::with_capacity(m.num_arcs_total());
    for q in m.states() {
        for a in m.arcs_slice(q) {
            out.push(
                alpha[q as usize].value() * a.weight.value() * beta[a.nextstate as usize].value()
                    / z,
            );
        }
    }
    Ok(out)
}

/// Returns the entropy, in nats, of the distribution over accepting paths,
/// $`-\sum_\pi P(\pi) \ln P(\pi) = \ln Z - \frac{1}{Z} \sum_\pi w(\pi) \ln w(\pi)`$,
/// computed in the first-order expectation semiring with arc weights
/// $`(w_e, w_e \ln w_e)`$.
///
/// This is the entropy of the distribution over paths, which equals the
/// entropy over strings only when the machine is unambiguous.
///
/// # Errors
///
/// As for [`arc_posteriors`].
pub fn entropy<W: ArrayWeight, F: ExpandedFst<W>>(fst: &F) -> Result<f64> {
    let xlogx = |p: f64| if p > 0.0 { p * p.ln() } else { 0.0 };
    let m = map_machine(
        fst,
        "entropy",
        |_, p| ExpectationWeight::from_parts(p, xlogx(p)),
        |p| ExpectationWeight::from_parts(p, xlogx(p)),
    )?;
    let t = total(&m)?;
    if t.p() <= 0.0 {
        return Err(Error::Precondition {
            algorithm: "entropy",
            message: "the machine has no accepting path of non-zero weight".into(),
        });
    }
    Ok(t.p().ln() - t.r() / t.p())
}

fn check_values(fst_arcs: usize, values: &[f64], what: &'static str) -> Result<()> {
    if values.len() != fst_arcs {
        return Err(Error::InvalidOperation(format!(
            "{what}: {} arc values for {fst_arcs} arcs",
            values.len()
        )));
    }
    Ok(())
}

/// Returns the expectation $`\sum_\pi P(\pi)\, x(\pi)`$ of the additive path
/// quantity $`x(\pi) = \sum_{e \in \pi} x_e`$, where `values[e]` is $`x_e`$
/// for the arc with state-major index `e`.
///
/// # Errors
///
/// As for [`arc_posteriors`], and [`Error::InvalidOperation`] when
/// `values` does not have one entry per arc.
pub fn expectation<W: ArrayWeight, F: ExpandedFst<W>>(fst: &F, values: &[f64]) -> Result<f64> {
    check_values(fst.num_arcs_total(), values, "expectation")?;
    let m = map_machine(
        fst,
        "expectation",
        |i, p| ExpectationWeight::from_parts(p, p * values[i]),
        |p| ExpectationWeight::from_parts(p, 0.0),
    )?;
    let t = total(&m)?;
    if t.p() <= 0.0 {
        return Err(Error::Precondition {
            algorithm: "expectation",
            message: "the machine has no accepting path of non-zero weight".into(),
        });
    }
    Ok(t.r() / t.p())
}

/// Returns the variance of the additive path quantity of [`expectation`],
/// computed in the second-order expectation semiring.
///
/// # Errors
///
/// As for [`expectation`].
pub fn variance<W: ArrayWeight, F: ExpandedFst<W>>(fst: &F, values: &[f64]) -> Result<f64> {
    check_values(fst.num_arcs_total(), values, "variance")?;
    let m = map_machine(
        fst,
        "variance",
        |i, p| {
            let x = values[i];
            SecondOrderExpectationWeight::from_parts(p, p * x, p * x, p * x * x)
        },
        |p| SecondOrderExpectationWeight::from_parts(p, 0.0, 0.0, 0.0),
    )?;
    let t = total(&m)?;
    let (z, r, _, tt) = *t.value();
    if z <= 0.0 {
        return Err(Error::Precondition {
            algorithm: "variance",
            message: "the machine has no accepting path of non-zero weight".into(),
        });
    }
    let mean = r / z;
    Ok(tt / z - mean * mean)
}
