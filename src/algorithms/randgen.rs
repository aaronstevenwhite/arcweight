//! Random generation of accepting paths.
//!
//! [`randgen`] draws `npath` accepting paths of a machine by random walks
//! from the start state and returns them as a machine: one chain per drawn
//! path, all leaving one start state, each arc copied with its labels and
//! weight and the last state final with the source path's final weight. So
//! every path of the result is an accepting path of the input with the same
//! labels and weight, drawn with multiplicity.
//!
//! Walks run on the trimmed machine (states both accessible and
//! coaccessible), so a walk can always continue or stop, and every walk ends
//! in a final state. At a state `q` the walk either stops (when `q` is final)
//! or takes one of the arcs to a live state:
//!
//! - **uniform** (`weighted: false`): each option has equal probability, as
//!   OpenFst's `UniformArcSelector`;
//! - **weighted** (`weighted: true`): paths are drawn from the distribution
//!   that gives each accepting path `π` the probability `m(π) / Z`, where
//!   `m` is the product of the [`Semiring::sampling_mass`] of its weights and
//!   `Z` the sum over all accepting paths. With backward masses `β(q)` (the
//!   sum over the paths from `q`, computed by
//!   [`shortest_distance_with`] in the probability semiring), the walk takes
//!   the arc `q -> r` with probability `m(w) β(r) / β(q)` and stops with
//!   probability `m(ρ(q)) / β(q)`, which samples exactly that distribution.
//!
//! A walk that reaches `max_length` arcs without stopping is discarded, so
//! the result holds at most `npath` paths. The random numbers come from a
//! SplitMix64 generator seeded by `seed` (or by the operating system's
//! generator when `seed` is `None`); with a seed the result is the same on
//! every platform and in every version of this crate's dependencies.
//!
//! # Examples
//!
//! ```rust
//! use arcweight::prelude::*;
//! use arcweight::algorithms::{randgen, RandGenConfig};
//!
//! // 0 -1-> 1 -2-> 2 (final): the only accepting path reads 1 2.
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! for _ in 0..3 {
//!     fst.add_state();
//! }
//! fst.set_start(0);
//! fst.set_final(2, TropicalWeight::one());
//! fst.add_arc(0, Arc::new(1, 1, TropicalWeight::one(), 1));
//! fst.add_arc(1, Arc::new(2, 2, TropicalWeight::one(), 2));
//!
//! let config = RandGenConfig { max_length: 10, npath: 5, weighted: true, seed: Some(42) };
//! let paths: VectorFst<TropicalWeight> = randgen(&fst, config)?;
//! // five chains of two arcs from one start state
//! assert_eq!(paths.num_arcs(paths.start().unwrap()), 5);
//! assert_eq!(paths.num_states(), 1 + 5 * 2);
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! # References
//!
//! - Cyril Allauzen, Michael Riley, Johan Schalkwyk, Wojciech Skut, and
//!   Mehryar Mohri. 2007. OpenFst: A general and efficient weighted
//!   finite-state transducer library. In *Implementation and Application of
//!   Automata (CIAA 2007)*, LNCS 4783. Springer, 11–23.
//!   <https://doi.org/10.1007/978-3-540-76336-9_3>
//! - Guy L. Steele Jr., Doug Lea, and Christine H. Flood. 2014. Fast
//!   splittable pseudorandom number generators. In *Proceedings of OOPSLA
//!   2014*. ACM, 453–472. <https://doi.org/10.1145/2660193.2660195>

use crate::algorithms::distance::{Direction, ShortestDistanceOptions, shortest_distance_with};
use crate::algorithms::structure::{accessible, coaccessible};
use crate::arc::Arc;
use crate::fst::{Fst, MutableFst, VectorFst};
use crate::semiring::{ProbabilityWeight, Semiring};
use crate::{Error, Result};

/// Random generation configuration.
#[derive(Debug, Clone)]
pub struct RandGenConfig {
    /// The largest number of arcs of a drawn path; longer walks are
    /// discarded.
    pub max_length: usize,
    /// The number of walks.
    pub npath: usize,
    /// Draw paths in proportion to their sampling mass (see the module
    /// documentation) instead of uniformly at each state.
    pub weighted: bool,
    /// The seed of the generator; `None` seeds from the operating system.
    pub seed: Option<u64>,
}

impl Default for RandGenConfig {
    fn default() -> Self {
        Self {
            max_length: 100,
            npath: 1,
            weighted: false,
            seed: None,
        }
    }
}

/// The SplitMix64 generator (Steele, Lea, and Flood 2014): small, fast, and
/// identical on every platform.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform number in `[0, 1)` with 53 random bits.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A uniform index in `0..n` (`n > 0`), by rejection so it is unbiased.
    fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let x = self.next_u64();
            if x < zone {
                return (x % n) as usize;
            }
        }
    }
}

/// Draws accepting paths of `fst` by random walks.
///
/// The result has one start state and one chain per drawn path. A walk on
/// the trimmed machine stops at a final state or takes an arc; with
/// `weighted: false` each option at a state is equally likely, and with
/// `weighted: true` the walk takes the arc `q -> r` with probability
/// `m(w) β(r) / β(q)` and stops with probability `m(ρ(q)) / β(q)`, where `m`
/// is [`Semiring::sampling_mass`] and `β` the backward masses, so each
/// accepting path `π` is drawn with probability `m(π) / β(start)`. Walks
/// longer than `max_length` arcs are discarded. With a seed the result is
/// reproducible on every platform (SplitMix64).
///
/// # Semiring requirements
///
/// Uniform sampling: none. Weighted sampling: every weight on a live path
/// must have a [`Semiring::sampling_mass`], and the backward masses must
/// exist (no divergent cycle).
///
/// # Errors
///
/// - [`Error::SemiringRequirement`] for weighted sampling when a weight has
///   no sampling mass.
/// - [`Error::Precondition`] when the backward masses diverge.
///
/// A machine without a start state or without an accepting path gives the
/// empty machine.
///
/// # Complexity
///
/// `O(V + E)` to trim (plus one shortest-distance computation for weighted
/// sampling), then `O(npath · max_length · d)` for the walks, with `d` the
/// largest out-degree.
pub fn randgen<W, F, M>(fst: &F, config: RandGenConfig) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> {
        let mut result = M::default();
        let Some(start) = fst.start() else {
            return Ok(result);
        };
        let n = fst.num_states();
        let acc = accessible(fst);
        let coacc = coaccessible(fst);
        let live: Vec<bool> = (0..n).map(|q| acc[q] && coacc[q]).collect();
        if !live[start as usize] {
            return Ok(result);
        }
        let mut rng = SplitMix64(config.seed.unwrap_or_else(rand::random::<u64>));

        // per state: (arc indices to live states, masses of the options, stop mass)
        let beta = if config.weighted {
            Some(backward_masses(fst, &live)?)
        } else {
            None
        };
        let mass = |w: &W| {
            w.sampling_mass().ok_or(Error::SemiringRequirement {
                algorithm: "randgen",
                requirement: "probability-valued (for weighted sampling)",
            })
        };

        let mut root = None;
        for _ in 0..config.npath {
            let mut q = start;
            let mut path: Vec<Arc<W>> = Vec::new();
            let final_weight = loop {
                let arcs: Vec<Arc<W>> =
                    fst.arcs(q).filter(|a| live[a.nextstate as usize]).collect();
                let fw = fst.final_weight(q).cloned();
                // choose an option: Some(i) = arc i, None = stop
                let choice = match &beta {
                    None => {
                        let k = arcs.len() + usize::from(fw.is_some());
                        let i = rng.below(k);
                        (i < arcs.len()).then_some(i)
                    }
                    Some(beta) => {
                        // option masses: stop first (when final), then each arc
                        let mut options: Vec<(Option<usize>, f64)> = Vec::new();
                        if let Some(f) = &fw {
                            options.push((None, mass(f)?));
                        }
                        for (i, a) in arcs.iter().enumerate() {
                            options.push((Some(i), mass(&a.weight)? * beta[a.nextstate as usize]));
                        }
                        let total: f64 = options.iter().map(|o| o.1).sum();
                        let x = rng.next_f64() * total;
                        let mut acc = 0.0;
                        let mut pick = None;
                        for &(o, m) in &options {
                            if m > 0.0 {
                                acc += m;
                                pick = Some(o);
                                if x < acc {
                                    break;
                                }
                            }
                        }
                        // a live state has an option of positive mass
                        pick.unwrap_or(None)
                    }
                };
                match choice {
                    None => break fw,
                    Some(i) => {
                        if path.len() == config.max_length {
                            break None;
                        }
                        path.push(arcs[i].clone());
                        q = arcs[i].nextstate;
                    }
                }
            };
            let Some(fw) = final_weight else {
                continue; // longer than max_length: discarded
            };
            let root = *root.get_or_insert_with(|| {
                let r = result.add_state();
                result.set_start(r);
                r
            });
            let mut cur = root;
            if path.is_empty() {
                let end = result.add_state();
                result.add_arc(root, Arc::new(0, 0, W::one(), end));
                result.set_final(end, fw);
                continue;
            }
            for a in &path {
                let next = result.add_state();
                result.add_arc(cur, Arc::new(a.ilabel, a.olabel, a.weight.clone(), next));
                cur = next;
            }
            result.set_final(cur, fw);
        }
        Ok(result)
    })();
    crate::utils::with_symbols(fst, result)
}

/// The backward sampling masses `β(q)` of the live states, by reverse
/// shortest distance in the probability semiring.
fn backward_masses<W: Semiring, F: Fst<W>>(fst: &F, live: &[bool]) -> Result<Vec<f64>> {
    let missing = || Error::SemiringRequirement {
        algorithm: "randgen",
        requirement: "probability-valued (for weighted sampling)",
    };
    let mut p = VectorFst::<ProbabilityWeight>::new();
    for _ in 0..fst.num_states() {
        p.add_state();
    }
    for q in fst.states() {
        if !live[q as usize] {
            continue;
        }
        if let Some(f) = fst.final_weight(q) {
            p.set_final(
                q,
                ProbabilityWeight::new(f.sampling_mass().ok_or_else(missing)?),
            );
        }
        for a in fst.arcs(q) {
            if live[a.nextstate as usize] {
                let m = a.weight.sampling_mass().ok_or_else(missing)?;
                p.add_arc(q, Arc::new(0, 0, ProbabilityWeight::new(m), a.nextstate));
            }
        }
    }
    let d = shortest_distance_with(
        &p,
        &ShortestDistanceOptions {
            direction: Direction::Reverse,
            ..ShortestDistanceOptions::default()
        },
    )?;
    Ok(d.into_iter().map(|w| *w.value()).collect())
}

/// Returns the state numbers of a chain machine (kept for the unit tests).
#[cfg(test)]
fn chain_lengths<W: Semiring, F: Fst<W>>(fst: &F) -> Vec<usize> {
    let Some(s) = fst.start() else {
        return Vec::new();
    };
    fst.arcs(s)
        .map(|a| {
            let mut len = usize::from(a.ilabel != 0 || a.olabel != 0);
            let mut q: crate::fst::StateId = a.nextstate;
            while let Some(b) = fst.arcs(q).next() {
                len += 1;
                q = b.nextstate;
            }
            len
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_randgen_config_default() {
        let config = RandGenConfig::default();
        assert_eq!(config.max_length, 100);
        assert_eq!(config.npath, 1);
        assert!(!config.weighted);
        assert_eq!(config.seed, None);
    }

    #[test]
    fn test_randgen_config_custom() {
        let config = RandGenConfig {
            max_length: 50,
            npath: 10,
            weighted: true,
            seed: Some(42),
        };
        assert_eq!(config.max_length, 50);
        assert_eq!(config.npath, 10);
        assert!(config.weighted);
        assert_eq!(config.seed, Some(42));
    }

    #[test]
    fn test_randgen_simple_fst() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));

        let config = RandGenConfig {
            max_length: 10,
            npath: 3,
            weighted: false,
            seed: Some(123),
        };
        let result: VectorFst<TropicalWeight> = randgen(&fst, config).unwrap();

        // Should generate paths
        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }

    #[test]
    fn test_randgen_single_path() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

        let config = RandGenConfig {
            max_length: 5,
            npath: 1,
            weighted: false,
            seed: Some(456),
        };
        let result: VectorFst<TropicalWeight> = randgen(&fst, config).unwrap();

        // Should generate exactly one path
        assert!(result.start().is_some());
        assert!(result.num_states() >= 2); // At least start and final state
    }

    #[test]
    fn test_randgen_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        let config = RandGenConfig::default();

        // no accepting path to draw: the empty machine (as OpenFst), not an error
        let result =
            randgen::<TropicalWeight, VectorFst<TropicalWeight>, VectorFst<TropicalWeight>>(
                &fst, config,
            )
            .unwrap();
        assert_eq!(result.num_states(), 0);
    }

    #[test]
    fn test_randgen_no_start_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_final(s0, TropicalWeight::one());
        // No start state set

        let config = RandGenConfig::default();
        // without a start state there is no path: the empty machine
        let result =
            randgen::<TropicalWeight, VectorFst<TropicalWeight>, VectorFst<TropicalWeight>>(
                &fst, config,
            )
            .unwrap();
        assert_eq!(result.num_states(), 0);
        assert!(result.start().is_none());
    }

    #[test]
    fn test_randgen_single_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::new(2.0));

        let config = RandGenConfig {
            max_length: 5,
            npath: 2,
            weighted: false,
            seed: Some(789),
        };
        let result: VectorFst<TropicalWeight> = randgen(&fst, config).unwrap();

        // Single-state FST with no arcs may produce empty paths
        // The result should be valid even if empty
        assert!(result.start().is_some() || result.num_states() == 0);
    }

    #[test]
    fn test_randgen_multiple_paths() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.set_final(s2, TropicalWeight::one());

        // Multiple path choices
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s2));

        let config = RandGenConfig {
            max_length: 10,
            npath: 5,
            weighted: false,
            seed: Some(321),
        };
        let result: VectorFst<TropicalWeight> = randgen(&fst, config).unwrap();

        // Should generate multiple paths
        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }

    #[test]
    fn test_randgen_weighted_selection() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.set_final(s2, TropicalWeight::one());

        // Different weights (though current implementation doesn't use them properly)
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.1), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s2));

        let config = RandGenConfig {
            max_length: 5,
            npath: 10,
            weighted: true, // Enable weighted selection
            seed: Some(654),
        };
        let result: VectorFst<TropicalWeight> = randgen(&fst, config).unwrap();

        // Should generate paths (weighted selection currently same as uniform)
        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }

    #[test]
    fn test_randgen_max_length_constraint() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Self-loop to test max length
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s0));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::one(), s1));

        let config = RandGenConfig {
            max_length: 3, // Short max length
            npath: 5,
            weighted: false,
            seed: Some(987),
        };
        let result: VectorFst<TropicalWeight> = randgen(&fst, config).unwrap();

        // Should respect max length constraint
        assert!(result.start().is_some());
    }

    #[test]
    fn test_randgen_linear_chain() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let states: Vec<_> = (0..5).map(|_| fst.add_state()).collect();

        fst.set_start(states[0]);
        fst.set_final(states[4], TropicalWeight::one());

        // Create linear chain
        for i in 0..4 {
            fst.add_arc(
                states[i],
                Arc::new(
                    (i + 1) as u32,
                    (i + 1) as u32,
                    TropicalWeight::new(i as f32),
                    states[i + 1],
                ),
            );
        }

        let config = RandGenConfig {
            max_length: 10,
            npath: 3,
            weighted: false,
            seed: Some(111),
        };
        let result: VectorFst<TropicalWeight> = randgen(&fst, config).unwrap();

        // Should follow linear chain
        assert!(result.start().is_some());
        assert!(result.num_states() > 0);
    }

    #[test]
    fn test_randgen_disconnected_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state(); // Disconnected state

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.set_final(s2, TropicalWeight::one()); // Unreachable

        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        // s2 is not connected to the graph

        let config = RandGenConfig {
            max_length: 10,
            npath: 5,
            weighted: false,
            seed: Some(222),
        };
        let result: VectorFst<TropicalWeight> = randgen(&fst, config).unwrap();

        // Should only reach connected states
        assert!(result.start().is_some());
    }

    #[test]
    fn test_randgen_zero_paths() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

        let config = RandGenConfig {
            max_length: 10,
            npath: 0, // Zero paths requested
            weighted: false,
            seed: Some(333),
        };
        let result: VectorFst<TropicalWeight> = randgen(&fst, config).unwrap();

        // Should return valid but empty FST
        assert!(result.start().is_none());
        assert_eq!(result.num_states(), 0);
    }

    #[test]
    fn test_randgen_reproducibility() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.set_final(s2, TropicalWeight::one());

        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::one(), s2));

        let config = RandGenConfig {
            max_length: 5,
            npath: 3,
            weighted: false,
            seed: Some(444), // Fixed seed
        };

        // Generate twice with same seed
        let result1: VectorFst<TropicalWeight> = randgen(&fst, config.clone()).unwrap();
        let result2: VectorFst<TropicalWeight> = randgen(&fst, config).unwrap();

        // Results should be identical (same seed)
        assert_eq!(result1.num_states(), result2.num_states());
        assert_eq!(result1.start(), result2.start());
    }

    fn linear(n: u32) -> VectorFst<TropicalWeight> {
        let mut f = VectorFst::new();
        let mut q = f.add_state();
        f.set_start(q);
        for l in 1..=n {
            let r = f.add_state();
            f.add_arc(q, Arc::new(l, l, TropicalWeight::new(0.1 * l as f32), r));
            q = r;
        }
        f.set_final(q, TropicalWeight::new(0.5));
        f
    }

    fn draw(f: &VectorFst<TropicalWeight>) -> VectorFst<TropicalWeight> {
        let config = RandGenConfig {
            max_length: 10,
            npath: 2,
            weighted: false,
            seed: Some(7),
        };
        randgen(f, config).unwrap()
    }

    #[test]
    fn test_add_path_to_fst_empty() {
        // the empty path is drawn as an epsilon arc to a final state, so two
        // draws stay two paths
        let r = draw(&linear(0));
        assert_eq!(chain_lengths(&r), vec![0, 0]);
        assert_eq!(r.num_states(), 3);
        assert_eq!(r.final_weight(1), Some(&TropicalWeight::new(0.5)));
    }

    #[test]
    fn test_add_path_to_fst_single_arc() {
        let r = draw(&linear(1));
        assert_eq!(chain_lengths(&r), vec![1, 1]);
        assert_eq!(r.num_states(), 1 + 2);
        assert!(r.start().is_some());
    }

    #[test]
    fn test_add_path_to_fst_multiple_arcs() {
        let r = draw(&linear(3));
        assert_eq!(chain_lengths(&r), vec![3, 3]);
        assert_eq!(r.num_states(), 1 + 2 * 3);
        // the chain keeps the labels and weights; its last state is final
        // with the source's final weight
        let mut q = r.start().unwrap();
        let mut labels = Vec::new();
        while let Some(a) = r.arcs(q).next() {
            labels.push((a.ilabel, a.weight));
            q = a.nextstate;
        }
        assert_eq!(labels[0], (1, TropicalWeight::new(0.1)));
        assert_eq!(labels.len(), 3);
        assert_eq!(r.final_weight(q), Some(&TropicalWeight::new(0.5)));
    }
}
