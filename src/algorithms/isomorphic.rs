//! FST isomorphism testing
//!
//! Determines if two FSTs are structurally identical up to state renumbering.
//!
//! ## Overview
//!
//! Two FSTs are isomorphic if there exists a bijection f between the states
//! reached from their start states that preserves:
//! - Start states: f(start₁) = start₂
//! - Final weights: ∀s, finalWeight(s) = finalWeight(f(s))
//! - Arc structure: ∀arc (s, i, o, w, t) ∈ E₁, ∃arc (f(s), i, o, w, f(t)) ∈ E₂,
//!   with arcs in one-to-one correspondence
//!
//! States that no path from the start reaches are ignored, as in OpenFst.
//!
//! This is essential for testing FST transformations that preserve structure
//! but may renumber states (e.g., minimization, state sorting).
//!
//! ## Algorithm
//!
//! A search from the start pair extends the bijection, kept in both
//! directions, pairing the arcs of each pair of states by labels and weight.
//! Where several arcs share labels and weight, it branches over the targets'
//! images that agree in final weight, arcs, and multiplicity, under a work
//! budget. See [`isomorphic_with`].
//!
//! ## Use Cases
//!
//! - **Transformation Testing:** Verify FST operations preserve structure
//! - **Minimization Verification:** Confirm minimal FSTs are equivalent
//! - **Normalization:** Check if differently-ordered FSTs are identical
//! - **Debugging:** Validate FST construction and manipulation
//!
//! ## Examples
//!
//! ### Isomorphic FSTs
//!
//! ```
//! use arcweight::prelude::*;
//!
//! // Create two structurally identical FSTs
//! let mut fst1 = VectorFst::<TropicalWeight>::new();
//! let s0 = fst1.add_state();
//! let s1 = fst1.add_state();
//! fst1.set_start(s0);
//! fst1.set_final(s1, TropicalWeight::new(1.0));
//! fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
//!
//! let mut fst2 = VectorFst::<TropicalWeight>::new();
//! let t0 = fst2.add_state();
//! let t1 = fst2.add_state();
//! fst2.set_start(t0);
//! fst2.set_final(t1, TropicalWeight::new(1.0));
//! fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.5), t1));
//!
//! assert!(isomorphic(&fst1, &fst2)?);
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! ### Non-Isomorphic FSTs
//!
//! ```
//! use arcweight::prelude::*;
//!
//! let mut fst1 = VectorFst::<TropicalWeight>::new();
//! let s0 = fst1.add_state();
//! let s1 = fst1.add_state();
//! fst1.set_start(s0);
//! fst1.set_final(s1, TropicalWeight::new(1.0));
//! fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
//!
//! let mut fst2 = VectorFst::<TropicalWeight>::new();
//! let t0 = fst2.add_state();
//! let t1 = fst2.add_state();
//! fst2.set_start(t0);
//! fst2.set_final(t1, TropicalWeight::new(2.0)); // Different weight
//! fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.5), t1));
//!
//! assert!(!isomorphic(&fst1, &fst2)?);
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! ## References
//!
//! - Hopcroft, J. E., and Karp, R. M. (1971). An n^(5/2) algorithm for maximum matchings
//!   in bipartite graphs. *SIAM Journal on Computing*, 2(4), 225-231.
//!   <https://doi.org/10.1137/0202019>
//! - Booth, K. S., and Colbourn, C. J. (1977). Problems polynomially equivalent to
//!   graph isomorphism. Technical Report CS-77-04, Computer Science Department,
//!   University of Waterloo.
//! - Mohri, M. (2009). Weighted automata algorithms. In *Handbook of Weighted
//!   Automata* (pp. 213-254). Springer. <https://doi.org/10.1007/978-3-642-01492-5_6>

use crate::fst::{Fst, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};
use std::collections::HashMap;

/// Options of [`isomorphic_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IsomorphicOptions {
    /// The largest number of state pairs to examine, counting each pair
    /// again on every branch of the search, or `None` for no limit.
    /// Default `Some(1 << 24)`.
    pub max_work: Option<usize>,
}

impl Default for IsomorphicOptions {
    fn default() -> Self {
        IsomorphicOptions {
            max_work: Some(1 << 24),
        }
    }
}

/// Returns whether `fst1` and `fst2` are isomorphic: whether some
/// bijection between the states reached from their start states maps the
/// start state to the start state and keeps final weights and arcs
/// (labels, weights, and targets).
///
/// As in OpenFst, only the parts reached from the start states are
/// compared, and states no path from the start reaches are ignored: they
/// carry no part of the weighted relation, and matching them would make the
/// question general graph isomorphism, with nothing to anchor the search.
/// Two machines without start states are isomorphic.
///
/// Equivalent to [`isomorphic_with`] with the default options.
///
/// # Errors
///
/// As for [`isomorphic_with`].
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
///
/// let mut fst1 = VectorFst::<TropicalWeight>::new();
/// let s0 = fst1.add_state();
/// let s1 = fst1.add_state();
/// fst1.set_start(s0);
/// fst1.set_final(s1, TropicalWeight::new(1.0));
/// fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
///
/// // the same machine numbered the other way, with a state no path reaches
/// let mut fst2 = VectorFst::<TropicalWeight>::new();
/// let t1 = fst2.add_state();
/// let t0 = fst2.add_state();
/// fst2.add_state();
/// fst2.set_start(t0);
/// fst2.set_final(t1, TropicalWeight::new(1.0));
/// fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.5), t1));
/// assert!(isomorphic(&fst1, &fst2)?);
///
/// fst2.set_final(t1, TropicalWeight::new(2.0));
/// assert!(!isomorphic(&fst1, &fst2)?);
/// # Ok::<(), arcweight::Error>(())
/// ```
pub fn isomorphic<W, F1, F2>(fst1: &F1, fst2: &F2) -> Result<bool>
where
    W: Semiring + PartialEq,
    F1: Fst<W>,
    F2: Fst<W>,
{
    isomorphic_with(fst1, fst2, &IsomorphicOptions::default())
}

/// Returns whether `fst1` and `fst2` are isomorphic, as [`isomorphic`]
/// defines it, with options.
///
/// # Algorithm
///
/// A search from the start pair extends a bijection between the states of
/// the two machines, kept in both directions. At each pair of states it
/// checks the final weights and pairs the arcs: arcs are grouped by their
/// labels and weight, and the groups must agree. Within a group, a target
/// already in the bijection must meet its image among the other machine's
/// targets; the targets not yet in it are paired next. A group with one
/// unpaired target on each side is paired at once, so a machine whose arcs
/// leaving each state differ in labels or weight (deterministic as a
/// weighted automaton over label pairs) is decided without backtracking.
/// Otherwise the search branches over the candidates for one target, after
/// pruning those whose final weight, number of arcs, labels and weights
/// differ, or whose multiplicity among the targets differs.
///
/// # Complexity
///
/// Without branching, $`O(|E| d)`$ for $`|E|`$ arcs reached and the
/// largest out-degree $`d`$. Machines with many arcs of equal labels and
/// weight leaving a state can need a search exponential in their size;
/// [`IsomorphicOptions::max_work`] bounds it.
///
/// # Errors
///
/// [`Error::WorkBudgetExceeded`] when the search examines more state pairs
/// than [`IsomorphicOptions::max_work`]; the answer is then unknown, not
/// "not isomorphic".
pub fn isomorphic_with<W, F1, F2>(fst1: &F1, fst2: &F2, options: &IsomorphicOptions) -> Result<bool>
where
    W: Semiring + PartialEq,
    F1: Fst<W>,
    F2: Fst<W>,
{
    let (start1, start2) = match (fst1.start(), fst2.start()) {
        (Some(s1), Some(s2)) => (s1, s2),
        (None, None) => return Ok(true),
        _ => return Ok(false),
    };
    let mut search = Search {
        fst1,
        fst2,
        work: 0,
        max_work: options.max_work,
        _weight: std::marker::PhantomData,
    };
    let mut map = Bijection::default();
    map.pair(start1, start2);
    search.run(map, vec![(start1, start2)])
}

/// A partial bijection between the states of two machines, both ways.
#[derive(Debug, Clone, Default)]
struct Bijection {
    forward: HashMap<StateId, StateId>,
    backward: HashMap<StateId, StateId>,
}

impl Bijection {
    fn pair(&mut self, s1: StateId, s2: StateId) {
        self.forward.insert(s1, s2);
        self.backward.insert(s2, s1);
    }
}

/// The arcs of a state grouped by labels and weight: each group's labels,
/// weight, and targets (one per arc). Groups of equal labels are adjacent.
type Groups<W> = Vec<((u32, u32), W, Vec<StateId>)>;

fn groups<W: Semiring, F: Fst<W>>(fst: &F, s: StateId) -> Groups<W> {
    let mut arcs: Vec<_> = fst.arcs(s).collect();
    arcs.sort_by_key(|a| (a.ilabel, a.olabel));
    let mut out: Groups<W> = Vec::new();
    let mut block = 0;
    for a in arcs {
        let labels = (a.ilabel, a.olabel);
        if out.last().is_none_or(|g| g.0 != labels) {
            block = out.len();
        }
        match out[block..].iter_mut().find(|g| g.1 == a.weight) {
            Some(g) => g.2.push(a.nextstate),
            None => out.push((labels, a.weight.clone(), vec![a.nextstate])),
        }
    }
    out
}

/// Pairs the groups of two states: for each group of the first, the index
/// of the group of the second with the same labels, weight, and number of
/// arcs, or `None` when the states' arcs differ in labels or weights.
fn pair_groups<W: Semiring>(g1: &Groups<W>, g2: &Groups<W>) -> Option<Vec<usize>> {
    if g1.len() != g2.len() {
        return None;
    }
    let mut used = vec![false; g2.len()];
    g1.iter()
        .map(|(l, w, t)| {
            let k = g2
                .iter()
                .enumerate()
                .position(|(k, g)| !used[k] && g.0 == *l && g.1 == *w && g.2.len() == t.len())?;
            used[k] = true;
            Some(k)
        })
        .collect()
}

/// Each distinct state of `t`, sorted, with its number of occurrences.
fn counts(t: &[StateId]) -> Vec<(StateId, usize)> {
    let mut t = t.to_vec();
    t.sort_unstable();
    let mut c: Vec<(StateId, usize)> = Vec::new();
    for x in t {
        match c.last_mut() {
            Some((y, n)) if *y == x => *n += 1,
            _ => c.push((x, 1)),
        }
    }
    c
}

struct Search<'f, W, F1, F2> {
    fst1: &'f F1,
    fst2: &'f F2,
    work: usize,
    max_work: Option<usize>,
    _weight: std::marker::PhantomData<W>,
}

impl<W, F1, F2> Search<'_, W, F1, F2>
where
    W: Semiring + PartialEq,
    F1: Fst<W>,
    F2: Fst<W>,
{
    /// Whether two states agree on what pairing them requires of them
    /// alone: final weight, number of arcs, and the labels and weights of
    /// their arcs.
    fn compatible(&self, s1: StateId, s2: StateId) -> bool {
        self.fst1.final_weight(s1) == self.fst2.final_weight(s2)
            && self.fst1.num_arcs(s1) == self.fst2.num_arcs(s2)
            && pair_groups(&groups(self.fst1, s1), &groups(self.fst2, s2)).is_some()
    }

    /// Completes the bijection `map` from the pairs in `queue` still to
    /// check, branching where a group of arcs leaves targets undetermined.
    fn run(&mut self, mut map: Bijection, mut queue: Vec<(StateId, StateId)>) -> Result<bool> {
        while let Some((s1, s2)) = queue.pop() {
            self.work += 1;
            if let Some(limit) = self.max_work {
                if self.work > limit {
                    return Err(Error::WorkBudgetExceeded {
                        algorithm: "isomorphic",
                        limit,
                    });
                }
            }
            if self.fst1.final_weight(s1) != self.fst2.final_weight(s2)
                || self.fst1.num_arcs(s1) != self.fst2.num_arcs(s2)
            {
                return Ok(false);
            }
            let (g1, g2) = (groups(self.fst1, s1), groups(self.fst2, s2));
            let Some(paired) = pair_groups(&g1, &g2) else {
                return Ok(false);
            };
            for (g, k) in g1.iter().zip(paired) {
                let (mut t1, mut t2) = (g.2.clone(), g2[k].2.clone());
                // targets already in the bijection meet their images
                let mut i = 0;
                while i < t1.len() {
                    if let Some(&image) = map.forward.get(&t1[i]) {
                        let Some(j) = t2.iter().position(|&t| t == image) else {
                            return Ok(false);
                        };
                        t1.swap_remove(i);
                        t2.swap_remove(j);
                    } else {
                        i += 1;
                    }
                }
                // what remains of the second must be unpaired as well
                if t2.iter().any(|t| map.backward.contains_key(t)) {
                    return Ok(false);
                }
                let (c1, c2) = (counts(&t1), counts(&t2));
                if c1.len() != c2.len() {
                    return Ok(false);
                }
                match c1.as_slice() {
                    [] => {}
                    [(u, _)] => {
                        // the groups have as many arcs, and as many were
                        // removed from each, so the one target of each
                        // remains as often
                        map.pair(*u, c2[0].0);
                        queue.push((*u, c2[0].0));
                    }
                    [(u, m), ..] => {
                        // branch on the image of one target among the
                        // candidates that agree with it; the pair (s1, s2)
                        // is checked again to pair the rest
                        let candidates: Vec<StateId> = c2
                            .iter()
                            .filter(|&&(c, n)| n == *m && self.compatible(*u, c))
                            .map(|&(c, _)| c)
                            .collect();
                        for c in candidates {
                            let mut branch = map.clone();
                            branch.pair(*u, c);
                            let mut next = queue.clone();
                            next.push((s1, s2));
                            next.push((*u, c));
                            if self.run(branch, next)? {
                                return Ok(true);
                            }
                        }
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arc::Arc;
    use crate::fst::{MutableFst, VectorFst};
    use crate::semiring::{BooleanWeight, IntegerWeight, TropicalWeight};
    use num_traits::One;

    #[test]
    fn test_isomorphic_identical_fsts() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::new(1.0));
        fst1.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(0.5), s1));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t1, TropicalWeight::new(1.0));
        fst2.add_arc(t0, Arc::new(1, 2, TropicalWeight::new(0.5), t1));

        assert!(isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_isomorphic_with_renumbered_states() {
        // FST1: states 0, 1, 2 in order
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        let s2 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s2, TropicalWeight::new(2.0));
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
        fst1.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(0.3), s2));

        // FST2: same structure, same state IDs (this test checks structural equality)
        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        let t2 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t2, TropicalWeight::new(2.0));
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.5), t1));
        fst2.add_arc(t1, Arc::new(2, 2, TropicalWeight::new(0.3), t2));

        assert!(isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_non_isomorphic_different_weights() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::new(1.0));
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t1, TropicalWeight::new(2.0)); // Different weight!
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.5), t1));

        assert!(!isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_non_isomorphic_different_labels() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::new(1.0));
        fst1.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(0.5), s1));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t1, TropicalWeight::new(1.0));
        fst2.add_arc(t0, Arc::new(1, 3, TropicalWeight::new(0.5), t1)); // Different output label!

        assert!(!isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_non_isomorphic_different_structure() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::new(1.0));
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        let t2 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t2, TropicalWeight::new(1.0));
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.5), t1));
        fst2.add_arc(t1, Arc::new(2, 2, TropicalWeight::new(0.3), t2));

        assert!(!isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_non_isomorphic_different_state_count() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s0, TropicalWeight::one());

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t1, TropicalWeight::one());

        assert!(!isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_non_isomorphic_different_arc_count() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::one());
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t1, TropicalWeight::one());
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::one(), t1));
        fst2.add_arc(t0, Arc::new(2, 2, TropicalWeight::one(), t1));

        assert!(!isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_isomorphic_empty_fsts() {
        let fst1 = VectorFst::<TropicalWeight>::new();
        let fst2 = VectorFst::<TropicalWeight>::new();

        assert!(isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_isomorphic_single_state() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s0, TropicalWeight::new(1.5));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t0, TropicalWeight::new(1.5));

        assert!(isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_isomorphic_linear_chain() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        let s2 = fst1.add_state();
        let s3 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s3, TropicalWeight::one());
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.1), s1));
        fst1.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(0.2), s2));
        fst1.add_arc(s2, Arc::new(3, 3, TropicalWeight::new(0.3), s3));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        let t2 = fst2.add_state();
        let t3 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t3, TropicalWeight::one());
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.1), t1));
        fst2.add_arc(t1, Arc::new(2, 2, TropicalWeight::new(0.2), t2));
        fst2.add_arc(t2, Arc::new(3, 3, TropicalWeight::new(0.3), t3));

        assert!(isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_isomorphic_branching_structure() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        let s2 = fst1.add_state();
        let s3 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::one());
        fst1.set_final(s2, TropicalWeight::new(2.0));
        fst1.set_final(s3, TropicalWeight::new(3.0));
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.1), s1));
        fst1.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(0.2), s2));
        fst1.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(0.3), s3));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        let t2 = fst2.add_state();
        let t3 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t1, TropicalWeight::one());
        fst2.set_final(t2, TropicalWeight::new(2.0));
        fst2.set_final(t3, TropicalWeight::new(3.0));
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.1), t1));
        fst2.add_arc(t0, Arc::new(2, 2, TropicalWeight::new(0.2), t2));
        fst2.add_arc(t0, Arc::new(3, 3, TropicalWeight::new(0.3), t3));

        assert!(isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_isomorphic_with_cycles() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::one());
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
        fst1.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(0.3), s0)); // Cycle back

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t1, TropicalWeight::one());
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.5), t1));
        fst2.add_arc(t1, Arc::new(2, 2, TropicalWeight::new(0.3), t0)); // Cycle back

        assert!(isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_isomorphic_different_semirings() {
        // Test with BooleanWeight
        let mut fst1 = VectorFst::<BooleanWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, BooleanWeight::one());
        fst1.add_arc(s0, Arc::new(1, 1, BooleanWeight::one(), s1));

        let mut fst2 = VectorFst::<BooleanWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t1, BooleanWeight::one());
        fst2.add_arc(t0, Arc::new(1, 1, BooleanWeight::one(), t1));

        assert!(isomorphic(&fst1, &fst2).unwrap());

        // Test with IntegerWeight
        let mut fst3 = VectorFst::<IntegerWeight>::new();
        let s0 = fst3.add_state();
        let s1 = fst3.add_state();
        fst3.set_start(s0);
        fst3.set_final(s1, IntegerWeight::new(5));
        fst3.add_arc(s0, Arc::new(1, 1, IntegerWeight::new(3), s1));

        let mut fst4 = VectorFst::<IntegerWeight>::new();
        let t0 = fst4.add_state();
        let t1 = fst4.add_state();
        fst4.set_start(t0);
        fst4.set_final(t1, IntegerWeight::new(5));
        fst4.add_arc(t0, Arc::new(1, 1, IntegerWeight::new(3), t1));

        assert!(isomorphic(&fst3, &fst4).unwrap());
    }

    #[test]
    fn test_isomorphic_epsilon_arcs() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::one());
        fst1.add_arc(s0, Arc::epsilon(TropicalWeight::new(0.5), s1));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t1, TropicalWeight::one());
        fst2.add_arc(t0, Arc::epsilon(TropicalWeight::new(0.5), t1));

        assert!(isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_non_isomorphic_missing_start_state() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s0, TropicalWeight::one());

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let _t0 = fst2.add_state();
        // No start state set for fst2

        assert!(!isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_isomorphic_multiple_arcs_same_state() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::one());
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1)); // Duplicate arc
        fst1.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(0.3), s1));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        fst2.set_final(t1, TropicalWeight::one());
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.5), t1));
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::new(0.5), t1)); // Duplicate arc
        fst2.add_arc(t0, Arc::new(2, 2, TropicalWeight::new(0.3), t1));

        assert!(isomorphic(&fst1, &fst2).unwrap());
    }

    #[test]
    fn test_non_isomorphic_one_final_one_not() {
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::one());
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        // t1 is NOT final
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::one(), t1));

        assert!(!isomorphic(&fst1, &fst2).unwrap());
    }

    /// A machine from its start, final weights, and arcs (source, label,
    /// weight, target), with `n` states numbered through `perm`.
    fn machine(
        n: usize,
        perm: &[StateId],
        start: StateId,
        finals: &[(StateId, f32)],
        arcs: &[(StateId, u32, f32, StateId)],
    ) -> VectorFst<TropicalWeight> {
        let mut f = VectorFst::new();
        for _ in 0..n {
            f.add_state();
        }
        f.set_start(perm[start as usize]);
        for &(q, w) in finals {
            f.set_final(perm[q as usize], TropicalWeight::new(w));
        }
        for &(q, l, w, r) in arcs {
            f.add_arc(
                perm[q as usize],
                Arc::new(l, l, TropicalWeight::new(w), perm[r as usize]),
            );
        }
        f
    }

    /// Two branches leaving the start on the same label and weight, which
    /// only their continuations tell apart: the arcs' targets cannot be
    /// paired by sorting, and every renumbering is still recognized without
    /// undoing a choice.
    #[test]
    fn ambiguous_machines_are_isomorphic_under_every_numbering() {
        let arcs = [
            (0, 1, 0.0, 1),
            (0, 1, 0.0, 2),
            (0, 1, 0.0, 3),
            (1, 2, 0.0, 4),
            (2, 3, 0.0, 4),
            (3, 2, 1.0, 4),
            (4, 5, 0.0, 4),
        ];
        let finals = [(4, 0.0)];
        let id: Vec<StateId> = (0..5).collect();
        let a = machine(5, &id, 0, &finals, &arcs);
        let mut perm = id.clone();
        let mut seen = 0;
        // every permutation of the five states, by Heap's algorithm
        let mut c = [0usize; 5];
        let mut i = 1;
        loop {
            let b = machine(5, &perm, 0, &finals, &arcs);
            assert!(isomorphic(&a, &b).unwrap(), "{perm:?}");
            assert!(isomorphic(&b, &a).unwrap(), "{perm:?}");
            seen += 1;
            // the branches differ in their first step, so pruning leaves one
            // candidate each time and no choice is undone: five pairs, and
            // the start pair checked again after each of its two choices
            let exact = IsomorphicOptions { max_work: Some(7) };
            assert!(isomorphic_with(&a, &b, &exact).unwrap(), "{perm:?}");
            while i < 5 && c[i] >= i {
                c[i] = 0;
                i += 1;
            }
            if i == 5 {
                break;
            }
            perm.swap(if i % 2 == 0 { 0 } else { c[i] }, i);
            c[i] += 1;
            i = 1;
        }
        assert_eq!(seen, 120);
    }

    /// Two branches on the same label and weight that agree in their first
    /// step and differ only in the final weight after it: no candidate is
    /// ruled out before branching, and under some numbering the first one
    /// tried is wrong, so the search must undo it.
    #[test]
    fn a_wrong_first_choice_is_undone() {
        let arcs = [
            (0, 1, 0.0, 1),
            (0, 1, 0.0, 2),
            (1, 2, 0.0, 3),
            (2, 2, 0.0, 4),
        ];
        let finals = [(3, 0.0), (4, 1.0)];
        let id: Vec<StateId> = (0..5).collect();
        let a = machine(5, &id, 0, &finals, &arcs);
        let mut perm = id.clone();
        let mut c = [0usize; 5];
        let mut i = 1;
        loop {
            let b = machine(5, &perm, 0, &finals, &arcs);
            assert!(isomorphic(&a, &b).unwrap(), "{perm:?}");
            // the final weights swapped between the branches' ends: the
            // same machine
            let swapped = machine(5, &perm, 0, &[(3, 1.0), (4, 0.0)], &arcs);
            assert!(isomorphic(&a, &swapped).unwrap(), "{perm:?}");
            // one end's final weight changed: not isomorphic
            let changed = machine(5, &perm, 0, &[(3, 1.0), (4, 1.0)], &arcs);
            assert!(!isomorphic(&a, &changed).unwrap(), "{perm:?}");
            while i < 5 && c[i] >= i {
                c[i] = 0;
                i += 1;
            }
            if i == 5 {
                break;
            }
            perm.swap(if i % 2 == 0 { 0 } else { c[i] }, i);
            c[i] += 1;
            i = 1;
        }
    }

    /// Two targets that agree in final weight and arcs but are reached by
    /// different numbers of arcs of one group: the count rules out the wrong
    /// image before branching, under every numbering.
    #[test]
    fn multiplicity_prunes_before_branching() {
        let arcs = [(0, 1, 0.0, 1), (0, 1, 0.0, 1), (0, 1, 0.0, 2)];
        let finals = [(1, 0.0), (2, 0.0)];
        let id: Vec<StateId> = (0..3).collect();
        let a = machine(3, &id, 0, &finals, &arcs);
        // three pairs, and the start pair checked again after its choice
        let exact = IsomorphicOptions { max_work: Some(4) };
        for perm in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let b = machine(3, &perm, 0, &finals, &arcs);
            assert!(isomorphic_with(&a, &b, &exact).unwrap(), "{perm:?}");
            assert!(isomorphic_with(&b, &a, &exact).unwrap(), "{perm:?}");
        }
    }

    /// Near misses that a map from the first machine's states to the
    /// second's satisfies, but no bijection: two states of the first map to
    /// one of the second, or the second machine's arcs repeat a target the
    /// first machine's arcs do not.
    #[test]
    fn non_injective_near_misses_are_not_isomorphic() {
        let id: Vec<StateId> = (0..4).collect();
        // two branches to equal states, against one branch reached twice
        let two = machine(
            3,
            &id,
            0,
            &[(1, 0.0), (2, 0.0)],
            &[(0, 1, 0.0, 1), (0, 1, 0.0, 2)],
        );
        let one = machine(3, &id, 0, &[(1, 0.0)], &[(0, 1, 0.0, 1), (0, 1, 0.0, 1)]);
        assert!(!isomorphic(&two, &one).unwrap());
        assert!(!isomorphic(&one, &two).unwrap());
        // the same with the merged state reached later, through the
        // bijection already built: 0 -> 1 -> 3 and 0 -> 2 -> 3 against
        // 0 -> 1 -> 3 and 0 -> 2 -> 1
        let a = machine(
            4,
            &id,
            0,
            &[(3, 0.0)],
            &[
                (0, 1, 0.0, 1),
                (0, 2, 0.0, 2),
                (1, 3, 0.0, 3),
                (2, 3, 0.0, 3),
            ],
        );
        let b = machine(
            4,
            &id,
            0,
            &[(3, 0.0)],
            &[
                (0, 1, 0.0, 1),
                (0, 2, 0.0, 2),
                (1, 3, 0.0, 3),
                (2, 3, 0.0, 1),
            ],
        );
        assert!(!isomorphic(&a, &b).unwrap());
        assert!(!isomorphic(&b, &a).unwrap());
        // a cycle of two states against a self-loop seen twice
        let cycle = machine(
            2,
            &id,
            0,
            &[(0, 0.0), (1, 0.0)],
            &[(0, 1, 0.0, 1), (1, 1, 0.0, 0)],
        );
        let lp = machine(2, &id, 0, &[(0, 0.0)], &[(0, 1, 0.0, 0)]);
        assert!(!isomorphic(&cycle, &lp).unwrap());
        assert!(!isomorphic(&lp, &cycle).unwrap());
    }

    /// States no path from the start reaches are ignored, so a machine is
    /// isomorphic to itself and to its trimmed form whatever it carries
    /// there.
    #[test]
    fn unreached_states_are_ignored() {
        let id: Vec<StateId> = (0..4).collect();
        let g = machine(3, &id, 0, &[(0, 0.0)], &[(0, 1, 0.0, 1)]);
        assert!(isomorphic(&g, &g).unwrap());
        let more = machine(
            4,
            &id,
            0,
            &[(0, 0.0), (3, 2.0)],
            &[(0, 1, 0.0, 1), (2, 5, 1.0, 3), (3, 6, 0.0, 1)],
        );
        let trimmed = machine(2, &id, 0, &[(0, 0.0)], &[(0, 1, 0.0, 1)]);
        assert!(isomorphic(&more, &trimmed).unwrap());
        assert!(isomorphic(&trimmed, &more).unwrap());
        // what is reached still counts
        let reached = machine(2, &id, 0, &[(0, 0.0), (1, 0.0)], &[(0, 1, 0.0, 1)]);
        assert!(!isomorphic(&reached, &trimmed).unwrap());
    }

    /// A binary tree whose leaves differ only in one final weight: the
    /// search branches at every internal state, so a small budget is
    /// exceeded with an error naming it, never answered "not isomorphic".
    #[test]
    fn the_work_budget_is_an_error() {
        let mut arcs = Vec::new();
        let leaves = 1 << 3;
        let internal = leaves - 1;
        for q in 0..internal {
            arcs.push((q as StateId, 1, 0.0, (2 * q + 1) as StateId));
            arcs.push((q as StateId, 1, 0.0, (2 * q + 2) as StateId));
        }
        let mut finals: Vec<(StateId, f32)> = (internal..internal + leaves)
            .map(|q| (q as StateId, 0.0))
            .collect();
        let id: Vec<StateId> = (0..(internal + leaves) as StateId).collect();
        let a = machine(internal + leaves, &id, 0, &finals, &arcs);
        finals.last_mut().unwrap().1 = 1.0;
        let b = machine(internal + leaves, &id, 0, &finals, &arcs);
        let tight = IsomorphicOptions { max_work: Some(10) };
        assert!(matches!(
            isomorphic_with(&a, &b, &tight),
            Err(Error::WorkBudgetExceeded {
                algorithm: "isomorphic",
                limit: 10
            })
        ));
        assert!(isomorphic_with(&a, &a, &tight).is_err());
        // with no limit the answers are exact
        let free = IsomorphicOptions { max_work: None };
        assert!(isomorphic_with(&a, &a, &free).unwrap());
        assert!(!isomorphic_with(&a, &b, &free).unwrap());
    }

    /// A deterministic machine is decided without branching: one visit per
    /// reached state pair.
    #[test]
    fn deterministic_machines_do_not_backtrack() {
        let n = 200;
        let id: Vec<StateId> = (0..n as StateId).collect();
        let rev: Vec<StateId> = (0..n as StateId).rev().collect();
        let arcs: Vec<_> = (0..n as StateId - 1)
            .flat_map(|q| [(q, 1, 0.0, q + 1), (q, 2, 1.0, (q * 7) % n as StateId)])
            .collect();
        let a = machine(n, &id, 0, &[(n as StateId - 1, 0.0)], &arcs);
        let b = machine(n, &rev, 0, &[(n as StateId - 1, 0.0)], &arcs);
        let exact = IsomorphicOptions { max_work: Some(n) };
        assert!(isomorphic_with(&a, &b, &exact).unwrap());
    }
}
