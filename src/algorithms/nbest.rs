//! The n best strings of a weighted machine.
//!
//! # References
//!
//! \[1\] Mohri, M., and Riley, M. 2002. An efficient algorithm for the
//!     n-best-strings problem. In *Proceedings of the 7th International
//!     Conference on Spoken Language Processing (ICSLP 2002)*, 1313–1316.
//!
//! \[2\] Mohri, M. 1997. Finite-state transducers in language and speech
//!     processing. *Computational Linguistics* 23, 2, 269–311.

use super::determinize::{WeightedSubset, expand_subset};
use super::distance::{Direction, DistanceMethod, ShortestDistanceOptions, shortest_distance_with};
use super::rational::{ProjectTape, project};
use super::rmepsilon::remove_epsilons_with;
use crate::fst::{Fst, Label, VectorFst};
use crate::semiring::{DivisibleSemiring, RankedSemiring, Semiring};
use crate::{Error, Result};
use core::cmp::Ordering;
use core::hash::Hash;
use rustc_hash::FxHashMap;
use std::collections::BinaryHeap;

/// Options of [`n_best_strings`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NBestOptions {
    /// The number of strings to return. Default 1.
    pub n: usize,
    /// The tape whose strings are ranked. Default [`ProjectTape::Input`].
    pub tape: ProjectTape,
    /// How the distances that bound each prefix's completions, and the
    /// epsilon closures, are computed. Default: the default options with
    /// [`DistanceMethod::Exact`], under which the ranking is exact.
    pub distance: ShortestDistanceOptions,
    /// The largest number of search entries to take from the queue, or
    /// `None` for no limit. Default `None`.
    pub max_work: Option<usize>,
}

impl Default for NBestOptions {
    fn default() -> Self {
        NBestOptions {
            n: 1,
            tape: ProjectTape::Input,
            distance: ShortestDistanceOptions {
                method: DistanceMethod::Exact,
                ..ShortestDistanceOptions::default()
            },
            max_work: None,
        }
    }
}

/// Returns the `options.n` best strings of one tape of `fst` with their
/// weights, best first in the order of [`RankedSemiring`].
///
/// The weight of a string $`x`$ is the sum over every path that reads it,
/// epsilons dropped:
///
/// ```math
/// A(x) = \bigoplus_{\pi \text{ reading } x} w(\pi)
/// ```
///
/// In the tropical semiring a string ranks by its best path; in the log and
/// probability semirings by its total mass, which can rank strings
/// differently (two paths of mass 0.3 outrank one of mass 0.4). Each string
/// is returned once. Fewer than `n` are returned when fewer strings have a
/// weight other than zero.
///
/// # Algorithm
///
/// The algorithm of Mohri and Riley \[1\], with the bound below in place of
/// their potential where the semiring is not idempotent. The tape is
/// projected and its epsilons removed, giving an automaton $`A`$, and the
/// distance $`d[q]`$ from each state to the final states (the sum of every
/// path) is computed. $`A`$ is then determinized on demand \[2\]: each prefix
/// $`u`$ of a string reaches one subset $`\{(q_i, r_i)\}`$ of states with
/// residual weights, with prefix weight $`p_u`$. A best-first search takes
/// prefixes from a queue ordered by
///
/// ```math
/// \pi(u) = p_u \otimes \bigoplus_i r_i \otimes d[q_i]
///        = \bigoplus_{y} A(u y),
/// ```
///
/// the sum of the weights of every string that extends $`u`$. A string
/// $`u`$ is queued, when $`u`$ is taken, with its own weight
/// $`p_u \otimes \bigoplus_i r_i \otimes \rho(q_i) = A(u)`$, and returned
/// when it is taken.
///
/// *Exactness.* In the order of [`RankedSemiring`] a sum is at least as good
/// as each summand, so the priority of a prefix is at least as good as the
/// weight of every string beneath it. When a complete string is taken from
/// the queue, it is at least as good as every entry still queued, and so as
/// every string not yet returned: strings are returned in rank order. In the
/// tropical semiring the bound is the best completion, as in \[1\]; in the
/// log semiring it is the total mass of the completions, which bounds the
/// best one, so a state may be reached by many prefixes and there is no limit
/// on how often it is taken.
///
/// *Termination.* The search takes only entries at least as good as the
/// `n`-th string's weight, those of equal priority in the order they were
/// queued, so it stops when the prefixes at least as good as that weight
/// are finitely many, which they are in two cases.
///
/// - When ⊕ is selective, as in the tropical semiring, a prefix's bound is
///   the weight of its best completion, so a prefix strictly better than the
///   `n`-th string is a prefix of one of the fewer than `n` strings strictly
///   better than it.
/// - When the total weight $`\bigoplus_x A(x)`$ is finite, as the log and
///   probability semirings require of a machine whose distances exist, the
///   bounds of the prefixes of length $`L`$ sum to the weight of the strings
///   at least $`L`$ long, which vanishes as $`L`$ grows. Along any infinite
///   branch of prefixes the bound thus tends to the semiring zero, and past
///   some length every bound is worse than the `n`-th string's weight.
///
/// Neither case needs $`A`$ to be determinizable: the search expands only
/// the subsets of the prefixes it takes, and a prefix from which no final
/// state is reachable has bound zero and is never queued. The number of
/// prefixes taken can still be very large (a near-uniform distribution over
/// long strings); [`NBestOptions::max_work`] bounds it.
///
/// The ranking is exact when the distances are: with
/// [`DistanceMethod::Exact`] (the default), or any method in the tropical
/// semiring. The iterative method closes large cycles to within
/// [`ShortestDistanceOptions::delta`] and may then rank strings whose
/// weights differ by less than that in either order. With exact distances,
/// two strings whose weights differ only in the last bits of their
/// floating-point values (reached through products grouped differently) may
/// also be ranked in either order.
///
/// # Semiring requirements
///
/// [`RankedSemiring`] for the order and [`DivisibleSemiring`] for the
/// determinization: the tropical, log, and probability semirings. The real
/// and integer semirings have no ranking order, so they are refused at
/// compile time:
///
/// ```compile_fail
/// use arcweight::prelude::*;
/// use arcweight::algorithms::{n_best_strings, NBestOptions};
/// let t = VectorFst::<RealWeight>::new();
/// let _ = n_best_strings(&t, &NBestOptions::default());
/// ```
///
/// ```compile_fail
/// use arcweight::prelude::*;
/// use arcweight::algorithms::{n_best_strings, NBestOptions};
/// let t = VectorFst::<IntegerWeight>::new();
/// let _ = n_best_strings(&t, &NBestOptions::default());
/// ```
///
/// # Complexity
///
/// The epsilon removal and distances, then for each queue entry taken the
/// expansion of its subset (once per distinct subset) and a heap operation
/// per extension.
///
/// # Errors
///
/// The errors of epsilon removal and of the distances, among them a cycle
/// whose closure diverges ([`Error::Precondition`]); and
/// [`Error::WorkBudgetExceeded`] when more than [`NBestOptions::max_work`]
/// entries are taken.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::{n_best_strings, NBestOptions};
///
/// # fn main() -> arcweight::Result<()> {
/// // a (b)*: the string a b^k has mass 0.5^(k + 1)
/// let half = LogWeight::new(2f64.ln());
/// let mut t = VectorFst::<LogWeight>::new();
/// let (s, f) = (t.add_state(), t.add_state());
/// t.set_start(s);
/// t.set_final(f, half);
/// t.add_arc(s, Arc::new(1, 1, LogWeight::one(), f));
/// t.add_arc(f, Arc::new(2, 2, half, f));
/// let best = n_best_strings(&t, &NBestOptions { n: 3, ..NBestOptions::default() })?;
/// let strings: Vec<_> = best.iter().map(|(x, _)| x.clone()).collect();
/// assert_eq!(strings, vec![vec![1], vec![1, 2], vec![1, 2, 2]]);
/// # Ok(())
/// # }
/// ```
pub fn n_best_strings<W, F>(fst: &F, options: &NBestOptions) -> Result<Vec<(Vec<Label>, W)>>
where
    W: RankedSemiring + DivisibleSemiring + Hash + Eq + Ord,
    F: Fst<W>,
{
    if options.n == 0 {
        return Ok(Vec::new());
    }
    let projected: VectorFst<W> = project(fst, options.tape)?;
    let a: VectorFst<W> = remove_epsilons_with(&projected, &options.distance)?;
    let Some(start) = a.start() else {
        return Ok(Vec::new());
    };
    let d = shortest_distance_with(
        &a,
        &ShortestDistanceOptions {
            direction: Direction::Reverse,
            ..options.distance
        },
    )?;
    let mut search = Search {
        a: &a,
        d: &d,
        subsets: Vec::new(),
        index: FxHashMap::default(),
        nodes: Vec::new(),
        heap: BinaryHeap::new(),
        sequence: 0,
    };
    let root = search.intern(WeightedSubset::start(start));
    search.offer_prefix(u32::MAX, 0, root, W::one());
    let mut out = Vec::new();
    let mut taken = 0usize;
    while let Some(entry) = search.heap.pop() {
        taken += 1;
        if let Some(limit) = options.max_work {
            if taken > limit {
                return Err(Error::WorkBudgetExceeded {
                    algorithm: "n_best_strings",
                    limit,
                });
            }
        }
        match entry.kind {
            Kind::Complete => {
                out.push((search.string(entry.node), entry.priority.0));
                if out.len() == options.n {
                    break;
                }
            }
            Kind::Prefix => search.extend(entry.node)?,
        }
    }
    Ok(out)
}

/// The final weight and transitions (label, target subset, weight) of a
/// determinized state.
type Expansion<W> = (Option<W>, Vec<(Label, u32, W)>);

/// A determinized state: its subset, the bound of its completions, and its
/// expansion once computed.
struct Subset<W: Semiring> {
    subset: WeightedSubset<W>,
    bound: W,
    expansion: Option<std::rc::Rc<Expansion<W>>>,
}

/// A prefix: its parent, its last label, its subset, and its weight.
struct Node<W> {
    parent: u32,
    label: Label,
    subset: u32,
    weight: W,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Prefix,
    Complete,
}

/// A queue entry; the better priority comes first, ties in insertion
/// order.
struct Entry<W> {
    priority: Ranked<W>,
    sequence: u64,
    node: u32,
    kind: Kind,
}

/// A weight ordered by [`RankedSemiring::rank_cmp`], better greater.
struct Ranked<W>(W);

impl<W: RankedSemiring> PartialEq for Entry<W> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<W: RankedSemiring> Eq for Entry<W> {}

impl<W: RankedSemiring> PartialOrd for Entry<W> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<W: RankedSemiring> Ord for Entry<W> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .priority
            .0
            .rank_cmp(&self.priority.0)
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

struct Search<'a, W: Semiring> {
    a: &'a VectorFst<W>,
    d: &'a [W],
    subsets: Vec<Subset<W>>,
    index: FxHashMap<WeightedSubset<W>, u32>,
    nodes: Vec<Node<W>>,
    heap: BinaryHeap<Entry<W>>,
    sequence: u64,
}

impl<W> Search<'_, W>
where
    W: RankedSemiring + DivisibleSemiring + Hash + Eq + Ord,
{
    /// Returns the index of `subset`, adding it with its bound
    /// $`\bigoplus_i r_i \otimes d[q_i]`$.
    fn intern(&mut self, subset: WeightedSubset<W>) -> u32 {
        if let Some(&i) = self.index.get(&subset) {
            return i;
        }
        let mut bound = W::zero();
        for (q, r) in subset.iter() {
            bound.plus_assign(&r.times(&self.d[q as usize]));
        }
        let i = self.subsets.len() as u32;
        self.index.insert(subset.clone(), i);
        self.subsets.push(Subset {
            subset,
            bound,
            expansion: None,
        });
        i
    }

    fn push(&mut self, priority: W, node: u32, kind: Kind) {
        self.sequence += 1;
        self.heap.push(Entry {
            priority: Ranked(priority),
            sequence: self.sequence,
            node,
            kind,
        });
    }

    /// Queues the prefix `parent` followed by `label`, which reaches
    /// `subset` with weight `weight`, unless no string extends it.
    fn offer_prefix(&mut self, parent: u32, label: Label, subset: u32, weight: W) {
        let priority = weight.times(&self.subsets[subset as usize].bound);
        if Semiring::is_zero(&priority) {
            return;
        }
        let node = self.nodes.len() as u32;
        self.nodes.push(Node {
            parent,
            label,
            subset,
            weight,
        });
        self.push(priority, node, Kind::Prefix);
    }

    /// Queues the prefix `node` as a complete string, if its subset is
    /// final, and every one-label extension of it.
    ///
    /// # Errors
    ///
    /// The errors of determinizing the subset of `node`.
    fn extend(&mut self, node: u32) -> Result<()> {
        let s = self.nodes[node as usize].subset as usize;
        let expansion = match &self.subsets[s].expansion {
            Some(e) => e.clone(),
            None => {
                let (final_weight, transitions) = expand_subset(self.a, &self.subsets[s].subset)?;
                let transitions = transitions
                    .into_iter()
                    .map(|((label, _), next, w)| (label, self.intern(next), w))
                    .collect();
                let e = std::rc::Rc::new((final_weight, transitions));
                self.subsets[s].expansion = Some(e.clone());
                e
            }
        };
        let weight = self.nodes[node as usize].weight.clone();
        if let Some(f) = &expansion.0 {
            let w = weight.times(f);
            if !Semiring::is_zero(&w) {
                self.push(w, node, Kind::Complete);
            }
        }
        for (label, t, w) in &expansion.1 {
            self.offer_prefix(node, *label, *t, weight.times(w));
        }
        Ok(())
    }

    /// Returns the labels of prefix `node`.
    fn string(&self, mut node: u32) -> Vec<Label> {
        let mut out = Vec::new();
        while node != 0 {
            let n = &self.nodes[node as usize];
            out.push(n.label);
            node = n.parent;
        }
        out.reverse();
        out
    }
}
