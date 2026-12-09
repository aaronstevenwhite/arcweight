//! Shortest distance: path sums from the start state and to the final
//! states.
//!
//! The *shortest distance* from the start state to a state $`q`$ is the
//! path sum over all paths from the start state to $`q`$,
//!
//! ```math
//! d(q) = \bigoplus_{\pi : s \to q} w(\pi),
//! ```
//!
//! and the *reverse* (backward) distance of $`q`$ is the path sum over all
//! paths from $`q`$ to a final state, each times its final weight,
//! $`\beta(q) = \bigoplus_{\pi : q \to f} w(\pi) \otimes \rho(f)`$. In the
//! tropical semiring they are shortest-path lengths; in the log and
//! probability semirings they are the forward and backward probabilities.
//!
//! The computation follows the strongly connected components of the
//! machine in topological order. A component without a cycle needs one
//! pass. A cyclic component is closed either exactly, by Kleene elimination
//! over its arc matrix using [`Semiring::closure`] of each pivot, or
//! iteratively, by Mohri's generic single-source algorithm with residuals,
//! which converges in k-closed semirings and, within the tolerance
//! [`ShortestDistanceOptions::delta`], in the log, probability, and real
//! semirings when the cycle weights are below one.
//!
//! | Task | Item |
//! | --- | --- |
//! | Forward distances, default options | [`shortest_distance`] |
//! | Forward or reverse distances with options | [`shortest_distance_with`] |
//! | Distances of an acyclic machine (refuses cycles) | [`shortest_distance_acyclic`], [`shortest_distance_acyclic_reverse`] |
//! | Distances as `f64` in the interchange encoding | [`shortest_distance_f64`] |
//!
//! # Examples
//!
//! ```
//! use arcweight::prelude::*;
//!
//! # fn main() -> arcweight::Result<()> {
//! // One state with a self-loop of probability 1/2: d = 1 + 1/2 + 1/4 + ... = 2.
//! let mut f = VectorFst::<ProbabilityWeight>::new();
//! let s = f.add_state();
//! f.set_start(s);
//! f.set_final(s, ProbabilityWeight::one());
//! f.add_arc(s, Arc::new(1, 1, ProbabilityWeight::new(0.5), s));
//! let d = shortest_distance(&f)?;
//! assert!((d[0].value() - 2.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```
//!
//! # References
//!
//! \[1\] Mohri, M. 2002. Semiring frameworks and algorithms for
//!     shortest-distance problems. *Journal of Automata, Languages and
//!     Combinatorics* 7, 3, 321–350. <https://doi.org/10.25596/jalc-2002-321>

use crate::algorithms::structure::components;
use crate::fst::Fst;
use crate::interchange::ArrayWeight;
use crate::semiring::{Closure, Semiring};
use crate::{Error, Result};
use std::collections::VecDeque;

/// How cyclic components are closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceMethod {
    /// Exact elimination for components of at most
    /// [`ShortestDistanceOptions::exact_threshold`] states whose pivots all
    /// have a known closure; the iterative method otherwise.
    #[default]
    Auto,
    /// Exact elimination for every cyclic component; refuses a component
    /// whose pivot closure is unknown.
    Exact,
    /// The iterative method for every cyclic component.
    Iterative,
}

/// The order in which the iterative method visits states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QueueDiscipline {
    /// First in, first out.
    #[default]
    Fifo,
    /// Last in, first out.
    Lifo,
    /// The state with the lowest state number first.
    StateOrder,
}

/// The direction of a distance computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Direction {
    /// From the start state to every state.
    #[default]
    Forward,
    /// From every state to the final states, final weights included.
    Reverse,
}

/// Options of [`shortest_distance_with`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShortestDistanceOptions {
    /// Forward or reverse distances.
    pub direction: Direction,
    /// How cyclic components are closed.
    pub method: DistanceMethod,
    /// The largest component closed exactly under [`DistanceMethod::Auto`].
    pub exact_threshold: usize,
    /// The queue discipline of the iterative method.
    pub queue: QueueDiscipline,
    /// The convergence tolerance of the iterative method, passed to
    /// [`Semiring::approx_eq`]: a relaxation that changes a distance by
    /// less is not propagated. Default `1e-6`, as OpenFst's
    /// `kShortestDelta`.
    pub delta: f64,
    /// The largest number of relaxations the iterative method performs per
    /// component before refusing.
    pub max_relaxations: usize,
}

impl Default for ShortestDistanceOptions {
    fn default() -> Self {
        ShortestDistanceOptions {
            direction: Direction::Forward,
            method: DistanceMethod::Auto,
            exact_threshold: 64,
            queue: QueueDiscipline::Fifo,
            delta: 1e-6,
            max_relaxations: 1_000_000,
        }
    }
}

/// An arc of the propagation graph: from `src` to `dst` with weight `w`.
struct Edge<W> {
    src: usize,
    dst: usize,
    w: W,
}

/// Returns the forward distances with default options. See
/// [`shortest_distance_with`].
///
/// # Errors
///
/// As for [`shortest_distance_with`].
pub fn shortest_distance<W: Semiring, F: Fst<W>>(fst: &F) -> Result<Vec<W>> {
    shortest_distance_with(fst, &ShortestDistanceOptions::default())
}

/// Returns the forward or reverse shortest distances of every state.
///
/// Forward: `d[q]` is the path sum from the start state to `q`, so
/// `d[start]` includes the empty path (one) and every cycle through the
/// start state. Reverse: `d[q]` is the path sum from `q` to the final
/// states, each path times its final weight. States not reached get zero.
/// A machine without a start state has all forward distances zero.
///
/// Products are formed in path order (forward: `d[p] ⊗ w`; reverse:
/// `w ⊗ d[q]`), so the result is correct in non-commutative semirings.
///
/// # Semiring requirements
///
/// The path sums must exist: for a cyclic component, the closure of its
/// arc matrix. Exact elimination needs [`Semiring::closure`] to return
/// [`Closure::Converges`] for each pivot. The iterative method converges in
/// k-closed semirings and, within `delta`, when cycle weights are below one
/// in the log, probability, and real semirings.
///
/// # Preconditions
///
/// None on the machine.
///
/// # Complexity
///
/// $`O(V + E)`$ for acyclic machines. A cyclic component of $`k`$ states
/// costs $`O(k^3)`$ by exact elimination, or one relaxation per arc per
/// improvement by the iterative method (at most `max_relaxations`).
///
/// # Errors
///
/// Returns [`Error::Precondition`] when a cyclic component diverges (a
/// pivot whose closure diverges, such as a probability cycle of weight at
/// least one or a negative tropical cycle), when [`DistanceMethod::Exact`]
/// meets a pivot whose closure is unknown, or when the iterative method
/// exceeds `max_relaxations` relaxations in a component.
///
/// # References
///
/// \[1\] Mohri, M. 2002. Semiring frameworks and algorithms for
///     shortest-distance problems. *Journal of Automata, Languages and
///     Combinatorics* 7, 3, 321–350. <https://doi.org/10.25596/jalc-2002-321>
pub fn shortest_distance_with<W: Semiring, F: Fst<W>>(
    fst: &F,
    options: &ShortestDistanceOptions,
) -> Result<Vec<W>> {
    let n = fst.num_states();
    let reverse = options.direction == Direction::Reverse;
    // Propagation graph and initial values.
    let mut edges: Vec<Edge<W>> = Vec::with_capacity(fst.num_arcs_total());
    let mut init = vec![W::zero(); n];
    for q in fst.states() {
        for a in fst.arcs(q) {
            let (src, dst) = if reverse {
                (a.nextstate as usize, q as usize)
            } else {
                (q as usize, a.nextstate as usize)
            };
            edges.push(Edge {
                src,
                dst,
                w: a.weight,
            });
        }
        if reverse {
            if let Some(f) = fst.final_weight(q) {
                init[q as usize] = f.clone();
            }
        }
    }
    if !reverse {
        match fst.start() {
            Some(s) => init[s as usize] = W::one(),
            None => return Ok(vec![W::zero(); n]),
        }
    }
    // Forward: extend a distance on the right (d ⊗ w). Reverse: on the left
    // (w ⊗ d), since the edge stands before the path to a final state.
    let extend = |d: &W, w: &W| if reverse { w.times(d) } else { d.times(w) };

    // Components in topological order of the propagation graph.
    let comps = components(fst);
    let k = comps.num_components;
    let order_of = |c: u32| {
        if reverse {
            k - 1 - c as usize
        } else {
            c as usize
        }
    };
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); k];
    for q in 0..n {
        members[order_of(comps.component[q])].push(q);
    }
    let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, e) in edges.iter().enumerate() {
        out_edges[e.src].push(i);
    }

    let mut acc = init;
    let mut dist = vec![W::zero(); n];
    let mut local = vec![usize::MAX; n];
    for comp in &members {
        for (i, &q) in comp.iter().enumerate() {
            local[q] = i;
        }
        let internal: Vec<usize> = comp
            .iter()
            .flat_map(|&q| out_edges[q].iter().copied())
            .filter(|&i| local[edges[i].dst] != usize::MAX && comp.contains(&edges[i].dst))
            .collect();
        if internal.is_empty() {
            for &q in comp {
                dist[q] = acc[q].clone();
            }
        } else {
            let closed = close_component(comp, &local, &edges, &internal, &acc, &extend, options)?;
            for (i, &q) in comp.iter().enumerate() {
                dist[q] = closed[i].clone();
            }
        }
        // Propagate to later components.
        for &q in comp {
            if Semiring::is_zero(&dist[q]) {
                continue;
            }
            for &i in &out_edges[q] {
                let e = &edges[i];
                if local[e.dst] == usize::MAX || !comp.contains(&e.dst) {
                    acc[e.dst] = acc[e.dst].plus(&extend(&dist[q], &e.w));
                }
            }
        }
        for &q in comp {
            local[q] = usize::MAX;
        }
    }
    Ok(dist)
}

/// Closes one cyclic component: given the incoming sums `acc` of its
/// states, returns their distances.
fn close_component<W: Semiring>(
    comp: &[usize],
    local: &[usize],
    edges: &[Edge<W>],
    internal: &[usize],
    acc: &[W],
    extend: &impl Fn(&W, &W) -> W,
    options: &ShortestDistanceOptions,
) -> Result<Vec<W>> {
    let m = comp.len();
    let exact = match options.method {
        DistanceMethod::Exact => true,
        DistanceMethod::Iterative => false,
        DistanceMethod::Auto => m <= options.exact_threshold,
    };
    if exact {
        match close_exact(comp, local, edges, internal, acc, extend)? {
            Some(d) => return Ok(d),
            None if options.method == DistanceMethod::Exact => {
                return Err(Error::Precondition {
                    algorithm: "shortest distance",
                    message: format!(
                        "exact closure of a component of {m} states needs the closure of a \
                         weight whose closure the semiring does not know"
                    ),
                });
            }
            None => {}
        }
    }
    close_iterative(comp, local, edges, internal, acc, extend, options)
}

/// Kleene elimination on the component matrix. Returns `None` when a pivot
/// closure is unknown; refuses when one diverges.
fn close_exact<W: Semiring>(
    comp: &[usize],
    local: &[usize],
    edges: &[Edge<W>],
    internal: &[usize],
    acc: &[W],
    extend: &impl Fn(&W, &W) -> W,
) -> Result<Option<Vec<W>>> {
    let m = comp.len();
    // a[i][j]: sum of internal edge weights from i to j, oriented in the
    // propagation direction; `extend(x, w)` applies an edge to a value.
    // We compute the closure M* such that d[j] = sum_i extend*(acc[i], M*[i][j]),
    // representing M as values combined with `extend` (forward: x ⊗ w;
    // reverse: w ⊗ x), which is matrix multiplication in the right order.
    let mut a = vec![vec![W::zero(); m]; m];
    for &i in internal {
        let e = &edges[i];
        let (u, v) = (local[e.src], local[e.dst]);
        a[u][v] = a[u][v].plus(&e.w);
    }
    // Composition of two edge weights in path order: first x then y.
    let seq = |x: &W, y: &W| extend(&extend(&W::one(), x), y);
    for p in 0..m {
        let star = match a[p][p].closure() {
            Closure::Converges(s) => s,
            Closure::Diverges => {
                return Err(Error::Precondition {
                    algorithm: "shortest distance",
                    message: format!(
                        "a cycle through state {} has weight {} whose closure diverges",
                        comp[p], a[p][p]
                    ),
                });
            }
            Closure::Unknown => return Ok(None),
        };
        // Lehmann's update, simultaneous in the old matrix: after every
        // pivot is eliminated, a[i][j] is the sum over non-empty paths.
        let mut next = a.clone();
        for i in 0..m {
            if Semiring::is_zero(&a[i][p]) {
                continue;
            }
            let ip = seq(&a[i][p], &star);
            for j in 0..m {
                if !Semiring::is_zero(&a[p][j]) {
                    next[i][j] = next[i][j].plus(&seq(&ip, &a[p][j]));
                }
            }
        }
        a = next;
    }
    // Closure M* = I ⊕ M+ where `a` now holds M+.
    let mut d = vec![W::zero(); m];
    for j in 0..m {
        let mut s = acc[comp[j]].clone();
        for i in 0..m {
            if !Semiring::is_zero(&acc[comp[i]]) && !Semiring::is_zero(&a[i][j]) {
                s = s.plus(&extend(&acc[comp[i]], &a[i][j]));
            }
        }
        d[j] = s;
    }
    Ok(Some(d))
}

/// Mohri's generic single-source algorithm with residuals, restricted to
/// the component.
fn close_iterative<W: Semiring>(
    comp: &[usize],
    local: &[usize],
    edges: &[Edge<W>],
    internal: &[usize],
    acc: &[W],
    extend: &impl Fn(&W, &W) -> W,
    options: &ShortestDistanceOptions,
) -> Result<Vec<W>> {
    let m = comp.len();
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); m];
    for &i in internal {
        out[local[edges[i].src]].push(i);
    }
    let mut d: Vec<W> = comp.iter().map(|&q| acc[q].clone()).collect();
    let mut r: Vec<W> = d.clone();
    let mut queued = vec![false; m];
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut heap = std::collections::BTreeSet::new();
    for i in 0..m {
        if !Semiring::is_zero(&r[i]) {
            queued[i] = true;
            match options.queue {
                QueueDiscipline::StateOrder => {
                    heap.insert(i);
                }
                _ => queue.push_back(i),
            }
        }
    }
    let mut relaxations = 0usize;
    loop {
        let q = match options.queue {
            QueueDiscipline::Fifo => queue.pop_front(),
            QueueDiscipline::Lifo => queue.pop_back(),
            QueueDiscipline::StateOrder => heap.pop_first(),
        };
        let Some(q) = q else { break };
        queued[q] = false;
        let rq = std::mem::replace(&mut r[q], W::zero());
        for &i in &out[q] {
            let e = &edges[i];
            let v = local[e.dst];
            relaxations += 1;
            if relaxations > options.max_relaxations {
                return Err(Error::Precondition {
                    algorithm: "shortest distance",
                    message: format!(
                        "no convergence within {} relaxations in a component of {m} states \
                         (state {}); the path sum may diverge",
                        options.max_relaxations, comp[v]
                    ),
                });
            }
            let x = extend(&rq, &e.w);
            let nd = d[v].plus(&x);
            if !nd.approx_eq(&d[v], options.delta) {
                d[v] = nd;
                r[v] = r[v].plus(&x);
                if !queued[v] {
                    queued[v] = true;
                    match options.queue {
                        QueueDiscipline::StateOrder => {
                            heap.insert(v);
                        }
                        _ => queue.push_back(v),
                    }
                }
            }
        }
    }
    Ok(d)
}

/// Returns the forward distances of an acyclic machine.
///
/// # Preconditions
///
/// The machine is acyclic. Checked; refused.
///
/// # Errors
///
/// Returns [`Error::Precondition`] for a cyclic machine.
pub fn shortest_distance_acyclic<W: Semiring, F: Fst<W>>(fst: &F) -> Result<Vec<W>> {
    require_acyclic(fst)?;
    shortest_distance(fst)
}

/// Returns the reverse distances of an acyclic machine.
///
/// # Preconditions
///
/// The machine is acyclic. Checked; refused.
///
/// # Errors
///
/// Returns [`Error::Precondition`] for a cyclic machine.
pub fn shortest_distance_acyclic_reverse<W: Semiring, F: Fst<W>>(fst: &F) -> Result<Vec<W>> {
    require_acyclic(fst)?;
    shortest_distance_with(
        fst,
        &ShortestDistanceOptions {
            direction: Direction::Reverse,
            ..ShortestDistanceOptions::default()
        },
    )
}

fn require_acyclic<W: Semiring, F: Fst<W>>(fst: &F) -> Result<()> {
    crate::algorithms::structure::topological_order(fst).map(|_| ())
}

/// Returns whether the machine's arc graph has no cycle.
pub fn is_acyclic<W: Semiring, F: Fst<W>>(fst: &F) -> bool {
    crate::algorithms::structure::topological_order(fst).is_ok()
}

/// Returns the forward distances, choosing the method by the machine's
/// structure. This is [`shortest_distance`], which already processes
/// acyclic machines in one pass and closes only the cyclic components.
///
/// # Errors
///
/// As for [`shortest_distance_with`].
pub fn shortest_distance_auto<W: Semiring, F: Fst<W>>(fst: &F) -> Result<Vec<W>> {
    shortest_distance(fst)
}

/// Returns the distances as `f64` values in the semiring's interchange
/// encoding (for example negated natural logarithms for [`LogWeight`](crate::semiring::LogWeight)).
///
/// # Errors
///
/// As for [`shortest_distance_with`].
pub fn shortest_distance_f64<W: ArrayWeight, F: Fst<W>>(
    fst: &F,
    options: &ShortestDistanceOptions,
) -> Result<Vec<f64>> {
    Ok(shortest_distance_with(fst, options)?
        .iter()
        .map(ArrayWeight::to_f64)
        .collect())
}
