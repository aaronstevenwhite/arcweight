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
//! | Distances on the CPU or the GPU | [`shortest_distance_on`], [`Backend`] |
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

use crate::algorithms::structure::components_of_graph;
use crate::fst::{Fst, StateId};
use crate::interchange::ArrayWeight;
use crate::semiring::{Closure, Semiring};
use crate::{Error, Result};
use std::collections::VecDeque;

/// How cyclic components are closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceMethod {
    /// Exact elimination for components of at most
    /// [`ShortestDistanceOptions::exact_threshold`] states whose pivots all
    /// have a known closure; shortest-first order (as
    /// [`ShortestFirst`](Self::ShortestFirst)) for larger components where
    /// it applies; the iterative method otherwise.
    #[default]
    Auto,
    /// Exact elimination for every cyclic component; refuses a component
    /// whose pivot closure is unknown.
    Exact,
    /// The iterative method for every cyclic component.
    Iterative,
    /// Dijkstra's order for every cyclic component: the state with the
    /// best distance is settled first, and each arc is relaxed once from
    /// its settled source. It applies when the semiring has the path
    /// property ([`SemiringProperties::path`](crate::semiring::SemiringProperties::path))
    /// and every arc inside the component satisfies
    /// $`\bar 1 \oplus w = \bar 1`$ (in the tropical semiring: a
    /// nonnegative cost), so that extending a path never improves it; the
    /// result is then exact and needs no relaxation budget. Refuses a
    /// component where it does not apply.
    ShortestFirst,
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

/// A queue of the states of one strongly connected component, for the
/// iterative method of [`shortest_distance_with_queue`].
///
/// States are the component's local indices `0..m`. The algorithm calls
/// [`push`](DistanceQueue::push) only for a state that is not in the queue
/// and [`pop`](DistanceQueue::pop) until it returns `None`.
///
/// # Laws
///
/// A queue returns from `pop` every state pushed and not yet popped, each
/// once, in any order, and `None` only when it holds no state. Mohri's
/// generic single-source algorithm is correct under every order (the order
/// changes only the number of relaxations); a queue that loses a state
/// breaks the computation, which the tests show by injecting such faults.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::distance::{
///     DistanceMethod, DistanceQueue, ShortestDistanceOptions, shortest_distance_with_queue,
/// };
///
/// /// Pops the state with the highest index first.
/// struct Highest(std::collections::BTreeSet<usize>);
/// impl DistanceQueue for Highest {
///     fn push(&mut self, state: usize) {
///         self.0.insert(state);
///     }
///     fn pop(&mut self) -> Option<usize> {
///         self.0.pop_last()
///     }
/// }
///
/// let mut f = VectorFst::<ProbabilityWeight>::new();
/// let s = f.add_state();
/// f.set_start(s);
/// f.set_final(s, ProbabilityWeight::one());
/// f.add_arc(s, Arc::new(1, 1, ProbabilityWeight::new(0.5), s));
/// let options = ShortestDistanceOptions { method: DistanceMethod::Iterative, ..Default::default() };
/// let d = shortest_distance_with_queue(&f, &options, &mut |_| {
///     Box::new(Highest(Default::default())) as Box<dyn DistanceQueue>
/// })?;
/// // 1 + 1/2 + 1/4 + ... = 2, within the default delta
/// assert!((d[0].value() - 2.0).abs() < 1e-5);
/// # Ok::<(), arcweight::Error>(())
/// ```
pub trait DistanceQueue {
    /// Adds `state`, which is not in the queue.
    fn push(&mut self, state: usize);
    /// Removes and returns a state, or returns `None` when the queue is
    /// empty.
    fn pop(&mut self) -> Option<usize>;
}

/// The queue of a [`QueueDiscipline`].
enum BuiltinQueue {
    Fifo(VecDeque<usize>),
    Lifo(Vec<usize>),
    StateOrder(std::collections::BTreeSet<usize>),
}

impl DistanceQueue for BuiltinQueue {
    fn push(&mut self, state: usize) {
        match self {
            BuiltinQueue::Fifo(q) => q.push_back(state),
            BuiltinQueue::Lifo(q) => q.push(state),
            BuiltinQueue::StateOrder(q) => {
                q.insert(state);
            }
        }
    }

    fn pop(&mut self) -> Option<usize> {
        match self {
            BuiltinQueue::Fifo(q) => q.pop_front(),
            BuiltinQueue::Lifo(q) => q.pop(),
            BuiltinQueue::StateOrder(q) => q.pop_first(),
        }
    }
}

impl QueueDiscipline {
    fn queue(self) -> BuiltinQueue {
        match self {
            QueueDiscipline::Fifo => BuiltinQueue::Fifo(VecDeque::new()),
            QueueDiscipline::Lifo => BuiltinQueue::Lifo(Vec::new()),
            QueueDiscipline::StateOrder => BuiltinQueue::StateOrder(Default::default()),
        }
    }
}

/// Makes the queue for a component of the given number of states.
type QueueFactory<'a> = &'a mut dyn FnMut(usize) -> Box<dyn DistanceQueue>;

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
    /// [`Semiring::approx_eq`]: every relaxation is added to the distance and
    /// to the state's residual, and the residual is propagated once it moves
    /// the distance by more than `delta` from its value when the state was
    /// last propagated; residuals still below that at the end are not
    /// propagated. Default `1e-6`, as OpenFst's `kShortestDelta`.
    pub delta: f64,
    /// The largest number of relaxations the iterative method performs per
    /// component before refusing. `None` (the default) scales the budget
    /// with the component (see [`Self::relaxation_budget`]); `Some(n)` fixes
    /// it at `n`.
    pub max_relaxations: Option<usize>,
}

impl ShortestDistanceOptions {
    /// Returns the relaxation budget of the iterative method for a
    /// component of `states` states and `arcs` arcs inside it, in a
    /// semiring with the path property (`path`) or without it.
    ///
    /// With [`max_relaxations`](Self::max_relaxations) set, that number.
    /// Otherwise, with the path property, $`(m + 1) \cdot E`$ for $`m`$
    /// states and $`E`$ arcs: first-in first-out relaxation settles every
    /// distance within $`m`$ passes over the arcs unless a cycle improves
    /// a path (then the path sum diverges), so with
    /// [`QueueDiscipline::Fifo`] a component is refused exactly when its
    /// path sum diverges (other queue disciplines may need more
    /// relaxations). Without the path property, where sums converge only
    /// in the limit, 1000 passes over the arcs, and at least 1,000,000
    /// relaxations.
    pub fn relaxation_budget(&self, states: usize, arcs: usize, path: bool) -> usize {
        match self.max_relaxations {
            Some(n) => n,
            None if path => states.saturating_add(1).saturating_mul(arcs),
            None => arcs.saturating_mul(1000).max(1_000_000),
        }
    }
}

impl Default for ShortestDistanceOptions {
    fn default() -> Self {
        ShortestDistanceOptions {
            direction: Direction::Forward,
            method: DistanceMethod::Auto,
            exact_threshold: 64,
            queue: QueueDiscipline::Fifo,
            delta: 1e-6,
            max_relaxations: None,
        }
    }
}

/// The propagation graph in flat arrays: the edges leaving `q` are the
/// indices `start[q]..start[q + 1]` of `dst` (their targets) and `w`
/// (their weights), in edge order.
struct Graph<W> {
    start: Vec<usize>,
    dst: Vec<StateId>,
    w: Vec<W>,
}

impl<W: Clone> Graph<W> {
    /// The indices of the edges leaving `q`, in edge order.
    fn out(&self, q: usize) -> std::ops::Range<usize> {
        self.start[q]..self.start[q + 1]
    }

    /// The graph with every edge reversed. The edges entering each state
    /// keep their order in this graph's edge order.
    fn transposed(&self) -> Graph<W> {
        let n = self.start.len() - 1;
        let mut start = vec![0usize; n + 1];
        for &t in &self.dst {
            start[t as usize + 1] += 1;
        }
        for q in 0..n {
            start[q + 1] += start[q];
        }
        let mut fill = start.clone();
        let mut dst: Vec<StateId> = vec![0; self.dst.len()];
        let mut w: Vec<Option<W>> = vec![None; self.dst.len()];
        for q in 0..n {
            for i in self.out(q) {
                let t = self.dst[i] as usize;
                dst[fill[t]] = q as StateId;
                w[fill[t]] = Some(self.w[i].clone());
                fill[t] += 1;
            }
        }
        Graph {
            start,
            dst,
            w: w.into_iter()
                .map(|w| w.expect("every edge is placed once"))
                .collect(),
        }
    }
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
/// and $`e`$ arcs costs $`O(k^3)`$ by exact elimination,
/// $`O((k + e) \log e)`$ in shortest-first order, or one relaxation per
/// arc per improvement by the iterative method (at most the budget of
/// [`ShortestDistanceOptions::relaxation_budget`]).
///
/// # Errors
///
/// Returns [`Error::Precondition`] when a cyclic component on a counted
/// path (forward: reachable from the start state; reverse: reaching a final
/// state) diverges (a pivot whose closure diverges, such as a probability
/// cycle of weight at least one or a negative tropical cycle), when
/// [`DistanceMethod::Exact`] meets a pivot whose closure is unknown in such
/// a component, when [`DistanceMethod::ShortestFirst`] meets a component
/// where shortest-first order does not apply, or when the iterative method
/// exceeds its relaxation budget in a component. A component that no counted path enters
/// has distance zero at every state, whatever its cycles weigh.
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
    distances(fst, options, None)
}

/// Returns the shortest distances as [`shortest_distance_with`] does, with
/// the iterative method's queue made by `new_queue` for each component it
/// closes (called with the component's number of states) in place of
/// `options.queue`.
///
/// This is the extension point for queue disciplines beyond
/// [`QueueDiscipline`] (OpenFst's shortest distance takes a queue the same
/// way). Components closed exactly or in shortest-first order do not use a
/// queue.
///
/// # Errors
///
/// As for [`shortest_distance_with`].
pub fn shortest_distance_with_queue<W: Semiring, F: Fst<W>>(
    fst: &F,
    options: &ShortestDistanceOptions,
    new_queue: &mut dyn FnMut(usize) -> Box<dyn DistanceQueue>,
) -> Result<Vec<W>> {
    distances(fst, options, Some(new_queue))
}

fn distances<W: Semiring, F: Fst<W>>(
    fst: &F,
    options: &ShortestDistanceOptions,
    mut new_queue: Option<QueueFactory<'_>>,
) -> Result<Vec<W>> {
    let n = fst.num_states();
    let reverse = options.direction == Direction::Reverse;
    // The machine's arcs by source, in arc order, and the initial values.
    let arcs = fst.num_arcs_total();
    let mut forward = Graph {
        start: Vec::with_capacity(n + 1),
        dst: Vec::with_capacity(arcs),
        w: Vec::with_capacity(arcs),
    };
    forward.start.push(0);
    let mut init = vec![W::zero(); n];
    for q in fst.states() {
        for a in fst.arcs(q) {
            forward.dst.push(a.nextstate);
            forward.w.push(a.weight);
        }
        forward.start.push(forward.dst.len());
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

    // Components in topological order of the machine's arcs (reversed for
    // reverse distances, below).
    let comps = components_of_graph(&forward.start, &forward.dst);
    // The propagation graph: the machine's arcs, reversed for reverse
    // distances.
    let graph = if reverse {
        forward.transposed()
    } else {
        forward
    };
    let k = comps.num_components;
    let order_of = |c: u32| {
        if reverse {
            k - 1 - c as usize
        } else {
            c as usize
        }
    };
    // the states of each component, in flat arrays and increasing order
    let mut member_start = vec![0usize; k + 1];
    for &cq in &comps.component {
        member_start[order_of(cq) + 1] += 1;
    }
    for c in 0..k {
        member_start[c + 1] += member_start[c];
    }
    let mut fill = member_start.clone();
    let mut member_list = vec![0usize; n];
    for (q, &cq) in comps.component.iter().enumerate() {
        let c = order_of(cq);
        member_list[fill[c]] = q;
        fill[c] += 1;
    }

    let mut acc = init;
    let mut dist = vec![W::zero(); n];
    let mut local = vec![usize::MAX; n];
    for c in 0..k {
        let comp = &member_list[member_start[c]..member_start[c + 1]];
        for (i, &q) in comp.iter().enumerate() {
            local[q] = i;
        }
        let cyclic = comp.iter().any(|&q| {
            graph
                .out(q)
                .any(|i| local[graph.dst[i] as usize] != usize::MAX)
        });
        if !cyclic {
            for &q in comp {
                dist[q] = acc[q].clone();
            }
        } else if comp.iter().all(|&q| Semiring::is_zero(&acc[q])) {
            // No counted path enters the component (forward: from the start
            // state; reverse: to a final state), so every distance in it is
            // zero whatever its cycles weigh; `dist` already holds zero.
        } else {
            let closed = close_component(
                comp,
                &local,
                &graph,
                &acc,
                &extend,
                options,
                new_queue.as_deref_mut(),
            )?;
            for (i, &q) in comp.iter().enumerate() {
                dist[q] = closed[i].clone();
            }
        }
        // Propagate to later components.
        for &q in comp {
            if Semiring::is_zero(&dist[q]) {
                continue;
            }
            for i in graph.out(q) {
                let t = graph.dst[i] as usize;
                if local[t] == usize::MAX {
                    acc[t] = acc[t].plus(&extend(&dist[q], &graph.w[i]));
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
    graph: &Graph<W>,
    acc: &[W],
    extend: &impl Fn(&W, &W) -> W,
    options: &ShortestDistanceOptions,
    new_queue: Option<&mut (dyn FnMut(usize) -> Box<dyn DistanceQueue> + '_)>,
) -> Result<Vec<W>> {
    let m = comp.len();
    let exact = match options.method {
        DistanceMethod::Exact => true,
        DistanceMethod::Iterative | DistanceMethod::ShortestFirst => false,
        DistanceMethod::Auto => m <= options.exact_threshold,
    };
    if exact {
        match close_exact(comp, local, graph, acc, extend)? {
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
    let shortest_first = match options.method {
        DistanceMethod::ShortestFirst | DistanceMethod::Auto => {
            W::properties().path
                && internal_edges(comp, local, graph)
                    .all(|i| W::one().plus(&graph.w[i]) == W::one())
        }
        _ => false,
    };
    if shortest_first {
        let d: Vec<W> = comp.iter().map(|&q| acc[q].clone()).collect();
        if options.method == DistanceMethod::Auto {
            let edges: usize = comp.iter().map(|&q| graph.out(q).len()).sum();
            let cap = LABEL_CORRECTING_PASSES * edges;
            return Ok(close_label_correcting(comp, local, graph, d, extend, cap));
        }
        let pending: Vec<usize> = (0..m).filter(|&i| !Semiring::is_zero(&d[i])).collect();
        return Ok(close_shortest_first(comp, local, graph, d, pending, extend));
    }
    if options.method == DistanceMethod::ShortestFirst {
        let why = if W::properties().path {
            "an arc inside it can improve a path (in the tropical semiring: a negative cost)"
        } else {
            "the semiring does not have the path property"
        };
        return Err(Error::Precondition {
            algorithm: "shortest distance",
            message: format!(
                "shortest-first order does not apply to a component of {m} states: {why}"
            ),
        });
    }
    match new_queue {
        Some(make) => {
            let mut q = make(m);
            close_iterative(comp, local, graph, acc, extend, options, &mut *q)
        }
        None => {
            let mut q = options.queue.queue();
            close_iterative(comp, local, graph, acc, extend, options, &mut q)
        }
    }
}

/// Kleene elimination on the component matrix. Returns `None` when a pivot
/// closure is unknown; refuses when one diverges.
fn close_exact<W: Semiring>(
    comp: &[usize],
    local: &[usize],
    graph: &Graph<W>,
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
    for (u, &q) in comp.iter().enumerate() {
        for i in graph.out(q) {
            let v = local[graph.dst[i] as usize];
            if v != usize::MAX {
                a[u][v] = a[u][v].plus(&graph.w[i]);
            }
        }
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

/// The indices of the edges inside the component, by source in component
/// order, then in edge order.
fn internal_edges<'a, W: Clone>(
    comp: &'a [usize],
    local: &'a [usize],
    graph: &'a Graph<W>,
) -> impl Iterator<Item = usize> + 'a {
    comp.iter()
        .flat_map(|&q| graph.out(q))
        .filter(|&i| local[graph.dst[i] as usize] != usize::MAX)
}

/// The passes over a component's edges that [`close_label_correcting`]
/// makes before it continues in shortest-first order.
///
/// A speed setting only: the distances are exact for every value. First-in
/// first-out relaxation settles sparse random machines within 1.2 to 3.2
/// passes (out-degree 2 to 8, up to 262,144 states), with no heap, so four
/// passes leave them a margin. A long grid needs many more (18 passes at
/// 300 by 300), and there the cap bounds the waste: the worst case is the
/// four passes plus shortest-first order from the states still queued,
/// about 1.6 times shortest-first order alone on that grid, where two
/// passes give about 1.4 times, eight passes 2.3 times, and no cap 3.4
/// times.
const LABEL_CORRECTING_PASSES: usize = 4;

/// Dijkstra's algorithm restricted to the component, for a semiring with
/// the path property whose internal arcs satisfy `1 + w = 1`: by
/// distributivity `x + extend(x, w) = extend(x, 1 + w) = x`, so extending
/// a path never improves it.
///
/// `d` holds the values reached so far, each the incoming sum of its state
/// plus the weights of some paths into it, and `pending` the states whose
/// edges are still to be relaxed at their current values: every other
/// state has relaxed its edges at its current value or is zero. With `d`
/// the incoming sums, `pending` is every state that is not zero.
///
/// The pending state with the best value is settled next. Its value is
/// final: the best path into it leaves the states relaxed at their final
/// values through an edge that has been relaxed, or starts at it. Each
/// value the heap receives is a settled value times an edge weight, no
/// better than that settled value, so the settled values come in
/// shortest-first order and no settled state improves again.
fn close_shortest_first<W: Semiring>(
    comp: &[usize],
    local: &[usize],
    graph: &Graph<W>,
    mut d: Vec<W>,
    pending: impl IntoIterator<Item = usize>,
    extend: &impl Fn(&W, &W) -> W,
) -> Vec<W> {
    let m = comp.len();
    let mut settled = vec![false; m];
    let mut heap = BestFirst::new(m);
    for i in pending {
        heap.improved(i, &d);
    }
    while let Some(q) = heap.pop(&d) {
        settled[q] = true;
        for i in graph.out(comp[q]) {
            let v = local[graph.dst[i] as usize];
            if v == usize::MAX || settled[v] {
                continue;
            }
            let better = d[v].plus(&extend(&d[q], &graph.w[i]));
            if better != d[v] {
                d[v] = better;
                heap.improved(v, &d);
            }
        }
    }
    d
}

/// Label-correcting relaxation in first-in first-out order, under the
/// conditions of [`close_shortest_first`], until the edges of the states
/// popped reach `cap`; then [`close_shortest_first`] continues from the
/// values reached, with the states still queued pending.
///
/// A state is queued whenever its value improves, and relaxes its edges at
/// its current value when popped. Under those conditions no cycle improves
/// a path, so the values settle to the best paths within as many passes
/// over the edges as the component has states. On sparse machines with
/// random weights they settle within two to three passes, each one
/// relaxation per edge with no heap, which costs less than settling every
/// state through a heap; on long grids they need many more. When the cap
/// is reached first, the states not queued have relaxed their edges at
/// their current values, as [`close_shortest_first`] requires, and only the
/// queued states and those they improve pass through its heap, each at most
/// once. The cost is thus at most the cap plus that of shortest-first
/// order, and the result is the shortest-first result: at each state, the
/// weight of the best path.
fn close_label_correcting<W: Semiring>(
    comp: &[usize],
    local: &[usize],
    graph: &Graph<W>,
    mut d: Vec<W>,
    extend: &impl Fn(&W, &W) -> W,
    cap: usize,
) -> Vec<W> {
    let m = comp.len();
    let mut queued = vec![false; m];
    let mut queue = VecDeque::with_capacity(m);
    for (i, w) in d.iter().enumerate() {
        if !Semiring::is_zero(w) {
            queued[i] = true;
            queue.push_back(i);
        }
    }
    let mut relaxed = 0usize;
    while let Some(q) = queue.pop_front() {
        if relaxed >= cap {
            queue.push_front(q);
            return close_shortest_first(comp, local, graph, d, queue, extend);
        }
        queued[q] = false;
        let out = graph.out(comp[q]);
        relaxed += out.len();
        for i in out {
            let v = local[graph.dst[i] as usize];
            if v == usize::MAX {
                continue;
            }
            let better = d[v].plus(&extend(&d[q], &graph.w[i]));
            if better != d[v] {
                d[v] = better;
                if !queued[v] {
                    queued[v] = true;
                    queue.push_back(v);
                }
            }
        }
    }
    d
}

/// A binary heap of a component's states ordered by their distances in
/// the natural order of a semiring with the path property: `a` comes
/// before `b` when `a + b != b` (then `a + b = a`, since the sum is
/// selective). Each state is in the heap at most once; an improved
/// distance moves its state up.
struct BestFirst {
    heap: Vec<usize>,
    /// The position of each state in `heap`, or `usize::MAX`.
    pos: Vec<usize>,
}

impl BestFirst {
    fn new(m: usize) -> Self {
        BestFirst {
            heap: Vec::new(),
            pos: vec![usize::MAX; m],
        }
    }

    fn before<W: Semiring>(d: &[W], a: usize, b: usize) -> bool {
        d[a].plus(&d[b]) != d[b]
    }

    fn place(&mut self, i: usize, q: usize) {
        self.heap[i] = q;
        self.pos[q] = i;
    }

    /// Inserts `q`, or moves it up after its distance improved.
    fn improved<W: Semiring>(&mut self, q: usize, d: &[W]) {
        let mut i = if self.pos[q] == usize::MAX {
            self.heap.push(q);
            self.heap.len() - 1
        } else {
            self.pos[q]
        };
        while i > 0 {
            let parent = (i - 1) / 2;
            let p = self.heap[parent];
            if !Self::before(d, q, p) {
                break;
            }
            self.place(i, p);
            i = parent;
        }
        self.place(i, q);
    }

    /// Removes and returns the state with the best distance.
    fn pop<W: Semiring>(&mut self, d: &[W]) -> Option<usize> {
        let top = *self.heap.first()?;
        self.pos[top] = usize::MAX;
        let last = self.heap.pop().expect("the heap is not empty");
        let n = self.heap.len();
        if n > 0 {
            let mut i = 0;
            loop {
                let (l, r) = (2 * i + 1, 2 * i + 2);
                let mut best = last;
                let mut at = i;
                if l < n && Self::before(d, self.heap[l], best) {
                    best = self.heap[l];
                    at = l;
                }
                if r < n && Self::before(d, self.heap[r], best) {
                    at = r;
                }
                if at == i {
                    break;
                }
                let child = self.heap[at];
                self.place(i, child);
                i = at;
            }
            self.place(i, last);
        }
        Some(top)
    }
}

/// Mohri's generic single-source algorithm with residuals, restricted to
/// the component.
fn close_iterative<W: Semiring>(
    comp: &[usize],
    local: &[usize],
    graph: &Graph<W>,
    acc: &[W],
    extend: &impl Fn(&W, &W) -> W,
    options: &ShortestDistanceOptions,
    queue: &mut dyn DistanceQueue,
) -> Result<Vec<W>> {
    let m = comp.len();
    let internal = internal_edges(comp, local, graph).count();
    let mut d: Vec<W> = comp.iter().map(|&q| acc[q].clone()).collect();
    let mut r: Vec<W> = d.clone();
    // d[q] = base[q] + r[q]: the distance when q was last popped (or zero
    // before), plus the residual not yet propagated; every contribution is
    // kept, and q is queued once its residual moves d[q] by more than delta
    let mut base: Vec<W> = vec![W::zero(); m];
    let mut queued = vec![false; m];
    for i in 0..m {
        if !Semiring::is_zero(&r[i]) {
            queued[i] = true;
            queue.push(i);
        }
    }
    let budget = options.relaxation_budget(m, internal, W::properties().path);
    let mut relaxations = 0usize;
    while let Some(q) = queue.pop() {
        if q >= m {
            return Err(Error::InvalidOperation(format!(
                "a distance queue returned state {q} of a component of {m} states"
            )));
        }
        queued[q] = false;
        let rq = std::mem::replace(&mut r[q], W::zero());
        base[q] = d[q].clone();
        for i in graph.out(comp[q]) {
            let v = local[graph.dst[i] as usize];
            if v == usize::MAX {
                continue;
            }
            relaxations += 1;
            if relaxations > budget {
                return Err(Error::Precondition {
                    algorithm: "shortest distance",
                    message: format!(
                        "no convergence within {budget} relaxations in a component of {m} states \
                         and {} arcs (state {}); the path sum may diverge",
                        internal, comp[v]
                    ),
                });
            }
            let x = extend(&rq, &graph.w[i]);
            d[v] = d[v].plus(&x);
            r[v] = r[v].plus(&x);
            if !queued[v] && !d[v].approx_eq(&base[v], options.delta) {
                queued[v] = true;
                queue.push(v);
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

/// Where a shortest-distance computation runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Backend {
    /// The CPU: [`shortest_distance_with`].
    #[default]
    Cpu,
    /// The GPU, through the process's shared context:
    /// [`GpuContext::shortest_distance`](crate::gpu::GpuContext::shortest_distance).
    /// Refuses with [`Error::GpuUnsupported`] when the GPU cannot run the
    /// request.
    #[cfg(feature = "gpu")]
    #[cfg_attr(docsrs, doc(cfg(feature = "gpu")))]
    Gpu,
    /// The GPU when it can run the request, the CPU otherwise: on
    /// [`Error::GpuUnsupported`] (no adapter, a device limit, a weight
    /// encoding the kernels do not provide, [`DistanceMethod::Exact`] on a
    /// cyclic machine) the CPU computes the result. Every other error is
    /// returned.
    #[cfg(feature = "gpu")]
    #[cfg_attr(docsrs, doc(cfg(feature = "gpu")))]
    GpuOrCpu,
}

/// Returns the forward or reverse shortest distances, computed on
/// `backend`.
///
/// With [`Backend::Cpu`] this is [`shortest_distance_with`]. The GPU
/// computes in `f32` with the precision stated at `GpuContext::path_sums`
/// (module `gpu`, feature `gpu`), for weights in the tropical, log, and
/// probability encodings.
///
/// # Errors
///
/// As for [`shortest_distance_with`] on the CPU, and as for
/// `GpuContext::shortest_distance` on the GPU.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::distance::{Backend, ShortestDistanceOptions, shortest_distance_on};
///
/// # fn main() -> arcweight::Result<()> {
/// let mut f = VectorFst::<TropicalWeight>::new();
/// let (s, t) = (f.add_state(), f.add_state());
/// f.set_start(s);
/// f.set_final(t, TropicalWeight::one());
/// f.add_arc(s, Arc::new(1, 1, TropicalWeight::new(1.5), t));
/// let d = shortest_distance_on(&f, &ShortestDistanceOptions::default(), Backend::Cpu)?;
/// assert_eq!(d[1], TropicalWeight::new(1.5));
/// # Ok(())
/// # }
/// ```
pub fn shortest_distance_on<W: ArrayWeight, F: Fst<W>>(
    fst: &F,
    options: &ShortestDistanceOptions,
    backend: Backend,
) -> Result<Vec<W>> {
    match backend {
        Backend::Cpu => shortest_distance_with(fst, options),
        #[cfg(feature = "gpu")]
        Backend::Gpu => crate::gpu::GpuContext::shared()?.shortest_distance(fst, options),
        #[cfg(feature = "gpu")]
        Backend::GpuOrCpu => {
            match crate::gpu::GpuContext::shared()
                .and_then(|ctx| ctx.shortest_distance(fst, options))
            {
                Err(Error::GpuUnsupported { .. }) => shortest_distance_with(fst, options),
                other => other,
            }
        }
    }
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
