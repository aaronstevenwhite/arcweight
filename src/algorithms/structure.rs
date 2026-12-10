//! Structure passes: reachability, trimming, strongly connected
//! components, condensation, topological order, and epsilon components.
//!
//! The passes that return a machine also return a [`Provenance`] (one
//! leaf: the input machine), from which the old-to-new and new-to-old state
//! and arc maps follow; [`StateMap`] gives the state maps directly as
//! `i64` arrays in the [interchange](crate::interchange) conventions. The
//! passes that analyze a machine return index arrays.
//!
//! | Task | Item |
//! | --- | --- |
//! | States reachable from the start state | [`accessible`] |
//! | States from which a final state is reachable | [`coaccessible`] |
//! | Remove states on no accepting path | [`connect`], [`connect_with_provenance`] |
//! | Strongly connected components, in topological order | [`components`] |
//! | Arcs between components | [`Components::condensation`] |
//! | Topological order of an acyclic machine | [`topological_order`] |
//! | Renumber states in topological order | [`topsort`], [`topsort_with_provenance`] |
//! | Components of the epsilon subgraph on some tapes | [`epsilon_components`] |
//!
//! # Examples
//!
//! ```
//! use arcweight::prelude::*;
//! use arcweight::algorithms::structure::{connect_with_provenance, StateMap};
//!
//! # fn main() -> arcweight::Result<()> {
//! let mut t = VectorFst::<LogWeight>::new();
//! let s0 = t.add_state();
//! let dead = t.add_state();
//! let s2 = t.add_state();
//! t.set_start(s0);
//! t.set_final(s2, LogWeight::one());
//! t.add_arc(s0, Arc::new(1, 1, LogWeight::one(), dead));
//! t.add_arc(s0, Arc::new(2, 2, LogWeight::one(), s2));
//!
//! let (trimmed, prov): (VectorFst<LogWeight>, _) = connect_with_provenance(&t)?;
//! let map = StateMap::from_provenance(&prov, t.num_states());
//! assert_eq!(map.old_to_new, vec![0, -1, 1]);
//! assert_eq!(map.new_to_old, vec![0, 2]);
//! assert_eq!(trimmed.num_arcs_total(), 1);
//! # Ok(())
//! # }
//! ```

use crate::algorithms::compose::{ArcRef, Provenance, WeightSource};
use crate::arc::Arc;
use crate::fst::{Fst, MutableFst, NO_STATE_ID, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};

/// Returns, for every state, whether it is reachable from the start state.
///
/// # Complexity
///
/// $`O(V + E)`$ time, $`O(V)`$ space.
pub fn accessible<W: Semiring, F: Fst<W>>(fst: &F) -> Vec<bool> {
    let n = fst.num_states();
    let mut seen = vec![false; n];
    let Some(s) = fst.start() else {
        return seen;
    };
    let mut stack = vec![s];
    seen[s as usize] = true;
    while let Some(q) = stack.pop() {
        for arc in fst.arcs(q) {
            let t = arc.nextstate as usize;
            if !seen[t] {
                seen[t] = true;
                stack.push(arc.nextstate);
            }
        }
    }
    seen
}

/// Returns, for every state, whether a final state is reachable from it.
///
/// # Complexity
///
/// $`O(V + E)`$ time and space.
pub fn coaccessible<W: Semiring, F: Fst<W>>(fst: &F) -> Vec<bool> {
    let n = fst.num_states();
    let mut preds: Vec<Vec<StateId>> = vec![Vec::new(); n];
    for q in fst.states() {
        for arc in fst.arcs(q) {
            preds[arc.nextstate as usize].push(q);
        }
    }
    let mut seen = vec![false; n];
    let mut stack: Vec<StateId> = Vec::new();
    for q in fst.states() {
        if fst.final_weight(q).is_some() {
            seen[q as usize] = true;
            stack.push(q);
        }
    }
    while let Some(q) = stack.pop() {
        for &p in &preds[q as usize] {
            if !seen[p as usize] {
                seen[p as usize] = true;
                stack.push(p);
            }
        }
    }
    seen
}

/// Old-to-new and new-to-old state maps of a single-leaf derived machine,
/// as `i64` arrays with `-1` for "none".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateMap {
    /// For each input state, its output state, or `-1` when removed.
    pub old_to_new: Vec<i64>,
    /// For each output state, the input state it stands for, or `-1` for a
    /// state the pass added.
    pub new_to_old: Vec<i64>,
}

impl StateMap {
    /// Returns the maps recorded in leaf 0 of `prov`, for an input machine
    /// of `num_old_states` states.
    pub fn from_provenance(prov: &Provenance, num_old_states: usize) -> Self {
        let mut old_to_new = vec![-1; num_old_states];
        let mut new_to_old = Vec::with_capacity(prov.num_states());
        for s in 0..prov.num_states() as StateId {
            let q = prov.leaf_states(s)[0];
            if q == NO_STATE_ID {
                new_to_old.push(-1);
            } else {
                new_to_old.push(q as i64);
                if let Some(slot) = old_to_new.get_mut(q as usize) {
                    *slot = s as i64;
                }
            }
        }
        StateMap {
            old_to_new,
            new_to_old,
        }
    }
}

/// Copies the states `keep` of `fst`, in the order given, with the arcs
/// between kept states, recording provenance.
fn renumber<W, F, M>(fst: &F, order: &[StateId]) -> (M, Provenance)
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let mut new_id = vec![NO_STATE_ID; fst.num_states()];
    for (i, &q) in order.iter().enumerate() {
        new_id[q as usize] = i as StateId;
    }
    let mut out = M::default();
    crate::utils::copy_symbols(fst, &mut out);
    let mut prov = Provenance::new(1, 0);
    out.reserve_states(order.len());
    for _ in order {
        out.add_state();
    }
    for (i, &q) in order.iter().enumerate() {
        let s = i as StateId;
        let mut finals = Vec::new();
        if let Some(w) = fst.final_weight(q) {
            out.set_final(s, w.clone());
            finals.push((0, q));
        }
        prov.push_state(&[q], &[], &mut finals);
        for (p, arc) in fst.arcs(q).enumerate() {
            let t = new_id[arc.nextstate as usize];
            if t == NO_STATE_ID {
                continue;
            }
            out.add_arc(s, Arc::new(arc.ilabel, arc.olabel, arc.weight, t));
            prov.push_arc(&mut [(
                0,
                WeightSource::Arc(ArcRef {
                    state: q,
                    position: p as u32,
                }),
            )]);
        }
    }
    if let Some(s) = fst.start() {
        if new_id[s as usize] != NO_STATE_ID {
            out.set_start(new_id[s as usize]);
        }
    }
    (out, prov)
}

/// Returns the machine restricted to states that are both accessible and
/// coaccessible, with its provenance.
///
/// Kept states keep their relative order. When the start state is not
/// coaccessible (the relation is empty) the result has no states and no
/// start state, as OpenFst's `Connect`.
///
/// # Semiring requirements
///
/// None.
///
/// # Complexity
///
/// $`O(V + E)`$ time and space.
///
/// # Errors
///
/// None at present.
pub fn connect_with_provenance<W, F, M>(fst: &F) -> Result<(M, Provenance)>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let acc = accessible(fst);
    let coacc = coaccessible(fst);
    let order: Vec<StateId> = fst
        .states()
        .filter(|&q| acc[q as usize] && coacc[q as usize])
        .collect();
    Ok(renumber(fst, &order))
}

/// Returns the machine restricted to states on some accepting path. See
/// [`connect_with_provenance`].
///
/// # Errors
///
/// None at present.
pub fn connect<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> { Ok(connect_with_provenance(fst)?.0) })();
    crate::utils::with_symbols(fst, result)
}

/// Strongly connected components of a machine's arc graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Components {
    /// For each state, its component. Components are numbered in a
    /// topological order of the condensation: every arc goes from a
    /// component to itself or to a component with a larger number.
    pub component: Vec<u32>,
    /// The number of components.
    pub num_components: usize,
}

impl Components {
    /// Returns the arcs of the condensation: the distinct pairs `(c, d)` with
    /// `c != d` such that some arc goes from a state of component `c` to a
    /// state of component `d`, sorted.
    pub fn condensation<W: Semiring, F: Fst<W>>(&self, fst: &F) -> Vec<(u32, u32)> {
        let mut edges = Vec::new();
        for q in fst.states() {
            let c = self.component[q as usize];
            for arc in fst.arcs(q) {
                let d = self.component[arc.nextstate as usize];
                if c != d {
                    edges.push((c, d));
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        edges
    }

    /// Returns, for each component, whether it has a cycle: more than one
    /// state, or one state with an arc to itself among `arcs`.
    fn cyclic_flags(&self, self_loops: &[bool]) -> Vec<bool> {
        let mut size = vec![0usize; self.num_components];
        for &c in &self.component {
            size[c as usize] += 1;
        }
        let mut cyclic: Vec<bool> = size.iter().map(|&n| n > 1).collect();
        for (q, &l) in self_loops.iter().enumerate() {
            if l {
                cyclic[self.component[q] as usize] = true;
            }
        }
        cyclic
    }
}

/// Tarjan's algorithm, iterative, over the arcs `keep` admits.
fn tarjan<W: Semiring, F: Fst<W>>(
    fst: &F,
    keep: impl Fn(&Arc<W>) -> bool,
) -> (Components, Vec<bool>) {
    let n = fst.num_states();
    let mut start = Vec::with_capacity(n + 1);
    let mut succ: Vec<StateId> = Vec::with_capacity(fst.num_arcs_total());
    start.push(0);
    for q in fst.states() {
        succ.extend(fst.arcs(q).filter(|a| keep(a)).map(|a| a.nextstate));
        start.push(succ.len());
    }
    let self_loops: Vec<bool> = (0..n)
        .map(|q| succ[start[q]..start[q + 1]].contains(&(q as StateId)))
        .collect();
    (components_of_graph(&start, &succ), self_loops)
}

/// Tarjan's algorithm, iterative, on a graph in flat arrays: the successors
/// of state `q` are `succ[start[q]..start[q + 1]]`, visited in that order,
/// and roots are taken in increasing order. Components are numbered in a
/// topological order of the condensation.
pub(crate) fn components_of_graph(start: &[usize], succ: &[StateId]) -> Components {
    let n = start.len() - 1;
    const UNSEEN: u32 = u32::MAX;
    let mut index = vec![UNSEEN; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<u32> = Vec::new();
    let mut comp = vec![0u32; n];
    let mut found = 0u32; // components found, in reverse topological order
    let mut next = 0u32;
    // the depth-first path: each state with the position of its next successor
    let mut call: Vec<(usize, usize)> = Vec::new();
    for root in 0..n {
        if index[root] != UNSEEN {
            continue;
        }
        call.push((root, start[root]));
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root as u32);
        on_stack[root] = true;
        while let Some(&mut (v, ref mut i)) = call.last_mut() {
            if *i < start[v + 1] {
                let w = succ[*i] as usize;
                *i += 1;
                if index[w] == UNSEEN {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w as u32);
                    on_stack[w] = true;
                    call.push((w, start[w]));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                call.pop();
                if let Some(&(u, _)) = call.last() {
                    low[u] = low[u].min(low[v]);
                }
                if low[v] == index[v] {
                    loop {
                        let w = stack.pop().expect("Tarjan stack holds the component") as usize;
                        on_stack[w] = false;
                        comp[w] = found;
                        if w == v {
                            break;
                        }
                    }
                    found += 1;
                }
            }
        }
    }
    // Tarjan finds components in reverse topological order; flip.
    for c in &mut comp {
        *c = found - 1 - *c;
    }
    Components {
        component: comp,
        num_components: found as usize,
    }
}

/// Returns the strongly connected components of a machine's arc graph,
/// numbered in a topological order of the condensation.
///
/// # Complexity
///
/// $`O(V + E)`$ time and space (Tarjan's algorithm, iterative).
///
/// # References
///
/// \[1\] Tarjan, R. 1972. Depth-first search and linear graph algorithms.
///     *SIAM J. Comput.* 1, 2 (June 1972), 146–160. <https://doi.org/10.1137/0201010>
pub fn components<W: Semiring, F: Fst<W>>(fst: &F) -> Components {
    tarjan(fst, |_| true).0
}

/// Returns the strongly connected components of `fst` together with, for
/// each component, whether it contains a cycle (more than one state, or a
/// state with an arc to itself).
///
/// # Complexity
///
/// $`O(V + E)`$ time and space.
pub fn components_with_cycles<W: Semiring, F: Fst<W>>(fst: &F) -> (Components, Vec<bool>) {
    tarjan(fst, |_| true)
}

/// Returns the condensation of `fst` as a weighted machine: one state per
/// strongly connected component (numbered as [`components`] numbers them, in
/// topological order), an arc `c -a:b/w-> d` for each label pair and pair of
/// distinct components `c != d`, with `w` the sum of the weights of the arcs
/// with those labels from a state of `c` to a state of `d`, and the final
/// weight of `c` the sum of the final weights of its states. The start state
/// is the start state's component. Arcs inside a component are dropped.
///
/// Arcs are sorted by source, input label, output label, and target.
///
/// # Complexity
///
/// $`O(V + E \log E)`$.
///
/// # Errors
///
/// None; the `Result` is kept for the 0.3.0 signature.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::condense;
///
/// // a two-state cycle 0 <-> 1, then 1 -> 2 (final): components {0, 1}, {2}
/// let mut f = VectorFst::<TropicalWeight>::new();
/// for _ in 0..3 {
///     f.add_state();
/// }
/// f.set_start(0);
/// f.set_final(2, TropicalWeight::one());
/// f.add_arc(0, Arc::new(1, 1, TropicalWeight::new(1.0), 1));
/// f.add_arc(1, Arc::new(2, 2, TropicalWeight::new(1.0), 0));
/// f.add_arc(1, Arc::new(3, 3, TropicalWeight::new(2.0), 2));
/// let c = condense(&f)?;
/// assert_eq!(c.num_states(), 2);
/// assert_eq!(c.num_arcs(0), 1);
/// # Ok::<(), arcweight::Error>(())
/// ```
pub fn condense<W: Semiring, F: Fst<W>>(fst: &F) -> Result<crate::fst::VectorFst<W>> {
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<crate::fst::VectorFst<W>> {
        use crate::fst::{MutableFst, VectorFst};
        let comps = components(fst);
        let mut out = VectorFst::<W>::new();
        for _ in 0..comps.num_components {
            out.add_state();
        }
        if let Some(s) = fst.start() {
            out.set_start(comps.component[s as usize] as StateId);
        }
        let mut finals: Vec<Option<W>> = vec![None; comps.num_components];
        let mut arcs: std::collections::BTreeMap<(u32, u32, u32, u32), W> = Default::default();
        for q in fst.states() {
            let c = comps.component[q as usize];
            if let Some(f) = fst.final_weight(q) {
                let e = &mut finals[c as usize];
                *e = Some(match e.take() {
                    Some(x) => x.plus(f),
                    None => f.clone(),
                });
            }
            for a in fst.arcs(q) {
                let d = comps.component[a.nextstate as usize];
                if c != d {
                    arcs.entry((c, a.ilabel, a.olabel, d))
                        .and_modify(|w| *w = w.plus(&a.weight))
                        .or_insert(a.weight);
                }
            }
        }
        for (c, f) in finals.into_iter().enumerate() {
            if let Some(f) = f {
                out.set_final(c as StateId, f);
            }
        }
        for ((c, il, ol, d), w) in arcs {
            out.add_arc(c as StateId, Arc::new(il, ol, w, d as StateId));
        }
        Ok(out)
    })();
    crate::utils::with_symbols(fst, result)
}

/// A set of tapes, for selecting arcs that are epsilon on all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpsilonTapes {
    /// Arcs whose input label is epsilon.
    Input,
    /// Arcs whose output label is epsilon.
    Output,
    /// Arcs whose input and output labels are both epsilon.
    Both,
}

/// Returns the strongly connected components of the subgraph of arcs that
/// are epsilon on `tapes`, numbered in a topological order of that
/// subgraph's condensation, together with, for each component, whether it
/// contains a cycle of such arcs.
///
/// # Complexity
///
/// $`O(V + E)`$ time and space.
pub fn epsilon_components<W: Semiring, F: Fst<W>>(
    fst: &F,
    tapes: EpsilonTapes,
) -> (Components, Vec<bool>) {
    let (c, loops) = tarjan(fst, |a| match tapes {
        EpsilonTapes::Input => a.ilabel == 0,
        EpsilonTapes::Output => a.olabel == 0,
        EpsilonTapes::Both => a.ilabel == 0 && a.olabel == 0,
    });
    let cyclic = c.cyclic_flags(&loops);
    (c, cyclic)
}

/// Returns the states of an acyclic machine in a topological order: every
/// arc goes from an earlier state to a later one. Among valid orders, it is
/// the one in which ties are broken by state number (Kahn's algorithm with
/// a min-heap), so the order is deterministic.
///
/// # Preconditions
///
/// The machine is acyclic (self-loops included). Checked; refused.
///
/// # Complexity
///
/// $`O(E + V \log V)`$ time, $`O(V + E)`$ space.
///
/// # Errors
///
/// Returns [`Error::Precondition`] naming a state on a cycle when the
/// machine is cyclic.
pub fn topological_order<W: Semiring, F: Fst<W>>(fst: &F) -> Result<Vec<StateId>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let n = fst.num_states();
    let mut indeg = vec![0usize; n];
    for q in fst.states() {
        for a in fst.arcs(q) {
            indeg[a.nextstate as usize] += 1;
        }
    }
    let mut heap: BinaryHeap<Reverse<StateId>> = (0..n as StateId)
        .filter(|&q| indeg[q as usize] == 0)
        .map(Reverse)
        .collect();
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(q)) = heap.pop() {
        order.push(q);
        for a in fst.arcs(q) {
            let t = a.nextstate as usize;
            indeg[t] -= 1;
            if indeg[t] == 0 {
                heap.push(Reverse(a.nextstate));
            }
        }
    }
    if order.len() < n {
        let q = (0..n)
            .find(|&q| indeg[q] > 0)
            .expect("a state with remaining in-degree");
        return Err(Error::Precondition {
            algorithm: "topological sort",
            message: format!("the machine is cyclic (state {q} lies on or after a cycle)"),
        });
    }
    Ok(order)
}

/// Returns an acyclic machine with its states renumbered in
/// [`topological_order`], with its provenance.
///
/// # Preconditions
///
/// As for [`topological_order`].
///
/// # Complexity
///
/// $`O(E + V \log V)`$ time, $`O(V + E)`$ space.
///
/// # Errors
///
/// Returns [`Error::Precondition`] when the machine is cyclic.
pub fn topsort_with_provenance<W, F, M>(fst: &F) -> Result<(M, Provenance)>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let order = topological_order(fst)?;
    Ok(renumber(fst, &order))
}

/// Returns an acyclic machine with its states renumbered in topological
/// order. See [`topsort_with_provenance`].
///
/// # Errors
///
/// Returns [`Error::Precondition`] when the machine is cyclic.
pub fn topsort<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> { Ok(topsort_with_provenance(fst)?.0) })();
    crate::utils::with_symbols(fst, result)
}
