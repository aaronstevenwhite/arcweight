//! Provenance of machines built from other machines.

use super::source::ArcRef;
use crate::fst::{NO_STATE_ID, StateId};
use crate::{Error, Result};

/// One factor of an output weight: a leaf arc's weight or a leaf state's
/// final weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WeightSource {
    /// The weight of a leaf arc.
    Arc(ArcRef),
    /// The final weight of a leaf state.
    Final(StateId),
}

/// Where each state, arc, and weight of a derived machine came from.
///
/// A derived machine is built from one or more *leaf* machines (the
/// operands, numbered from 0 in argument order; for a nested composition,
/// the leaves from left to right). The provenance records:
///
/// - for each output state and each leaf, the leaf state it stands for, or
///   [`NO_STATE_ID`] when it stands for none of that leaf's states (a state
///   the operation added);
/// - for each output state, the indices of the filter states of the
///   composition nodes that built it (none for operations other than
///   composition);
/// - for each output arc and each leaf, the list of [`WeightSource`]s from
///   that leaf whose product is the arc's weight, and for each output state
///   and leaf, the leaf arcs and leaf final weights whose product is the
///   state's final weight. The arcs are those a failure (phi) chain of a
///   composition passed on its way to a final state; without such a chain
///   the list of arcs is empty.
///
/// # Laws
///
/// Unless [`Self::is_reweighted`] is true, every output arc weight equals
/// the product, over leaves in order and sources in list order, of the
/// listed weights (one when no source is listed), and every output final
/// weight is the product, over leaves in order, of the leaf's listed final
/// arcs in order and then its listed final weights. Arcs are numbered in
/// state-major order: the arcs of state 0 in order, then those of state 1,
/// and so on. A composition arc lists no arc for a leaf that did not
/// advance, and one arc for a leaf that did, except that an arc matched
/// through a failure chain also lists the failure arcs before it.
///
/// The products are exact equalities, with the factors multiplied in one
/// canonical order: from left to right in the order just stated, each
/// factor times the product of those before it, starting from the first
/// (`((w1 ⊗ w2) ⊗ w3) ⊗ ...`). Composition forms its weights in this
/// order, through nested compositions and failure chains too. The order
/// matters where products are not associative in floating point (the log,
/// probability, and real semirings): another grouping of the same factors
/// can differ in the last bit, so a reader that recomputes a weight from its
/// sources multiplies them in this order to get the weight exactly. The
/// kernel test suite checks these laws for every operation that returns a
/// provenance.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Provenance {
    num_leaves: usize,
    num_nodes: usize,
    num_states: usize,
    num_arcs: usize,
    reweighted: bool,
    state_leaves: Vec<StateId>,
    state_filters: Vec<u32>,
    final_offsets: Vec<usize>,
    final_refs: Vec<StateId>,
    final_arc_offsets: Vec<usize>,
    final_arc_refs: Vec<ArcRef>,
    arc_offsets: Vec<usize>,
    arc_refs: Vec<WeightSource>,
}

impl Provenance {
    /// Creates an empty provenance over `num_leaves` leaves and `num_nodes`
    /// composition nodes.
    pub(crate) fn new(num_leaves: usize, num_nodes: usize) -> Self {
        Provenance {
            num_leaves,
            num_nodes,
            final_offsets: vec![0],
            final_arc_offsets: vec![0],
            arc_offsets: vec![0],
            ..Default::default()
        }
    }

    pub(crate) fn set_reweighted(&mut self, reweighted: bool) {
        self.reweighted = reweighted;
    }

    /// Adds one state. `leaves` has one entry per leaf; `finals` holds
    /// `(leaf, state)` final-weight factors.
    pub(crate) fn push_state(
        &mut self,
        leaves: &[StateId],
        filters: &[u32],
        finals: &mut [(usize, StateId)],
    ) {
        self.push_state_with_final_arcs(leaves, filters, finals, &mut []);
    }

    /// Adds one state whose final weight also has leaf arc factors:
    /// `final_arcs` holds `(leaf, arc)` pairs, kept in order within a leaf.
    pub(crate) fn push_state_with_final_arcs(
        &mut self,
        leaves: &[StateId],
        filters: &[u32],
        finals: &mut [(usize, StateId)],
        final_arcs: &mut [(usize, ArcRef)],
    ) {
        if !final_arcs.is_sorted_by_key(|&(leaf, _)| leaf) {
            final_arcs.sort_by_key(|&(leaf, _)| leaf);
        }
        let mut it = final_arcs.iter().peekable();
        for leaf in 0..self.num_leaves {
            while let Some(&&(l, r)) = it.peek() {
                if l != leaf {
                    break;
                }
                self.final_arc_refs.push(r);
                it.next();
            }
            self.final_arc_offsets.push(self.final_arc_refs.len());
        }
        debug_assert_eq!(leaves.len(), self.num_leaves);
        debug_assert_eq!(filters.len(), self.num_nodes);
        self.state_leaves.extend_from_slice(leaves);
        self.state_filters.extend_from_slice(filters);
        if !finals.is_sorted_by_key(|&(leaf, _)| leaf) {
            finals.sort_by_key(|&(leaf, _)| leaf);
        }
        let mut it = finals.iter().peekable();
        for leaf in 0..self.num_leaves {
            while let Some(&&(l, s)) = it.peek() {
                if l != leaf {
                    break;
                }
                self.final_refs.push(s);
                it.next();
            }
            self.final_offsets.push(self.final_refs.len());
        }
        self.num_states += 1;
    }

    /// Adds one arc; `refs` holds `(leaf, source)` pairs. The sort is
    /// stable, so sources of one leaf keep their order.
    pub(crate) fn push_arc(&mut self, refs: &mut [(usize, WeightSource)]) {
        if !refs.is_sorted_by_key(|&(leaf, _)| leaf) {
            refs.sort_by_key(|&(leaf, _)| leaf);
        }
        let mut it = refs.iter().peekable();
        for leaf in 0..self.num_leaves {
            while let Some(&&(l, r)) = it.peek() {
                if l != leaf {
                    break;
                }
                self.arc_refs.push(r);
                it.next();
            }
            self.arc_offsets.push(self.arc_refs.len());
        }
        self.num_arcs += 1;
    }

    /// Returns the number of leaf machines.
    pub fn num_leaves(&self) -> usize {
        self.num_leaves
    }

    /// Returns the number of composition nodes whose filter states each
    /// output state records.
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the number of states described.
    pub fn num_states(&self) -> usize {
        self.num_states
    }

    /// Returns the number of arcs described.
    pub fn num_arcs(&self) -> usize {
        self.num_arcs
    }

    /// Returns whether a filter reweighted the arcs and final weights, in
    /// which case the weight law of the [type documentation](Self) does not
    /// hold (see [`PushWeightsFilter`](super::PushWeightsFilter)).
    pub fn is_reweighted(&self) -> bool {
        self.reweighted
    }

    /// Returns the leaf states that output state `state` stands for, one per
    /// leaf, with [`NO_STATE_ID`] for a leaf it does not stand for.
    pub fn leaf_states(&self, state: StateId) -> &[StateId] {
        let k = self.num_leaves;
        &self.state_leaves[state as usize * k..(state as usize + 1) * k]
    }

    /// Returns the filter-state indices of output state `state`, one per
    /// composition node. Filter states are numbered per node in order of
    /// first use, starting at 0 for the start state's.
    pub fn filter_states(&self, state: StateId) -> &[u32] {
        let k = self.num_nodes;
        &self.state_filters[state as usize * k..(state as usize + 1) * k]
    }

    /// Returns the states of leaf `leaf` whose final weights are factors of
    /// output state `state`'s final weight.
    pub fn final_sources(&self, state: StateId, leaf: usize) -> &[StateId] {
        let i = state as usize * self.num_leaves + leaf;
        &self.final_refs[self.final_offsets[i]..self.final_offsets[i + 1]]
    }

    /// Returns the arcs of leaf `leaf` whose weights are factors of output
    /// state `state`'s final weight: the failure arcs passed on the way to a
    /// final leaf state, empty unless a failure matcher was used.
    pub fn final_arc_sources(&self, state: StateId, leaf: usize) -> &[ArcRef] {
        let i = state as usize * self.num_leaves + leaf;
        &self.final_arc_refs[self.final_arc_offsets[i]..self.final_arc_offsets[i + 1]]
    }

    /// Returns the weight factors from leaf `leaf` of output arc `arc`.
    pub fn arc_sources(&self, arc: usize, leaf: usize) -> &[WeightSource] {
        let i = arc * self.num_leaves + leaf;
        &self.arc_refs[self.arc_offsets[i]..self.arc_offsets[i + 1]]
    }

    /// Returns the leaf arcs (not final weights) among the weight factors
    /// from leaf `leaf` of output arc `arc`.
    pub fn arc_arcs(&self, arc: usize, leaf: usize) -> impl Iterator<Item = ArcRef> + '_ {
        self.arc_sources(arc, leaf).iter().filter_map(|s| match s {
            WeightSource::Arc(r) => Some(*r),
            WeightSource::Final(_) => None,
        })
    }

    /// Returns the provenance of a machine over itself: one leaf, no
    /// composition node; every state stands for itself, every arc's weight
    /// is its own, every final weight its own.
    ///
    /// `arc_counts[q]` is the number of arcs of state `q`.
    pub fn identity(arc_counts: &[usize], finals: &[bool]) -> Provenance {
        let mut p = Provenance::new(1, 0);
        let mut refs = Vec::with_capacity(1);
        let mut fin = Vec::with_capacity(1);
        for (q, (&n, &f)) in arc_counts.iter().zip(finals).enumerate() {
            let q = q as StateId;
            fin.clear();
            if f {
                fin.push((0, q));
            }
            p.push_state(&[q], &[], &mut fin);
            for position in 0..n {
                refs.clear();
                refs.push((
                    0,
                    WeightSource::Arc(ArcRef {
                        state: q,
                        position: position as u32,
                    }),
                ));
                p.push_arc(&mut refs);
            }
        }
        p
    }

    /// Returns the provenance of a machine built by an operation from
    /// machines that are themselves derived, over the leaves of all of them.
    ///
    /// `op` is the operation's provenance, whose leaves are its inputs;
    /// `inputs[i]` is the provenance of input `i` over its own leaves, and
    /// `input_arc_offsets[i]` the prefix sums of input `i`'s per-state arc
    /// counts (`S_i + 1` entries, as [`arc_offsets`](crate::interchange::arc_offsets)
    /// gives). The result's leaves are input 0's leaves, then input 1's, and
    /// so on; its composition nodes are the inputs' nodes in order, then
    /// `op`'s. Each output state stands for the leaf states its input states
    /// stand for ([`NO_STATE_ID`] for every leaf of an input it does not
    /// stand for; filter index `u32::MAX` for that input's nodes); each
    /// weight factor that `op` lists is replaced by the factors of the input
    /// arc or input final weight it names. So the product law of the
    /// [type documentation](Self) carries over.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when the number of inputs differs
    /// from `op`'s leaves or an arc offset table is too short.
    pub fn substitute(
        op: &Provenance,
        inputs: &[&Provenance],
        input_arc_offsets: &[&[usize]],
    ) -> Result<Provenance> {
        if inputs.len() != op.num_leaves || input_arc_offsets.len() != op.num_leaves {
            return Err(Error::InvalidOperation(format!(
                "an operation over {} inputs was given {} provenances and {} offset tables",
                op.num_leaves,
                inputs.len(),
                input_arc_offsets.len()
            )));
        }
        let leaf_base: Vec<usize> = inputs
            .iter()
            .scan(0, |acc, p| {
                let b = *acc;
                *acc += p.num_leaves;
                Some(b)
            })
            .collect();
        let num_leaves: usize = inputs.iter().map(|p| p.num_leaves).sum();
        let num_nodes: usize = inputs.iter().map(|p| p.num_nodes).sum::<usize>() + op.num_nodes;
        let mut out = Provenance::new(num_leaves, num_nodes);
        out.reweighted = op.reweighted || inputs.iter().any(|p| p.reweighted);
        let arc_index = |i: usize, r: &ArcRef| -> Result<usize> {
            input_arc_offsets[i]
                .get(r.state as usize)
                .map(|b| b + r.position as usize)
                .ok_or_else(|| {
                    Error::InvalidOperation(format!(
                        "arc offset table of input {i} has no entry for state {}",
                        r.state
                    ))
                })
        };
        let mut leaves = Vec::with_capacity(num_leaves);
        let mut filters = Vec::with_capacity(num_nodes);
        let mut finals = Vec::new();
        let mut final_arcs = Vec::new();
        for s in 0..op.num_states as StateId {
            leaves.clear();
            filters.clear();
            finals.clear();
            final_arcs.clear();
            for (i, p) in inputs.iter().enumerate() {
                let si = op.leaf_states(s)[i];
                if si == NO_STATE_ID {
                    leaves.extend(std::iter::repeat_n(NO_STATE_ID, p.num_leaves));
                    filters.extend(std::iter::repeat_n(u32::MAX, p.num_nodes));
                } else {
                    leaves.extend_from_slice(p.leaf_states(si));
                    filters.extend_from_slice(p.filter_states(si));
                }
                for r in op.final_arc_sources(s, i) {
                    let k = arc_index(i, r)?;
                    for l in 0..p.num_leaves {
                        for f in p.arc_sources(k, l) {
                            match f {
                                WeightSource::Arc(a) => final_arcs.push((leaf_base[i] + l, *a)),
                                WeightSource::Final(u) => finals.push((leaf_base[i] + l, *u)),
                            }
                        }
                    }
                }
                for &t in op.final_sources(s, i) {
                    for l in 0..p.num_leaves {
                        for &r in p.final_arc_sources(t, l) {
                            final_arcs.push((leaf_base[i] + l, r));
                        }
                        for &u in p.final_sources(t, l) {
                            finals.push((leaf_base[i] + l, u));
                        }
                    }
                }
            }
            filters.extend_from_slice(op.filter_states(s));
            out.push_state_with_final_arcs(&leaves, &filters, &mut finals, &mut final_arcs);
        }
        let mut refs = Vec::new();
        for a in 0..op.num_arcs {
            refs.clear();
            for (i, p) in inputs.iter().enumerate() {
                for src in op.arc_sources(a, i) {
                    match src {
                        WeightSource::Arc(r) => {
                            let k = arc_index(i, r)?;
                            for l in 0..p.num_leaves {
                                for &f in p.arc_sources(k, l) {
                                    refs.push((leaf_base[i] + l, f));
                                }
                            }
                        }
                        WeightSource::Final(t) => {
                            for l in 0..p.num_leaves {
                                for &u in p.final_sources(*t, l) {
                                    refs.push((leaf_base[i] + l, WeightSource::Final(u)));
                                }
                            }
                        }
                    }
                }
            }
            out.push_arc(&mut refs);
        }
        Ok(out)
    }

    /// Returns the provenance with its leaves reordered: leaf `k` of the
    /// result is leaf `order[k]` of `self`.
    ///
    /// # Panics
    ///
    /// Panics when `order` is not a permutation of the leaves.
    pub fn permute_leaves(&self, order: &[usize]) -> Provenance {
        let n = self.num_leaves;
        assert_eq!(order.len(), n, "a permutation of {n} leaves");
        let mut out = Provenance::new(n, self.num_nodes);
        out.reweighted = self.reweighted;
        let mut leaves = Vec::with_capacity(n);
        let mut finals = Vec::new();
        let mut final_arcs = Vec::new();
        for s in 0..self.num_states as StateId {
            leaves.clear();
            finals.clear();
            final_arcs.clear();
            for (k, &l) in order.iter().enumerate() {
                leaves.push(self.leaf_states(s)[l]);
                for &f in self.final_sources(s, l) {
                    finals.push((k, f));
                }
                for &r in self.final_arc_sources(s, l) {
                    final_arcs.push((k, r));
                }
            }
            out.push_state_with_final_arcs(
                &leaves,
                self.filter_states(s),
                &mut finals,
                &mut final_arcs,
            );
        }
        let mut refs = Vec::new();
        for a in 0..self.num_arcs {
            refs.clear();
            for (k, &l) in order.iter().enumerate() {
                for &r in self.arc_sources(a, l) {
                    refs.push((k, r));
                }
            }
            out.push_arc(&mut refs);
        }
        out
    }

    /// Merges leaf columns: old leaf `l` becomes new leaf `map[l]` (`map`
    /// onto `0..num`). Leaves merged into one must be exclusive: in every
    /// state at most one of them has a state; the merged column takes it,
    /// and the merged sources are the concatenation in old leaf order.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when two merged leaves both have a state
    /// in some state.
    pub(crate) fn merge_leaves(&self, map: &[usize], num: usize) -> Result<Provenance> {
        assert_eq!(map.len(), self.num_leaves, "one new leaf per leaf");
        let mut out = Provenance::new(num, self.num_nodes);
        out.reweighted = self.reweighted;
        let mut leaves = vec![NO_STATE_ID; num];
        let mut finals = Vec::new();
        let mut final_arcs = Vec::new();
        for s in 0..self.num_states as StateId {
            leaves.iter_mut().for_each(|x| *x = NO_STATE_ID);
            finals.clear();
            final_arcs.clear();
            for (l, &k) in map.iter().enumerate() {
                let q = self.leaf_states(s)[l];
                if q != NO_STATE_ID {
                    if leaves[k] != NO_STATE_ID {
                        return Err(Error::InvalidOperation(format!(
                            "merged provenance leaves are not exclusive in state {s}"
                        )));
                    }
                    leaves[k] = q;
                }
                for &f in self.final_sources(s, l) {
                    finals.push((k, f));
                }
                for &r in self.final_arc_sources(s, l) {
                    final_arcs.push((k, r));
                }
            }
            out.push_state_with_final_arcs(
                &leaves,
                self.filter_states(s),
                &mut finals,
                &mut final_arcs,
            );
        }
        let mut refs = Vec::new();
        for a in 0..self.num_arcs {
            refs.clear();
            for (l, &k) in map.iter().enumerate() {
                for &r in self.arc_sources(a, l) {
                    refs.push((k, r));
                }
            }
            out.push_arc(&mut refs);
        }
        Ok(out)
    }

    /// Returns the provenance as flat arrays with global arc indices.
    ///
    /// `leaf_arc_offsets[l]` is the prefix sum of leaf `l`'s per-state arc
    /// counts in state order (as
    /// [`MachineArrays::arc_offsets`](crate::interchange::MachineArrays)
    /// holds), so the global index of [`ArcRef`] `r` in leaf `l` is
    /// `leaf_arc_offsets[l][r.state] + r.position`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when `leaf_arc_offsets` does not
    /// have one table per leaf or a table lacks an entry the provenance
    /// refers to.
    pub fn to_arrays(&self, leaf_arc_offsets: &[&[i64]]) -> Result<ProvenanceArrays> {
        if leaf_arc_offsets.len() != self.num_leaves {
            return Err(Error::InvalidOperation(format!(
                "provenance has {} leaves but {} arc offset tables were given",
                self.num_leaves,
                leaf_arc_offsets.len()
            )));
        }
        let lookup = |leaf: usize, r: &ArcRef| -> Result<i64> {
            let base = leaf_arc_offsets[leaf]
                .get(r.state as usize)
                .ok_or_else(|| {
                    Error::InvalidOperation(format!(
                        "arc offset table of leaf {leaf} has no entry for state {}",
                        r.state
                    ))
                })?;
            Ok(base + r.position as i64)
        };
        let mut kinds = Vec::with_capacity(self.arc_refs.len());
        let mut indices = Vec::with_capacity(self.arc_refs.len());
        for arc in 0..self.num_arcs {
            for leaf in 0..self.num_leaves {
                for src in self.arc_sources(arc, leaf) {
                    match src {
                        WeightSource::Arc(r) => {
                            kinds.push(0);
                            indices.push(lookup(leaf, r)?);
                        }
                        WeightSource::Final(s) => {
                            kinds.push(1);
                            indices.push(*s as i64);
                        }
                    }
                }
            }
        }
        let mut final_arc_indices = Vec::with_capacity(self.final_arc_refs.len());
        for s in 0..self.num_states as StateId {
            for leaf in 0..self.num_leaves {
                for r in self.final_arc_sources(s, leaf) {
                    final_arc_indices.push(lookup(leaf, r)?);
                }
            }
        }
        let state = |s: &StateId| if *s == NO_STATE_ID { -1 } else { *s as i64 };
        Ok(ProvenanceArrays {
            schema_version: crate::interchange::SCHEMA_VERSION,
            num_leaves: self.num_leaves as i64,
            num_nodes: self.num_nodes as i64,
            num_states: self.num_states as i64,
            num_arcs: self.num_arcs as i64,
            reweighted: self.reweighted,
            state_leaves: self.state_leaves.iter().map(state).collect(),
            state_filters: self
                .state_filters
                .iter()
                .map(|&f| if f == u32::MAX { -1 } else { f as i64 })
                .collect(),
            final_offsets: self.final_offsets.iter().map(|&o| o as i64).collect(),
            final_states: self.final_refs.iter().map(state).collect(),
            final_arc_offsets: self.final_arc_offsets.iter().map(|&o| o as i64).collect(),
            final_arc_indices,
            arc_source_offsets: self.arc_offsets.iter().map(|&o| o as i64).collect(),
            arc_source_kinds: kinds,
            arc_source_indices: indices,
        })
    }

    /// Returns, for every output arc, the global index of the single arc of
    /// leaf `leaf` it followed, or `-1` when it has no source in that leaf.
    ///
    /// `leaf_arc_offsets` is as for one leaf of [`Self::to_arrays`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when `leaf` is out of range, when
    /// an output arc has more than one source in the leaf or a final-weight
    /// source (use [`Self::to_arrays`] then), or when an arc reference lies
    /// outside `leaf_arc_offsets`.
    pub fn single_arc_ids(&self, leaf: usize, leaf_arc_offsets: &[i64]) -> Result<Vec<i64>> {
        if leaf >= self.num_leaves {
            return Err(Error::InvalidOperation(format!(
                "leaf {leaf} out of range: the provenance has {} leaves",
                self.num_leaves
            )));
        }
        let mut out = Vec::with_capacity(self.num_arcs);
        for a in 0..self.num_arcs {
            match self.arc_sources(a, leaf) {
                [] => out.push(-1),
                [WeightSource::Arc(r)] => {
                    let base = leaf_arc_offsets.get(r.state as usize).ok_or_else(|| {
                        Error::InvalidOperation(format!(
                            "arc offset table has no entry for leaf state {}",
                            r.state
                        ))
                    })?;
                    out.push(base + r.position as i64);
                }
                more => {
                    return Err(Error::InvalidOperation(format!(
                        "output arc {a} has {} weight sources in leaf {leaf}, not one arc; \
                         use the CSR form",
                        more.len()
                    )));
                }
            }
        }
        Ok(out)
    }
}

/// A [`Provenance`] as flat arrays, in the interchange schema.
///
/// All integer arrays are `i64`, except `arc_source_kinds` (`u8`); `-1`
/// marks an absent state. With `n` leaves, `m` composition nodes, `S`
/// states, and `A` arcs:
///
/// | Field | Length | Content |
/// | --- | --- | --- |
/// | `state_leaves` | `S * n` | leaf state per output state, row-major |
/// | `state_filters` | `S * m` | filter-state index per composition node, row-major; `-1` when no state of that node is involved |
/// | `final_offsets` | `S * n + 1` | CSR offsets into `final_states`, row `s * n + l` |
/// | `final_states` | | leaf states whose final weights multiply into the output final weight |
/// | `final_arc_offsets` | `S * n + 1` | CSR offsets into `final_arc_indices`, row `s * n + l` |
/// | `final_arc_indices` | | global leaf arc indices whose weights also multiply into the output final weight (failure arcs; empty without a failure matcher) |
/// | `arc_source_offsets` | `A * n + 1` | CSR offsets into the two source arrays, row `a * n + l` |
/// | `arc_source_kinds` | | `0` for a leaf arc, `1` for a leaf final weight |
/// | `arc_source_indices` | | global leaf arc index (kind 0) or leaf state (kind 1) |
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvenanceArrays {
    /// The interchange schema version, [`SCHEMA_VERSION`](crate::interchange::SCHEMA_VERSION).
    pub schema_version: u32,
    /// The number of leaf machines `n`.
    pub num_leaves: i64,
    /// The number of composition nodes `m`.
    pub num_nodes: i64,
    /// The number of output states `S`.
    pub num_states: i64,
    /// The number of output arcs `A`.
    pub num_arcs: i64,
    /// Whether a filter reweighted the output (see [`Provenance::is_reweighted`]).
    pub reweighted: bool,
    /// Leaf state per output state and leaf, row-major; `-1` for none.
    pub state_leaves: Vec<i64>,
    /// Filter-state index per output state and composition node, row-major.
    pub state_filters: Vec<i64>,
    /// CSR offsets of the final-weight sources, row `s * n + l`.
    pub final_offsets: Vec<i64>,
    /// Leaf states whose final weights are factors of output final weights.
    pub final_states: Vec<i64>,
    /// CSR offsets of the final-weight arc sources, row `s * n + l`.
    pub final_arc_offsets: Vec<i64>,
    /// Global leaf arc indices whose weights are factors of output final
    /// weights, before the leaf final weights.
    pub final_arc_indices: Vec<i64>,
    /// CSR offsets of the arc weight sources, row `a * n + l`.
    pub arc_source_offsets: Vec<i64>,
    /// Kind of each arc weight source: `0` leaf arc, `1` leaf final weight.
    pub arc_source_kinds: Vec<u8>,
    /// Index of each arc weight source: global leaf arc index or leaf state.
    pub arc_source_indices: Vec<i64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(state: StateId, position: u32) -> ArcRef {
        ArcRef { state, position }
    }

    /// Two states over two leaves: state 1's final weight has the failure
    /// arcs (0, 1) and (2, 0) of leaf 1 before leaf 1's final state 3, and
    /// leaf 0's final state 1.
    fn with_final_arcs() -> Provenance {
        let mut p = Provenance::new(2, 1);
        p.push_state(&[0, 0], &[0], &mut []);
        p.push_state_with_final_arcs(
            &[1, 3],
            &[0],
            &mut [(1, 3), (0, 1)],
            &mut [(1, r(0, 1)), (1, r(2, 0))],
        );
        p.push_arc(&mut [
            (0, WeightSource::Arc(r(0, 0))),
            (1, WeightSource::Arc(r(0, 0))),
        ]);
        p
    }

    #[test]
    fn final_arc_sources_are_kept_per_state_and_leaf_in_order() {
        let p = with_final_arcs();
        assert!(p.final_arc_sources(0, 0).is_empty());
        assert!(p.final_arc_sources(0, 1).is_empty());
        assert!(p.final_arc_sources(1, 0).is_empty());
        assert_eq!(p.final_arc_sources(1, 1), &[r(0, 1), r(2, 0)]);
        assert_eq!(p.final_sources(1, 0), &[1]);
        assert_eq!(p.final_sources(1, 1), &[3]);
    }

    #[test]
    fn final_arc_sources_become_global_arc_indices() {
        let p = with_final_arcs();
        // Leaf 1 has arcs 0..2 at state 0, none at state 1, one at state 2.
        let a = p.to_arrays(&[&[0, 1, 1, 1], &[0, 2, 2, 3]]).unwrap();
        assert_eq!(a.final_arc_offsets, vec![0, 0, 0, 0, 2]);
        assert_eq!(a.final_arc_indices, vec![1, 2]);
        assert_eq!(a.final_offsets, vec![0, 0, 0, 1, 2]);
        assert_eq!(a.final_states, vec![1, 3]);
    }

    #[test]
    fn permuting_and_merging_leaves_carry_final_arcs() {
        let p = with_final_arcs();
        let q = p.permute_leaves(&[1, 0]);
        assert_eq!(q.final_arc_sources(1, 0), &[r(0, 1), r(2, 0)]);
        assert!(q.final_arc_sources(1, 1).is_empty());
        assert_eq!(q.final_sources(1, 0), &[3]);
        let m = q.permute_leaves(&[1, 0]);
        assert_eq!(m, p);
    }

    #[test]
    fn substitution_expands_final_arcs_through_the_inputs() {
        // The operation has one leaf whose final arc (0, 0) is, in the
        // input, an arc with sources: leaf arc (5, 2) and leaf final state 7.
        // Its final state 4 has, in the input, final arc (6, 1) and final
        // state 8.
        let mut op = Provenance::new(1, 0);
        op.push_state_with_final_arcs(&[0], &[], &mut [(0, 4)], &mut [(0, r(0, 0))]);
        let mut input = Provenance::new(1, 0);
        input.push_state(&[5], &[], &mut []);
        input.push_arc(&mut [(0, WeightSource::Arc(r(5, 2))), (0, WeightSource::Final(7))]);
        for _ in 1..4 {
            input.push_state(&[NO_STATE_ID], &[], &mut []);
        }
        input.push_state_with_final_arcs(&[9], &[], &mut [(0, 8)], &mut [(0, r(6, 1))]);
        let out = Provenance::substitute(&op, &[&input], &[&[0, 1, 1, 1, 1, 1]]).unwrap();
        assert_eq!(out.final_arc_sources(0, 0), &[r(5, 2), r(6, 1)]);
        assert_eq!(out.final_sources(0, 0), &[7, 8]);
    }
}
