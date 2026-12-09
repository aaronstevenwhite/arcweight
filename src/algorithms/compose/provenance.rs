//! Provenance of composed machines.

use super::source::ArcRef;
use crate::fst::StateId;
use crate::{Error, Result};

/// Where each state and arc of a composed machine came from.
///
/// A composition of $`n`$ leaf machines (two for a binary composition, more
/// for a nested one) records, for every output state, the tuple of leaf
/// states it pairs and the filter state of every composition node, and for
/// every output arc and every leaf, the leaf arcs it consumed (none when the
/// leaf did not advance). Arcs are numbered in state-major order: the arcs of
/// state 0 in order, then those of state 1, and so on, which is the order of
/// the machine's arc lists.
///
/// The weight of an output arc is the product of the weights of the leaf
/// arcs it lists (times any reweighting a filter applies, which
/// [`PushWeightsFilter`](super::PushWeightsFilter) does and no other filter
/// does), so a caller that holds the leaf weights elsewhere can recompute
/// the output weights from these indices.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Provenance {
    num_leaves: usize,
    num_states: usize,
    num_arcs: usize,
    state_leaves: Vec<StateId>,
    state_filters: Vec<u32>,
    arc_offsets: Vec<usize>,
    arc_refs: Vec<ArcRef>,
}

impl Provenance {
    pub(crate) fn new(num_leaves: usize) -> Self {
        Provenance {
            num_leaves,
            arc_offsets: vec![0],
            ..Default::default()
        }
    }

    pub(crate) fn push_state(&mut self, leaves: &[StateId], filters: &[u32]) {
        debug_assert_eq!(leaves.len(), self.num_leaves);
        debug_assert_eq!(filters.len(), self.num_leaves - 1);
        self.state_leaves.extend_from_slice(leaves);
        self.state_filters.extend_from_slice(filters);
        self.num_states += 1;
    }

    /// Adds one arc; `refs` holds `(leaf, arc)` pairs in any order.
    pub(crate) fn push_arc(&mut self, refs: &mut [(usize, ArcRef)]) {
        refs.sort_by_key(|&(leaf, r)| (leaf, r));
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

    /// Returns the number of states described.
    pub fn num_states(&self) -> usize {
        self.num_states
    }

    /// Returns the number of arcs described.
    pub fn num_arcs(&self) -> usize {
        self.num_arcs
    }

    /// Returns the leaf states that output state `state` pairs, one per leaf.
    pub fn leaf_states(&self, state: StateId) -> &[StateId] {
        let k = self.num_leaves;
        &self.state_leaves[state as usize * k..(state as usize + 1) * k]
    }

    /// Returns the filter-state indices of output state `state`, one per
    /// composition node (`num_leaves() - 1` entries). Filter states are
    /// numbered per composition node in order of first use, starting at 0
    /// for the start state's filter state.
    pub fn filter_states(&self, state: StateId) -> &[u32] {
        let k = self.num_leaves - 1;
        &self.state_filters[state as usize * k..(state as usize + 1) * k]
    }

    /// Returns the arcs of leaf `leaf` that output arc `arc` consumed; the
    /// slice is empty when that leaf did not advance.
    pub fn arc_sources(&self, arc: usize, leaf: usize) -> &[ArcRef] {
        let i = arc * self.num_leaves + leaf;
        &self.arc_refs[self.arc_offsets[i]..self.arc_offsets[i + 1]]
    }

    /// Returns the leaf states of all output states as one row-major array
    /// of `num_states() * num_leaves()` entries.
    pub fn state_leaves_flat(&self) -> &[StateId] {
        &self.state_leaves
    }

    /// Returns the filter-state indices of all output states as one
    /// row-major array of `num_states() * (num_leaves() - 1)` entries.
    pub fn state_filters_flat(&self) -> &[u32] {
        &self.state_filters
    }

    /// Returns the CSR offsets of the arc sources: the sources of arc `a`
    /// for leaf `l` are `arc_refs_flat()[o[a * n + l]..o[a * n + l + 1]]`
    /// with `n = num_leaves()`.
    pub fn arc_offsets_flat(&self) -> &[usize] {
        &self.arc_offsets
    }

    /// Returns the arc sources referenced by [`Self::arc_offsets_flat`].
    pub fn arc_refs_flat(&self) -> &[ArcRef] {
        &self.arc_refs
    }

    /// Returns, for every output arc, the global index of the single arc of
    /// leaf `leaf` it consumed, or `-1` when that leaf did not advance.
    ///
    /// `leaf_arc_offsets` is the prefix sum of the leaf machine's per-state
    /// arc counts in state order (length: number of leaf states plus one),
    /// so the global index of [`ArcRef`] `r` is
    /// `leaf_arc_offsets[r.state] + r.position`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when `leaf` is out of range, when
    /// an output arc consumed more than one arc of the leaf (use
    /// [`Self::arc_offsets_flat`] and [`Self::arc_refs_flat`] then), or when
    /// an arc reference lies outside `leaf_arc_offsets`.
    pub fn single_arc_ids(&self, leaf: usize, leaf_arc_offsets: &[u64]) -> Result<Vec<i64>> {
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
                [r] => {
                    let base = leaf_arc_offsets.get(r.state as usize).ok_or_else(|| {
                        Error::InvalidOperation(format!(
                            "arc offset table has no entry for leaf state {}",
                            r.state
                        ))
                    })?;
                    out.push((base + r.position as u64) as i64);
                }
                more => {
                    return Err(Error::InvalidOperation(format!(
                        "output arc {a} consumed {} arcs of leaf {leaf}; use the CSR form",
                        more.len()
                    )));
                }
            }
        }
        Ok(out)
    }
}
