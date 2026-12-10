//! Operands of composition: machines that expand one state at a time.

use crate::Result;
use crate::arc::Arc;
use crate::fst::{Fst, StateId};
use crate::semiring::Semiring;
use std::borrow::Cow;

/// A reference to one arc of a leaf machine: its source state and its
/// position in that state's arc list.
///
/// A leaf machine is an operand that is not itself a composition. The global
/// arc index used by the bulk exports is
/// `arc_offsets[state] + position`, where `arc_offsets` is the prefix sum
/// of the leaf machine's per-state arc counts in state order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ArcRef {
    /// The state the arc leaves.
    pub state: StateId,
    /// The arc's position in the state's arc list.
    pub position: u32,
}

/// A machine that composition can read state by state.
///
/// An arc source is either a leaf machine (any [`Fst`] wrapped in
/// [`Leaf`]) or an on-demand composition
/// ([`LazyCompose`](super::LazyCompose)), whose states are computed when
/// first read and may fail to compute, for example when a state budget is
/// exceeded. Every method is therefore fallible.
///
/// # Laws
///
/// - The answers for a state never change once given: `arcs(s)` returns the
///   same arcs in the same order on every call, and so do `final_weight`
///   and the provenance methods.
/// - `num_leaves` is fixed for the lifetime of the source, and
///   `leaf_states` and `arc_leaves` report exactly that many leaves, in
///   operand order from left to right.
pub trait ArcSource<W: Semiring> {
    /// Returns the start state, or `None` for a machine with no states.
    fn start(&self) -> Result<Option<StateId>>;

    /// Returns the final weight of `state`, or `None` when it is not final.
    fn final_weight(&self, state: StateId) -> Result<Option<W>>;

    /// Returns the arcs leaving `state`, in a fixed order.
    fn arcs(&self, state: StateId) -> Result<Cow<'_, [Arc<W>]>>;

    /// Returns the number of leaf machines this source is built from.
    fn num_leaves(&self) -> usize;

    /// Appends the leaf states that `state` stands for, one per leaf.
    fn leaf_states(&self, state: StateId, out: &mut Vec<StateId>) -> Result<()>;

    /// Appends the filter-state indices that `state` carries, one per
    /// composition node inside this source (`num_leaves() - 1` entries), in
    /// the order of a post-order walk of the composition tree.
    fn filter_states(&self, state: StateId, out: &mut Vec<u32>) -> Result<()>;

    /// Calls `visit(leaf, state)` for every leaf state whose final weight is
    /// a factor of `state`'s final weight; nothing when `state` is not final.
    fn final_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, StateId)) -> Result<()>;

    /// Calls `visit(leaf, arc)` for every leaf arc whose weight is a factor
    /// of `state`'s final weight: the failure arcs a composition with a phi
    /// label followed to a final state. Nothing when `state` is not final,
    /// and nothing for a source with no such composition inside it.
    fn final_arc_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, ArcRef)) -> Result<()>;

    /// Calls `visit(leaf, arc)` for every leaf arc that the arc at
    /// `position` of `state` consumed. A leaf that did not advance is not
    /// visited.
    fn arc_leaves(
        &self,
        state: StateId,
        position: u32,
        visit: &mut dyn FnMut(usize, ArcRef),
    ) -> Result<()>;

    /// Returns whether this source is an acceptor (every arc has equal input
    /// and output labels), when that is known without expanding on-demand
    /// states; `None` when it is not.
    ///
    /// The default is `None`. A [`Leaf`] answers from its machine's
    /// properties ([`Fst::properties`]), which a stored machine computes
    /// and an on-demand machine declares, and a composition from its
    /// operands. [`RewriteMode::Auto`](super::RewriteMode::Auto) decides
    /// from this answer.
    ///
    /// # Errors
    ///
    /// None for the sources of this crate.
    fn known_acceptor(&self) -> Result<Option<bool>> {
        Ok(None)
    }

    /// Returns the weight of arc `r` of leaf `leaf`: a factor
    /// [`arc_leaves`](Self::arc_leaves) or
    /// [`final_arc_leaves`](Self::final_arc_leaves) reported.
    ///
    /// The default serves a source that is its own single leaf: the weight
    /// of its own arc.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when the
    /// leaf or the arc does not exist, and the errors of
    /// [`arcs`](Self::arcs).
    fn leaf_arc_weight(&self, leaf: usize, r: ArcRef) -> Result<W> {
        if leaf != 0 || self.num_leaves() != 1 {
            return Err(crate::Error::InvalidOperation(format!(
                "a source of {} leaves has no leaf {leaf} of its own",
                self.num_leaves()
            )));
        }
        self.arcs(r.state)?
            .get(r.position as usize)
            .map(|a| a.weight.clone())
            .ok_or_else(|| {
                crate::Error::InvalidOperation(format!(
                    "state {} has no arc {}",
                    r.state, r.position
                ))
            })
    }

    /// Returns the final weight of state `state` of leaf `leaf`: a factor
    /// [`final_leaves`](Self::final_leaves) reported.
    ///
    /// The default serves a source that is its own single leaf: its own
    /// final weight.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when the
    /// leaf does not exist or the state is not final, and the errors of
    /// [`final_weight`](Self::final_weight).
    fn leaf_final_weight(&self, leaf: usize, state: StateId) -> Result<W> {
        if leaf != 0 || self.num_leaves() != 1 {
            return Err(crate::Error::InvalidOperation(format!(
                "a source of {} leaves has no leaf {leaf} of its own",
                self.num_leaves()
            )));
        }
        self.final_weight(state)?
            .ok_or_else(|| crate::Error::InvalidOperation(format!("state {state} is not final")))
    }

    /// Returns the states created and moves examined by every composition
    /// inside this source so far; zero for a leaf.
    fn stats(&self) -> super::ComposeStats {
        super::ComposeStats::default()
    }

    /// Returns the input symbol table (tape 0), if any; `None` by default.
    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        None
    }

    /// Returns the output symbol table (tape 1), if any; `None` by default.
    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        None
    }
}

/// A leaf machine: any [`Fst`] read as an [`ArcSource`], borrowing the
/// arcs of a machine that stores them as a slice ([`Fst::stored_arcs`])
/// and collecting them from [`Fst::arcs`] otherwise.
#[derive(Debug, Clone, Copy)]
pub struct Leaf<'a, F>(pub &'a F);

impl<W: Semiring, F: Fst<W>> ArcSource<W> for Leaf<'_, F> {
    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.0.input_symbols()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.0.output_symbols()
    }

    fn start(&self) -> Result<Option<StateId>> {
        Ok(self.0.start())
    }

    fn final_weight(&self, state: StateId) -> Result<Option<W>> {
        Ok(self.0.final_weight(state).cloned())
    }

    fn arcs(&self, state: StateId) -> Result<Cow<'_, [Arc<W>]>> {
        // the stored slice when the machine keeps one, else the arcs
        // collected from its iterator (computed, packed or columnar storage)
        Ok(match self.0.stored_arcs(state) {
            Some(arcs) => Cow::Borrowed(arcs),
            None => Cow::Owned(self.0.arcs(state).collect()),
        })
    }

    fn num_leaves(&self) -> usize {
        1
    }

    fn known_acceptor(&self) -> Result<Option<bool>> {
        let p = self.0.properties();
        let flag = crate::properties::PropertyFlags::ACCEPTOR;
        Ok(p.known.contains(flag).then(|| p.properties.contains(flag)))
    }

    fn leaf_states(&self, state: StateId, out: &mut Vec<StateId>) -> Result<()> {
        out.push(state);
        Ok(())
    }

    fn filter_states(&self, _state: StateId, _out: &mut Vec<u32>) -> Result<()> {
        Ok(())
    }

    fn final_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, StateId)) -> Result<()> {
        if self.0.final_weight(state).is_some() {
            visit(0, state);
        }
        Ok(())
    }

    fn final_arc_leaves(
        &self,
        _state: StateId,
        _visit: &mut dyn FnMut(usize, ArcRef),
    ) -> Result<()> {
        // A leaf's final weight is its own.
        Ok(())
    }

    fn arc_leaves(
        &self,
        state: StateId,
        position: u32,
        visit: &mut dyn FnMut(usize, ArcRef),
    ) -> Result<()> {
        visit(0, ArcRef { state, position });
        Ok(())
    }
}

/// Returns the states reachable from the start state, in breadth-first
/// order.
pub(crate) fn reachable_states<W: Semiring, S: ArcSource<W>>(source: &S) -> Result<Vec<StateId>> {
    let Some(start) = source.start()? else {
        return Ok(Vec::new());
    };
    let mut seen = rustc_hash::FxHashSet::default();
    let mut order = vec![start];
    seen.insert(start);
    let mut i = 0;
    while i < order.len() {
        let s = order[i];
        i += 1;
        for arc in source.arcs(s)?.iter() {
            if seen.insert(arc.nextstate) {
                order.push(arc.nextstate);
            }
        }
    }
    Ok(order)
}

impl<W: Semiring, S: ArcSource<W> + ?Sized> ArcSource<W> for Box<S> {
    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        (**self).input_symbols()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        (**self).output_symbols()
    }

    fn start(&self) -> Result<Option<StateId>> {
        (**self).start()
    }

    fn final_weight(&self, state: StateId) -> Result<Option<W>> {
        (**self).final_weight(state)
    }

    fn arcs(&self, state: StateId) -> Result<Cow<'_, [Arc<W>]>> {
        (**self).arcs(state)
    }

    fn num_leaves(&self) -> usize {
        (**self).num_leaves()
    }

    fn known_acceptor(&self) -> Result<Option<bool>> {
        (**self).known_acceptor()
    }

    fn leaf_states(&self, state: StateId, out: &mut Vec<StateId>) -> Result<()> {
        (**self).leaf_states(state, out)
    }

    fn filter_states(&self, state: StateId, out: &mut Vec<u32>) -> Result<()> {
        (**self).filter_states(state, out)
    }

    fn final_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, StateId)) -> Result<()> {
        (**self).final_leaves(state, visit)
    }

    fn final_arc_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, ArcRef)) -> Result<()> {
        (**self).final_arc_leaves(state, visit)
    }

    fn arc_leaves(
        &self,
        state: StateId,
        position: u32,
        visit: &mut dyn FnMut(usize, ArcRef),
    ) -> Result<()> {
        (**self).arc_leaves(state, position, visit)
    }

    fn leaf_arc_weight(&self, leaf: usize, r: ArcRef) -> Result<W> {
        (**self).leaf_arc_weight(leaf, r)
    }

    fn leaf_final_weight(&self, leaf: usize, state: StateId) -> Result<W> {
        (**self).leaf_final_weight(leaf, state)
    }
    fn stats(&self) -> super::ComposeStats {
        (**self).stats()
    }
}

/// A borrowed source reads as the source itself, so one on-demand machine
/// can be an operand of several compositions.
impl<W: Semiring, S: ArcSource<W> + ?Sized> ArcSource<W> for &S {
    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        (**self).input_symbols()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        (**self).output_symbols()
    }

    fn start(&self) -> Result<Option<StateId>> {
        (**self).start()
    }

    fn final_weight(&self, state: StateId) -> Result<Option<W>> {
        (**self).final_weight(state)
    }

    fn arcs(&self, state: StateId) -> Result<Cow<'_, [Arc<W>]>> {
        (**self).arcs(state)
    }

    fn num_leaves(&self) -> usize {
        (**self).num_leaves()
    }

    fn known_acceptor(&self) -> Result<Option<bool>> {
        (**self).known_acceptor()
    }

    fn leaf_states(&self, state: StateId, out: &mut Vec<StateId>) -> Result<()> {
        (**self).leaf_states(state, out)
    }

    fn filter_states(&self, state: StateId, out: &mut Vec<u32>) -> Result<()> {
        (**self).filter_states(state, out)
    }

    fn final_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, StateId)) -> Result<()> {
        (**self).final_leaves(state, visit)
    }

    fn final_arc_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, ArcRef)) -> Result<()> {
        (**self).final_arc_leaves(state, visit)
    }

    fn arc_leaves(
        &self,
        state: StateId,
        position: u32,
        visit: &mut dyn FnMut(usize, ArcRef),
    ) -> Result<()> {
        (**self).arc_leaves(state, position, visit)
    }

    fn leaf_arc_weight(&self, leaf: usize, r: ArcRef) -> Result<W> {
        (**self).leaf_arc_weight(leaf, r)
    }

    fn leaf_final_weight(&self, leaf: usize, state: StateId) -> Result<W> {
        (**self).leaf_final_weight(leaf, state)
    }

    fn stats(&self) -> super::ComposeStats {
        (**self).stats()
    }
}
