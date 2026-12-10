//! Composition filters.
//!
//! A composition filter decides which moves of the product construction
//! become arcs of the composed machine. From a composed state
//! $`(q_1, q_2, f)`$, where $`f`$ is the filter state, three kinds of
//! [`Move`] exist:
//!
//! - [`Move::Match`]: an arc of the left machine and an arc of the right
//!   machine advance together, the left arc's output label equal to the
//!   right arc's input label (both may be epsilon);
//! - [`Move::Left`]: the left machine follows an arc whose output label is
//!   epsilon while the right machine stays;
//! - [`Move::Right`]: the right machine follows an arc whose input label is
//!   epsilon while the left machine stays.
//!
//! A label-pushing filter ([`PushLabelsFilter`](super::lookahead::PushLabelsFilter))
//! adds two more: [`Move::Push`], a left epsilon move that reads the right
//! machine's next arc early, and [`Move::Release`], the later left arc whose
//! output label that read consumed. Composition offers them only to a filter
//! that asks for them through [`ComposeFilter::push_label`] and
//! [`ComposeFilter::pending_label`].
//!
//! Without a filter, a pair of paths whose shared-tape epsilons are
//! interleaved in several ways yields several composed paths, which
//! multiplies path sums in a semiring that is not idempotent. A filter that
//! admits exactly one interleaving per pair of paths makes composition
//! exact: the weight of a string pair in the composed machine is the
//! relational composition of the operands' weights.
//!
//! | Filter | Interleaving admitted | Filter states |
//! | --- | --- | --- |
//! | [`SequenceFilter`] | left epsilons, then right epsilons | 2 |
//! | [`AltSequenceFilter`] | right epsilons, then left epsilons | 2 |
//! | [`MatchFilter`] | epsilon pairs advance together when they can | 3 |
//! | [`TrivialFilter`] | every move (exact only without shared epsilons on one side) | 1 |
//! | [`NullFilter`] | matches only: epsilon is an ordinary symbol | 1 |
//!
//! The lookahead, weight-pushing and label-pushing filters in
//! [`super::lookahead`] wrap any of these.
//!
//! # References
//!
//! \[1\] Mohri, M., Pereira, F., and Riley, M. 2002. Weighted finite-state
//!     transducers in speech recognition. *Computer Speech & Language* 16, 1,
//!     69–88. <https://doi.org/10.1006/csla.2001.0184>
//!
//! \[2\] Allauzen, C., Riley, M., and Schalkwyk, J. 2009. A generalized
//!     composition algorithm for weighted finite-state transducers. In
//!     *Proceedings of Interspeech 2009* (Brighton, UK, September 2009).
//!     ISCA, 1203–1206. <https://doi.org/10.21437/Interspeech.2009-348>

use super::source::ArcSource;
use crate::arc::Arc;
use crate::fst::{Label, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};
use std::fmt::Debug;
use std::hash::Hash;

/// One candidate move of the product construction.
#[derive(Debug, Clone, Copy)]
pub enum Move<'a, W: Semiring> {
    /// Both machines advance: `left.olabel == right.ilabel`.
    Match {
        /// The left machine's arc.
        left: &'a Arc<W>,
        /// The right machine's arc.
        right: &'a Arc<W>,
    },
    /// The left machine follows an output-epsilon arc; the right stays.
    Left(&'a Arc<W>),
    /// The right machine follows an input-epsilon arc; the left stays.
    Right(&'a Arc<W>),
    /// The left machine follows an output-epsilon arc and the right machine
    /// follows an arc whose input label is the label the left machine must
    /// output next, read ahead of time. The composed arc has the left arc's
    /// input label and the right arc's output label.
    Push {
        /// The left machine's arc, with output epsilon.
        left: &'a Arc<W>,
        /// The right machine's arc, whose input label is pushed.
        right: &'a Arc<W>,
    },
    /// The left machine follows the arc whose output label was pushed and
    /// read earlier; the right stays. The composed arc has output epsilon.
    Release(&'a Arc<W>),
}

/// What a filter may know about the composed state being expanded.
#[derive(Debug, Clone, Copy)]
pub struct StateView<'a, W: Semiring> {
    /// The left machine's state.
    pub left_state: StateId,
    /// The right machine's state.
    pub right_state: StateId,
    /// The arcs leaving the left machine's state.
    pub left_arcs: &'a [Arc<W>],
    /// The arcs leaving the right machine's state.
    pub right_arcs: &'a [Arc<W>],
    /// The left machine's final weight at its state.
    pub left_final: Option<&'a W>,
    /// The right machine's final weight at its state.
    pub right_final: Option<&'a W>,
}

/// A composition filter.
///
/// Composition calls [`prepare`](Self::prepare) once with both operands,
/// then, for each composed state, [`set_state`](Self::set_state) followed by
/// [`filter_move`](Self::filter_move) for every candidate move and
/// [`filter_final`](Self::filter_final) when both component states are
/// final. [`Move::Push`] and [`Move::Release`] are offered only after
/// [`push_label`](Self::push_label) or [`pending_label`](Self::pending_label)
/// returns a label for the current state; a filter that keeps the defaults
/// never sees them.
///
/// # Laws
///
/// A filter is *exact* when, for every pair of accepting paths of the left
/// and right machines whose shared-tape strings agree, it admits exactly
/// one composed path, and that path's weight (after any reweighting by the
/// filter, telescoped along the path) equals the product of the two path
/// weights. Every filter in this crate is exact on all inputs it accepts,
/// except [`NullFilter`], which defines a different operation (epsilon on
/// the shared tape is an ordinary symbol). The kernel test suite checks
/// exactness against an enumeration oracle.
pub trait ComposeFilter<W: Semiring> {
    /// The filter state carried in each composed state.
    type State: Clone + Eq + Hash + Debug;

    /// Inspects the operands once before expansion and refuses them if a
    /// precondition of the filter fails.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Precondition`] when the operands violate a
    /// precondition of the filter.
    fn prepare<A: ArcSource<W>, B: ArcSource<W>>(&mut self, left: &A, right: &B) -> Result<()> {
        let _ = (left, right);
        Ok(())
    }

    /// Returns the filter state of the start state.
    fn start(&self) -> Self::State;

    /// Sets the composed state whose moves are filtered next.
    fn set_state(&mut self, view: &StateView<'_, W>, state: &Self::State);

    /// Returns the next filter state for `mv`, or `None` to reject it. The
    /// filter may rewrite `weight`, which on entry is the product of the
    /// weights of the arcs that advance.
    fn filter_move(&mut self, mv: &Move<'_, W>, weight: &mut W) -> Option<Self::State>;

    /// Rewrites the final weight of the current composed state, which on
    /// entry is the product of the two component final weights.
    fn filter_final(&self, weight: &mut W) {
        let _ = weight;
    }

    /// Returns whether the filter rewrites weights, so that a composed weight
    /// is no longer the product of the operand weights it combines.
    fn reweights(&self) -> bool {
        false
    }

    /// Returns the label pushed by the left move along `left`, an arc of the
    /// current left state with output epsilon, if the filter pushes one.
    /// Composition then also offers [`Move::Push`] with every right arc of
    /// the current state whose input label is that label. The default
    /// pushes nothing.
    fn push_label(&self, left: &Arc<W>) -> Option<Label> {
        let _ = left;
        None
    }

    /// Returns the label the current composed state owes: pushed and read
    /// by the right machine, not yet output by the left one. Composition
    /// then also offers [`Move::Release`] for every left arc with that
    /// output label. The default owes nothing.
    fn pending_label(&self) -> Option<Label> {
        None
    }

    /// Returns whether the filter stays exact when one operand carries
    /// special (sigma, rho, or phi) arcs, whose labels stand for other
    /// labels. A filter that reads the operands' labels ahead of the
    /// matcher returns `false`, and composition with a special label then
    /// refuses it. The default is `true`.
    fn admits_special_matching(&self) -> bool {
        true
    }
}

/// What one operand state offers on the shared tape, as far as an
/// [`EpsilonFilter`] reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EpsilonSummary {
    /// Some arc has epsilon on the shared tape.
    pub epsilons: bool,
    /// Every arc has epsilon on the shared tape and the state is not final
    /// (so every accepting continuation starts with an epsilon move).
    pub only_epsilons: bool,
}

impl EpsilonSummary {
    /// Returns the summary of a left operand state: its arcs `arcs`, read
    /// on their output labels, and whether it is final.
    pub fn of_left<W: Semiring>(arcs: &[Arc<W>], is_final: bool) -> Self {
        Self::of(arcs.iter().map(|a| a.olabel), is_final)
    }

    /// Returns the summary of a right operand state: its arcs `arcs`, read
    /// on their input labels, and whether it is final.
    pub fn of_right<W: Semiring>(arcs: &[Arc<W>], is_final: bool) -> Self {
        Self::of(arcs.iter().map(|a| a.ilabel), is_final)
    }

    fn of(labels: impl Iterator<Item = Label>, is_final: bool) -> Self {
        let (mut epsilons, mut all) = (false, true);
        for l in labels {
            epsilons |= l == 0;
            all &= l == 0;
        }
        EpsilonSummary {
            epsilons,
            only_epsilons: all && !is_final,
        }
    }
}

/// The kind of a move, which is all an [`EpsilonFilter`] reads of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveKind {
    /// [`Move::Left`].
    Left,
    /// [`Move::Right`].
    Right,
    /// [`Move::Match`], on the shared-tape label epsilon or not.
    Match {
        /// Whether the matched label is epsilon.
        epsilon: bool,
    },
}

impl MoveKind {
    /// Returns the kind of `mv`, or `None` for [`Move::Push`] and
    /// [`Move::Release`], which no epsilon filter admits.
    pub fn of<W: Semiring>(mv: &Move<'_, W>) -> Option<Self> {
        match mv {
            Move::Left(_) => Some(MoveKind::Left),
            Move::Right(_) => Some(MoveKind::Right),
            Move::Match { left, .. } => Some(MoveKind::Match {
                epsilon: left.olabel == 0,
            }),
            Move::Push { .. } | Move::Release(_) => None,
        }
    }
}

/// A filter whose decisions at a composed state depend only on the
/// [`EpsilonSummary`] of each operand state, its own state, and the
/// [`MoveKind`] of each move: [`SequenceFilter`], [`AltSequenceFilter`],
/// and [`MatchFilter`].
///
/// Such a filter needs no operand arcs, only whether they include shared
/// epsilons, which lets [three-way composition](super::ThreeWayCompose)
/// filter the moves of the left and middle machines without forming the
/// arcs of their composition that the right machine cannot read.
///
/// # Laws
///
/// The filter's [`ComposeFilter`] implementation agrees with this one:
/// [`set_state`](ComposeFilter::set_state) is
/// [`set_summaries`](Self::set_summaries) with the summaries of the view's
/// operand states, [`filter_move`](ComposeFilter::filter_move) is
/// [`admit`](Self::admit) of the move's kind and does not rewrite the
/// weight, and [`Move::Push`] and [`Move::Release`] are rejected.
pub trait EpsilonFilter: Debug {
    /// The filter state carried in each composed state.
    type State: Clone + Eq + Hash + Debug;

    /// Whether [`set_summaries`](Self::set_summaries) reads the left
    /// summary; a caller may pass the default summary when not.
    const READS_LEFT: bool;

    /// Whether [`set_summaries`](Self::set_summaries) reads the right
    /// summary; a caller may pass the default summary when not.
    const READS_RIGHT: bool;

    /// Returns the filter state of the start state.
    fn initial(&self) -> Self::State;

    /// Sets the composed state whose moves are admitted next: the summaries
    /// of its left and right operand states and its filter state.
    fn set_summaries(&mut self, left: EpsilonSummary, right: EpsilonSummary, state: &Self::State);

    /// Returns the next filter state for a move of kind `kind`, or `None` to
    /// reject it.
    fn admit(&self, kind: MoveKind) -> Option<Self::State>;
}

/// [`ComposeFilter::set_state`] for an [`EpsilonFilter`]: the summaries it
/// reads, taken from `view`.
fn set_epsilon_state<W: Semiring, E: EpsilonFilter>(
    filter: &mut E,
    view: &StateView<'_, W>,
    state: &E::State,
) {
    let left = if E::READS_LEFT {
        EpsilonSummary::of_left(view.left_arcs, view.left_final.is_some())
    } else {
        EpsilonSummary::default()
    };
    let right = if E::READS_RIGHT {
        EpsilonSummary::of_right(view.right_arcs, view.right_final.is_some())
    } else {
        EpsilonSummary::default()
    };
    filter.set_summaries(left, right, state);
}

/// The epsilon-sequencing filter, the default.
///
/// Within each block of shared-tape epsilon moves, the left machine's moves
/// come first and the right machine's moves after them; an epsilon-epsilon
/// match (both advancing) is rejected, because the same pair of moves is
/// reached by a left move followed by a right move. Filter state 0 admits
/// either kind of epsilon move and state 1 (entered by a right move) admits
/// only right moves and matches.
///
/// Two refinements of OpenFst's `SequenceComposeFilter` are kept because
/// they remove states without removing paths: a right move does not enter
/// state 1 when the left state has no output-epsilon arcs, and a right move
/// is rejected when every arc of the left state has an output epsilon and
/// the left state is not final (any accepting continuation must take a left
/// move first, which state 1 would forbid).
#[derive(Debug, Clone, Copy, Default)]
pub struct SequenceFilter {
    all_eps: bool,
    no_eps: bool,
    state: u8,
}

impl EpsilonFilter for SequenceFilter {
    type State = u8;
    const READS_LEFT: bool = true;
    const READS_RIGHT: bool = false;

    fn initial(&self) -> u8 {
        0
    }

    fn set_summaries(&mut self, left: EpsilonSummary, _right: EpsilonSummary, state: &u8) {
        self.all_eps = left.only_epsilons;
        self.no_eps = !left.epsilons;
        self.state = *state;
    }

    fn admit(&self, kind: MoveKind) -> Option<u8> {
        match kind {
            MoveKind::Right => {
                if self.all_eps {
                    None
                } else if self.no_eps {
                    Some(0)
                } else {
                    Some(1)
                }
            }
            MoveKind::Left => (self.state == 0).then_some(0),
            MoveKind::Match { epsilon } => (!epsilon).then_some(0),
        }
    }
}

impl<W: Semiring> ComposeFilter<W> for SequenceFilter {
    type State = u8;

    fn start(&self) -> u8 {
        self.initial()
    }

    fn set_state(&mut self, view: &StateView<'_, W>, state: &u8) {
        set_epsilon_state(self, view, state);
    }

    fn filter_move(&mut self, mv: &Move<'_, W>, _weight: &mut W) -> Option<u8> {
        MoveKind::of(mv).and_then(|k| self.admit(k))
    }
}

/// The alternative epsilon-sequencing filter: the mirror image of
/// [`SequenceFilter`], with the right machine's epsilon moves first.
#[derive(Debug, Clone, Copy, Default)]
pub struct AltSequenceFilter {
    all_eps: bool,
    no_eps: bool,
    state: u8,
}

impl EpsilonFilter for AltSequenceFilter {
    type State = u8;
    const READS_LEFT: bool = false;
    const READS_RIGHT: bool = true;

    fn initial(&self) -> u8 {
        0
    }

    fn set_summaries(&mut self, _left: EpsilonSummary, right: EpsilonSummary, state: &u8) {
        self.all_eps = right.only_epsilons;
        self.no_eps = !right.epsilons;
        self.state = *state;
    }

    fn admit(&self, kind: MoveKind) -> Option<u8> {
        match kind {
            MoveKind::Left => {
                if self.all_eps {
                    None
                } else if self.no_eps {
                    Some(0)
                } else {
                    Some(1)
                }
            }
            MoveKind::Right => (self.state == 0).then_some(0),
            MoveKind::Match { epsilon } => (!epsilon).then_some(0),
        }
    }
}

impl<W: Semiring> ComposeFilter<W> for AltSequenceFilter {
    type State = u8;

    fn start(&self) -> u8 {
        self.initial()
    }

    fn set_state(&mut self, view: &StateView<'_, W>, state: &u8) {
        set_epsilon_state(self, view, state);
    }

    fn filter_move(&mut self, mv: &Move<'_, W>, _weight: &mut W) -> Option<u8> {
        MoveKind::of(mv).and_then(|k| self.admit(k))
    }
}

/// The epsilon-matching filter.
///
/// An epsilon-epsilon match (both machines advance on shared-tape epsilons)
/// is admitted in filter state 0 and preferred: after a left move the
/// filter is in state 1 and admits only further left moves and matches of
/// non-epsilon labels, and after a right move it is in state 2 and admits
/// only further right moves and non-epsilon matches. This is OpenFst's
/// `MatchComposeFilter`; it yields fewer epsilon arcs than
/// [`SequenceFilter`] when the operands' epsilons line up.
#[derive(Debug, Clone, Copy, Default)]
pub struct MatchFilter {
    all_eps1: bool,
    no_eps1: bool,
    all_eps2: bool,
    no_eps2: bool,
    state: u8,
}

impl EpsilonFilter for MatchFilter {
    type State = u8;
    const READS_LEFT: bool = true;
    const READS_RIGHT: bool = true;

    fn initial(&self) -> u8 {
        0
    }

    fn set_summaries(&mut self, left: EpsilonSummary, right: EpsilonSummary, state: &u8) {
        self.all_eps1 = left.only_epsilons;
        self.no_eps1 = !left.epsilons;
        self.all_eps2 = right.only_epsilons;
        self.no_eps2 = !right.epsilons;
        self.state = *state;
    }

    fn admit(&self, kind: MoveKind) -> Option<u8> {
        match kind {
            MoveKind::Left => match self.state {
                0 if self.no_eps2 => Some(0),
                0 if self.all_eps2 => None,
                0 => Some(1),
                1 => Some(1),
                _ => None,
            },
            MoveKind::Right => match self.state {
                0 if self.no_eps1 => Some(0),
                0 if self.all_eps1 => None,
                0 => Some(2),
                2 => Some(2),
                _ => None,
            },
            MoveKind::Match { epsilon: true } => (self.state == 0).then_some(0),
            MoveKind::Match { epsilon: false } => Some(0),
        }
    }
}

impl<W: Semiring> ComposeFilter<W> for MatchFilter {
    type State = u8;

    fn start(&self) -> u8 {
        self.initial()
    }

    fn set_state(&mut self, view: &StateView<'_, W>, state: &u8) {
        set_epsilon_state(self, view, state);
    }

    fn filter_move(&mut self, mv: &Move<'_, W>, _weight: &mut W) -> Option<u8> {
        MoveKind::of(mv).and_then(|k| self.admit(k))
    }
}

/// The trivial filter: admits every move except [`Move::Push`] and
/// [`Move::Release`], which only a label-pushing filter is offered.
///
/// It is exact only when the left machine has no output epsilons or the
/// right machine has no input epsilons, because then no two moves can be
/// interleaved. [`prepare`](ComposeFilter::prepare) checks this over the
/// reachable states of both operands and refuses otherwise.
#[derive(Debug, Clone, Copy, Default)]
pub struct TrivialFilter;

impl<W: Semiring> ComposeFilter<W> for TrivialFilter {
    type State = ();

    fn prepare<A: ArcSource<W>, B: ArcSource<W>>(&mut self, left: &A, right: &B) -> Result<()> {
        let mut left_eps = false;
        for s in super::source::reachable_states(left)? {
            if left.arcs(s)?.iter().any(|a| a.olabel == 0) {
                left_eps = true;
                break;
            }
        }
        if !left_eps {
            return Ok(());
        }
        for s in super::source::reachable_states(right)? {
            if right.arcs(s)?.iter().any(|a| a.ilabel == 0) {
                return Err(Error::Precondition {
                    algorithm: "composition with the trivial filter",
                    message: format!(
                        "both operands have epsilons on the shared tape (right machine state {s}); \
                         use the sequence filter"
                    ),
                });
            }
        }
        Ok(())
    }

    fn start(&self) {}

    fn set_state(&mut self, _view: &StateView<'_, W>, _state: &()) {}

    fn filter_move(&mut self, mv: &Move<'_, W>, _weight: &mut W) -> Option<()> {
        (!matches!(mv, Move::Push { .. } | Move::Release(_))).then_some(())
    }
}

/// The null filter: admits matches only.
///
/// Epsilon on the shared tape is treated as an ordinary symbol: a left arc
/// with output epsilon advances only together with a right arc with input
/// epsilon. The result is the composition of the operands read as machines
/// over an alphabet that contains epsilon as a letter, which differs from
/// the composition of their weighted relations whenever the shared tape
/// carries epsilons.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullFilter;

impl<W: Semiring> ComposeFilter<W> for NullFilter {
    type State = ();

    fn start(&self) {}

    fn set_state(&mut self, _view: &StateView<'_, W>, _state: &()) {}

    fn filter_move(&mut self, mv: &Move<'_, W>, _weight: &mut W) -> Option<()> {
        matches!(mv, Move::Match { .. }).then_some(())
    }
}

/// A filter that admits a move only when an inner filter admits it and a
/// caller-given predicate accepts it.
///
/// This is the extension point for restricting composition by a test on
/// arc pairs: the predicate sees every [`Move`] the inner filter admits. A predicate
/// that rejects moves changes the composed relation; that is its purpose.
/// To write a filter with its own state, implement [`ComposeFilter`]
/// directly.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::compose::{compose_with, ComposeOptions, Move, PredicateFilter, SequenceFilter};
///
/// # fn main() -> arcweight::Result<()> {
/// let mut t = VectorFst::<LogWeight>::new();
/// let s0 = t.add_state();
/// let s1 = t.add_state();
/// t.set_start(s0);
/// t.set_final(s1, LogWeight::one());
/// t.add_arc(s0, Arc::new(1, 1, LogWeight::new(0.5), s1));
/// t.add_arc(s0, Arc::new(2, 2, LogWeight::new(0.5), s1));
///
/// // Keep only matches on label 2.
/// let only_two = |mv: &Move<'_, LogWeight>| matches!(mv, Move::Match { left, .. } if left.olabel == 2);
/// let c: VectorFst<LogWeight> = compose_with(
///     &t, &t, PredicateFilter::new(SequenceFilter::default(), only_two), &ComposeOptions::default())?;
/// assert_eq!(c.num_arcs_total(), 1);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct PredicateFilter<F, P> {
    inner: F,
    predicate: P,
}

impl<F, P> PredicateFilter<F, P> {
    /// Wraps `inner`, admitting only moves for which `predicate` is true.
    pub fn new(inner: F, predicate: P) -> Self {
        PredicateFilter { inner, predicate }
    }
}

impl<F: Debug, P> Debug for PredicateFilter<F, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PredicateFilter")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl<W, F, P> ComposeFilter<W> for PredicateFilter<F, P>
where
    W: Semiring,
    F: ComposeFilter<W>,
    P: FnMut(&Move<'_, W>) -> bool,
{
    type State = F::State;

    fn prepare<A: ArcSource<W>, B: ArcSource<W>>(&mut self, left: &A, right: &B) -> Result<()> {
        self.inner.prepare(left, right)
    }

    fn start(&self) -> F::State {
        self.inner.start()
    }

    fn set_state(&mut self, view: &StateView<'_, W>, state: &F::State) {
        self.inner.set_state(view, state);
    }

    fn filter_move(&mut self, mv: &Move<'_, W>, weight: &mut W) -> Option<F::State> {
        let next = self.inner.filter_move(mv, weight)?;
        (self.predicate)(mv).then_some(next)
    }

    fn filter_final(&self, weight: &mut W) {
        self.inner.filter_final(weight)
    }

    fn reweights(&self) -> bool {
        self.inner.reweights()
    }

    fn push_label(&self, left: &Arc<W>) -> Option<Label> {
        self.inner.push_label(left)
    }

    fn pending_label(&self) -> Option<Label> {
        self.inner.pending_label()
    }

    fn admits_special_matching(&self) -> bool {
        self.inner.admits_special_matching()
    }
}
