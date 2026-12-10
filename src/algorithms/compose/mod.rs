//! Composition of weighted transducers.
//!
//! The composition of a machine $`T_1`$ with a machine $`T_2`$ is a machine
//! $`T`$ whose weighted relation is the relational composition of theirs:
//!
//! ```math
//! T(x, z) = \bigoplus_{y} T_1(x, y) \otimes T_2(y, z)
//! ```
//!
//! where $`T(x, z)`$ is the path sum over the accepting paths of $`T`$ with
//! input string $`x`$ and output string $`z`$. The construction pairs states
//! of the two machines and follows arcs whose shared-tape labels agree; a
//! [composition filter](filter) decides how shared-tape epsilons are
//! interleaved so that each pair of matched paths yields exactly one
//! composed path.
//!
//! | Task | Item |
//! | --- | --- |
//! | Compose two machines with the default filter | [`compose`] |
//! | Choose a filter, matcher, or state budget | [`compose_with`], [`ComposeOptions`] |
//! | Match sigma, rho, or phi (failure) arcs | [`ComposeOptions::special`], [`SpecialMatcher`] |
//! | Record where every state and arc came from | [`compose_with_provenance`], [`Provenance`] |
//! | Expand states only when read | [`LazyCompose`] |
//! | Compose three or more machines without intermediate machines | [`compose_chain`], [`ThreeWayCompose`], [`compose_three`] |
//! | Intersect two acceptors | [`intersect`] |
//! | Filters | [`SequenceFilter`], [`AltSequenceFilter`], [`MatchFilter`], [`TrivialFilter`], [`NullFilter`], [`LookaheadFilter`], [`PushWeightsFilter`], [`PushLabelsFilter`] |
//!
//! # Examples
//!
//! The running example of Mohri, Pereira, and Riley: $`T_1`$ maps `abcd` to
//! `ad`, $`T_2`$ maps `ad` to `dea`, and the composition maps `abcd` to
//! `dea` along a single path.
//!
//! ```
//! use arcweight::prelude::*;
//!
//! # fn main() -> arcweight::Result<()> {
//! let (a, b, c, d, e) = (1, 2, 3, 4, 5);
//! let mut t1 = VectorFst::<LogWeight>::new();
//! for _ in 0..5 {
//!     t1.add_state();
//! }
//! t1.set_start(0);
//! t1.set_final(4, LogWeight::one());
//! t1.add_arc(0, Arc::new(a, a, LogWeight::one(), 1));
//! t1.add_arc(1, Arc::new(b, 0, LogWeight::one(), 2));
//! t1.add_arc(2, Arc::new(c, 0, LogWeight::one(), 3));
//! t1.add_arc(3, Arc::new(d, d, LogWeight::one(), 4));
//!
//! let mut t2 = VectorFst::<LogWeight>::new();
//! for _ in 0..4 {
//!     t2.add_state();
//! }
//! t2.set_start(0);
//! t2.set_final(3, LogWeight::one());
//! t2.add_arc(0, Arc::new(a, d, LogWeight::one(), 1));
//! t2.add_arc(1, Arc::new(0, e, LogWeight::one(), 2));
//! t2.add_arc(2, Arc::new(d, a, LogWeight::one(), 3));
//!
//! let t: VectorFst<LogWeight> = compose(&t1, &t2)?;
//! // One path: a:d, b:eps, c:eps, eps:e, d:a.
//! assert_eq!(t.num_states(), 6);
//! assert_eq!(t.num_arcs_total(), 5);
//! # Ok(())
//! # }
//! ```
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

mod chain;
mod engine;
pub mod filter;
mod lazy;
pub mod lookahead;
mod parallel;
mod provenance;
mod source;
pub mod special;
mod three;

pub use chain::{ComposeChain, compose_chain, compose_chain_materialize};
pub use engine::MatcherKind;
pub use filter::{
    AltSequenceFilter, ComposeFilter, EpsilonFilter, EpsilonSummary, MatchFilter, Move, MoveKind,
    NullFilter, PredicateFilter, SequenceFilter, StateView, TrivialFilter,
};
pub use lazy::LazyCompose;
pub use lookahead::{LookaheadFilter, PushLabelsFilter, PushWeightsFilter};
pub use parallel::compose_parallel;
pub use provenance::{Provenance, ProvenanceArrays, WeightSource};
pub use source::{ArcRef, ArcSource, Leaf};
pub use special::{MatchSide, RewriteMode, SpecialKind, SpecialMatcher};
pub use three::{ComposeThree, ThreeWayCompose, compose_three};

use crate::fst::{Fst, MutableFst};
use crate::semiring::Semiring;
use crate::{Error, Result};
use engine::Engine;

/// Options of composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComposeOptions {
    /// How the right machine's arcs are matched. Default
    /// [`MatcherKind::Auto`].
    pub matcher: MatcherKind,
    /// The largest number of composed states to create, or `None` for no
    /// limit. Composition fails with [`Error::BudgetExceeded`] when it would
    /// create more.
    pub max_states: Option<usize>,
    /// The largest number of moves to examine (pairs of matching operand
    /// arcs and single-sided epsilon moves offered to the filter), or `None`
    /// for no limit. Composition fails with [`Error::WorkBudgetExceeded`]
    /// when it would examine more. In a nested composition every node counts
    /// its own moves against its own budget.
    pub max_work: Option<usize>,
    /// Whether to refuse operands whose shared tape has incompatible symbol
    /// tables (the left operand's output table against the right operand's
    /// input table; see [`symbols_compatible`](crate::utils::symbols_compatible))
    /// with [`Error::IncompatibleSymbols`]. Default `true`; `false` composes
    /// by label numbers alone, which is the explicit way to compose machines
    /// whose tables differ.
    pub check_symbols: bool,
    /// A special label on one operand: sigma, rho, or phi (failure) arcs
    /// (see [`special`]), or `None` for none. Default `None`. The lookahead,
    /// push-weights, and push-labels filters are refused with a special
    /// label.
    pub special: Option<SpecialMatcher>,
}

impl Default for ComposeOptions {
    /// Returns the automatic matcher, no budgets, symbol tables checked, and
    /// no special label.
    fn default() -> Self {
        ComposeOptions {
            matcher: MatcherKind::default(),
            max_states: None,
            max_work: None,
            check_symbols: true,
            special: None,
        }
    }
}

/// What a composition expanded: the states it created and the moves it
/// examined (the quantities [`ComposeOptions::max_states`] and
/// [`ComposeOptions::max_work`] bound).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ComposeStats {
    /// Composed states created, before any trimming.
    pub visited_states: usize,
    /// Moves examined.
    pub examined_arcs: usize,
}

impl std::ops::Add for ComposeStats {
    type Output = ComposeStats;

    /// Returns the componentwise sum.
    fn add(self, other: ComposeStats) -> ComposeStats {
        ComposeStats {
            visited_states: self.visited_states + other.visited_states,
            examined_arcs: self.examined_arcs + other.examined_arcs,
        }
    }
}

fn run_eager<W, A, B, F, M>(
    engine: Engine<W, A, B, F>,
    provenance: Option<&mut Provenance>,
) -> Result<M>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    F: ComposeFilter<W>,
    M: MutableFst<W> + Default,
{
    run_eager_counted(engine, provenance).map(|(m, _)| m)
}

fn run_eager_counted<W, A, B, F, M>(
    mut engine: Engine<W, A, B, F>,
    mut provenance: Option<&mut Provenance>,
) -> Result<(M, ComposeStats)>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    F: ComposeFilter<W>,
    M: MutableFst<W> + Default,
{
    let mut out = M::default();
    engine.set_symbols(&mut out);
    if let Some(prov) = provenance.as_deref_mut() {
        prov.set_reweighted(engine.reweights());
    }
    let Some(start) = engine.start() else {
        return Ok((out, engine.stats()));
    };
    let mut s = 0usize;
    let mut refs = Vec::new();
    let mut finals = Vec::new();
    let mut final_arcs = Vec::new();
    while s < engine.num_states() {
        let e = engine.expand(s as u32)?;
        while out.num_states() < engine.num_states() {
            out.add_state();
        }
        if let Some(prov) = provenance.as_deref_mut() {
            let (s1, s2, fi) = engine.table.tuples[s];
            finals.clear();
            final_arcs.clear();
            if e.final_weight.is_some() {
                let ([q1, q2], chain) = e.final_states((s1, s2));
                finals.extend([(0, q1), (1, q2)]);
                if let Some((op, arcs)) = chain {
                    final_arcs.extend(arcs.iter().map(|&r| (*op as usize, r)));
                }
            }
            prov.push_state_with_final_arcs(&[s1, s2], &[fi], &mut finals, &mut final_arcs);
            for i in 0..e.arcs.len() {
                refs.clear();
                e.arc_refs(i, (s1, s2), |op, r| {
                    refs.push((op, WeightSource::Arc(r)));
                    Ok(())
                })?;
                prov.push_arc(&mut refs);
            }
        }
        if let Some(w) = e.final_weight {
            out.set_final(s as u32, w);
        }
        out.reserve_arcs(s as u32, e.arcs.len());
        for arc in e.arcs {
            out.add_arc(s as u32, arc);
        }
        s += 1;
    }
    out.set_start(start);
    Ok((out, engine.stats()))
}

/// Returns the composition of `left` with `right` under the
/// epsilon-sequencing filter.
///
/// The result's weighted relation is the relational composition of the
/// operands' relations (see the [module documentation](self)). States are
/// numbered in breadth-first order of discovery from the start state, and
/// only states reachable from the start state are created; states that
/// cannot reach a final state are kept (trim them with
/// [`connect`](crate::algorithms::connect)). The result has no start state
/// when either operand has none.
///
/// This is [`compose_with`] with [`SequenceFilter`] and default
/// [`ComposeOptions`].
///
/// # Semiring requirements
///
/// Commutative.
///
/// # Preconditions
///
/// None on the operands: arcs need not be sorted (an unsorted state of the
/// right machine is indexed on its first visit), and epsilons may appear on
/// any tape, in cycles included. The operands may be any [`Fst`]: a machine
/// that stores each state's arcs as a slice ([`Fst::stored_arcs`]:
/// `VectorFst`, `ConstFst`, `CompactFst`) is read in place, and any other
/// (CSR, lazy, cached, concurrent) through its arc iterator, one state's
/// arcs collected per visit, with the same result.
///
/// # Complexity
///
/// $`O(V \cdot (d_1 \log d_2 + d_2) + E)`$ time for $`V`$ composed states,
/// $`E`$ composed arcs, and out-degrees at most $`d_1`$ and $`d_2`$ in the
/// operands, plus $`O(d_2 \log d_2)`$ once per unsorted right state; the
/// state table takes $`O(V)`$ space.
///
/// # Errors
///
/// Returns [`Error::SemiringRequirement`] when the semiring is not
/// commutative, and [`Error::IncompatibleSymbols`] when the left operand's
/// output table and the right operand's input table are incompatible (the
/// result carries the left operand's input table and the right operand's
/// output table; [`compose_with`] with [`ComposeOptions::check_symbols`] set
/// to `false` composes anyway).
///
/// # Examples
///
/// See the [module documentation](self).
///
/// # References
///
/// \[1\] Mohri, M., Pereira, F., and Riley, M. 2002. Weighted finite-state
///     transducers in speech recognition. *Computer Speech & Language* 16, 1,
///     69–88. <https://doi.org/10.1006/csla.2001.0184>
pub fn compose<W, F1, F2, M>(left: &F1, right: &F2) -> Result<M>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
{
    compose_with(
        left,
        right,
        SequenceFilter::default(),
        &ComposeOptions::default(),
    )
}

/// Returns the composition of `left` with `right` under `filter` and
/// `options`.
///
/// See [`compose`] for the result's shape. The filter decides which
/// interleavings of shared-tape epsilon moves are admitted; every filter but
/// [`NullFilter`] yields the relational composition.
///
/// # Semiring requirements
///
/// Commutative; the filter may add requirements (see
/// [`PushWeightsFilter`]).
///
/// # Preconditions
///
/// With [`MatcherKind::Sorted`], every visited state of `right` has its arcs
/// sorted by input label (checked; refused). The filter may add
/// preconditions (see [`TrivialFilter`]).
///
/// # Complexity
///
/// As for [`compose`], plus the filter's preparation.
///
/// # Errors
///
/// Returns [`Error::SemiringRequirement`] when the semiring is not
/// commutative, [`Error::Precondition`] when a precondition fails,
/// [`Error::BudgetExceeded`] when more than
/// [`ComposeOptions::max_states`] states would be created, and
/// [`Error::IncompatibleSymbols`] when the shared tape's tables are
/// incompatible and [`ComposeOptions::check_symbols`] is `true`.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::compose::{compose_with, ComposeOptions, MatchFilter};
///
/// # fn main() -> arcweight::Result<()> {
/// let mut t = VectorFst::<TropicalWeight>::new();
/// let s0 = t.add_state();
/// let s1 = t.add_state();
/// t.set_start(s0);
/// t.set_final(s1, TropicalWeight::one());
/// t.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
///
/// let options = ComposeOptions { max_states: Some(1), ..ComposeOptions::default() };
/// let result: arcweight::Result<VectorFst<TropicalWeight>> =
///     compose_with(&t, &t, MatchFilter::default(), &options);
/// // Two composed states are needed, and the budget allows one.
/// assert!(matches!(result, Err(arcweight::Error::BudgetExceeded { limit: 1, .. })));
/// # Ok(())
/// # }
/// ```
///
/// # References
///
/// \[1\] Allauzen, C., Riley, M., and Schalkwyk, J. 2009. A generalized
///     composition algorithm for weighted finite-state transducers. In
///     *Proceedings of Interspeech 2009* (Brighton, UK, September 2009).
///     ISCA, 1203–1206. <https://doi.org/10.21437/Interspeech.2009-348>
pub fn compose_with<W, F1, F2, M, F>(
    left: &F1,
    right: &F2,
    filter: F,
    options: &ComposeOptions,
) -> Result<M>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
    F: ComposeFilter<W>,
{
    let engine = Engine::new(
        Leaf(left),
        Leaf(right),
        filter,
        options.matcher,
        options.max_states,
        "composition",
        options.check_symbols,
    )?
    .with_max_work(options.max_work)
    .with_special(options.special)?;
    run_eager(engine, None)
}

/// Returns the composition of `left` with `right` together with its
/// [`Provenance`].
///
/// The machine is the one [`compose_with`] returns. The provenance has two
/// leaves (leaf 0 is `left`, leaf 1 is `right`); for each output state it
/// gives the pair of operand states and the filter-state index, and for each
/// output arc the operand arc each side followed (none for a side that
/// stayed).
///
/// # Semiring requirements
///
/// As for [`compose_with`].
///
/// # Preconditions
///
/// As for [`compose_with`].
///
/// # Complexity
///
/// As for [`compose_with`], plus $`O(V + E)`$ space for the provenance.
///
/// # Errors
///
/// As for [`compose_with`].
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::compose::{compose_with_provenance, ComposeOptions, SequenceFilter};
///
/// # fn main() -> arcweight::Result<()> {
/// let mut t = VectorFst::<LogWeight>::new();
/// let s0 = t.add_state();
/// let s1 = t.add_state();
/// t.set_start(s0);
/// t.set_final(s1, LogWeight::one());
/// t.add_arc(s0, Arc::new(1, 1, LogWeight::new(0.5), s1));
///
/// let (c, prov): (VectorFst<LogWeight>, _) =
///     compose_with_provenance(&t, &t, SequenceFilter::default(), &ComposeOptions::default())?;
/// assert_eq!(c.num_arcs_total(), 1);
/// assert_eq!(prov.leaf_states(1), &[1, 1]);
/// // Output arc 0 followed arc 0 of state 0 in both operands.
/// assert_eq!(prov.single_arc_ids(0, &[0, 1, 1])?, vec![0]);
/// assert_eq!(prov.single_arc_ids(1, &[0, 1, 1])?, vec![0]);
/// # Ok(())
/// # }
/// ```
pub fn compose_with_provenance<W, F1, F2, M, F>(
    left: &F1,
    right: &F2,
    filter: F,
    options: &ComposeOptions,
) -> Result<(M, Provenance)>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
    F: ComposeFilter<W>,
{
    let engine = Engine::new(
        Leaf(left),
        Leaf(right),
        filter,
        options.matcher,
        options.max_states,
        "composition",
        options.check_symbols,
    )?
    .with_max_work(options.max_work)
    .with_special(options.special)?;
    let mut prov = Provenance::new(2, 1);
    let m = run_eager(engine, Some(&mut prov))?;
    Ok((m, prov))
}

/// Returns the composition with its provenance, as
/// [`compose_with_provenance`], and the [`ComposeStats`] of the expansion.
///
/// # Errors
///
/// As for [`compose_with_provenance`], and [`Error::WorkBudgetExceeded`]
/// when [`ComposeOptions::max_work`] is exceeded.
pub fn compose_with_provenance_stats<W, F1, F2, M, F>(
    left: &F1,
    right: &F2,
    filter: F,
    options: &ComposeOptions,
) -> Result<(M, Provenance, ComposeStats)>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
    F: ComposeFilter<W>,
{
    let engine = Engine::new(
        Leaf(left),
        Leaf(right),
        filter,
        options.matcher,
        options.max_states,
        "composition",
        options.check_symbols,
    )?
    .with_max_work(options.max_work)
    .with_special(options.special)?;
    let mut prov = Provenance::new(2, 1);
    let (m, stats) = run_eager_counted(engine, Some(&mut prov))?;
    Ok((m, prov, stats))
}

/// Checks that every arc of every state of `fst` has equal input and output
/// labels.
pub(crate) fn require_acceptor<W: Semiring, F: Fst<W>>(
    fst: &F,
    algorithm: &'static str,
    which: &str,
) -> Result<()> {
    for s in fst.states() {
        if let Some(a) = fst.arcs(s).find(|a| a.ilabel != a.olabel) {
            return Err(Error::Precondition {
                algorithm,
                message: format!(
                    "the {which} machine is not an acceptor: state {s} has an arc {}:{}",
                    a.ilabel, a.olabel
                ),
            });
        }
    }
    Ok(())
}

/// Returns the intersection of two acceptors.
///
/// The weight of a string in the result is the product of its weights in
/// the operands. The intersection is the composition of the operands read
/// as identity transducers, computed with [`compose`].
///
/// # Semiring requirements
///
/// Commutative.
///
/// # Preconditions
///
/// Both operands are acceptors: every arc has equal input and output labels.
/// Checked over all states; refused otherwise.
///
/// # Complexity
///
/// As for [`compose`], plus one pass over the operands' arcs.
///
/// # Errors
///
/// Returns [`Error::Precondition`] when an operand is not an acceptor and
/// [`Error::SemiringRequirement`] when the semiring is not commutative.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
///
/// # fn main() -> arcweight::Result<()> {
/// let mut a = VectorFst::<ProbabilityWeight>::new();
/// let s0 = a.add_state();
/// let s1 = a.add_state();
/// a.set_start(s0);
/// a.set_final(s1, ProbabilityWeight::one());
/// a.add_arc(s0, Arc::new(7, 7, ProbabilityWeight::new(0.5), s1));
///
/// let i: VectorFst<ProbabilityWeight> = intersect(&a, &a)?;
/// let arc = i.arcs(0).next().expect("one arc");
/// assert_eq!(arc.weight, ProbabilityWeight::new(0.25));
/// # Ok(())
/// # }
/// ```
pub fn intersect<W, F1, F2, M>(left: &F1, right: &F2) -> Result<M>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
{
    require_acceptor(left, "intersection", "left")?;
    require_acceptor(right, "intersection", "right")?;
    compose(left, right)
}

/// Returns the composition of `left` with `right` restricted to its first
/// `max_states` states, and whether it is complete.
///
/// States are created in the breadth-first order of [`compose`]. Once
/// `max_states` states exist, every arc whose target would be a new state
/// is left out, so the result is the sub-machine of the full composition on
/// its first `max_states` states with the arcs among them. The flag is
/// `true` when no arc was left out, in which case the result equals
/// [`compose`]'s. Use this to explore a composition too large to build; use
/// [`ComposeOptions::max_states`] to fail instead.
///
/// # Semiring requirements
///
/// Commutative.
///
/// # Complexity
///
/// As for [`compose`], for at most `max_states` states.
///
/// # Errors
///
/// Returns [`Error::SemiringRequirement`] when the semiring is not
/// commutative.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::compose_bounded;
///
/// # fn main() -> arcweight::Result<()> {
/// let mut t = VectorFst::<LogWeight>::new();
/// let s0 = t.add_state();
/// let s1 = t.add_state();
/// t.set_start(s0);
/// t.set_final(s1, LogWeight::one());
/// t.add_arc(s0, Arc::new(1, 1, LogWeight::one(), s1));
///
/// let (c, complete): (VectorFst<LogWeight>, bool) = compose_bounded(&t, &t, 1)?;
/// assert_eq!((c.num_states(), complete), (1, false));
/// let (c, complete): (VectorFst<LogWeight>, bool) = compose_bounded(&t, &t, 10)?;
/// assert_eq!((c.num_states(), complete), (2, true));
/// # Ok(())
/// # }
/// ```
pub fn compose_bounded<W, F1, F2, M>(left: &F1, right: &F2, max_states: usize) -> Result<(M, bool)>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
{
    compose_bounded_with(left, right, max_states, None).map(|(m, complete, _)| (m, complete))
}

/// Returns [`compose_bounded`]'s result under a work budget, with the work
/// done.
///
/// `max_states` truncates as in [`compose_bounded`]. `max_work` is the work
/// budget of [`ComposeOptions::max_work`]: the moves offered to the
/// composition filter, counted per expanded state before its targets are
/// numbered; when the count would exceed it, the call fails with
/// [`Error::WorkBudgetExceeded`] (the other composition forms fail the same
/// way). The returned [`ComposeStats`] counts the states expanded and the
/// moves examined.
///
/// # Errors
///
/// [`Error::SemiringRequirement`] when the semiring is not commutative;
/// [`Error::WorkBudgetExceeded`] when the work exceeds `max_work`.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::compose::compose_bounded_with;
///
/// # fn main() -> arcweight::Result<()> {
/// let mut t = VectorFst::<LogWeight>::new();
/// let (s0, s1) = (t.add_state(), t.add_state());
/// t.set_start(s0);
/// t.set_final(s1, LogWeight::one());
/// t.add_arc(s0, Arc::new(1, 1, LogWeight::one(), s1));
///
/// let (c, complete, stats): (VectorFst<LogWeight>, _, _) =
///     compose_bounded_with(&t, &t, 10, Some(10))?;
/// assert_eq!((c.num_states(), complete), (2, true));
/// assert_eq!(stats.examined_arcs, 1);
/// let refused = compose_bounded_with::<_, _, _, VectorFst<LogWeight>>(&t, &t, 10, Some(0));
/// assert!(matches!(refused, Err(Error::WorkBudgetExceeded { .. })));
/// # Ok(())
/// # }
/// ```
pub fn compose_bounded_with<W, F1, F2, M>(
    left: &F1,
    right: &F2,
    max_states: usize,
    max_work: Option<usize>,
) -> Result<(M, bool, ComposeStats)>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
{
    if max_states == 0 {
        // No room for the start state.
        engine::require_commutative::<W>("bounded composition")?;
        let empty = left.start().is_none() || right.start().is_none();
        let mut out = M::default();
        out.set_input_symbols(left.input_symbols().cloned());
        out.set_output_symbols(right.output_symbols().cloned());
        return Ok((out, empty, ComposeStats::default()));
    }
    let mut engine = Engine::new(
        Leaf(left),
        Leaf(right),
        SequenceFilter::default(),
        MatcherKind::Auto,
        Some(max_states),
        "bounded composition",
        true,
    )?
    .with_max_work(max_work);
    let mut out = M::default();
    engine.set_symbols(&mut out);
    let mut complete = true;
    let Some(start) = engine.start() else {
        return Ok((out, true, engine.stats()));
    };
    let mut s = 0usize;
    while s < engine.num_states() {
        let moves = engine.moves(s as u32)?;
        let (e, dropped) = engine.intern_truncating(moves)?;
        complete &= !dropped;
        while out.num_states() < engine.num_states() {
            out.add_state();
        }
        if let Some(w) = e.final_weight {
            out.set_final(s as u32, w);
        }
        for arc in e.arcs {
            out.add_arc(s as u32, arc);
        }
        s += 1;
    }
    out.set_start(start);
    let stats = engine.stats();
    Ok((out, complete, stats))
}
