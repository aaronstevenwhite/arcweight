//! Structural plans: a recipe of operations over leaf machines compiled into
//! one trimmed machine with provenance back to the leaves.
//!
//! A *recipe* ([`Recipe`]) is a tree whose leaves name input machines and
//! whose inner nodes are operations: n-ary composition, intersection, join
//! on a tape pair, union, concatenation, closure, projection onto tapes,
//! inversion, conditioning a tape on a word, trimming, and
//! auto-intersection. [`compile_plan`] evaluates the tree on multi-tape
//! machines, conditions the result's tapes on observed words, trims it, and
//! returns a [`Plan`]: the machine, a [`Provenance`] that lists for every
//! arc and final weight the leaf arcs and leaf final weights whose product
//! it is, the strongly connected components of the machine in topological
//! order of the condensation with a cyclic flag per component, and the work
//! the expansion did.
//!
//! Provenance leaves are the *occurrences* of input machines in the recipe,
//! in left-to-right order, followed by the linear acceptors that
//! [`Recipe::Condition`] nodes and observed tapes add, in that order;
//! [`Plan::leaf_inputs`] maps each provenance leaf back to the input machine
//! (or acceptor) it is. When every input occurs once, in order, the
//! provenance leaves are the inputs themselves.
//!
//! Every compilation runs under a state budget and a work budget
//! ([`PlanOptions::max_states`], [`PlanOptions::max_work`]; by default
//! [`DEFAULT_MAX_STATES`] and [`DEFAULT_MAX_WORK`]), checked in each
//! expansion and over the whole recipe, and refused with
//! [`Error::BudgetExceeded`] or [`Error::WorkBudgetExceeded`] when exceeded.
//! A budget is always in force: recipes whose expansion is infinite or
//! exponential (an intersection of multi-tape operands whose delay buffers
//! take every word, for example) end with an error instead of exhausting
//! memory.
//!
//! | Task | Item |
//! | --- | --- |
//! | Compile a recipe | [`compile_plan`] |
//! | Describe a recipe | [`Recipe`] |
//! | Limits and filter choice | [`PlanOptions`] |
//! | The result, as arrays | [`Plan::machine_arrays`], [`Plan::provenance_arrays`] |
//! | Compile many plans | [`compile_plan_batch`] |
//! | Total weight and gradient for given leaf weights | [`PlanEvaluator`], [`evaluate_batch`] |
//! | The same with every tape observed, without building the plan | [`ObservedEvaluator`] |
//! | Leaf weights in one buffer per input machine | [`InputWeights`], [`PlanEvaluator::evaluate_inputs_into`], [`ObservedEvaluator::evaluate_inputs_into`] |
//!
//! # Examples
//!
//! ```
//! use arcweight::prelude::*;
//! use arcweight::multitape::MultiTapeFst;
//! use arcweight::plan::{PlanOptions, Recipe, compile_plan};
//!
//! # fn main() -> arcweight::Result<()> {
//! // a: 1 -> 2, b: 2 -> 3; compose(a, b) observed with input "1".
//! let mut a = MultiTapeFst::<BooleanWeight>::new(2);
//! let s = a.add_state();
//! let t = a.add_state();
//! a.set_start(s);
//! a.set_final(t, BooleanWeight::one());
//! a.add_arc(s, &[1, 2], BooleanWeight::one(), t)?;
//! let mut b = MultiTapeFst::<BooleanWeight>::new(2);
//! let s = b.add_state();
//! let t = b.add_state();
//! b.set_start(s);
//! b.set_final(t, BooleanWeight::one());
//! b.add_arc(s, &[2, 3], BooleanWeight::one(), t)?;
//!
//! let recipe = Recipe::Compose(vec![Recipe::Leaf(0), Recipe::Leaf(1)]);
//! let plan = compile_plan(&[a, b], &recipe, &[Some(vec![1]), None], &PlanOptions::default())?;
//! assert_eq!(plan.machine.num_tapes(), 2);
//! assert_eq!(plan.machine.num_states(), 2);
//! // the one arc uses arc 0 of each leaf and arc 0 of the acceptor of "1"
//! assert_eq!(plan.leaf_inputs, vec![0, 1, 2]);
//! assert_eq!(plan.provenance.arc_arcs(0, 0).count(), 1);
//! assert_eq!(plan.provenance.arc_arcs(0, 2).count(), 1);
//! # Ok(())
//! # }
//! ```

mod direct;
mod evaluate;

pub use direct::{ObservedEvaluator, ObservedWorkspace};
pub use evaluate::{
    EvalOptions, EvalSemiring, EvalTotals, EvalWorkspace, Evaluation, InputGradients, InputWeights,
    ParamLayout, PlanEvaluator, evaluate_batch, flatten_leaf_weights,
};

use crate::algorithms::compose::{
    AltSequenceFilter, ArcRef, ComposeOptions, ComposeStats, MatchFilter, Provenance,
    ProvenanceArrays, SequenceFilter, WeightSource,
};
use crate::fst::{Label, NO_STATE_ID, StateId};
use crate::interchange::{ArrayWeight, MachineArrays};
use crate::multitape::{MultiTapeFst, auto_intersect_with, join_with_options};
use crate::semiring::Semiring;
use crate::{Error, Result};

/// One node of a recipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Recipe {
    /// Input machine `i`.
    Leaf(usize),
    /// Composition, left to right: tape 1 of each operand matched with tape
    /// 0 of the next. Every operand has two tapes; the result has two.
    Compose(Vec<Recipe>),
    /// Intersection of operands with equal tape counts `T`: the tuples in
    /// every operand's relation, with the product of their weights. For
    /// `T > 1` the tapes after the first are matched by auto-intersection
    /// with [`PlanOptions::max_delay`] (intersection of transducers is not
    /// rational in general; refused beyond the bound, never truncated).
    Intersect(Vec<Recipe>),
    /// Join on one tape of each operand: the result's tapes are the left
    /// operand's, then the right operand's without `right_tape`; with
    /// `keep_shared` false the shared tape (`left_tape`) is dropped too.
    Join {
        /// The left operand.
        left: Box<Recipe>,
        /// The right operand.
        right: Box<Recipe>,
        /// The left operand's shared tape.
        left_tape: usize,
        /// The right operand's shared tape.
        right_tape: usize,
        /// Whether the result keeps the shared tape.
        keep_shared: bool,
    },
    /// Union of operands with equal tape counts.
    Union(Vec<Recipe>),
    /// Concatenation of operands with equal tape counts, in order.
    Concat(Vec<Recipe>),
    /// Kleene closure (star).
    Closure(Box<Recipe>),
    /// The tapes `tapes` of the operand, in that order (projection and
    /// permutation; a tape may not repeat).
    Project {
        /// The operand.
        child: Box<Recipe>,
        /// The tapes kept, in their new order.
        tapes: Vec<usize>,
    },
    /// The operand with its tapes in reverse order (input and output
    /// exchanged for two tapes).
    Invert(Box<Recipe>),
    /// The tuples of the operand whose string on `tape` is `word`; with
    /// `drop_tape` the result omits that tape (its string is `word` in every
    /// tuple), otherwise it keeps every tape of the operand.
    Condition {
        /// The operand.
        child: Box<Recipe>,
        /// The conditioned tape.
        tape: usize,
        /// The word, as labels (no epsilon).
        word: Vec<Label>,
        /// Whether the result omits the conditioned tape.
        drop_tape: bool,
    },
    /// The operand restricted to states that are accessible and
    /// coaccessible.
    Trim(Box<Recipe>),
    /// The tuples of the operand whose strings on `tape_a` and `tape_b` are
    /// equal, built with delays bounded by `max_delay` (refused beyond).
    AutoIntersect {
        /// The operand.
        child: Box<Recipe>,
        /// The first tape.
        tape_a: usize,
        /// The second tape.
        tape_b: usize,
        /// The largest delay between the tapes.
        max_delay: usize,
    },
}

/// The exact composition filter used for every match on a shared tape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlanFilter {
    /// The epsilon-sequencing filter.
    #[default]
    Sequence,
    /// The alternative sequencing filter.
    AltSequence,
    /// The match filter.
    Match,
}

/// Limits and choices of [`compile_plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanOptions {
    /// The largest number of states the expansions may create, in total
    /// over the recipe and in each expansion, before trimming. Exceeding it
    /// fails with [`Error::BudgetExceeded`]. `None` means
    /// [`DEFAULT_MAX_STATES`]: a budget is always enforced, so no recipe can
    /// exhaust memory; pass a larger value (up to `usize::MAX`) to raise it.
    pub max_states: Option<usize>,
    /// The largest number of moves the expansions may examine, in total and
    /// in each expansion. Exceeding it fails with
    /// [`Error::WorkBudgetExceeded`]. An auto-intersection also charges the
    /// labels each new state holds in its delay buffer against this budget
    /// (not against the reported statistics), so the memory of the buffers
    /// is bounded too. `None` means [`DEFAULT_MAX_WORK`].
    pub max_work: Option<usize>,
    /// The delay bound of auto-intersections that [`Recipe::Intersect`]
    /// adds for operands with more than one tape.
    pub max_delay: usize,
    /// The composition filter.
    pub filter: PlanFilter,
}

impl PlanOptions {
    /// Returns the state budget in force: [`PlanOptions::max_states`], or
    /// [`DEFAULT_MAX_STATES`] when it is `None`.
    pub fn state_budget(&self) -> usize {
        self.max_states.unwrap_or(DEFAULT_MAX_STATES)
    }

    /// Returns the work budget in force: [`PlanOptions::max_work`], or
    /// [`DEFAULT_MAX_WORK`] when it is `None`.
    pub fn work_budget(&self) -> usize {
        self.max_work.unwrap_or(DEFAULT_MAX_WORK)
    }
}

/// The moves and states per observation cell (the product of the observed
/// words' lengths plus one) that [`compile_plan`] spends on expanding a
/// recipe before it conditions the result; past it, the observation is
/// pushed into the recipe instead. Measured on a composition of three
/// machines whose unobserved expansion costs about 150,000 moves
/// (`plan_evaluation/channel` in `benches/algorithms/plan_evaluation.rs`):
/// pushing is faster at 121 cells (19 ms against 39 ms) and slower at 2,601
/// and 10,201 cells (416 ms against 285 ms, 1.78 s against 1.17 s), so the
/// crossover lies between 58 and 1,254 moves per cell.
pub const PROBE_WORK_PER_CELL: usize = 64;

/// The state budget [`PlanOptions`] applies when none is given: 4,194,304
/// states (2^22) over all expansions of one compilation.
pub const DEFAULT_MAX_STATES: usize = 1 << 22;

/// The work budget [`PlanOptions`] applies when none is given: 33,554,432
/// moves (2^25) over all expansions of one compilation.
pub const DEFAULT_MAX_WORK: usize = 1 << 25;

impl Default for PlanOptions {
    fn default() -> Self {
        PlanOptions {
            max_states: Some(DEFAULT_MAX_STATES),
            max_work: Some(DEFAULT_MAX_WORK),
            max_delay: 64,
            filter: PlanFilter::Sequence,
        }
    }
}

/// A compiled plan. See the [module documentation](self).
#[derive(Debug, Clone)]
pub struct Plan<W: Semiring> {
    /// The trimmed machine: every state accessible and coaccessible.
    pub machine: MultiTapeFst<W>,
    /// Provenance of every state, arc, and final weight over the provenance
    /// leaves.
    pub provenance: Provenance,
    /// For each provenance leaf, the index of the input machine it is an
    /// occurrence of; acceptors added for conditions and observations get
    /// `inputs.len() + k` for the `k`-th acceptor.
    pub leaf_inputs: Vec<usize>,
    /// The acceptors, in order: `(tape of the result or of the condition
    /// node's operand, word)`.
    pub acceptors: Vec<(usize, Vec<Label>)>,
    /// For each state of the machine, its strongly connected component,
    /// numbered in topological order of the condensation.
    pub components: Vec<u32>,
    /// The number of components.
    pub num_components: usize,
    /// For each component, whether it contains a cycle.
    pub component_cyclic: Vec<bool>,
    /// The states created and moves examined by every expansion of the form
    /// [`compile_plan`] built, before trimming (an abandoned probe of the
    /// unobserved expansion is not counted).
    pub stats: ComposeStats,
}

impl<W: Semiring> Plan<W> {
    /// Returns the provenance as arrays with global arc indices, given the
    /// arc offsets of every input machine and of every acceptor (see
    /// [`Provenance::to_arrays`]); [`Self::leaf_arc_offsets`] computes them.
    ///
    /// # Errors
    ///
    /// As for [`Provenance::to_arrays`].
    pub fn provenance_arrays(&self, inputs: &[MultiTapeFst<W>]) -> Result<ProvenanceArrays> {
        let offsets = self.leaf_arc_offsets(inputs);
        let refs: Vec<&[i64]> = offsets.iter().map(Vec::as_slice).collect();
        self.provenance.to_arrays(&refs)
    }

    /// Returns the CSR arc offsets of every provenance leaf (the input
    /// machine it is an occurrence of, or its acceptor, whose state `k` has
    /// one arc reading the `k`-th symbol).
    pub fn leaf_arc_offsets(&self, inputs: &[MultiTapeFst<W>]) -> Vec<Vec<i64>> {
        self.leaf_inputs
            .iter()
            .map(|&i| match inputs.get(i) {
                Some(m) => {
                    let mut o = Vec::with_capacity(m.num_states() + 1);
                    let mut acc = 0i64;
                    o.push(0);
                    for q in 0..m.num_states() {
                        acc += m.arcs(q as StateId).len() as i64;
                        o.push(acc);
                    }
                    o
                }
                None => {
                    let len = self.acceptors[i - inputs.len()].1.len() as i64;
                    (0..=len)
                        .map(|k| k.min(len))
                        .chain(std::iter::once(len))
                        .collect()
                }
            })
            .collect()
    }
}

impl<W: ArrayWeight> Plan<W> {
    /// Returns the machine as arrays in the interchange schema.
    pub fn machine_arrays(&self) -> MachineArrays {
        self.machine.to_arrays()
    }
}

/// An intermediate result: a machine with provenance over its own leaf
/// occurrences, which `leaves` names (input index, or acceptor index offset
/// by the number of inputs).
struct Part<W: Semiring> {
    m: MultiTapeFst<W>,
    p: Provenance,
    leaves: Vec<usize>,
}

struct Ctx<'a, W: Semiring> {
    inputs: &'a [MultiTapeFst<W>],
    options: PlanOptions,
    acceptors: Vec<(usize, Vec<Label>)>,
    stats: ComposeStats,
    /// the observed tapes of the result, in tape order: `(tape, word)`.
    observed: Vec<(usize, Vec<Label>)>,
    /// the number of condition nodes in the recipe; observed tape `i` is
    /// the acceptor `conditions + i`.
    conditions: usize,
}

impl<'a, W: Semiring> Ctx<'a, W> {
    fn new(inputs: &'a [MultiTapeFst<W>], options: &PlanOptions) -> Self {
        Ctx {
            inputs,
            options: *options,
            acceptors: Vec::new(),
            stats: ComposeStats::default(),
            observed: Vec::new(),
            conditions: 0,
        }
    }
}

/// The number of condition nodes in `r`.
fn count_conditions(r: &Recipe) -> usize {
    match r {
        Recipe::Leaf(_) => 0,
        Recipe::Compose(c) | Recipe::Intersect(c) | Recipe::Union(c) | Recipe::Concat(c) => {
            c.iter().map(count_conditions).sum()
        }
        Recipe::Join { left, right, .. } => count_conditions(left) + count_conditions(right),
        Recipe::Closure(c) | Recipe::Invert(c) | Recipe::Trim(c) => count_conditions(c),
        Recipe::Project { child, .. } | Recipe::AutoIntersect { child, .. } => {
            count_conditions(child)
        }
        Recipe::Condition { child, .. } => 1 + count_conditions(child),
    }
}

/// The number of tapes of `r`'s result, or `None` when `r` is malformed in
/// a way that evaluation reports (a leaf out of range, an empty operand
/// list, a tape out of range).
fn tape_count<W: Semiring>(inputs: &[MultiTapeFst<W>], r: &Recipe) -> Option<usize> {
    match r {
        Recipe::Leaf(i) => inputs.get(*i).map(MultiTapeFst::num_tapes),
        Recipe::Compose(c) => (!c.is_empty()).then_some(2),
        Recipe::Intersect(c) | Recipe::Union(c) | Recipe::Concat(c) => {
            tape_count(inputs, c.first()?)
        }
        Recipe::Join {
            left,
            right,
            left_tape,
            right_tape,
            keep_shared,
        } => {
            let l = tape_count(inputs, left)?;
            let r = tape_count(inputs, right)?;
            if *left_tape >= l || *right_tape >= r {
                return None;
            }
            Some(l + r - 1 - usize::from(!keep_shared))
        }
        Recipe::Closure(c) | Recipe::Invert(c) | Recipe::Trim(c) => tape_count(inputs, c),
        Recipe::Project { tapes, .. } => Some(tapes.len()),
        Recipe::Condition {
            child,
            tape,
            drop_tape,
            ..
        } => {
            let n = tape_count(inputs, child)?;
            if *tape >= n {
                return None;
            }
            Some(n - usize::from(*drop_tape))
        }
        Recipe::AutoIntersect { child, .. } => tape_count(inputs, child),
    }
}

/// Compiles `recipe` over `inputs`, conditions each result tape `t` with
/// `observation[t] = Some(word)` on that word, and trims the result.
///
/// See the [module documentation](self) for the result. An empty
/// `observation` leaves every tape unobserved; otherwise it has one entry
/// per result tape.
///
/// When expanding the whole recipe costs at most [`PROBE_WORK_PER_CELL`]
/// moves and states per observation cell, the expansion is conditioned on
/// the observation at the end (a one-pass product with the words).
/// Otherwise the observation is pushed into the recipe before anything is
/// combined:
/// an operation whose result tapes are tapes of its operands (composition,
/// join, intersection, projection, inversion, condition, trim,
/// auto-intersection) passes each observed word to the operand tape it
/// comes from (for a composition, tape 0 to the first operand and tape 1
/// to the last; for a join, the shared tape to the left operand; for an
/// intersection, to the first operand), and leaves, unions,
/// concatenations and closures are conditioned on their words as soon as
/// they are built. So an operand that reads an observed tape is expanded
/// only as far as its word allows. Conditioning commutes with each of
/// these operations, so the plan's relation and its weights through
/// provenance are those of expanding the whole recipe first and
/// conditioning the result; the state numbering and [`Plan::stats`] may
/// differ. An auto-intersection whose delay is bounded only once an
/// operand is conditioned is accepted.
///
/// # Semiring requirements
///
/// Commutative (composition and join need it).
///
/// # Errors
///
/// - [`Error::InvalidOperation`] for a leaf index out of range, operands
///   with the wrong number of tapes, tape indices out of range, an empty
///   operand list, an observation whose length differs from the result's
///   tape count, or an epsilon in a word.
/// - [`Error::BudgetExceeded`] / [`Error::WorkBudgetExceeded`] when
///   [`PlanOptions::max_states`] / [`PlanOptions::max_work`] is exceeded,
///   naming the step.
/// - [`Error::Precondition`] when an auto-intersection exceeds its delay
///   bound.
/// - [`Error::SemiringRequirement`] for a non-commutative semiring.
///
/// # Complexity
///
/// The sum of the expansions' sizes, which the budgets bound.
pub fn compile_plan<W: Semiring>(
    inputs: &[MultiTapeFst<W>],
    recipe: &Recipe,
    observation: &[Option<Vec<Label>>],
    options: &PlanOptions,
) -> Result<Plan<W>> {
    compile(inputs, recipe, observation, options, Mode::Auto)
}

/// How [`compile`] applies the observation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Probe the unobserved expansion, push past [`PROBE_WORK_PER_CELL`].
    Auto,
    /// Always push the observation into the recipe.
    Push,
    /// Always expand the whole recipe first.
    ExpandFirst,
}

/// Compiles as [`compile_plan`] does, always pushing the observation into
/// the recipe (never expanding the whole recipe first).
///
/// # Errors
///
/// As for [`compile_plan`].
#[doc(hidden)]
pub fn compile_plan_pushed<W: Semiring>(
    inputs: &[MultiTapeFst<W>],
    recipe: &Recipe,
    observation: &[Option<Vec<Label>>],
    options: &PlanOptions,
) -> Result<Plan<W>> {
    compile(inputs, recipe, observation, options, Mode::Push)
}

/// Compiles as [`compile_plan`] does, but expands the whole recipe before
/// conditioning the result on the observation, instead of conditioning the
/// operands before they are combined.
///
/// The plan has the same relation, the same provenance leaves and
/// acceptors, and the same weights through provenance as
/// [`compile_plan`]'s; its states may be numbered differently and its
/// statistics count the larger expansion. It is the reference against which
/// the pushed form is tested, and the form to use when the unobserved
/// expansion is wanted in the statistics.
///
/// # Errors
///
/// As for [`compile_plan`].
#[doc(hidden)]
pub fn compile_plan_expanding_first<W: Semiring>(
    inputs: &[MultiTapeFst<W>],
    recipe: &Recipe,
    observation: &[Option<Vec<Label>>],
    options: &PlanOptions,
) -> Result<Plan<W>> {
    compile(inputs, recipe, observation, options, Mode::ExpandFirst)
}

fn compile<W: Semiring>(
    inputs: &[MultiTapeFst<W>],
    recipe: &Recipe,
    observation: &[Option<Vec<Label>>],
    options: &PlanOptions,
    mode: Mode,
) -> Result<Plan<W>> {
    let mut ctx = Ctx::new(inputs, options);
    let observed = observation.iter().any(Option::is_some);
    let pushable = mode != Mode::ExpandFirst
        && observed
        && tape_count(inputs, recipe) == Some(observation.len());
    let part = if pushable && mode == Mode::Push {
        let ids = register_observation(&mut ctx, recipe, observation)?;
        eval_obs(&mut ctx, recipe, &ids)?
    } else if pushable {
        // probe: the unobserved expansion, if it costs at most
        // PROBE_WORK_PER_CELL moves and states per observation cell.
        let cells = observation
            .iter()
            .flatten()
            .fold(1usize, |c, w| c.saturating_mul(w.len() + 1));
        let cap = cells.saturating_mul(PROBE_WORK_PER_CELL);
        let probe_options = PlanOptions {
            max_states: Some(options.state_budget().min(cap)),
            max_work: Some(options.work_budget().min(cap)),
            ..*options
        };
        let mut probe = Ctx::new(inputs, &probe_options);
        match eval(&mut probe, recipe) {
            Ok(part) => {
                probe.options = *options;
                ctx = probe;
                let ids = register_observation(&mut ctx, recipe, observation)?;
                observe(&mut ctx, part, &ids)?
            }
            Err(
                Error::BudgetExceeded { .. }
                | Error::WorkBudgetExceeded { .. }
                | Error::Precondition { .. },
            ) => {
                let ids = register_observation(&mut ctx, recipe, observation)?;
                eval_obs(&mut ctx, recipe, &ids)?
            }
            Err(e) => return Err(e),
        }
    } else {
        let mut part = eval(&mut ctx, recipe)?;
        if !observation.is_empty() {
            if observation.len() != part.m.num_tapes() {
                return Err(Error::InvalidOperation(format!(
                    "{} observed words for a result with {} tapes",
                    observation.len(),
                    part.m.num_tapes()
                )));
            }
            if observed {
                let ids = register_observation(&mut ctx, recipe, observation)?;
                part = observe(&mut ctx, part, &ids)?;
            }
        }
        part
    };
    ctx.acceptors.append(&mut ctx.observed);
    let mut part = trim(part)?;
    if part.m.num_states() == 0 {
        // no accepting path: the plan is the start state alone, standing for
        // no leaf state.
        let s = part.m.add_state();
        part.m.set_start(s);
        let leaves = vec![NO_STATE_ID; part.p.num_leaves()];
        let filters = vec![u32::MAX; part.p.num_nodes()];
        part.p.push_state(&leaves, &filters, &mut []);
    }
    // provenance leaves: input occurrences first, then acceptors in order
    let n_in = inputs.len();
    let mut order: Vec<usize> = (0..part.leaves.len()).collect();
    order.sort_by_key(|&l| {
        if part.leaves[l] >= n_in {
            (1, part.leaves[l])
        } else {
            (0, l)
        }
    });
    let p = if order.iter().enumerate().all(|(i, &l)| i == l) {
        part.p
    } else {
        part.p.permute_leaves(&order)
    };
    let leaf_inputs: Vec<usize> = order.iter().map(|&l| part.leaves[l]).collect();
    let (comps, cyclic) = components(&part.m);
    Ok(Plan {
        machine: part.m,
        provenance: p,
        leaf_inputs,
        acceptors: ctx.acceptors,
        num_components: comps.iter().map(|&c| c as usize + 1).max().unwrap_or(0),
        components: comps,
        component_cyclic: cyclic,
        stats: ctx.stats,
    })
}

/// One compilation request of [`compile_plan_batch`]: the inputs, the
/// recipe, and the observation.
pub type PlanJob<'a, W> = (&'a [MultiTapeFst<W>], &'a Recipe, &'a [Option<Vec<Label>>]);

/// Compiles many plans with the same options; in parallel with the
/// `parallel` feature. Results are in input order and each equals
/// [`compile_plan`]'s for its request.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::multitape::MultiTapeFst;
/// use arcweight::plan::{PlanOptions, Recipe, compile_plan_batch};
///
/// let mut a = MultiTapeFst::<LogWeight>::new(2);
/// let s = a.add_state();
/// a.set_start(s);
/// a.set_final(s, LogWeight::one());
/// a.add_arc(s, &[1, 1], LogWeight::new(0.5), s)?;
/// let inputs = [a];
/// let recipe = Recipe::Leaf(0);
/// let (o1, o2) = ([Some(vec![1]), None], [Some(vec![1, 1]), None]);
/// let plans = compile_plan_batch(
///     &[(&inputs[..], &recipe, &o1[..]), (&inputs[..], &recipe, &o2[..])],
///     &PlanOptions::default(),
/// );
/// assert_eq!(plans[0].as_ref().unwrap().machine.num_states(), 2);
/// assert_eq!(plans[1].as_ref().unwrap().machine.num_states(), 3);
/// # Ok::<(), arcweight::Error>(())
/// ```
pub fn compile_plan_batch<W: Semiring>(
    jobs: &[PlanJob<'_, W>],
    options: &PlanOptions,
) -> Vec<Result<Plan<W>>> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        jobs.par_iter()
            .map(|(i, r, o)| compile_plan(i, r, o, options))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        jobs.iter()
            .map(|(i, r, o)| compile_plan(i, r, o, options))
            .collect()
    }
}

fn compose_options<W: Semiring>(ctx: &Ctx<'_, W>) -> ComposeOptions {
    ComposeOptions {
        max_states: Some(ctx.options.state_budget()),
        max_work: Some(ctx.options.work_budget()),
        ..ComposeOptions::default()
    }
}

/// Adds a step's stats to the total and checks the total against the
/// budgets.
fn charge<W: Semiring>(ctx: &mut Ctx<'_, W>, s: ComposeStats, step: &'static str) -> Result<()> {
    ctx.stats = ctx.stats + s;
    {
        let limit = ctx.options.state_budget();
        if ctx.stats.visited_states > limit {
            return Err(Error::BudgetExceeded {
                algorithm: step,
                limit,
            });
        }
    }
    {
        let limit = ctx.options.work_budget();
        if ctx.stats.examined_arcs > limit {
            return Err(Error::WorkBudgetExceeded {
                algorithm: step,
                limit,
            });
        }
    }
    Ok(())
}

fn arc_offsets_of<W: Semiring>(m: &MultiTapeFst<W>) -> Vec<usize> {
    let mut o = Vec::with_capacity(m.num_states() + 1);
    let mut acc = 0;
    o.push(0);
    for q in 0..m.num_states() {
        acc += m.arcs(q as StateId).len();
        o.push(acc);
    }
    o
}

fn identity<W: Semiring>(m: &MultiTapeFst<W>) -> Provenance {
    let counts: Vec<usize> = (0..m.num_states())
        .map(|q| m.arcs(q as StateId).len())
        .collect();
    let finals: Vec<bool> = (0..m.num_states())
        .map(|q| m.final_weight(q as StateId).is_some())
        .collect();
    Provenance::identity(&counts, &finals)
}

/// Combines an operation's result with the provenances of its inputs.
fn lift<W: Semiring>(m: MultiTapeFst<W>, op: &Provenance, inputs: &[&Part<W>]) -> Result<Part<W>> {
    let offsets: Vec<Vec<usize>> = inputs.iter().map(|x| arc_offsets_of(&x.m)).collect();
    let offs: Vec<&[usize]> = offsets.iter().map(Vec::as_slice).collect();
    let provs: Vec<&Provenance> = inputs.iter().map(|x| &x.p).collect();
    let p = Provenance::substitute(op, &provs, &offs)?;
    let leaves = inputs
        .iter()
        .flat_map(|x| x.leaves.iter().copied())
        .collect();
    Ok(Part { m, p, leaves })
}

/// Records the observed words in `ctx` (in tape order, after the
/// recipe's condition nodes) and returns, per result tape, the index of its
/// observed word.
fn register_observation<W: Semiring>(
    ctx: &mut Ctx<'_, W>,
    recipe: &Recipe,
    observation: &[Option<Vec<Label>>],
) -> Result<Vec<Option<usize>>> {
    ctx.conditions = count_conditions(recipe);
    let mut ids = Vec::with_capacity(observation.len());
    for (t, o) in observation.iter().enumerate() {
        match o {
            Some(w) => {
                if w.contains(&0) {
                    return Err(Error::InvalidOperation(
                        "an observed word may not contain epsilon (label 0)".into(),
                    ));
                }
                ids.push(Some(ctx.observed.len()));
                ctx.observed.push((t, w.clone()));
            }
            None => ids.push(None),
        }
    }
    Ok(ids)
}

fn eval<W: Semiring>(ctx: &mut Ctx<'_, W>, r: &Recipe) -> Result<Part<W>> {
    eval_obs(ctx, r, &[])
}

/// Evaluates `r` conditioned on the observed words `obs` names per result
/// tape (`obs` is empty or has one entry per result tape). Nodes that map
/// their result tapes one to one onto operand tapes pass the observation
/// to the operands; leaves, unions, concatenations and closures condition
/// their own result.
fn eval_obs<W: Semiring>(
    ctx: &mut Ctx<'_, W>,
    r: &Recipe,
    obs: &[Option<usize>],
) -> Result<Part<W>> {
    if obs.iter().all(Option::is_none) {
        return eval_node(ctx, r, &[]);
    }
    if tape_count(ctx.inputs, r) != Some(obs.len()) {
        // malformed: evaluation reports why
        eval_node(ctx, r, &[])?;
        return Err(Error::InvalidOperation(format!(
            "{} observed tapes for an operand with another tape count",
            obs.len()
        )));
    }
    eval_node(ctx, r, obs)
}

fn eval_node<W: Semiring>(
    ctx: &mut Ctx<'_, W>,
    r: &Recipe,
    obs: &[Option<usize>],
) -> Result<Part<W>> {
    let observed = !obs.is_empty();
    let none = |n: usize| vec![None; n];
    match r {
        Recipe::Leaf(i) => {
            let m = ctx.inputs.get(*i).ok_or_else(|| {
                Error::InvalidOperation(format!(
                    "leaf {i} out of range: {} inputs",
                    ctx.inputs.len()
                ))
            })?;
            let part = Part {
                m: m.clone(),
                p: identity(m),
                leaves: vec![*i],
            };
            if observed {
                observe(ctx, part, obs)
            } else {
                Ok(part)
            }
        }
        Recipe::Compose(children) => {
            let mut parts = if observed && !children.is_empty() {
                // tape 0 is the first operand's tape 0, tape 1 the last
                // operand's tape 1.
                let last = children.len() - 1;
                let mut parts = Vec::with_capacity(children.len());
                for (j, c) in children.iter().enumerate() {
                    let o = [
                        if j == 0 { obs[0] } else { None },
                        if j == last { obs[1] } else { None },
                    ];
                    parts.push(eval_obs(ctx, c, &o)?);
                }
                parts
            } else {
                eval_all(ctx, children, "composition")?
            };
            for x in &parts {
                require_tapes(&x.m, 2, "composition")?;
            }
            let mut acc = parts.remove(0);
            for next in parts {
                let joined = join_parts(ctx, &acc, 1, &next, 0)?;
                // tapes: acc 0, acc 1 (shared), next 1: keep 0 and 2
                acc = select(joined, &[0, 2])?;
            }
            Ok(acc)
        }
        Recipe::Intersect(children) => {
            let mut parts = if observed && !children.is_empty() {
                // the intersection is a subset of the first operand.
                let mut parts = Vec::with_capacity(children.len());
                for (j, c) in children.iter().enumerate() {
                    if j == 0 {
                        parts.push(eval_obs(ctx, c, obs)?);
                    } else {
                        parts.push(eval(ctx, c)?);
                    }
                }
                parts
            } else {
                eval_all(ctx, children, "intersection")?
            };
            let t = parts[0].m.num_tapes();
            for x in &parts {
                require_tapes(&x.m, t, "intersection")?;
            }
            let mut acc = parts.remove(0);
            for next in parts {
                let mut j = join_parts(ctx, &acc, 0, &next, 0)?;
                // tapes: acc 0..t, then next 1..t at positions t..2t-1
                for k in 1..t {
                    j = auto_intersect_part(ctx, j, k, t + k - 1, ctx.options.max_delay)?;
                }
                let keep: Vec<usize> = (0..t).collect();
                acc = select(j, &keep)?;
            }
            Ok(acc)
        }
        Recipe::Join {
            left,
            right,
            left_tape,
            right_tape,
            keep_shared,
        } => {
            let (l, r) = if observed {
                let nl = tape_count(ctx.inputs, left).unwrap_or(0);
                let nr = tape_count(ctx.inputs, right).unwrap_or(0);
                let mut lo = none(nl);
                let mut ro = none(nr);
                for (u, &o) in obs.iter().enumerate() {
                    // the tape of the join before the shared tape is dropped
                    let t = if *keep_shared || u < *left_tape {
                        u
                    } else {
                        u + 1
                    };
                    if t < nl {
                        lo[t] = o;
                    } else {
                        let k = t - nl;
                        ro[if k < *right_tape { k } else { k + 1 }] = o;
                    }
                }
                (eval_obs(ctx, left, &lo)?, eval_obs(ctx, right, &ro)?)
            } else {
                (eval(ctx, left)?, eval(ctx, right)?)
            };
            let j = join_parts(ctx, &l, *left_tape, &r, *right_tape)?;
            if *keep_shared {
                Ok(j)
            } else {
                let keep: Vec<usize> = (0..j.m.num_tapes()).filter(|t| t != left_tape).collect();
                select(j, &keep)
            }
        }
        Recipe::Union(children) => {
            if observed && !children.is_empty() {
                // every operand is conditioned on the words; a state of the
                // union stands for a state of one operand, so the operands'
                // acceptors of one tape merge into one leaf.
                let mut parts = Vec::with_capacity(children.len());
                for c in children {
                    parts.push(eval_obs(ctx, c, obs)?);
                }
                let part = union(&parts)?;
                merge_observed_leaves(ctx, part)
            } else {
                let parts = eval_all(ctx, children, "union")?;
                union(&parts)
            }
        }
        // the observed word may be split across the operands: condition
        // the result.
        Recipe::Concat(children) => {
            let parts = eval_all(ctx, children, "concatenation")?;
            let part = concat(&parts)?;
            if observed {
                observe(ctx, part, obs)
            } else {
                Ok(part)
            }
        }
        Recipe::Closure(child) => {
            let c = eval(ctx, child)?;
            let part = closure(&c)?;
            if observed {
                observe(ctx, part, obs)
            } else {
                Ok(part)
            }
        }
        Recipe::Project { child, tapes } => {
            let c = if observed {
                let n = tape_count(ctx.inputs, child).unwrap_or(0);
                let mut co = none(n);
                for (u, &t) in tapes.iter().enumerate() {
                    if t < n {
                        co[t] = obs[u];
                    }
                }
                eval_obs(ctx, child, &co)?
            } else {
                eval(ctx, child)?
            };
            select(c, tapes)
        }
        Recipe::Invert(child) => {
            let c = if observed {
                let co: Vec<Option<usize>> = obs.iter().rev().copied().collect();
                eval_obs(ctx, child, &co)?
            } else {
                eval(ctx, child)?
            };
            let tapes: Vec<usize> = (0..c.m.num_tapes()).rev().collect();
            select(c, &tapes)
        }
        Recipe::Condition {
            child,
            tape,
            word,
            drop_tape,
        } => {
            let c = if observed && *drop_tape {
                // the result's tapes are the operand's without `tape`
                let n = tape_count(ctx.inputs, child).unwrap_or(0);
                let mut co = none(n);
                for (u, &o) in obs.iter().enumerate() {
                    let t = if u < *tape { u } else { u + 1 };
                    if t < n {
                        co[t] = o;
                    }
                }
                eval_obs(ctx, child, &co)?
            } else {
                eval_obs(ctx, child, obs)?
            };
            let c = condition(ctx, c, *tape, word)?;
            if *drop_tape {
                let keep: Vec<usize> = (0..c.m.num_tapes()).filter(|t| t != tape).collect();
                select(c, &keep)
            } else {
                Ok(c)
            }
        }
        Recipe::Trim(child) => {
            let c = eval_obs(ctx, child, obs)?;
            trim(c)
        }
        Recipe::AutoIntersect {
            child,
            tape_a,
            tape_b,
            max_delay,
        } => {
            let c = eval_obs(ctx, child, obs)?;
            auto_intersect_part(ctx, c, *tape_a, *tape_b, *max_delay)
        }
    }
}

/// Merges the provenance leaves of `c` that are the same observed acceptor
/// (they come from exclusive operands of a union) into the first of them.
fn merge_observed_leaves<W: Semiring>(ctx: &Ctx<'_, W>, c: Part<W>) -> Result<Part<W>> {
    let base = ctx.inputs.len() + ctx.conditions;
    let mut map = Vec::with_capacity(c.leaves.len());
    let mut leaves: Vec<usize> = Vec::new();
    for &id in &c.leaves {
        let existing = (id >= base)
            .then(|| leaves.iter().position(|&x| x == id))
            .flatten();
        match existing {
            Some(k) => map.push(k),
            None => {
                map.push(leaves.len());
                leaves.push(id);
            }
        }
    }
    if leaves.len() == c.leaves.len() {
        return Ok(c);
    }
    let p = c.p.merge_leaves(&map, leaves.len())?;
    Ok(Part { m: c.m, p, leaves })
}

fn eval_all<W: Semiring>(
    ctx: &mut Ctx<'_, W>,
    children: &[Recipe],
    what: &str,
) -> Result<Vec<Part<W>>> {
    if children.is_empty() {
        return Err(Error::InvalidOperation(format!("{what} of no operands")));
    }
    children.iter().map(|c| eval(ctx, c)).collect()
}

fn require_tapes<W: Semiring>(m: &MultiTapeFst<W>, t: usize, what: &str) -> Result<()> {
    if m.num_tapes() == t {
        Ok(())
    } else {
        Err(Error::InvalidOperation(format!(
            "{what} needs operands with {t} tapes, got {}",
            m.num_tapes()
        )))
    }
}

fn join_parts<W: Semiring>(
    ctx: &mut Ctx<'_, W>,
    l: &Part<W>,
    lt: usize,
    r: &Part<W>,
    rt: usize,
) -> Result<Part<W>> {
    let opts = compose_options(ctx);
    let (m, p, s) = match ctx.options.filter {
        PlanFilter::Sequence => {
            join_with_options(&l.m, lt, &r.m, rt, SequenceFilter::default(), &opts)?
        }
        PlanFilter::AltSequence => {
            join_with_options(&l.m, lt, &r.m, rt, AltSequenceFilter::default(), &opts)?
        }
        PlanFilter::Match => join_with_options(&l.m, lt, &r.m, rt, MatchFilter::default(), &opts)?,
    };
    charge(ctx, s, "plan (join)")?;
    refold(ctx, lift(m, &p, &[l, r])?)
}

fn auto_intersect_part<W: Semiring>(
    ctx: &mut Ctx<'_, W>,
    c: Part<W>,
    a: usize,
    b: usize,
    max_delay: usize,
) -> Result<Part<W>> {
    let opts = compose_options(ctx);
    let (m, p, s) = auto_intersect_with(&c.m, a, b, max_delay, &opts)?;
    charge(ctx, s, "plan (auto-intersection)")?;
    // each arc and final weight copies one of `c`'s, already in canonical
    // order, so there is nothing to refold
    lift(m, &p, &[&c])
}

/// Sets every arc and final weight of `c` to the product of the leaf
/// weights its provenance lists, multiplied in the canonical order of
/// [`Provenance`]: leaf by leaf, each factor times the product of those
/// before it.
///
/// A join multiplies the stored weights of its operands, and an operand
/// that is itself a composition stores the product of its own leaves:
/// joining `a` with the composition of `b` and `c` forms `a ⊗ (b ⊗ c)`,
/// where the provenance law requires `(a ⊗ b) ⊗ c`. The two groupings differ in the last bits in the log,
/// probability and real semirings, so the weights are formed again from
/// the leaves, as [`compose`](crate::algorithms::compose) forms them
/// through nested operands. Acceptor leaves (conditions and observations)
/// have weight one.
fn refold<W: Semiring>(ctx: &Ctx<'_, W>, mut c: Part<W>) -> Result<Part<W>> {
    use crate::algorithms::compose::WeightSource;
    if c.p.is_reweighted() || c.leaves.len() < 2 {
        return Ok(c);
    }
    let missing =
        || Error::Algorithm("plan provenance names a leaf weight that does not exist".into());
    let arc_weight = |k: usize, r: &ArcRef| -> Result<W> {
        match ctx.inputs.get(c.leaves[k]) {
            Some(m) => m
                .arcs(r.state)
                .get(r.position as usize)
                .map(|a| a.weight.clone())
                .ok_or_else(missing),
            None => Ok(W::one()),
        }
    };
    let final_weight = |k: usize, q: StateId| -> Result<W> {
        match ctx.inputs.get(c.leaves[k]) {
            Some(m) => m.final_weight(q).cloned().ok_or_else(missing),
            None => Ok(W::one()),
        }
    };
    let times = |acc: Option<W>, w: W| Some(acc.map_or(w.clone(), |a| a.times(&w)));
    let n = c.leaves.len();
    let mut g = 0usize;
    for q in 0..c.m.num_states() as StateId {
        let mut arcs = c.m.arcs(q).to_vec();
        for a in &mut arcs {
            let mut acc = None;
            for k in 0..n {
                for src in c.p.arc_sources(g, k) {
                    acc = times(
                        acc,
                        match src {
                            WeightSource::Arc(r) => arc_weight(k, r)?,
                            WeightSource::Final(s) => final_weight(k, *s)?,
                        },
                    );
                }
            }
            a.weight = acc.unwrap_or_else(W::one);
            g += 1;
        }
        c.m.set_arcs_unchecked(q, arcs);
        if c.m.final_weight(q).is_some() {
            let mut acc = None;
            for k in 0..n {
                for r in c.p.final_arc_sources(q, k) {
                    acc = times(acc, arc_weight(k, r)?);
                }
                for &s in c.p.final_sources(q, k) {
                    acc = times(acc, final_weight(k, s)?);
                }
            }
            c.m.set_final(q, acc.unwrap_or_else(W::one));
        }
    }
    Ok(c)
}

/// Projection and permutation keep states and arcs, so the provenance is
/// unchanged.
fn select<W: Semiring>(c: Part<W>, tapes: &[usize]) -> Result<Part<W>> {
    let m = c.m.select_tapes(tapes)?;
    Ok(Part {
        m,
        p: c.p,
        leaves: c.leaves,
    })
}

fn condition<W: Semiring>(
    ctx: &mut Ctx<'_, W>,
    c: Part<W>,
    tape: usize,
    word: &[Label],
) -> Result<Part<W>> {
    if tape >= c.m.num_tapes() {
        return Err(Error::InvalidOperation(format!(
            "condition on tape {tape} of a machine with {} tapes",
            c.m.num_tapes()
        )));
    }
    if word.contains(&0) {
        return Err(Error::InvalidOperation(
            "an observed word may not contain epsilon (label 0)".into(),
        ));
    }
    let mut acc = MultiTapeFst::<W>::new(1);
    let mut q = acc.add_state();
    acc.set_start(q);
    for &l in word {
        let n = acc.add_state();
        acc.add_arc(q, &[l], W::one(), n)?;
        q = n;
    }
    acc.set_final(q, W::one());
    let k = ctx.acceptors.len();
    ctx.acceptors.push((tape, word.to_vec()));
    let leaf = Part {
        p: identity(&acc),
        m: acc,
        leaves: vec![ctx.inputs.len() + k],
    };
    // join(child tape, acceptor tape 0): the result keeps the child's tapes
    join_parts(ctx, &c, tape, &leaf, 0)
}

/// Conditions every observed tape of `c` on its word at once: the product of
/// `c` with one linear acceptor per observed tape, built breadth-first from
/// the start state, so only accessible states are created and the work is
/// counted from the start of the product.
///
/// `obs` names, per tape of `c`, the index of its word in `ctx.observed`
/// (or `None`); the acceptor of word `i` is the provenance leaf
/// `inputs.len() + ctx.conditions + i`.
///
/// A product state is `(q, positions)`. An arc of `q` whose label on each
/// observed tape `t` is epsilon or `word_t[pos_t]` moves to its target with
/// the positions of the tapes it reads advanced; the acceptors have no
/// epsilon arcs, so each path of `c` consistent with the words gives exactly
/// one product path, as the joins of [`condition`] do. Each state's arcs
/// are found through an index of its arcs by their observed labels (at most
/// `2^k` lookups for `k` observed tapes), so the cost is proportional to the
/// arcs that match rather than to all arcs. Provenance lists the acceptor
/// arcs read and the acceptors' final states, as the joins do.
fn observe<W: Semiring>(
    ctx: &mut Ctx<'_, W>,
    c: Part<W>,
    obs: &[Option<usize>],
) -> Result<Part<W>> {
    use rustc_hash::FxHashMap;
    use smallvec::SmallVec;
    type Key = SmallVec<[Label; 4]>;

    let tapes: Vec<usize> = (0..obs.len()).filter(|&t| obs[t].is_some()).collect();
    let ids: Vec<usize> = tapes.iter().map(|&t| obs[t].expect("observed")).collect();
    let all_words: Vec<Vec<Label>> = ids.iter().map(|&i| ctx.observed[i].1.clone()).collect();
    let words: Vec<&[Label]> = all_words.iter().map(Vec::as_slice).collect();
    let k = tapes.len();
    let base = ctx.inputs.len() + ctx.conditions;
    let acc_leaves: Vec<usize> = ids.iter().map(|&i| base + i).collect();

    let m = &c.m;
    let mut out = MultiTapeFst::<W>::new(m.num_tapes());
    out.copy_symbols_from(m);
    // provenance is built directly over the leaves of `c` followed by the
    // acceptors (what substituting a product provenance would give).
    let nl = c.p.num_leaves();
    let mut op = Provenance::new(nl + k, c.p.num_nodes());
    let c_offsets = arc_offsets_of(m);
    let mut leaves_out: Vec<usize> = c.leaves.clone();
    leaves_out.extend(acc_leaves.iter().copied());
    let mut stats = ComposeStats::default();
    let Some(start) = m.start() else {
        return Ok(Part {
            m: out,
            p: op,
            leaves: leaves_out,
        });
    };
    // per machine state, its arcs indexed by their observed labels; up to
    // four labels are packed into one integer key.
    let packed = k <= 4;
    let pack = |labels: &[Label]| -> u128 {
        labels
            .iter()
            .fold(0u128, |acc, &l| (acc << 32) | u128::from(l))
    };
    let mut index: Vec<Option<FxHashMap<u128, Vec<u32>>>> = vec![None; m.num_states()];
    let mut index_wide: Vec<Option<FxHashMap<Key, Vec<u32>>>> = vec![None; m.num_states()];
    // product state numbers: a dense table over (q, positions) when it is
    // small enough, a hash map otherwise.
    let radix: Vec<usize> = words.iter().map(|w| w.len() + 1).collect();
    let cells = radix
        .iter()
        .try_fold(m.num_states(), |acc, &r| acc.checked_mul(r))
        .filter(|&c| c <= 1 << 26);
    let mut dense: Vec<StateId> = match cells {
        Some(c) => vec![NO_STATE_ID; c],
        None => Vec::new(),
    };
    let cell = |q: StateId, pos: &[Label]| -> usize {
        let mut c = q as usize;
        for i in 0..k {
            c = c * radix[i] + pos[i] as usize;
        }
        c
    };
    let mut ids: FxHashMap<(StateId, Key), StateId> = FxHashMap::default();
    let mut queue: Vec<(StateId, Key)> = Vec::new();
    let start_key: Key = SmallVec::from_elem(0, k);
    if cells.is_some() {
        dense[cell(start, &start_key)] = 0;
    } else {
        ids.insert((start, start_key.clone()), 0);
    }
    queue.push((start, start_key));
    out.add_state();
    out.set_start(0);
    let mut leaf_states: Vec<StateId> = vec![0; nl + k];
    let mut head = 0;
    let mut combo: Key = SmallVec::from_elem(0, k);
    let mut fin: Vec<(usize, StateId)> = Vec::new();
    let mut fin_arcs: Vec<(usize, ArcRef)> = Vec::new();
    while head < queue.len() {
        let q = queue[head].0;
        let pos = std::mem::take(&mut queue[head].1);
        let s = head as StateId;
        head += 1;
        stats.visited_states += 1;
        {
            let limit = ctx.options.state_budget();
            if ctx.stats.visited_states + stats.visited_states > limit {
                return Err(Error::BudgetExceeded {
                    algorithm: "plan (observation)",
                    limit,
                });
            }
        }
        leaf_states[..nl].copy_from_slice(c.p.leaf_states(q));
        for i in 0..k {
            leaf_states[nl + i] = pos[i];
        }
        fin.clear();
        fin_arcs.clear();
        let complete = (0..k).all(|i| pos[i] as usize == words[i].len());
        if complete {
            if let Some(w) = m.final_weight(q) {
                out.set_final(s, w.clone());
                for l in 0..nl {
                    for &r in c.p.final_arc_sources(q, l) {
                        fin_arcs.push((l, r));
                    }
                    for &f in c.p.final_sources(q, l) {
                        fin.push((l, f));
                    }
                }
                for i in 0..k {
                    fin.push((nl + i, pos[i]));
                }
            }
        }
        op.push_state_with_final_arcs(&leaf_states, c.p.filter_states(q), &mut fin, &mut fin_arcs);
        if packed {
            index[q as usize].get_or_insert_with(|| {
                let mut h: FxHashMap<u128, Vec<u32>> = FxHashMap::default();
                for (j, a) in m.arcs(q).iter().enumerate() {
                    let key: Key = tapes.iter().map(|&t| a.labels[t]).collect();
                    h.entry(pack(&key)).or_default().push(j as u32);
                }
                h
            });
        } else {
            index_wide[q as usize].get_or_insert_with(|| {
                let mut h: FxHashMap<Key, Vec<u32>> = FxHashMap::default();
                for (j, a) in m.arcs(q).iter().enumerate() {
                    let key: Key = tapes.iter().map(|&t| a.labels[t]).collect();
                    h.entry(key).or_default().push(j as u32);
                }
                h
            });
        }
        let mut state_arcs: Vec<crate::multitape::MultiTapeArc<W>> = Vec::with_capacity(4);
        // every choice of epsilon or the next symbol on each observed tape.
        for mask in 0u32..(1u32 << k) {
            let mut ok = true;
            for i in 0..k {
                if mask & (1 << i) != 0 {
                    match words[i].get(pos[i] as usize) {
                        Some(&l) => combo[i] = l,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                } else {
                    combo[i] = 0;
                }
            }
            if !ok {
                continue;
            }
            let found = if packed {
                index[q as usize]
                    .as_ref()
                    .and_then(|h| h.get(&pack(&combo)))
            } else {
                index_wide[q as usize].as_ref().and_then(|h| h.get(&combo))
            };
            let Some(list) = found else {
                continue;
            };
            for &j in list {
                stats.examined_arcs += 1;
                let a = &m.arcs(q)[j as usize];
                let mut npos = pos.clone();
                for i in 0..k {
                    if mask & (1 << i) != 0 {
                        npos[i] += 1;
                    }
                }
                let existing = if cells.is_some() {
                    Some(dense[cell(a.nextstate, &npos)]).filter(|&t| t != NO_STATE_ID)
                } else {
                    ids.get(&(a.nextstate, npos.clone())).copied()
                };
                let t = match existing {
                    Some(t) => t,
                    None => {
                        let t = queue.len() as StateId;
                        if cells.is_some() {
                            dense[cell(a.nextstate, &npos)] = t;
                        } else {
                            ids.insert((a.nextstate, npos.clone()), t);
                        }
                        queue.push((a.nextstate, npos));
                        out.add_state();
                        t
                    }
                };
                state_arcs.push(crate::multitape::MultiTapeArc {
                    labels: a.labels.clone(),
                    weight: a.weight.clone(),
                    nextstate: t,
                });
                let mut refs: SmallVec<[(usize, WeightSource); 8]> = SmallVec::new();
                let g = c_offsets[q as usize] + j as usize;
                for l in 0..nl {
                    for &src in c.p.arc_sources(g, l) {
                        refs.push((l, src));
                    }
                }
                for i in 0..k {
                    if mask & (1 << i) != 0 {
                        refs.push((
                            nl + i,
                            WeightSource::Arc(ArcRef {
                                state: pos[i],
                                position: 0,
                            }),
                        ));
                    }
                }
                op.push_arc(&mut refs);
            }
        }
        out.set_arcs_unchecked(s, state_arcs);
        {
            let limit = ctx.options.work_budget();
            if ctx.stats.examined_arcs + stats.examined_arcs > limit {
                return Err(Error::WorkBudgetExceeded {
                    algorithm: "plan (observation)",
                    limit,
                });
            }
        }
    }
    charge(ctx, stats, "plan (observation)")?;
    Ok(Part {
        m: out,
        p: op,
        leaves: leaves_out,
    })
}

/// The states of `m` reachable from the start state, and those from which a
/// final state is reachable.
fn live_states<W: Semiring>(m: &MultiTapeFst<W>) -> Vec<bool> {
    let n = m.num_states();
    let mut acc = vec![false; n];
    let mut stack: Vec<StateId> = m.start().into_iter().collect();
    for &s in &stack {
        acc[s as usize] = true;
    }
    // predecessors in compressed rows.
    let mut pred_off = vec![0usize; n + 1];
    for q in 0..n {
        for a in m.arcs(q as StateId) {
            pred_off[a.nextstate as usize + 1] += 1;
        }
    }
    for q in 0..n {
        pred_off[q + 1] += pred_off[q];
    }
    let mut fill = pred_off.clone();
    let mut preds = vec![0 as StateId; pred_off[n]];
    for q in 0..n {
        for a in m.arcs(q as StateId) {
            let t = a.nextstate as usize;
            preds[fill[t]] = q as StateId;
            fill[t] += 1;
        }
    }
    while let Some(q) = stack.pop() {
        for a in m.arcs(q) {
            if !acc[a.nextstate as usize] {
                acc[a.nextstate as usize] = true;
                stack.push(a.nextstate);
            }
        }
    }
    let mut co = vec![false; n];
    let mut stack: Vec<StateId> = (0..n as StateId)
        .filter(|&q| m.final_weight(q).is_some())
        .collect();
    for &s in &stack {
        co[s as usize] = true;
    }
    while let Some(q) = stack.pop() {
        for &p in &preds[pred_off[q as usize]..pred_off[q as usize + 1]] {
            if !co[p as usize] {
                co[p as usize] = true;
                stack.push(p);
            }
        }
    }
    acc.iter().zip(&co).map(|(a, c)| *a && *c).collect()
}

/// Whether the states are numbered in the breadth-first order from the
/// start state that [`trim`] produces.
fn is_breadth_first<W: Semiring>(m: &MultiTapeFst<W>) -> bool {
    let n = m.num_states();
    let Some(s) = m.start() else {
        return n == 0;
    };
    if s != 0 {
        return false;
    }
    let mut next = 1usize;
    for q in 0..n {
        if q >= next {
            return false; // not reached from the start
        }
        for a in m.arcs(q as StateId) {
            let t = a.nextstate as usize;
            if t >= next {
                if t != next {
                    return false;
                }
                next += 1;
            }
        }
    }
    next == n
}

/// Keeps the live states and the arcs between them, numbering the states in
/// breadth-first order from the start state (so the start state is 0) and
/// keeping each state's arcs in their order.
fn trim<W: Semiring>(c: Part<W>) -> Result<Part<W>> {
    let live = live_states(&c.m);
    if live.iter().all(|&l| l) && is_breadth_first(&c.m) {
        // nothing to remove and the numbering is already the one trim
        // gives: the identity.
        return Ok(c);
    }
    let mut new_id = vec![NO_STATE_ID; live.len()];
    let mut order: Vec<StateId> = Vec::new();
    if let Some(s) = c.m.start() {
        if live[s as usize] {
            new_id[s as usize] = 0;
            order.push(s);
            let mut head = 0;
            while head < order.len() {
                let q = order[head];
                head += 1;
                for a in c.m.arcs(q) {
                    let t = a.nextstate as usize;
                    if live[t] && new_id[t] == NO_STATE_ID {
                        new_id[t] = order.len() as StateId;
                        order.push(a.nextstate);
                    }
                }
            }
        }
    }
    let mut out = MultiTapeFst::<W>::new(c.m.num_tapes());
    out.copy_symbols_from(&c.m);
    for _ in &order {
        out.add_state();
    }
    let mut op = Provenance::new(1, 0);
    for &qs in &order {
        let q = qs as usize;
        let mut fin = Vec::new();
        if let Some(w) = c.m.final_weight(qs) {
            out.set_final(new_id[q], w.clone());
            fin.push((0, qs));
        }
        op.push_state(&[qs], &[], &mut fin);
        for (position, a) in c.m.arcs(qs).iter().enumerate() {
            if !live[a.nextstate as usize] {
                continue;
            }
            out.add_arc(
                new_id[q],
                &a.labels,
                a.weight.clone(),
                new_id[a.nextstate as usize],
            )?;
            op.push_arc(&mut [(
                0,
                WeightSource::Arc(ArcRef {
                    state: qs,
                    position: position as u32,
                }),
            )]);
        }
    }
    if !order.is_empty() {
        out.set_start(0);
    }
    lift(out, &op, &[&c])
}

/// Union of operands with equal tape counts: a new start state with an
/// epsilon arc of weight one to each operand's start state.
fn union<W: Semiring>(parts: &[Part<W>]) -> Result<Part<W>> {
    let t = parts[0].m.num_tapes();
    for x in parts {
        require_tapes(&x.m, t, "union")?;
    }
    let eps = vec![0; t];
    let mut out = MultiTapeFst::<W>::new(t);
    let machines: Vec<&MultiTapeFst<W>> = parts.iter().map(|x| &x.m).collect();
    out.set_all_symbols(MultiTapeFst::joint_symbols("union", &machines)?);
    let mut op = Provenance::new(parts.len(), 0);
    let start = out.add_state();
    out.set_start(start);
    let mut none = vec![NO_STATE_ID; parts.len()];
    // states: the new start, then each operand's states
    let mut base = Vec::with_capacity(parts.len());
    for x in parts {
        base.push(out.num_states() as StateId);
        for _ in 0..x.m.num_states() {
            out.add_state();
        }
    }
    op.push_state(&none, &[], &mut Vec::new());
    for (i, x) in parts.iter().enumerate() {
        if let Some(s) = x.m.start() {
            out.add_arc(start, &eps, W::one(), base[i] + s)?;
            op.push_arc(&mut []);
        }
    }
    for (i, x) in parts.iter().enumerate() {
        copy_into(&mut out, &mut op, &x.m, i, base[i], &mut none, true)?;
    }
    let refs: Vec<&Part<W>> = parts.iter().collect();
    lift(out, &op, &refs)
}

/// Copies `m` into `out` at offset `base` as operand `i` of `op`; with
/// `keep_finals`, final weights are copied (otherwise the caller handles
/// them).
fn copy_into<W: Semiring>(
    out: &mut MultiTapeFst<W>,
    op: &mut Provenance,
    m: &MultiTapeFst<W>,
    i: usize,
    base: StateId,
    none: &mut [StateId],
    keep_finals: bool,
) -> Result<()> {
    for q in 0..m.num_states() as StateId {
        none[i] = q;
        let mut fin = Vec::new();
        if keep_finals {
            if let Some(w) = m.final_weight(q) {
                out.set_final(base + q, w.clone());
                fin.push((i, q));
            }
        }
        op.push_state(none, &[], &mut fin);
        none[i] = NO_STATE_ID;
        for (position, a) in m.arcs(q).iter().enumerate() {
            out.add_arc(base + q, &a.labels, a.weight.clone(), base + a.nextstate)?;
            op.push_arc(&mut [(
                i,
                WeightSource::Arc(ArcRef {
                    state: q,
                    position: position as u32,
                }),
            )]);
        }
    }
    Ok(())
}

/// Concatenation in order: every final state of an operand gets an epsilon
/// arc, weighted by its final weight, to the next operand's start state;
/// only the last operand's final states stay final.
fn concat<W: Semiring>(parts: &[Part<W>]) -> Result<Part<W>> {
    let t = parts[0].m.num_tapes();
    for x in parts {
        require_tapes(&x.m, t, "concatenation")?;
    }
    let eps = vec![0; t];
    let mut out = MultiTapeFst::<W>::new(t);
    let machines: Vec<&MultiTapeFst<W>> = parts.iter().map(|x| &x.m).collect();
    out.set_all_symbols(MultiTapeFst::joint_symbols("concat", &machines)?);
    let mut op = Provenance::new(parts.len(), 0);
    if parts.iter().any(|x| x.m.start().is_none()) {
        let refs: Vec<&Part<W>> = parts.iter().collect();
        return lift(out, &op, &refs);
    }
    let mut base = Vec::with_capacity(parts.len());
    for x in parts {
        base.push(out.num_states() as StateId);
        for _ in 0..x.m.num_states() {
            out.add_state();
        }
    }
    out.set_start(base[0] + parts[0].m.start().unwrap_or(0));
    let mut none = vec![NO_STATE_ID; parts.len()];
    let last = parts.len() - 1;
    for (i, x) in parts.iter().enumerate() {
        for q in 0..x.m.num_states() as StateId {
            none[i] = q;
            let mut fin = Vec::new();
            if i == last {
                if let Some(w) = x.m.final_weight(q) {
                    out.set_final(base[i] + q, w.clone());
                    fin.push((i, q));
                }
            }
            op.push_state(&none, &[], &mut fin);
            none[i] = NO_STATE_ID;
            for (position, a) in x.m.arcs(q).iter().enumerate() {
                out.add_arc(
                    base[i] + q,
                    &a.labels,
                    a.weight.clone(),
                    base[i] + a.nextstate,
                )?;
                op.push_arc(&mut [(
                    i,
                    WeightSource::Arc(ArcRef {
                        state: q,
                        position: position as u32,
                    }),
                )]);
            }
            if i < last {
                if let Some(w) = x.m.final_weight(q) {
                    let next = base[i + 1] + parts[i + 1].m.start().unwrap_or(0);
                    out.add_arc(base[i] + q, &eps, w.clone(), next)?;
                    op.push_arc(&mut [(i, WeightSource::Final(q))]);
                }
            }
        }
    }
    let refs: Vec<&Part<W>> = parts.iter().collect();
    lift(out, &op, &refs)
}

/// Kleene closure: a new final start state with an epsilon arc to the
/// operand's start state, and from every final state of the operand an
/// epsilon arc, weighted by its final weight, back to the operand's start
/// state (the state stays final).
fn closure<W: Semiring>(c: &Part<W>) -> Result<Part<W>> {
    let t = c.m.num_tapes();
    let eps = vec![0; t];
    let mut out = MultiTapeFst::<W>::new(t);
    out.copy_symbols_from(&c.m);
    let mut op = Provenance::new(1, 0);
    let s = out.add_state();
    out.set_start(s);
    out.set_final(s, W::one());
    for _ in 0..c.m.num_states() {
        out.add_state();
    }
    op.push_state(&[NO_STATE_ID], &[], &mut Vec::new());
    if let Some(cs) = c.m.start() {
        out.add_arc(s, &eps, W::one(), 1 + cs)?;
        op.push_arc(&mut []);
    }
    for q in 0..c.m.num_states() as StateId {
        let mut fin = Vec::new();
        if let Some(w) = c.m.final_weight(q) {
            out.set_final(1 + q, w.clone());
            fin.push((0, q));
        }
        op.push_state(&[q], &[], &mut fin);
        for (position, a) in c.m.arcs(q).iter().enumerate() {
            out.add_arc(1 + q, &a.labels, a.weight.clone(), 1 + a.nextstate)?;
            op.push_arc(&mut [(
                0,
                WeightSource::Arc(ArcRef {
                    state: q,
                    position: position as u32,
                }),
            )]);
        }
        if let (Some(w), Some(cs)) = (c.m.final_weight(q), c.m.start()) {
            out.add_arc(1 + q, &eps, w.clone(), 1 + cs)?;
            op.push_arc(&mut [(0, WeightSource::Final(q))]);
        }
    }
    lift(out, &op, &[c])
}

/// Strongly connected components in topological order of the condensation
/// (Tarjan's algorithm gives them in reverse topological order), with a
/// cyclic flag per component.
fn components<W: Semiring>(m: &MultiTapeFst<W>) -> (Vec<u32>, Vec<bool>) {
    let n = m.num_states();
    let mut index = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut comp = vec![u32::MAX; n];
    let mut found: Vec<Vec<usize>> = Vec::new();
    let mut counter = 0u32;
    for root in 0..n {
        if index[root] != u32::MAX {
            continue;
        }
        // iterative depth-first search: (state, next arc position)
        let mut dfs: Vec<(usize, usize)> = vec![(root, 0)];
        index[root] = counter;
        low[root] = counter;
        counter += 1;
        stack.push(root);
        on_stack[root] = true;
        while let Some(&mut (v, ref mut k)) = dfs.last_mut() {
            let arcs = m.arcs(v as StateId);
            if *k < arcs.len() {
                let w = arcs[*k].nextstate as usize;
                *k += 1;
                if index[w] == u32::MAX {
                    index[w] = counter;
                    low[w] = counter;
                    counter += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    dfs.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                dfs.pop();
                if let Some(&(u, _)) = dfs.last() {
                    low[u] = low[u].min(low[v]);
                }
                if low[v] == index[v] {
                    let mut members = Vec::new();
                    loop {
                        let w = stack.pop().expect("tarjan stack");
                        on_stack[w] = false;
                        members.push(w);
                        if w == v {
                            break;
                        }
                    }
                    found.push(members);
                }
            }
        }
    }
    let k = found.len();
    let mut cyclic = vec![false; k];
    for (j, members) in found.iter().enumerate() {
        // Tarjan emits components in reverse topological order
        let c = (k - 1 - j) as u32;
        for &q in members {
            comp[q] = c;
        }
        cyclic[k - 1 - j] = members.len() > 1;
    }
    for q in 0..n {
        if m.arcs(q as StateId)
            .iter()
            .any(|a| a.nextstate as usize == q)
        {
            cyclic[comp[q] as usize] = true;
        }
    }
    (comp, cyclic)
}
