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
//! | Task | Item |
//! | --- | --- |
//! | Compile a recipe | [`compile_plan`] |
//! | Describe a recipe | [`Recipe`] |
//! | Limits and filter choice | [`PlanOptions`] |
//! | The result, as arrays | [`Plan::machine_arrays`], [`Plan::provenance_arrays`] |
//! | Total weight and gradient for given leaf weights | [`PlanEvaluator`], [`evaluate_batch`] |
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

mod evaluate;

pub use evaluate::{
    EvalOptions, EvalSemiring, EvalTotals, EvalWorkspace, Evaluation, ParamLayout, PlanEvaluator,
    evaluate_batch, flatten_leaf_weights,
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
    /// The tuples of the operand whose string on `tape` is `word`.
    Condition {
        /// The operand.
        child: Box<Recipe>,
        /// The conditioned tape.
        tape: usize,
        /// The word, as labels (no epsilon).
        word: Vec<Label>,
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
    /// fails with [`Error::BudgetExceeded`].
    pub max_states: Option<usize>,
    /// The largest number of moves the expansions may examine, in total and
    /// in each expansion. Exceeding it fails with
    /// [`Error::WorkBudgetExceeded`].
    pub max_work: Option<usize>,
    /// The delay bound of auto-intersections that [`Recipe::Intersect`]
    /// adds for operands with more than one tape.
    pub max_delay: usize,
    /// The composition filter.
    pub filter: PlanFilter,
}

impl Default for PlanOptions {
    fn default() -> Self {
        PlanOptions {
            max_states: None,
            max_work: None,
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
    /// The states created and moves examined by every expansion, before
    /// trimming.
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
}

/// Compiles `recipe` over `inputs`, conditions each result tape `t` with
/// `observation[t] = Some(word)` on that word, and trims the result.
///
/// See the [module documentation](self) for the result. An empty
/// `observation` leaves every tape unobserved; otherwise it has one entry
/// per result tape.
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
    let mut ctx = Ctx {
        inputs,
        options: *options,
        acceptors: Vec::new(),
        stats: ComposeStats::default(),
    };
    let mut part = eval(&mut ctx, recipe)?;
    if !observation.is_empty() {
        if observation.len() != part.m.num_tapes() {
            return Err(Error::InvalidOperation(format!(
                "{} observed words for a result with {} tapes",
                observation.len(),
                part.m.num_tapes()
            )));
        }
        for (tape, word) in observation.iter().enumerate() {
            if let Some(word) = word {
                part = condition(&mut ctx, part, tape, word)?;
            }
        }
    }
    let part = trim(part)?;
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
    let p = part.p.permute_leaves(&order);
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

fn compose_options<W: Semiring>(ctx: &Ctx<'_, W>) -> ComposeOptions {
    ComposeOptions {
        max_states: ctx.options.max_states,
        max_work: ctx.options.max_work,
        ..ComposeOptions::default()
    }
}

/// Adds a step's stats to the total and checks the total against the
/// budgets.
fn charge<W: Semiring>(ctx: &mut Ctx<'_, W>, s: ComposeStats, step: &'static str) -> Result<()> {
    ctx.stats = ctx.stats + s;
    if let Some(limit) = ctx.options.max_states {
        if ctx.stats.visited_states > limit {
            return Err(Error::BudgetExceeded {
                algorithm: step,
                limit,
            });
        }
    }
    if let Some(limit) = ctx.options.max_work {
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

fn eval<W: Semiring>(ctx: &mut Ctx<'_, W>, r: &Recipe) -> Result<Part<W>> {
    match r {
        Recipe::Leaf(i) => {
            let m = ctx.inputs.get(*i).ok_or_else(|| {
                Error::InvalidOperation(format!(
                    "leaf {i} out of range: {} inputs",
                    ctx.inputs.len()
                ))
            })?;
            Ok(Part {
                m: m.clone(),
                p: identity(m),
                leaves: vec![*i],
            })
        }
        Recipe::Compose(children) => {
            let mut parts = eval_all(ctx, children, "composition")?;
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
            let mut parts = eval_all(ctx, children, "intersection")?;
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
            let l = eval(ctx, left)?;
            let r = eval(ctx, right)?;
            let j = join_parts(ctx, &l, *left_tape, &r, *right_tape)?;
            if *keep_shared {
                Ok(j)
            } else {
                let keep: Vec<usize> = (0..j.m.num_tapes()).filter(|t| t != left_tape).collect();
                select(j, &keep)
            }
        }
        Recipe::Union(children) => {
            let parts = eval_all(ctx, children, "union")?;
            union(&parts)
        }
        Recipe::Concat(children) => {
            let parts = eval_all(ctx, children, "concatenation")?;
            concat(&parts)
        }
        Recipe::Closure(child) => {
            let c = eval(ctx, child)?;
            closure(&c)
        }
        Recipe::Project { child, tapes } => {
            let c = eval(ctx, child)?;
            select(c, tapes)
        }
        Recipe::Invert(child) => {
            let c = eval(ctx, child)?;
            let tapes: Vec<usize> = (0..c.m.num_tapes()).rev().collect();
            select(c, &tapes)
        }
        Recipe::Condition { child, tape, word } => {
            let c = eval(ctx, child)?;
            condition(ctx, c, *tape, word)
        }
        Recipe::Trim(child) => {
            let c = eval(ctx, child)?;
            trim(c)
        }
        Recipe::AutoIntersect {
            child,
            tape_a,
            tape_b,
            max_delay,
        } => {
            let c = eval(ctx, child)?;
            auto_intersect_part(ctx, c, *tape_a, *tape_b, *max_delay)
        }
    }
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
    lift(m, &p, &[l, r])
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
    lift(m, &p, &[&c])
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

/// The states of `m` reachable from the start state, and those from which a
/// final state is reachable.
fn live_states<W: Semiring>(m: &MultiTapeFst<W>) -> Vec<bool> {
    let n = m.num_states();
    let mut acc = vec![false; n];
    let mut stack: Vec<StateId> = m.start().into_iter().collect();
    for &s in &stack {
        acc[s as usize] = true;
    }
    let mut preds: Vec<Vec<StateId>> = vec![Vec::new(); n];
    for q in 0..n {
        for a in m.arcs(q as StateId) {
            preds[a.nextstate as usize].push(q as StateId);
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
        for &p in &preds[q as usize] {
            if !co[p as usize] {
                co[p as usize] = true;
                stack.push(p);
            }
        }
    }
    acc.iter().zip(&co).map(|(a, c)| *a && *c).collect()
}

/// Keeps the live states and the arcs between them, numbering the states in
/// breadth-first order from the start state (so the start state is 0) and
/// keeping each state's arcs in their order.
fn trim<W: Semiring>(c: Part<W>) -> Result<Part<W>> {
    let live = live_states(&c.m);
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
