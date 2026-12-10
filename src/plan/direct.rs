//! Direct evaluation of a recipe whose every result tape is observed,
//! over the implicit product of the recipe's machine with the observation
//! positions, without building the plan.

// the passes index several parallel arrays by state, tape, and cell.
#![allow(clippy::needless_range_loop)]

use super::PlanEvaluator;
use super::evaluate::{FlatBuffers, InputGradients, InputWeights, diverges, lse, param_layout};
use super::{Ctx, EvalOptions, EvalSemiring, EvalTotals, Evaluation, ParamLayout, PlanOptions};
use super::{Recipe, eval};
use crate::algorithms::compose::{ComposeStats, WeightSource};
use crate::fst::{Label, StateId};
use crate::multitape::MultiTapeFst;
use crate::semiring::Semiring;
use crate::{Error, Result};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// No arcs read this label on this tape.
const NONE: u32 = u32::MAX;

/// Key spaces up to this size use a dense table from key to arcs.
const DENSE_KEYS: u64 = 1 << 20;

/// Log costs within this bound are evaluated with scaled linear values;
/// beyond it the passes run in log space.
const LINEAR_COST_BOUND: f64 = 600.0;

/// A cell's values are rescaled when their largest magnitude leaves
/// `[RESCALE_LOW, RESCALE_HIGH]`.
const RESCALE_LOW: f64 = 1e-100;
const RESCALE_HIGH: f64 = 1e100;

/// Evaluates a recipe whose every result tape is observed, without
/// materializing the plan.
///
/// The total weight, gradient, and expected counts are those that
/// [`compile_plan`](super::compile_plan) with every tape observed followed
/// by [`PlanEvaluator`](super::PlanEvaluator) computes, for the same
/// parameter vector (same [`ParamLayout`]). The recipe is expanded once,
/// when the evaluator is built, into its machine `M` before observation;
/// each evaluation then runs the forward and backward passes over the
/// implicit product of `M`'s states with the positions in the observed
/// words, one *cell* (a tuple of positions) at a time. Every arc that reads
/// a label advances the position of each tape it reads, so cells are
/// processed in row-major order of their positions (for two tapes, any
/// order that respects the anti-diagonals), and the only cycles of the
/// product are the cycles of `M`'s all-epsilon arcs inside one cell. Those
/// are closed exactly (Lehmann's elimination, once per evaluation and
/// component) when the component has at most
/// [`EvalOptions::exact_threshold`] states, and by Jacobi sweeps in each
/// cell otherwise, with the divergence tests of `PlanEvaluator`. A
/// divergent component is refused only when it is live (reachable and
/// co-reachable) in some cell, as the plan path refuses only live
/// components.
///
/// Labelled arcs of `M` are indexed by the tuple of their labels, so each
/// cell looks up, for each nonempty set of tapes that advance, the arcs that
/// read the next observed symbols on those tapes and epsilon elsewhere.
///
/// # Numerics
///
/// In the real semiring, and in the log semiring when every arc and final
/// weight's cost is within ±600, values are linear with one scale factor (a
/// logarithm) per cell, rescaled only when a cell's largest magnitude leaves
/// $`[10^{-100}, 10^{100}]`$; otherwise the passes run in log space. Results
/// agree with the plan path to rounding; where the plan path's linear real
/// total underflows to zero the scaled total does not.
///
/// # Complexity
///
/// Building: the recipe's expansion, as [`compile_plan`](super::compile_plan)
/// without the observation, plus linear work to index it. Each evaluation:
/// $`O(C \cdot (2^k + m_C))`$ for `C` cells (the product of the word
/// lengths plus one), `k` tapes, and $`m_C`$ arcs of `M` matching per cell,
/// plus the epsilon closures. Memory: two values per state of `M` and
/// cell, held in an [`ObservedWorkspace`] that is reused across calls.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::multitape::MultiTapeFst;
/// use arcweight::plan::{EvalOptions, EvalSemiring, ObservedEvaluator, PlanOptions, Recipe};
///
/// # fn main() -> arcweight::Result<()> {
/// // one state; 1:1 with weight 0.5, 1:eps with weight 0.25; final weight 1.
/// let mut m = MultiTapeFst::<RealWeight>::new(2);
/// let s = m.add_state();
/// m.set_start(s);
/// m.set_final(s, RealWeight::one());
/// m.add_arc(s, &[1, 1], RealWeight::new(0.5), s)?;
/// m.add_arc(s, &[1, 0], RealWeight::new(0.25), s)?;
/// let options = EvalOptions { semiring: EvalSemiring::Real, ..EvalOptions::default() };
/// let ev = ObservedEvaluator::new(&[m], &Recipe::Leaf(0), &PlanOptions::default(), options)?;
/// // ("1 1", "1"): two paths, 0.5 * 0.25 and 0.25 * 0.5.
/// let out = ev.evaluate(&[vec![1, 1], vec![1]], &[0.5, 0.25, 1.0])?;
/// assert_eq!(out.totals.total, 0.25);
/// // each path uses each arc once: one expected use of each.
/// assert!((out.counts[0] - 1.0).abs() < 1e-12);
/// assert!((out.counts[1] - 1.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct ObservedEvaluator {
    /// whether evaluations run over the shared expansion (otherwise every
    /// evaluation compiles its observation with `pushed`).
    shared: bool,
    pushed: PushedCompiler,
    options: EvalOptions,
    layout: ParamLayout,
    budget: usize,
    num_tapes: usize,
    num_states: usize,
    start: Option<u32>,
    stats: ComposeStats,
    // arcs of M: source, target, and the CSR of their parameter slots.
    arc_src: Vec<u32>,
    arc_dst: Vec<u32>,
    slot_offsets: Vec<u32>,
    slots: Vec<u32>,
    // final weights: whether final, and the CSR of their slots.
    is_final: Vec<bool>,
    final_offsets: Vec<u32>,
    final_slots: Vec<u32>,
    // labelled arcs grouped by key; per tape the dense id of each label (0
    // is epsilon) and the mixed-radix weight of the tape in a key.
    label_ids: Vec<FxHashMap<Label, u32>>,
    radix: Vec<u64>,
    dense: Option<Vec<u32>>,
    sparse: FxHashMap<u64, (u32, u32)>,
    keyed: Vec<u32>,
    // the all-epsilon arcs by source, and their strongly connected
    // components in topological order.
    eps_offsets: Vec<u32>,
    eps_arcs: Vec<u32>,
    scc_offsets: Vec<u32>,
    scc_states: Vec<u32>,
    scc_cyclic: Vec<bool>,
    scc_of: Vec<u32>,
    local: Vec<u32>,
}

/// Compiles one observation with the observation pushed into the recipe
/// ([`compile_plan`](super::compile_plan)) and prepares the plan's
/// evaluator.
type CompileFn = dyn Fn(&[&[Label]]) -> Result<PlanEvaluator> + Send + Sync;

#[derive(Clone)]
struct PushedCompiler(Arc<CompileFn>);

impl std::fmt::Debug for PushedCompiler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PushedCompiler")
    }
}

impl PushedCompiler {
    fn new<W: Semiring>(
        inputs: &[MultiTapeFst<W>],
        recipe: &Recipe,
        plan_options: &PlanOptions,
        options: EvalOptions,
    ) -> Self {
        let inputs: Vec<MultiTapeFst<W>> = inputs.to_vec();
        let recipe = recipe.clone();
        let plan_options = *plan_options;
        PushedCompiler(Arc::new(move |words: &[&[Label]]| {
            let observation: Vec<Option<Vec<Label>>> =
                words.iter().map(|w| Some(w.to_vec())).collect();
            let plan = super::compile_plan_pushed(&inputs, &recipe, &observation, &plan_options)?;
            PlanEvaluator::new(&plan, &inputs, options)
        }))
    }
}

/// Reusable buffers for [`ObservedEvaluator::evaluate_into`]. They grow to
/// the largest observation evaluated and are reused, so a run of
/// evaluations allocates only when a larger observation arrives.
#[derive(Debug, Clone, Default)]
pub struct ObservedWorkspace {
    flat: FlatBuffers,
    w: Vec<f64>,
    rho: Vec<f64>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    sa: Vec<f64>,
    sb: Vec<f64>,
    acc: Vec<f64>,
    facc: Vec<f64>,
    ids: Vec<Vec<u32>>,
    lens: Vec<usize>,
    strides: Vec<usize>,
    // the cell offset of advancing the tapes of each mask
    mask_offsets: Vec<usize>,
    closure: Vec<f64>,
    closure_at: Vec<usize>,
    diverges: Vec<bool>,
    jacobi_failed: Vec<bool>,
    // the message of the first iterative closure that failed
    failed: Option<String>,
    tmp_a: Vec<f64>,
    tmp_b: Vec<f64>,
}

/// How values are represented in one run of the passes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Repr {
    /// Linear values, one log scale per cell.
    Linear,
    /// Natural logarithms of masses.
    Log,
}

#[inline]
fn zero(r: Repr) -> f64 {
    if r == Repr::Log {
        f64::NEG_INFINITY
    } else {
        0.0
    }
}

#[inline]
fn one(r: Repr) -> f64 {
    if r == Repr::Log { 0.0 } else { 1.0 }
}

#[inline]
fn add(r: Repr, a: f64, b: f64) -> f64 {
    if r == Repr::Log { lse(a, b) } else { a + b }
}

#[inline]
fn mul(r: Repr, a: f64, b: f64) -> f64 {
    if r == Repr::Log { a + b } else { a * b }
}

/// The factor that brings a value at scale `from` to scale `to` (`from <=
/// to`), in the representation.
#[inline]
fn rescale(r: Repr, from: f64, to: f64) -> f64 {
    if r == Repr::Log {
        0.0
    } else if from == to {
        1.0
    } else {
        (from - to).exp()
    }
}

impl ObservedEvaluator {
    /// Expands `recipe` over `inputs` (with the budgets of `plan_options`, as
    /// [`compile_plan`](super::compile_plan) does) and prepares it for
    /// evaluation under full observation.
    ///
    /// The expansion is shared by every evaluation. When the recipe's
    /// unobserved expansion is refused (it exceeds a budget, or an
    /// auto-intersection exceeds its delay bound, which an observation can
    /// prevent), the evaluator is built as by [`Self::new_pushed`]
    /// instead, and each evaluation compiles its observation into the
    /// recipe; [`Self::shares_expansion`] reports which form was built. An
    /// evaluation whose dense product of states and cells exceeds the state
    /// budget is also compiled with its observation pushed into the recipe.
    /// So the evaluator refuses an observation exactly when
    /// [`compile_plan`](super::compile_plan) followed by
    /// [`PlanEvaluator`] refuses it.
    ///
    /// The evaluator keeps a copy of `inputs` for the pushed form.
    ///
    /// # Errors
    ///
    /// The errors of [`compile_plan`](super::compile_plan) for the recipe's
    /// expansion other than the refusals above, and
    /// [`Error::InvalidOperation`] when the label tuples of the machine do
    /// not fit a 64-bit key (more than about 2^64 distinct tuples).
    pub fn new<W: Semiring>(
        inputs: &[MultiTapeFst<W>],
        recipe: &Recipe,
        plan_options: &PlanOptions,
        options: EvalOptions,
    ) -> Result<Self> {
        match Self::shared(inputs, recipe, plan_options, options) {
            Err(
                Error::BudgetExceeded { .. }
                | Error::WorkBudgetExceeded { .. }
                | Error::Precondition { .. },
            ) => Self::new_pushed(inputs, recipe, plan_options, options),
            other => other,
        }
    }

    /// Prepares an evaluator that compiles each observation with the
    /// observation pushed into the recipe, as
    /// [`compile_plan`](super::compile_plan) does, and evaluates that plan
    /// with [`PlanEvaluator`]; nothing but the inputs is shared between
    /// evaluations.
    ///
    /// This form expands only what each observation allows: the operands
    /// that read the observed tapes are conditioned on their words before
    /// they are combined. It is the faster form when the recipe's unobserved
    /// expansion is much larger than its observed part (see the measurements
    /// in `benches/algorithms/plan_evaluation.rs`, group
    /// `plan_evaluation/channel`); [`Self::new`] is faster when the
    /// expansion is small and shared by many evaluations.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when the recipe is malformed (a leaf out
    /// of range, an empty operand list, a tape out of range). Every other
    /// refusal is reported by the evaluation it concerns.
    pub fn new_pushed<W: Semiring>(
        inputs: &[MultiTapeFst<W>],
        recipe: &Recipe,
        plan_options: &PlanOptions,
        options: EvalOptions,
    ) -> Result<Self> {
        let Some(num_tapes) = super::tape_count(inputs, recipe) else {
            // evaluation reports why the recipe is malformed
            let mut ctx = Ctx::new(inputs, plan_options);
            eval(&mut ctx, recipe)?;
            return Err(Error::InvalidOperation("malformed recipe".into()));
        };
        let (layout, _) = param_layout(inputs);
        Ok(ObservedEvaluator {
            shared: false,
            pushed: PushedCompiler::new(inputs, recipe, plan_options, options),
            options,
            layout,
            budget: plan_options.state_budget(),
            num_tapes,
            num_states: 0,
            start: None,
            stats: ComposeStats::default(),
            arc_src: Vec::new(),
            arc_dst: Vec::new(),
            slot_offsets: vec![0],
            slots: Vec::new(),
            is_final: Vec::new(),
            final_offsets: vec![0],
            final_slots: Vec::new(),
            label_ids: Vec::new(),
            radix: Vec::new(),
            dense: None,
            sparse: FxHashMap::default(),
            keyed: Vec::new(),
            eps_offsets: vec![0],
            eps_arcs: Vec::new(),
            scc_offsets: vec![0],
            scc_states: Vec::new(),
            scc_cyclic: Vec::new(),
            scc_of: Vec::new(),
            local: Vec::new(),
        })
    }

    /// Returns whether evaluations run over one expansion of the recipe
    /// shared by all of them (built by [`Self::new`]), or compile each
    /// observation into the recipe ([`Self::new_pushed`], or [`Self::new`]
    /// when the unobserved expansion is refused).
    pub fn shares_expansion(&self) -> bool {
        self.shared
    }

    fn shared<W: Semiring>(
        inputs: &[MultiTapeFst<W>],
        recipe: &Recipe,
        plan_options: &PlanOptions,
        options: EvalOptions,
    ) -> Result<Self> {
        let mut ctx = Ctx::new(inputs, plan_options);
        let part = eval(&mut ctx, recipe)?;
        let (layout, in_offsets) = param_layout(inputs);
        let m = &part.m;
        let p = &part.p;
        let k = m.num_tapes();
        let n = m.num_states();
        let bad = |what: String| Error::InvalidOperation(format!("plan evaluation: {what}"));
        let leaf_slot = |leaf: usize, src: &WeightSource| -> Result<Option<u32>> {
            let input = part.leaves[leaf];
            if input >= inputs.len() {
                return Ok(None); // an acceptor of a condition node: weight one
            }
            let mi = &inputs[input];
            match *src {
                WeightSource::Arc(r) => {
                    let q = r.state as usize;
                    if q >= mi.num_states() || r.position as usize >= mi.arcs(r.state).len() {
                        return Err(bad(format!("input {input} has no arc {r:?}")));
                    }
                    Ok(Some(
                        (layout.arcs[input] + in_offsets[input][q] + r.position as usize) as u32,
                    ))
                }
                WeightSource::Final(q) => Ok(Some((layout.finals[input] + q as usize) as u32)),
            }
        };

        let mut arc_src = Vec::new();
        let mut arc_dst = Vec::new();
        let mut slot_offsets = vec![0u32];
        let mut slots = Vec::new();
        let mut is_final = vec![false; n];
        let mut final_offsets = vec![0u32];
        let mut final_slots = Vec::new();
        let mut label_ids: Vec<FxHashMap<Label, u32>> = vec![FxHashMap::default(); k];
        let mut a_global = 0usize;
        for q in 0..n {
            for a in m.arcs(q as StateId) {
                arc_src.push(q as u32);
                arc_dst.push(a.nextstate);
                for leaf in 0..p.num_leaves() {
                    for src in p.arc_sources(a_global, leaf) {
                        if let Some(s) = leaf_slot(leaf, src)? {
                            slots.push(s);
                        }
                    }
                }
                slot_offsets.push(slots.len() as u32);
                for (t, &l) in a.labels.iter().enumerate() {
                    if l != 0 {
                        let next = label_ids[t].len() as u32 + 1;
                        label_ids[t].entry(l).or_insert(next);
                    }
                }
                a_global += 1;
            }
            if m.final_weight(q as StateId).is_some() {
                is_final[q] = true;
                for leaf in 0..p.num_leaves() {
                    for &r in p.final_arc_sources(q as StateId, leaf) {
                        if let Some(s) = leaf_slot(leaf, &WeightSource::Arc(r))? {
                            final_slots.push(s);
                        }
                    }
                    for &fq in p.final_sources(q as StateId, leaf) {
                        if let Some(s) = leaf_slot(leaf, &WeightSource::Final(fq))? {
                            final_slots.push(s);
                        }
                    }
                }
            }
            final_offsets.push(final_slots.len() as u32);
        }

        // mixed-radix keys: tape t contributes id_t * radix[t].
        let mut radix = vec![0u64; k];
        let mut space: u64 = 1;
        for t in (0..k).rev() {
            radix[t] = space;
            space = space
                .checked_mul(label_ids[t].len() as u64 + 1)
                .ok_or_else(|| bad("the label tuples do not fit a 64-bit key".into()))?;
        }
        let key_of = |labels: &[Label]| -> u64 {
            labels
                .iter()
                .enumerate()
                .map(|(t, &l)| {
                    if l == 0 {
                        0
                    } else {
                        label_ids[t][&l] as u64 * radix[t]
                    }
                })
                .sum()
        };
        let mut labelled: Vec<(u64, u32)> = Vec::new();
        let mut eps_count = vec![0u32; n + 1];
        let mut a_id = 0u32;
        for q in 0..n {
            for a in m.arcs(q as StateId) {
                if a.labels.iter().all(|&l| l == 0) {
                    eps_count[q + 1] += 1;
                } else {
                    labelled.push((key_of(&a.labels), a_id));
                }
                a_id += 1;
            }
        }
        labelled.sort_unstable();
        let keyed: Vec<u32> = labelled.iter().map(|x| x.1).collect();
        let mut dense = None;
        let mut sparse = FxHashMap::default();
        if space <= DENSE_KEYS {
            let mut offsets = vec![0u32; space as usize + 1];
            for &(key, _) in &labelled {
                offsets[key as usize + 1] += 1;
            }
            for i in 0..space as usize {
                offsets[i + 1] += offsets[i];
            }
            dense = Some(offsets);
        } else {
            let mut i = 0;
            while i < labelled.len() {
                let mut j = i;
                while j < labelled.len() && labelled[j].0 == labelled[i].0 {
                    j += 1;
                }
                sparse.insert(labelled[i].0, (i as u32, j as u32));
                i = j;
            }
        }

        // all-epsilon arcs by source, and their components.
        for q in 0..n {
            eps_count[q + 1] += eps_count[q];
        }
        let eps_offsets = eps_count;
        let mut eps_arcs = vec![0u32; eps_offsets[n] as usize];
        let mut fill: Vec<u32> = eps_offsets[..n].to_vec();
        let mut a_id = 0u32;
        for (q, slot) in fill.iter_mut().enumerate() {
            for a in m.arcs(q as StateId) {
                if a.labels.iter().all(|&l| l == 0) {
                    eps_arcs[*slot as usize] = a_id;
                    *slot += 1;
                }
                a_id += 1;
            }
        }
        let (scc_of, scc_count) = eps_components(n, &eps_offsets, &eps_arcs, &arc_dst);
        let mut scc_offsets = vec![0u32; scc_count + 1];
        for &c in &scc_of {
            scc_offsets[c as usize + 1] += 1;
        }
        for c in 0..scc_count {
            scc_offsets[c + 1] += scc_offsets[c];
        }
        let mut fill = scc_offsets.clone();
        let mut scc_states = vec![0u32; n];
        let mut local = vec![0u32; n];
        for (q, &c) in scc_of.iter().enumerate() {
            let at = fill[c as usize];
            local[q] = at - scc_offsets[c as usize];
            scc_states[at as usize] = q as u32;
            fill[c as usize] += 1;
        }
        let mut scc_cyclic = vec![false; scc_count];
        for q in 0..n {
            for &a in &eps_arcs[eps_offsets[q] as usize..eps_offsets[q + 1] as usize] {
                let d = arc_dst[a as usize] as usize;
                if scc_of[d] == scc_of[q] {
                    scc_cyclic[scc_of[q] as usize] = true;
                }
            }
        }

        Ok(ObservedEvaluator {
            shared: true,
            pushed: PushedCompiler::new(inputs, recipe, plan_options, options),
            options,
            layout,
            budget: plan_options.state_budget(),
            num_tapes: k,
            num_states: n,
            start: m.start(),
            stats: ctx.stats,
            arc_src,
            arc_dst,
            slot_offsets,
            slots,
            is_final,
            final_offsets,
            final_slots,
            label_ids,
            radix,
            dense,
            sparse,
            keyed,
            eps_offsets,
            eps_arcs,
            scc_offsets,
            scc_states,
            scc_cyclic,
            scc_of,
            local,
        })
    }

    /// Returns the parameter layout (the same as
    /// [`PlanEvaluator::layout`](super::PlanEvaluator::layout) for the same
    /// inputs).
    pub fn layout(&self) -> &ParamLayout {
        &self.layout
    }

    /// Returns the number of result tapes, which is the number of words an
    /// observation has.
    pub fn num_tapes(&self) -> usize {
        self.num_tapes
    }

    /// Returns the number of states of the recipe's machine before
    /// observation.
    pub fn num_states(&self) -> usize {
        self.num_states
    }

    /// Returns the work the recipe's expansion did when the evaluator was
    /// built.
    pub fn expansion_stats(&self) -> ComposeStats {
        self.stats
    }

    /// Returns an empty workspace.
    pub fn workspace(&self) -> ObservedWorkspace {
        ObservedWorkspace::default()
    }

    /// Evaluates the recipe on the observation `words` (one word per result
    /// tape) at `theta`.
    ///
    /// # Errors
    ///
    /// As [`evaluate_into`](Self::evaluate_into).
    pub fn evaluate<L: AsRef<[Label]>>(&self, words: &[L], theta: &[f64]) -> Result<Evaluation> {
        let mut ws = self.workspace();
        let mut gradient = vec![0.0; self.layout.len];
        let mut counts = vec![0.0; self.layout.len];
        let refs: Vec<&[Label]> = words.iter().map(AsRef::as_ref).collect();
        let totals = self.evaluate_into(&mut ws, &refs, theta, &mut gradient, Some(&mut counts))?;
        Ok(Evaluation {
            totals,
            gradient,
            counts,
        })
    }

    /// Evaluates many observations, each at its own parameter vector; in
    /// parallel with the `parallel` feature, with one workspace per worker.
    /// Results are in input order and equal [`evaluate`](Self::evaluate)'s.
    pub fn evaluate_many<L: AsRef<[Label]> + Sync>(
        &self,
        jobs: &[(&[L], &[f64])],
    ) -> Vec<Result<Evaluation>> {
        let run = |ws: &mut ObservedWorkspace, (words, theta): &(&[L], &[f64])| {
            let mut gradient = vec![0.0; self.layout.len];
            let mut counts = vec![0.0; self.layout.len];
            let refs: Vec<&[Label]> = words.iter().map(AsRef::as_ref).collect();
            self.evaluate_into(ws, &refs, theta, &mut gradient, Some(&mut counts))
                .map(|totals| Evaluation {
                    totals,
                    gradient,
                    counts,
                })
        };
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            jobs.par_iter()
                .map_init(ObservedWorkspace::default, run)
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut ws = ObservedWorkspace::default();
            jobs.iter().map(|j| run(&mut ws, j)).collect()
        }
    }

    /// Evaluates the observation `words` with the leaf weights given per
    /// input machine (see [`InputWeights`]), writing the gradient, and the
    /// counts when requested, per input in the same layout. The result
    /// equals [`Self::evaluate_into`] on the concatenated vector.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when the number of inputs or a buffer's
    /// length differs from the layout; otherwise as
    /// [`Self::evaluate_into`].
    pub fn evaluate_inputs_into(
        &self,
        ws: &mut ObservedWorkspace,
        words: &[&[Label]],
        weights: &[InputWeights<'_>],
        gradient: &mut [InputGradients<'_>],
        counts: Option<&mut [InputGradients<'_>]>,
    ) -> Result<EvalTotals> {
        let mut flat = std::mem::take(&mut ws.flat);
        let out = (|| {
            self.layout.gather(weights, &mut flat.theta)?;
            self.layout.check_outputs(gradient)?;
            if let Some(c) = counts.as_deref() {
                self.layout.check_outputs(c)?;
            }
            flat.gradient.resize(self.layout.len, 0.0);
            flat.counts.resize(self.layout.len, 0.0);
            let want_counts = counts.is_some();
            let totals = self.evaluate_into(
                ws,
                words,
                &flat.theta,
                &mut flat.gradient,
                want_counts.then_some(&mut flat.counts[..]),
            )?;
            self.layout.scatter(&flat.gradient, gradient);
            if let Some(c) = counts {
                self.layout.scatter(&flat.counts, c);
            }
            Ok(totals)
        })();
        ws.flat = flat;
        out
    }

    /// Evaluates the recipe on the observation `words` at `theta` into
    /// caller-owned buffers, as
    /// [`PlanEvaluator::evaluate_into`](super::PlanEvaluator::evaluate_into)
    /// does for the plan.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidOperation`] when `words` does not have one word per
    ///   result tape, a word holds epsilon (label 0), `theta`, `gradient`, or
    ///   `counts` does not have [`ParamLayout::len`] entries, or a log weight
    ///   is NaN or $`-\infty`$.
    /// - [`Error::Precondition`] when a live all-epsilon component diverges
    ///   or its iterative closure exceeds [`EvalOptions::max_iterations`].
    /// - When the evaluator does not share its expansion, or the product of
    ///   the machine's states and the cells exceeds the state budget the
    ///   evaluator was built with, the observation is compiled into the
    ///   recipe (see [`Self::new`]), with the errors of
    ///   [`compile_plan`](super::compile_plan) (budgets, delay bounds) and of
    ///   [`PlanEvaluator::evaluate_into`].
    pub fn evaluate_into(
        &self,
        ws: &mut ObservedWorkspace,
        words: &[&[Label]],
        theta: &[f64],
        gradient: &mut [f64],
        mut counts: Option<&mut [f64]>,
    ) -> Result<EvalTotals> {
        let len = self.layout.len;
        let k = self.num_tapes;
        if theta.len() != len
            || gradient.len() != len
            || counts.as_ref().is_some_and(|c| c.len() != len)
        {
            return Err(Error::InvalidOperation(format!(
                "plan evaluation needs {len} parameters, gradient and count entries"
            )));
        }
        if words.len() != k {
            return Err(Error::InvalidOperation(format!(
                "{} observed words for a result with {k} tapes",
                words.len()
            )));
        }
        if words.iter().any(|w| w.contains(&0)) {
            return Err(Error::InvalidOperation(
                "an observed word may not contain epsilon (label 0)".into(),
            ));
        }
        let log = self.options.semiring == EvalSemiring::Log;
        if log && theta.iter().any(|c| c.is_nan() || *c == f64::NEG_INFINITY) {
            return Err(Error::InvalidOperation(
                "a log weight is NaN or -inf (an infinite mass)".into(),
            ));
        }
        gradient.iter_mut().for_each(|g| *g = 0.0);
        if let Some(c) = counts.as_deref_mut() {
            c.iter_mut().for_each(|x| *x = 0.0);
        }
        let empty = EvalTotals {
            total: if log { f64::INFINITY } else { 0.0 },
            log_total: f64::NEG_INFINITY,
            residual: 0.0,
        };
        if !self.shared {
            return self.evaluate_pushed(words, theta, gradient, counts);
        }
        let n = self.num_states;
        let Some(start) = self.start else {
            return Ok(empty);
        };

        // cells: row-major over the positions, last tape fastest.
        ws.lens.clear();
        ws.lens.extend(words.iter().map(|w| w.len()));
        let mut cells: usize = 1;
        for &l in &ws.lens {
            cells = cells.saturating_mul(l + 1);
        }
        if cells.saturating_mul(n) > self.budget {
            // the dense product does not fit: expand what the observation
            // allows.
            return self.evaluate_pushed(words, theta, gradient, counts);
        }
        ws.strides.clear();
        ws.strides.resize(k, 1);
        for t in (0..k.saturating_sub(1)).rev() {
            ws.strides[t] = ws.strides[t + 1] * (ws.lens[t + 1] + 1);
        }
        ws.mask_offsets.clear();
        ws.mask_offsets.extend((0..1usize << k).map(|mask| {
            (0..k)
                .filter(|t| mask >> t & 1 == 1)
                .map(|t| ws.strides[t])
                .sum::<usize>()
        }));
        ws.ids.resize_with(k, Vec::new);
        for t in 0..k {
            ws.ids[t].clear();
            let ids = &self.label_ids[t];
            ws.ids[t].extend(words[t].iter().map(|l| ids.get(l).copied().unwrap_or(NONE)));
        }

        // arc and final weights in the representation.
        let na = self.arc_src.len();
        let cost = |slots: &[u32]| -> f64 { slots.iter().map(|&s| theta[s as usize]).sum() };
        let product = |slots: &[u32]| -> f64 { slots.iter().map(|&s| theta[s as usize]).product() };
        let arc_slots = |a: usize| {
            &self.slots[self.slot_offsets[a] as usize..self.slot_offsets[a + 1] as usize]
        };
        let fin_slots = |q: usize| {
            &self.final_slots[self.final_offsets[q] as usize..self.final_offsets[q + 1] as usize]
        };
        let repr = if log {
            let within = |c: f64| c == f64::INFINITY || c.abs() <= LINEAR_COST_BOUND;
            let ok = (0..na).all(|a| within(cost(arc_slots(a))))
                && (0..n).all(|q| !self.is_final[q] || within(cost(fin_slots(q))));
            if ok { Repr::Linear } else { Repr::Log }
        } else {
            Repr::Linear
        };
        ws.w.resize(na, 0.0);
        ws.rho.resize(n, 0.0);
        for a in 0..na {
            ws.w[a] = match (log, repr) {
                (false, _) => product(arc_slots(a)),
                (true, Repr::Linear) => (-cost(arc_slots(a))).exp(),
                (true, Repr::Log) => -cost(arc_slots(a)),
            };
        }
        for q in 0..n {
            ws.rho[q] = if !self.is_final[q] {
                zero(repr)
            } else {
                match (log, repr) {
                    (false, _) => product(fin_slots(q)),
                    (true, Repr::Linear) => (-cost(fin_slots(q))).exp(),
                    (true, Repr::Log) => -cost(fin_slots(q)),
                }
            };
        }

        // closures of the cyclic epsilon components, exact ones once here.
        let nscc = self.scc_cyclic.len();
        ws.closure_at.clear();
        ws.closure_at.resize(nscc, usize::MAX);
        ws.diverges.clear();
        ws.diverges.resize(nscc, false);
        ws.closure.clear();
        for c in 0..nscc {
            let size = (self.scc_offsets[c + 1] - self.scc_offsets[c]) as usize;
            if self.scc_cyclic[c] && size <= self.options.exact_threshold {
                ws.closure_at[c] = ws.closure.len();
                ws.closure
                    .resize(ws.closure.len() + size * size, zero(repr));
                let at = ws.closure_at[c];
                if !self.lehmann(repr, c, &ws.w, &mut ws.closure[at..at + size * size]) {
                    ws.diverges[c] = true;
                }
            }
        }
        let total_size = cells * n;
        ws.alpha.resize(total_size, 0.0);
        ws.beta.resize(total_size, 0.0);
        ws.sa.resize(cells, 0.0);
        ws.sb.resize(cells, 0.0);
        ws.tmp_a.resize(n, 0.0);
        ws.tmp_b.resize(n, 0.0);

        // a divergent component is an error only where it is live.
        if ws.diverges.iter().any(|&d| d) {
            let targets = ws.diverges.clone();
            if self.structural_check(ws, start, cells, &targets) {
                return Err(diverges());
            }
        }

        ws.jacobi_failed.clear();
        ws.jacobi_failed.resize(nscc, false);
        ws.failed = None;
        let mut residual = 0.0f64;
        residual = residual.max(self.forward(ws, repr, start, cells, true)?);
        residual = residual.max(self.backward(ws, repr, cells, true)?);
        // an iterative closure that failed is an error only where it is live
        if let Some(e) = ws.failed.take() {
            let targets = ws.jacobi_failed.clone();
            if self.structural_check(ws, start, cells, &targets) {
                return Err(Error::Precondition {
                    algorithm: "plan evaluation",
                    message: e,
                });
            }
            // dead everywhere: the weighted passes stand, but the structural
            // check overwrote their buffers, so they are run again
            residual = 0.0;
            residual = residual.max(self.forward(ws, repr, start, cells, false)?);
            residual = residual.max(self.backward(ws, repr, cells, false)?);
        }

        // the total: beta at the origin cell and the start state.
        let s = start as usize;
        let b0 = ws.beta[s];
        let (log_z, sign) = match repr {
            Repr::Log => (b0, 1.0),
            Repr::Linear => {
                if b0 == 0.0 {
                    (f64::NEG_INFINITY, 1.0)
                } else {
                    (ws.sb[0] + b0.abs().ln(), b0.signum())
                }
            }
        };
        let totals = EvalTotals {
            total: if log {
                -log_z
            } else if log_z == f64::NEG_INFINITY {
                0.0
            } else {
                sign * log_z.exp()
            },
            log_total: log_z,
            residual,
        };
        if log_z == f64::NEG_INFINITY {
            return Ok(totals);
        }

        // per arc of M: A_a = sum over cells of alpha beta / Z (linear real
        // and log), or the expected count itself (log space).
        ws.acc.clear();
        ws.acc.resize(na, 0.0);
        ws.facc.clear();
        ws.facc.resize(n, 0.0);
        self.accumulate(ws, repr, cells, log_z, sign);

        // distribution to the parameter slots, as PlanEvaluator does.
        for a in 0..na {
            let sl = arc_slots(a);
            if sl.is_empty() || ws.acc[a] == 0.0 {
                continue;
            }
            distribute(
                log,
                repr,
                ws.acc[a],
                ws.w[a],
                sl,
                theta,
                gradient,
                counts.as_deref_mut(),
            );
        }
        for q in 0..n {
            let sl = fin_slots(q);
            if !self.is_final[q] || sl.is_empty() || ws.facc[q] == 0.0 {
                continue;
            }
            distribute(
                log,
                repr,
                ws.facc[q],
                ws.rho[q],
                sl,
                theta,
                gradient,
                counts.as_deref_mut(),
            );
        }
        Ok(totals)
    }

    /// The arcs that read, on the tapes of `mask`, the labels with ids `id`
    /// (positions given by `ids_at`), and epsilon on the other tapes.
    #[inline]
    /// Compiles the observation into the recipe and evaluates the plan.
    fn evaluate_pushed(
        &self,
        words: &[&[Label]],
        theta: &[f64],
        gradient: &mut [f64],
        counts: Option<&mut [f64]>,
    ) -> Result<EvalTotals> {
        let pe = (self.pushed.0)(words)?;
        let mut ws = pe.workspace();
        pe.evaluate_into(&mut ws, theta, gradient, counts)
    }

    fn arcs_for(&self, key: u64) -> &[u32] {
        match &self.dense {
            Some(off) => {
                let k = key as usize;
                &self.keyed[off[k] as usize..off[k + 1] as usize]
            }
            None => match self.sparse.get(&key) {
                Some(&(i, j)) => &self.keyed[i as usize..j as usize],
                None => &[],
            },
        }
    }

    /// The key of the move into (`into = true`) or out of cell `pos` on the
    /// tapes of `mask`, or `None` when it leaves the cell grid or reads a
    /// label no arc reads.
    #[inline]
    fn move_key(
        &self,
        ws: &ObservedWorkspace,
        pos: &[usize],
        mask: usize,
        into: bool,
    ) -> Option<u64> {
        let mut key = 0u64;
        for t in 0..self.num_tapes {
            if mask >> t & 1 == 1 {
                let p = if into {
                    if pos[t] == 0 {
                        return None;
                    }
                    pos[t] - 1
                } else {
                    if pos[t] == ws.lens[t] {
                        return None;
                    }
                    pos[t]
                };
                let id = ws.ids[t][p];
                if id == NONE {
                    return None;
                }
                key += id as u64 * self.radix[t];
            }
        }
        Some(key)
    }

    #[inline]
    fn mask_offset(ws: &ObservedWorkspace, mask: usize, _k: usize) -> usize {
        ws.mask_offsets[mask]
    }

    /// Forward pass: alpha by cells in row-major order, pulling from the
    /// predecessor cells, then the epsilon closure inside the cell.
    fn forward(
        &self,
        ws: &mut ObservedWorkspace,
        repr: Repr,
        start: u32,
        cells: usize,
        check: bool,
    ) -> Result<f64> {
        let n = self.num_states;
        let k = self.num_tapes;
        let z = zero(repr);
        let mut pos = vec![0usize; k];
        let mut residual = 0.0f64;
        for c in 0..cells {
            let base = c * n;
            ws.alpha[base..base + n].iter_mut().for_each(|x| *x = z);
            // the cell's scale: the largest scale of its predecessors.
            let mut scale = f64::NEG_INFINITY;
            if c == 0 {
                scale = 0.0;
                ws.alpha[start as usize] = one(repr);
            }
            for mask in 1..1usize << k {
                if (0..k).any(|t| mask >> t & 1 == 1 && pos[t] == 0) {
                    continue;
                }
                let pred = c - Self::mask_offset(ws, mask, k);
                scale = scale.max(ws.sa[pred]);
            }
            if scale == f64::NEG_INFINITY {
                ws.sa[c] = f64::NEG_INFINITY;
                advance(&mut pos, &ws.lens);
                continue;
            }
            for mask in 1..1usize << k {
                let Some(key) = self.move_key(ws, &pos, mask, true) else {
                    continue;
                };
                let pred = c - Self::mask_offset(ws, mask, k);
                if ws.sa[pred] == f64::NEG_INFINITY {
                    continue;
                }
                let f = rescale(repr, ws.sa[pred], scale);
                let pbase = pred * n;
                for &a in self.arcs_for(key) {
                    let a = a as usize;
                    let v = ws.alpha[pbase + self.arc_src[a] as usize];
                    if v == z {
                        continue;
                    }
                    let d = base + self.arc_dst[a] as usize;
                    ws.alpha[d] = add(repr, ws.alpha[d], mul(repr, mul(repr, v, ws.w[a]), f));
                }
            }
            if !self.eps_arcs.is_empty() {
                residual = residual.max(self.close_cell(ws, repr, c, true, check)?);
            }
            ws.sa[c] = normalize(repr, &mut ws.alpha[base..base + n], scale);
            advance(&mut pos, &ws.lens);
        }
        Ok(residual)
    }

    /// Backward pass: beta by cells in reverse row-major order, pulling from
    /// the successor cells, then the epsilon closure inside the cell.
    fn backward(
        &self,
        ws: &mut ObservedWorkspace,
        repr: Repr,
        cells: usize,
        check: bool,
    ) -> Result<f64> {
        let n = self.num_states;
        let k = self.num_tapes;
        let z = zero(repr);
        let mut pos: Vec<usize> = ws.lens.clone();
        let mut residual = 0.0f64;
        for c in (0..cells).rev() {
            let base = c * n;
            let mut scale = f64::NEG_INFINITY;
            if c == cells - 1 {
                ws.beta[base..base + n].copy_from_slice(&ws.rho);
                scale = 0.0;
            } else {
                ws.beta[base..base + n].iter_mut().for_each(|x| *x = z);
            }
            for mask in 1..1usize << k {
                if (0..k).any(|t| mask >> t & 1 == 1 && pos[t] == ws.lens[t]) {
                    continue;
                }
                let succ = c + Self::mask_offset(ws, mask, k);
                scale = scale.max(ws.sb[succ]);
            }
            if scale == f64::NEG_INFINITY {
                ws.sb[c] = f64::NEG_INFINITY;
                retreat(&mut pos, &ws.lens);
                continue;
            }
            for mask in 1..1usize << k {
                let Some(key) = self.move_key(ws, &pos, mask, false) else {
                    continue;
                };
                let succ = c + Self::mask_offset(ws, mask, k);
                if ws.sb[succ] == f64::NEG_INFINITY {
                    continue;
                }
                let f = rescale(repr, ws.sb[succ], scale);
                let sbase = succ * n;
                for &a in self.arcs_for(key) {
                    let a = a as usize;
                    let v = ws.beta[sbase + self.arc_dst[a] as usize];
                    if v == z {
                        continue;
                    }
                    let s = base + self.arc_src[a] as usize;
                    ws.beta[s] = add(repr, ws.beta[s], mul(repr, mul(repr, ws.w[a], v), f));
                }
            }
            if !self.eps_arcs.is_empty() {
                residual = residual.max(self.close_cell(ws, repr, c, false, check)?);
            }
            ws.sb[c] = normalize(repr, &mut ws.beta[base..base + n], scale);
            retreat(&mut pos, &ws.lens);
        }
        Ok(residual)
    }

    /// The epsilon closure inside cell `c`: components in topological order
    /// (forward: push along epsilon arcs after closing each component;
    /// backward: pull, then close, in reverse order).
    fn close_cell(
        &self,
        ws: &mut ObservedWorkspace,
        repr: Repr,
        c: usize,
        forward: bool,
        check: bool,
    ) -> Result<f64> {
        let n = self.num_states;
        let base = c * n;
        let z = zero(repr);
        let nscc = self.scc_cyclic.len();
        let mut residual = 0.0f64;
        for i in 0..nscc {
            let comp = if forward { i } else { nscc - 1 - i };
            let members = &self.scc_states
                [self.scc_offsets[comp] as usize..self.scc_offsets[comp + 1] as usize];
            if !forward {
                for &q in members {
                    let q = q as usize;
                    let mut acc = ws.beta[base + q];
                    for &a in &self.eps_arcs
                        [self.eps_offsets[q] as usize..self.eps_offsets[q + 1] as usize]
                    {
                        let d = self.arc_dst[a as usize] as usize;
                        if self.scc_of[d] as usize != comp {
                            let v = ws.beta[base + d];
                            if v != z {
                                acc = add(repr, acc, mul(repr, ws.w[a as usize], v));
                            }
                        }
                    }
                    ws.beta[base + q] = acc;
                }
            }
            if self.scc_cyclic[comp] {
                let v = if forward { &mut ws.alpha } else { &mut ws.beta };
                if members.iter().all(|&q| v[base + q as usize] == z) {
                    // nothing enters: the closure leaves zeros
                } else if ws.diverges[comp] {
                    // a divergent component is dead in every cell (the
                    // structural check refused it otherwise): zero it out
                    for &q in members {
                        v[base + q as usize] = z;
                    }
                } else if ws.closure_at[comp] != usize::MAX {
                    let size = members.len();
                    let at = ws.closure_at[comp];
                    let mat = &ws.closure[at..at + size * size];
                    for (i, &q) in members.iter().enumerate() {
                        ws.tmp_a[i] = v[base + q as usize];
                    }
                    for (j, &q) in members.iter().enumerate() {
                        let mut acc = z;
                        for i in 0..size {
                            let m = if forward {
                                mat[i * size + j]
                            } else {
                                mat[j * size + i]
                            };
                            let m = if i == j { add(repr, m, one(repr)) } else { m };
                            acc = add(repr, acc, mul(repr, ws.tmp_a[i], m));
                        }
                        v[base + q as usize] = acc;
                    }
                } else {
                    match self.jacobi(ws, repr, base, comp, forward) {
                        Ok(r) => residual = residual.max(r),
                        Err(e) => {
                            // refused only if the component is live: decided
                            // after the passes, by the structural check
                            if check {
                                let message = match e {
                                    Error::Precondition { message, .. } => message,
                                    other => other.to_string(),
                                };
                                ws.failed.get_or_insert(message);
                                ws.jacobi_failed[comp] = true;
                            }
                            let v = if forward { &mut ws.alpha } else { &mut ws.beta };
                            for &q in members {
                                v[base + q as usize] = z;
                            }
                        }
                    }
                }
            }
            if forward {
                for &q in members {
                    let q = q as usize;
                    let v = ws.alpha[base + q];
                    if v == z {
                        continue;
                    }
                    for &a in &self.eps_arcs
                        [self.eps_offsets[q] as usize..self.eps_offsets[q + 1] as usize]
                    {
                        let d = self.arc_dst[a as usize] as usize;
                        if self.scc_of[d] as usize != comp {
                            ws.alpha[base + d] =
                                add(repr, ws.alpha[base + d], mul(repr, v, ws.w[a as usize]));
                        }
                    }
                }
            }
        }
        Ok(residual)
    }

    /// Jacobi sweeps `x = e + x M` (forward) or `x = e + M x` (backward) on
    /// one component inside one cell, as `PlanEvaluator`'s iterative
    /// closure.
    fn jacobi(
        &self,
        ws: &mut ObservedWorkspace,
        repr: Repr,
        base: usize,
        comp: usize,
        forward: bool,
    ) -> Result<f64> {
        let members =
            &self.scc_states[self.scc_offsets[comp] as usize..self.scc_offsets[comp + 1] as usize];
        let z = zero(repr);
        for &q in members {
            let l = self.local[q as usize] as usize;
            ws.tmp_a[l] = if forward {
                ws.alpha[base + q as usize]
            } else {
                ws.beta[base + q as usize]
            };
        }
        let mut residual = f64::INFINITY;
        for _ in 0..self.options.max_iterations {
            for &q in members {
                let l = self.local[q as usize] as usize;
                ws.tmp_b[l] = ws.tmp_a[l];
            }
            for &q in members {
                let q = q as usize;
                for &a in
                    &self.eps_arcs[self.eps_offsets[q] as usize..self.eps_offsets[q + 1] as usize]
                {
                    let d = self.arc_dst[a as usize] as usize;
                    if self.scc_of[d] as usize != comp {
                        continue;
                    }
                    let w = ws.w[a as usize];
                    if forward {
                        let ld = self.local[d] as usize;
                        let x = ws.alpha[base + q];
                        ws.tmp_b[ld] = add(repr, ws.tmp_b[ld], mul(repr, x, w));
                    } else {
                        let lq = self.local[q] as usize;
                        let x = ws.beta[base + d];
                        ws.tmp_b[lq] = add(repr, ws.tmp_b[lq], mul(repr, w, x));
                    }
                }
            }
            residual = 0.0;
            for &q in members {
                let q = q as usize;
                let l = self.local[q] as usize;
                let new = ws.tmp_b[l];
                let slot = if forward {
                    &mut ws.alpha[base + q]
                } else {
                    &mut ws.beta[base + q]
                };
                let old = *slot;
                let change = match repr {
                    Repr::Log => {
                        if new == z && old == z {
                            0.0
                        } else {
                            (1.0 - (old - new).exp()).abs()
                        }
                    }
                    Repr::Linear => {
                        if new == 0.0 && old == 0.0 {
                            0.0
                        } else {
                            ((new - old) / new.abs().max(old.abs())).abs()
                        }
                    }
                };
                if !new.is_finite() && !(repr == Repr::Log && new == z) {
                    return Err(diverges());
                }
                residual = residual.max(change);
                *slot = new;
            }
            if residual <= self.options.tolerance {
                return Ok(residual);
            }
        }
        Err(Error::Precondition {
            algorithm: "plan evaluation",
            message: format!(
                "a cyclic component did not converge in {} sweeps (last relative change {residual})",
                self.options.max_iterations
            ),
        })
    }

    /// Lehmann's elimination on component `comp`'s matrix of epsilon arc
    /// weights, leaving `M+` in `mat`; `false` when a pivot's star does not
    /// exist (the component diverges).
    fn lehmann(&self, repr: Repr, comp: usize, w: &[f64], mat: &mut [f64]) -> bool {
        let members =
            &self.scc_states[self.scc_offsets[comp] as usize..self.scc_offsets[comp + 1] as usize];
        let k = members.len();
        let z = zero(repr);
        mat.iter_mut().for_each(|x| *x = z);
        for &q in members {
            let i = self.local[q as usize] as usize;
            let q = q as usize;
            for &a in &self.eps_arcs[self.eps_offsets[q] as usize..self.eps_offsets[q + 1] as usize]
            {
                let d = self.arc_dst[a as usize] as usize;
                if self.scc_of[d] as usize == comp {
                    let j = self.local[d] as usize;
                    mat[i * k + j] = add(repr, mat[i * k + j], w[a as usize]);
                }
            }
        }
        // the log semiring in linear form tests the mass like the log form
        let log_masses = self.options.semiring == EvalSemiring::Log;
        for p in 0..k {
            let x = mat[p * k + p];
            let star = match repr {
                Repr::Log => {
                    if x >= 0.0 {
                        return false;
                    }
                    -(-x.exp()).ln_1p()
                }
                Repr::Linear => {
                    if (log_masses && x >= 1.0) || (!log_masses && x.abs() >= 1.0) {
                        return false;
                    }
                    1.0 / (1.0 - x)
                }
            };
            for i in 0..k {
                let ip = mat[i * k + p];
                if ip == z || i == p {
                    continue;
                }
                let ips = mul(repr, ip, star);
                for j in 0..k {
                    let pj = mat[p * k + j];
                    if pj == z || j == p {
                        continue;
                    }
                    mat[i * k + j] = add(repr, mat[i * k + j], mul(repr, ips, pj));
                }
            }
            for i in 0..k {
                if i != p {
                    mat[i * k + p] = mul(repr, mat[i * k + p], star);
                    mat[p * k + i] = mul(repr, star, mat[p * k + i]);
                }
            }
            mat[p * k + p] = mul(repr, x, star);
        }
        true
    }

    /// Returns whether a component flagged in `targets` is live (reachable
    /// and co-reachable) in some cell: structural forward and backward
    /// reachability (every weight one, every cyclic closure all ones), in
    /// the linear representation. The weighted passes are run afterwards,
    /// so the buffers it uses are overwritten.
    fn structural_check(
        &self,
        ws: &mut ObservedWorkspace,
        start: u32,
        cells: usize,
        targets: &[bool],
    ) -> bool {
        let saved_w = std::mem::take(&mut ws.w);
        let saved_rho = std::mem::take(&mut ws.rho);
        let saved_closure = std::mem::take(&mut ws.closure);
        let saved_div = std::mem::take(&mut ws.diverges);
        ws.w = vec![1.0; saved_w.len()];
        ws.rho = saved_rho
            .iter()
            .enumerate()
            .map(|(q, _)| if self.is_final[q] { 1.0 } else { 0.0 })
            .collect();
        ws.closure = vec![1.0; saved_closure.len()];
        ws.diverges = vec![false; saved_div.len()];
        // jacobi on all-ones weights would not converge: give every cyclic
        // component an all-ones closure.
        let mut at = ws.closure.len();
        let saved_at = ws.closure_at.clone();
        for c in 0..self.scc_cyclic.len() {
            if self.scc_cyclic[c] && ws.closure_at[c] == usize::MAX {
                let s = (self.scc_offsets[c + 1] - self.scc_offsets[c]) as usize;
                ws.closure_at[c] = at;
                ws.closure.resize(at + s * s, 1.0);
                at += s * s;
            }
        }
        let fw = self.forward(ws, Repr::Linear, start, cells, false);
        let bw = fw.and_then(|_| self.backward(ws, Repr::Linear, cells, false));
        // a failed structural pass cannot happen (no closure diverges and no
        // sweep runs); count it as live to stay on the safe side.
        let mut live = bw.is_err();
        if !live {
            let n = self.num_states;
            'cells: for c in 0..cells {
                for (comp, &d) in targets.iter().enumerate() {
                    if !d {
                        continue;
                    }
                    let members = &self.scc_states
                        [self.scc_offsets[comp] as usize..self.scc_offsets[comp + 1] as usize];
                    if members.iter().any(|&q| {
                        ws.alpha[c * n + q as usize] != 0.0 && ws.beta[c * n + q as usize] != 0.0
                    }) {
                        live = true;
                        break 'cells;
                    }
                }
            }
        }
        ws.w = saved_w;
        ws.rho = saved_rho;
        ws.closure = saved_closure;
        ws.closure_at = saved_at;
        ws.diverges = saved_div;
        live
    }

    /// Sums `alpha beta / Z` per arc of `M` (and `alpha / Z` per final
    /// state), times the arc weight in log space.
    fn accumulate(
        &self,
        ws: &mut ObservedWorkspace,
        repr: Repr,
        cells: usize,
        log_z: f64,
        sign: f64,
    ) {
        let n = self.num_states;
        let k = self.num_tapes;
        let z = zero(repr);
        let mut pos = vec![0usize; k];
        // the factor exp(sa + sb - ln Z) / sign(Z) of a pair of cells.
        let factor = |sa: f64, sb: f64| -> f64 { (sa + sb - log_z).exp() * sign };
        for c in 0..cells {
            let base = c * n;
            if ws.sb[c] != f64::NEG_INFINITY {
                for mask in 1..1usize << k {
                    let Some(key) = self.move_key(ws, &pos, mask, true) else {
                        continue;
                    };
                    let pred = c - Self::mask_offset(ws, mask, k);
                    if ws.sa[pred] == f64::NEG_INFINITY {
                        continue;
                    }
                    let pbase = pred * n;
                    let f = if repr == Repr::Linear {
                        factor(ws.sa[pred], ws.sb[c])
                    } else {
                        0.0
                    };
                    for &a in self.arcs_for(key) {
                        let a = a as usize;
                        let x = ws.alpha[pbase + self.arc_src[a] as usize];
                        let y = ws.beta[base + self.arc_dst[a] as usize];
                        if x == z || y == z {
                            continue;
                        }
                        ws.acc[a] += match repr {
                            Repr::Linear => x * y * f,
                            Repr::Log => (x + ws.w[a] + y - log_z).exp(),
                        };
                    }
                }
                if !self.eps_arcs.is_empty() && ws.sa[c] != f64::NEG_INFINITY {
                    let f = if repr == Repr::Linear {
                        factor(ws.sa[c], ws.sb[c])
                    } else {
                        0.0
                    };
                    for q in 0..n {
                        let x = ws.alpha[base + q];
                        if x == z {
                            continue;
                        }
                        for &a in &self.eps_arcs
                            [self.eps_offsets[q] as usize..self.eps_offsets[q + 1] as usize]
                        {
                            let a = a as usize;
                            let y = ws.beta[base + self.arc_dst[a] as usize];
                            if y == z {
                                continue;
                            }
                            ws.acc[a] += match repr {
                                Repr::Linear => x * y * f,
                                Repr::Log => (x + ws.w[a] + y - log_z).exp(),
                            };
                        }
                    }
                }
            }
            advance(&mut pos, &ws.lens);
        }
        // final weights at the last cell.
        let last = cells - 1;
        if ws.sa[last] != f64::NEG_INFINITY {
            let f = if repr == Repr::Linear {
                factor(ws.sa[last], 0.0)
            } else {
                0.0
            };
            for q in 0..n {
                let x = ws.alpha[last * n + q];
                if !self.is_final[q] || x == z {
                    continue;
                }
                ws.facc[q] += match repr {
                    Repr::Linear => x * f,
                    Repr::Log => (x + ws.rho[q] - log_z).exp(),
                };
            }
        }
    }
}

/// Moves `pos` to the next cell in row-major order (last tape fastest).
#[inline]
fn advance(pos: &mut [usize], lens: &[usize]) {
    for t in (0..pos.len()).rev() {
        if pos[t] < lens[t] {
            pos[t] += 1;
            return;
        }
        pos[t] = 0;
    }
}

/// Moves `pos` to the previous cell in row-major order.
#[inline]
fn retreat(pos: &mut [usize], lens: &[usize]) {
    for t in (0..pos.len()).rev() {
        if pos[t] > 0 {
            pos[t] -= 1;
            return;
        }
        pos[t] = lens[t];
    }
}

/// Rescales a linear cell whose largest magnitude leaves the comfortable
/// range and returns its scale; log cells keep scale 0.
#[inline]
fn normalize(repr: Repr, v: &mut [f64], scale: f64) -> f64 {
    if repr == Repr::Log {
        return if v.iter().all(|x| *x == f64::NEG_INFINITY) {
            f64::NEG_INFINITY
        } else {
            0.0
        };
    }
    let m = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if m == 0.0 {
        return f64::NEG_INFINITY;
    }
    if (RESCALE_LOW..=RESCALE_HIGH).contains(&m) {
        return scale;
    }
    let inv = 1.0 / m;
    v.iter_mut().for_each(|x| *x *= inv);
    scale + m.ln()
}

/// Adds one arc's (or final weight's) share to the slot gradient and
/// counts: `acc` is `sum alpha beta / Z` (linear) or the expected count
/// (log space); `w` the weight in the representation.
#[allow(clippy::too_many_arguments)]
#[inline]
fn distribute(
    log: bool,
    repr: Repr,
    acc: f64,
    w: f64,
    slots: &[u32],
    theta: &[f64],
    gradient: &mut [f64],
    counts: Option<&mut [f64]>,
) {
    if log {
        let gamma = if repr == Repr::Log { acc } else { acc * w };
        for &s in slots {
            gradient[s as usize] -= gamma;
        }
        if let Some(c) = counts {
            for &s in slots {
                c[s as usize] += gamma;
            }
        }
    } else {
        if let Some(c) = counts {
            let gamma = acc * w;
            for &s in slots {
                c[s as usize] += gamma;
            }
        }
        let n = slots.len();
        let mut prefix = 1.0;
        for i in 0..n {
            let mut suffix = 1.0;
            for &s in &slots[i + 1..] {
                suffix *= theta[s as usize];
            }
            gradient[slots[i] as usize] += acc * prefix * suffix;
            prefix *= theta[slots[i] as usize];
        }
    }
}

/// Strongly connected components of the all-epsilon subgraph, numbered in
/// topological order (Tarjan's algorithm, iterative; Tarjan numbers
/// components in reverse topological order, so they are renumbered).
fn eps_components(n: usize, offsets: &[u32], arcs: &[u32], dst: &[u32]) -> (Vec<u32>, usize) {
    const UNSEEN: u32 = u32::MAX;
    let mut index = vec![UNSEEN; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<u32> = Vec::new();
    let mut comp = vec![UNSEEN; n];
    let mut count = 0u32;
    let mut next = 0u32;
    let mut call: Vec<(u32, u32)> = Vec::new();
    for root in 0..n as u32 {
        if index[root as usize] != UNSEEN {
            continue;
        }
        call.push((root, offsets[root as usize]));
        index[root as usize] = next;
        low[root as usize] = next;
        next += 1;
        stack.push(root);
        on_stack[root as usize] = true;
        while let Some(top) = call.len().checked_sub(1) {
            let (v, i) = call[top];
            if i < offsets[v as usize + 1] {
                call[top].1 += 1;
                let w = dst[arcs[i as usize] as usize];
                if index[w as usize] == UNSEEN {
                    index[w as usize] = next;
                    low[w as usize] = next;
                    next += 1;
                    stack.push(w);
                    on_stack[w as usize] = true;
                    call.push((w, offsets[w as usize]));
                } else if on_stack[w as usize] {
                    low[v as usize] = low[v as usize].min(index[w as usize]);
                }
            } else {
                call.pop();
                if let Some(&(u, _)) = call.last() {
                    low[u as usize] = low[u as usize].min(low[v as usize]);
                }
                if low[v as usize] == index[v as usize] {
                    loop {
                        let w = stack.pop().expect("tarjan stack");
                        on_stack[w as usize] = false;
                        comp[w as usize] = count;
                        if w == v {
                            break;
                        }
                    }
                    count += 1;
                }
            }
        }
    }
    let total = count as usize;
    for c in &mut comp {
        *c = count - 1 - *c;
    }
    (comp, total)
}
