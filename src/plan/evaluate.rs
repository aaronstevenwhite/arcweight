//! Evaluation of a compiled plan: its total weight and the gradient of the
//! log total weight with respect to the leaf weights.

use super::Plan;
use crate::algorithms::compose::WeightSource;
use crate::fst::StateId;
use crate::interchange::MachineArrays;
use crate::multitape::MultiTapeFst;
use crate::semiring::Semiring;
use crate::{Error, Result};

/// The semiring a plan is evaluated in, with the encoding of its weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalSemiring {
    /// The log semiring: every weight is a negated natural logarithm `c`,
    /// standing for the probability-like mass $`e^{-c}`$, so $`+\infty`$ is
    /// the semiring zero. Computation stays in log space.
    Log,
    /// The real semiring: every weight is a real number, `0.0` is zero.
    Real,
}

/// Options of [`PlanEvaluator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalOptions {
    /// The semiring and weight encoding.
    pub semiring: EvalSemiring,
    /// Cyclic components with at most this many states are closed exactly
    /// (Kleene elimination); larger ones iteratively.
    pub exact_threshold: usize,
    /// The largest relative change at which the iterative closure stops.
    pub tolerance: f64,
    /// The largest number of sweeps of the iterative closure per component
    /// and pass; past it the evaluation fails with [`Error::Precondition`].
    pub max_iterations: usize,
}

impl Default for EvalOptions {
    fn default() -> Self {
        EvalOptions {
            semiring: EvalSemiring::Log,
            exact_threshold: 64,
            tolerance: 1e-12,
            max_iterations: 10_000,
        }
    }
}

/// The scalar results of one evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalTotals {
    /// The total weight in the evaluator's encoding: $`-\ln Z`$ for
    /// [`EvalSemiring::Log`] (so `+inf` when there is no accepting path),
    /// $`Z`$ for [`EvalSemiring::Real`].
    pub total: f64,
    /// $`\ln |Z|`$ (`-inf` when $`Z = 0`$).
    pub log_total: f64,
    /// The largest relative change of the last sweep of any iterative
    /// closure in either pass; `0.0` when every component was acyclic or
    /// closed exactly.
    pub residual: f64,
}

/// The results of one evaluation, owned.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    /// The scalar results.
    pub totals: EvalTotals,
    /// $`\partial \ln Z / \partial \theta_s`$ for every parameter slot, in
    /// the parameter's own encoding (for the log semiring this is minus the
    /// expected count of the slot).
    pub gradient: Vec<f64>,
    /// The expected number of times each parameter slot is used by an
    /// accepting path, under the path distribution $`\lambda(\pi)/Z`$,
    /// with a slot used `k` times by one arc counted `k` times.
    pub counts: Vec<f64>,
}

/// Offsets of the parameter slots of each input machine in the flat
/// parameter vector: input `i`'s arc weights occupy
/// `arcs[i]..arcs[i] + num_arcs[i]` (interchange arc order: state-major),
/// and its final weights `finals[i]..finals[i] + num_states[i]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamLayout {
    /// The first slot of each input's arc weights.
    pub arcs: Vec<usize>,
    /// The first slot of each input's final weights.
    pub finals: Vec<usize>,
    /// The number of slots.
    pub len: usize,
}

/// A compiled plan prepared for repeated evaluation with changing leaf
/// weights.
///
/// The plan's structure is fixed when the evaluator is built; each call
/// supplies the leaf weights as one flat parameter vector `θ` (see
/// [`ParamLayout`] and [`flatten_leaf_weights`]). Every plan arc's weight
/// is the product of the parameter slots its [provenance](super::Plan::provenance)
/// lists (occurrences of one input share its slots; acceptor arcs weigh
/// one), and likewise every final weight.
///
/// [`evaluate`](Self::evaluate) returns the path sum $`Z`$ of the machine so
/// weighted and the gradient of $`\ln Z`$ with respect to `θ`, through the
/// forward and backward distances:
///
/// $$`
/// \frac{\partial \ln Z}{\partial \theta_s} = \frac{1}{Z}\Big(\sum_a \alpha(p_a)\,
/// \frac{\partial w_a}{\partial \theta_s}\,\beta(n_a) + \sum_q \alpha(q)\,
/// \frac{\partial \rho_q}{\partial \theta_s}\Big),
/// `$$
///
/// which for the log encoding ($`w = e^{-c}`$) is minus the expected count of
/// the slot (the arc posteriors summed over the plan arcs using it). When
/// $`Z = 0`$ (no accepting path) the gradient and counts are zero.
///
/// # Complexity
///
/// Building: linear in the plan's states, arcs, and provenance. Each
/// evaluation: linear in those for acyclic plans (one forward and one
/// backward pass in topological order of the components); a cyclic
/// component of `k` states costs $`O(k^3)`$ when closed exactly and
/// $`O(r \cdot m_k)`$ for `r` sweeps over its `m_k` arcs otherwise. A
/// [`EvalWorkspace`] holds every buffer, so
/// [`evaluate_into`](Self::evaluate_into) allocates nothing.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::multitape::MultiTapeFst;
/// use arcweight::plan::{
///     EvalOptions, EvalSemiring, PlanEvaluator, PlanOptions, Recipe, compile_plan,
/// };
///
/// # fn main() -> arcweight::Result<()> {
/// // one leaf with two parallel arcs 1:1 of probabilities 0.25 and 0.5.
/// let mut a = MultiTapeFst::<RealWeight>::new(2);
/// let (s, t) = (a.add_state(), a.add_state());
/// a.set_start(s);
/// a.set_final(t, RealWeight::one());
/// a.add_arc(s, &[1, 1], RealWeight::new(0.25), t)?;
/// a.add_arc(s, &[1, 1], RealWeight::new(0.5), t)?;
/// let plan = compile_plan(&[a.clone()], &Recipe::Leaf(0), &[], &PlanOptions::default())?;
/// let options = EvalOptions { semiring: EvalSemiring::Real, ..EvalOptions::default() };
/// let ev = PlanEvaluator::new(&plan, &[a], options)?;
/// // θ: the two arc weights, then the final weights of states 0 and 1.
/// let out = ev.evaluate(&[0.25, 0.5, 0.0, 1.0])?;
/// assert_eq!(out.totals.total, 0.75);
/// // d ln Z / d θ_0 = 1 / Z; expected count of arc 0 = 0.25 / 0.75.
/// assert!((out.gradient[0] - 1.0 / 0.75).abs() < 1e-12);
/// assert!((out.counts[0] - 1.0 / 3.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct PlanEvaluator {
    options: EvalOptions,
    layout: ParamLayout,
    num_states: usize,
    start: Option<usize>,
    // plan arcs, state-major: source, target, and the CSR of their slots.
    arc_src: Vec<u32>,
    arc_dst: Vec<u32>,
    arc_slot_offsets: Vec<u32>,
    arc_slots: Vec<u32>,
    // final weights: per state, whether final, and the CSR of their slots.
    is_final: Vec<bool>,
    final_slot_offsets: Vec<u32>,
    final_slots: Vec<u32>,
    // components in topological order: their states, cyclic flags, and for
    // each state its index within its component.
    comp_offsets: Vec<u32>,
    comp_states: Vec<u32>,
    comp_cyclic: Vec<bool>,
    comp_of: Vec<u32>,
    local_index: Vec<u32>,
    // arcs by source (state-major already) and by target.
    out_offsets: Vec<u32>,
    in_offsets: Vec<u32>,
    in_arcs: Vec<u32>,
    max_exact: usize,
}

/// The leaf weights of one input machine, in the interchange order:
/// [`MachineArrays::arc_weights`](crate::interchange::MachineArrays) (arcs
/// state-major) and
/// [`MachineArrays::final_weights`](crate::interchange::MachineArrays) (one
/// per state, the semiring's zero for a non-final state).
///
/// The `*_inputs_into` methods of [`PlanEvaluator`] and
/// [`ObservedEvaluator`](super::ObservedEvaluator) take one per input
/// machine, so a caller that holds each machine's weights in its own buffer
/// passes them without concatenating. Every occurrence of an input in the
/// recipe reads that input's weights (tied parameters). To give two
/// occurrences of one machine their own weights, list the machine twice in
/// the inputs and name each copy once in the recipe; the provenance leaves
/// are then the inputs.
#[derive(Debug, Clone, Copy)]
pub struct InputWeights<'a> {
    /// The arc weights.
    pub arcs: &'a [f64],
    /// The final weights.
    pub finals: &'a [f64],
}

/// Output buffers of one input machine, laid out as its
/// [`InputWeights`].
#[derive(Debug)]
pub struct InputGradients<'a> {
    /// One entry per arc.
    pub arcs: &'a mut [f64],
    /// One entry per state.
    pub finals: &'a mut [f64],
}

impl ParamLayout {
    /// The number of arc weights and of final weights of input `i`.
    fn input_lens(&self, i: usize) -> (usize, usize) {
        let next = self.arcs.get(i + 1).copied().unwrap_or(self.len);
        (self.finals[i] - self.arcs[i], next - self.finals[i])
    }

    /// Copies per-input weights into the flat vector `theta`.
    pub(super) fn gather(&self, weights: &[InputWeights<'_>], theta: &mut Vec<f64>) -> Result<()> {
        if weights.len() != self.arcs.len() {
            return Err(Error::InvalidOperation(format!(
                "plan evaluation needs weights for {} inputs, got {}",
                self.arcs.len(),
                weights.len()
            )));
        }
        theta.clear();
        for (i, w) in weights.iter().enumerate() {
            let (na, nf) = self.input_lens(i);
            if w.arcs.len() != na || w.finals.len() != nf {
                return Err(Error::InvalidOperation(format!(
                    "input {i} needs {na} arc weights and {nf} final weights, got {} and {}",
                    w.arcs.len(),
                    w.finals.len()
                )));
            }
            theta.extend_from_slice(w.arcs);
            theta.extend_from_slice(w.finals);
        }
        Ok(())
    }

    /// Checks that per-input output buffers have this layout.
    pub(super) fn check_outputs(&self, out: &[InputGradients<'_>]) -> Result<()> {
        if out.len() != self.arcs.len() {
            return Err(Error::InvalidOperation(format!(
                "plan evaluation needs output buffers for {} inputs, got {}",
                self.arcs.len(),
                out.len()
            )));
        }
        for (i, g) in out.iter().enumerate() {
            let (na, nf) = self.input_lens(i);
            if g.arcs.len() != na || g.finals.len() != nf {
                return Err(Error::InvalidOperation(format!(
                    "input {i} needs output buffers of {na} arcs and {nf} states"
                )));
            }
        }
        Ok(())
    }

    /// Copies the flat vector `flat` into per-input buffers.
    pub(super) fn scatter(&self, flat: &[f64], out: &mut [InputGradients<'_>]) {
        for (i, g) in out.iter_mut().enumerate() {
            let (na, nf) = self.input_lens(i);
            let a = self.arcs[i];
            g.arcs.copy_from_slice(&flat[a..a + na]);
            g.finals.copy_from_slice(&flat[a + na..a + na + nf]);
        }
    }
}

/// The flat buffers the `*_inputs_into` methods gather into.
#[derive(Debug, Clone, Default)]
pub(super) struct FlatBuffers {
    pub(super) theta: Vec<f64>,
    pub(super) gradient: Vec<f64>,
    pub(super) counts: Vec<f64>,
}

/// Reusable buffers for [`PlanEvaluator::evaluate_into`].
#[derive(Debug, Clone, Default)]
pub struct EvalWorkspace {
    flat: FlatBuffers,
    arc_w: Vec<f64>,
    final_w: Vec<f64>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    matrix: Vec<f64>,
    vec_a: Vec<f64>,
    vec_b: Vec<f64>,
}

/// Builds the flat parameter vector of [`PlanEvaluator`] from the inputs'
/// interchange arrays: for each input in order, its arc weights then its
/// final weights.
pub fn flatten_leaf_weights(inputs: &[&MachineArrays]) -> Vec<f64> {
    let mut theta = Vec::new();
    for a in inputs {
        theta.extend_from_slice(&a.arc_weights);
        theta.extend_from_slice(&a.final_weights);
    }
    theta
}

/// The parameter layout of `inputs` and, per input, the offset of each
/// state's first arc in its state-major arc order.
pub(super) fn param_layout<W: Semiring>(
    inputs: &[MultiTapeFst<W>],
) -> (ParamLayout, Vec<Vec<usize>>) {
    let mut arcs = Vec::with_capacity(inputs.len());
    let mut finals = Vec::with_capacity(inputs.len());
    let mut in_offsets: Vec<Vec<usize>> = Vec::with_capacity(inputs.len());
    let mut len = 0usize;
    for m in inputs {
        let mut o = Vec::with_capacity(m.num_states() + 1);
        o.push(0);
        for q in 0..m.num_states() {
            o.push(o[q] + m.arcs(q as StateId).len());
        }
        arcs.push(len);
        len += o[m.num_states()];
        finals.push(len);
        len += m.num_states();
        in_offsets.push(o);
    }
    (ParamLayout { arcs, finals, len }, in_offsets)
}

// numerics in the two encodings. log values are ln of masses (so the
// encoding's c is -value); real values are values.
#[inline]
pub(super) fn lse(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

impl PlanEvaluator {
    /// Prepares `plan`, compiled over `inputs`, for evaluation.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when `inputs` is not the input list the
    /// plan was compiled from (a provenance source names a state or arc the
    /// input does not have), or when the plan's provenance is reweighted
    /// (the push-weights filter, which the plan module never uses).
    #[allow(clippy::needless_range_loop)]
    pub fn new<W: Semiring>(
        plan: &Plan<W>,
        inputs: &[MultiTapeFst<W>],
        options: EvalOptions,
    ) -> Result<Self> {
        let p = &plan.provenance;
        if p.is_reweighted() {
            return Err(Error::InvalidOperation(
                "plan evaluation needs provenance whose weights are products of leaf weights"
                    .into(),
            ));
        }
        let (layout, in_offsets) = param_layout(inputs);
        let bad = |what: String| Error::InvalidOperation(format!("plan evaluation: {what}"));
        let leaf_slot = |leaf: usize, src: &WeightSource| -> Result<Option<u32>> {
            let input = plan.leaf_inputs[leaf];
            if input >= inputs.len() {
                return Ok(None); // an acceptor: weight one
            }
            let m = &inputs[input];
            match *src {
                WeightSource::Arc(r) => {
                    let q = r.state as usize;
                    if q >= m.num_states() || r.position as usize >= m.arcs(r.state).len() {
                        return Err(bad(format!("input {input} has no arc {r:?}")));
                    }
                    Ok(Some(
                        (layout.arcs[input] + in_offsets[input][q] + r.position as usize) as u32,
                    ))
                }
                WeightSource::Final(q) => {
                    if q as usize >= m.num_states() {
                        return Err(bad(format!("input {input} has no state {q}")));
                    }
                    Ok(Some((layout.finals[input] + q as usize) as u32))
                }
            }
        };

        let m = &plan.machine;
        let n = m.num_states();
        let mut arc_src = Vec::new();
        let mut arc_dst = Vec::new();
        let mut arc_slot_offsets = vec![0u32];
        let mut arc_slots = Vec::new();
        let mut out_offsets = vec![0u32];
        let mut is_final = vec![false; n];
        let mut final_slot_offsets = vec![0u32];
        let mut final_slots = Vec::new();
        let mut a_global = 0usize;
        for q in 0..n {
            for a in m.arcs(q as StateId) {
                arc_src.push(q as u32);
                arc_dst.push(a.nextstate);
                for leaf in 0..p.num_leaves() {
                    for src in p.arc_sources(a_global, leaf) {
                        if let Some(s) = leaf_slot(leaf, src)? {
                            arc_slots.push(s);
                        }
                    }
                }
                arc_slot_offsets.push(arc_slots.len() as u32);
                a_global += 1;
            }
            out_offsets.push(a_global as u32);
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
            final_slot_offsets.push(final_slots.len() as u32);
        }
        // arcs by target.
        let mut in_count = vec![0u32; n + 1];
        for &d in &arc_dst {
            in_count[d as usize + 1] += 1;
        }
        for i in 0..n {
            in_count[i + 1] += in_count[i];
        }
        let in_offsets_t = in_count.clone();
        let mut fill = in_count;
        let mut in_arcs = vec![0u32; arc_dst.len()];
        for (a, &d) in arc_dst.iter().enumerate() {
            in_arcs[fill[d as usize] as usize] = a as u32;
            fill[d as usize] += 1;
        }
        // components in topological order.
        let k = plan.num_components;
        let mut comp_offsets = vec![0u32; k + 1];
        for &c in &plan.components {
            comp_offsets[c as usize + 1] += 1;
        }
        for i in 0..k {
            comp_offsets[i + 1] += comp_offsets[i];
        }
        let mut fillc = comp_offsets.clone();
        let mut comp_states = vec![0u32; n];
        let mut local_index = vec![0u32; n];
        for (q, &c) in plan.components.iter().enumerate() {
            let at = fillc[c as usize];
            local_index[q] = at - comp_offsets[c as usize];
            comp_states[at as usize] = q as u32;
            fillc[c as usize] += 1;
        }
        let max_exact = (0..k)
            .filter(|&c| plan.component_cyclic[c])
            .map(|c| (comp_offsets[c + 1] - comp_offsets[c]) as usize)
            .filter(|&s| s <= options.exact_threshold)
            .max()
            .unwrap_or(0);
        Ok(PlanEvaluator {
            options,
            layout,
            num_states: n,
            start: m.start().map(|s| s as usize),
            arc_src,
            arc_dst,
            arc_slot_offsets,
            arc_slots,
            is_final,
            final_slot_offsets,
            final_slots,
            comp_offsets,
            comp_states,
            comp_cyclic: plan.component_cyclic.clone(),
            comp_of: plan.components.clone(),
            local_index,
            out_offsets,
            in_offsets: in_offsets_t,
            in_arcs,
            max_exact,
        })
    }

    /// Returns the parameter layout.
    pub fn layout(&self) -> &ParamLayout {
        &self.layout
    }

    /// Returns the options.
    pub fn options(&self) -> &EvalOptions {
        &self.options
    }

    /// Returns a workspace sized for this evaluator.
    pub fn workspace(&self) -> EvalWorkspace {
        let mut w = EvalWorkspace::default();
        self.size(&mut w);
        w
    }

    fn size(&self, w: &mut EvalWorkspace) {
        let n = self.num_states;
        w.arc_w.resize(self.arc_src.len(), 0.0);
        w.final_w.resize(n, 0.0);
        w.alpha.resize(n, 0.0);
        w.beta.resize(n, 0.0);
        let k = self.max_exact;
        w.matrix.resize(k * k, 0.0);
        w.vec_a.resize(n, 0.0);
        w.vec_b.resize(n, 0.0);
    }

    /// Evaluates the plan at `theta` and returns the totals, the gradient,
    /// and the expected counts.
    ///
    /// # Errors
    ///
    /// As [`evaluate_into`](Self::evaluate_into).
    pub fn evaluate(&self, theta: &[f64]) -> Result<Evaluation> {
        let mut ws = self.workspace();
        let mut gradient = vec![0.0; self.layout.len];
        let mut counts = vec![0.0; self.layout.len];
        let totals = self.evaluate_into(&mut ws, theta, &mut gradient, Some(&mut counts))?;
        Ok(Evaluation {
            totals,
            gradient,
            counts,
        })
    }

    /// Evaluates with the leaf weights given per input machine (see
    /// [`InputWeights`]), writing the gradient, and the counts when
    /// requested, per input in the same layout. The result equals
    /// [`Self::evaluate_into`] on the concatenated vector.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when the number of inputs or a buffer's
    /// length differs from the layout; otherwise as
    /// [`Self::evaluate_into`].
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::multitape::MultiTapeFst;
    /// use arcweight::plan::{
    ///     EvalOptions, EvalSemiring, InputGradients, InputWeights, PlanEvaluator, PlanOptions,
    ///     Recipe, compile_plan,
    /// };
    ///
    /// # fn main() -> arcweight::Result<()> {
    /// // one arc 1:1 into a final state.
    /// let mut m = MultiTapeFst::<RealWeight>::new(2);
    /// let (s, t) = (m.add_state(), m.add_state());
    /// m.set_start(s);
    /// m.set_final(t, RealWeight::one());
    /// m.add_arc(s, &[1, 1], RealWeight::one(), t)?;
    /// let inputs = [m];
    /// let plan = compile_plan(&inputs, &Recipe::Leaf(0), &[], &PlanOptions::default())?;
    /// let options = EvalOptions { semiring: EvalSemiring::Real, ..EvalOptions::default() };
    /// let ev = PlanEvaluator::new(&plan, &inputs, options)?;
    /// let mut ws = ev.workspace();
    /// // Z = arc * final(t) = 0.5 * 2.0; d ln Z / d arc = 1 / 0.5
    /// let weights = [InputWeights { arcs: &[0.5], finals: &[0.0, 2.0] }];
    /// let (mut ga, mut gf) = ([0.0; 1], [0.0; 2]);
    /// let mut grads = [InputGradients { arcs: &mut ga, finals: &mut gf }];
    /// let totals = ev.evaluate_inputs_into(&mut ws, &weights, &mut grads, None)?;
    /// assert_eq!(totals.total, 1.0);
    /// assert_eq!(ga, [2.0]);
    /// assert_eq!(gf, [0.0, 0.5]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn evaluate_inputs_into(
        &self,
        ws: &mut EvalWorkspace,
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

    /// Evaluates the plan at `theta` into caller-owned buffers: `gradient`
    /// (and `counts`, when given) receive one value per parameter slot.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidOperation`] when `theta`, `gradient`, or `counts`
    ///   does not have [`ParamLayout::len`] entries, or a log weight is NaN
    ///   or $`-\infty`$.
    /// - [`Error::Precondition`] when a cyclic component diverges (a pivot
    ///   whose closure does not exist: a real cycle weight of absolute value
    ///   at least one, a log cycle mass at least one) or its iterative
    ///   closure exceeds [`EvalOptions::max_iterations`].
    pub fn evaluate_into(
        &self,
        ws: &mut EvalWorkspace,
        theta: &[f64],
        gradient: &mut [f64],
        mut counts: Option<&mut [f64]>,
    ) -> Result<EvalTotals> {
        let len = self.layout.len;
        if theta.len() != len
            || gradient.len() != len
            || counts.as_ref().is_some_and(|c| c.len() != len)
        {
            return Err(Error::InvalidOperation(format!(
                "plan evaluation needs {len} parameters, gradient and count entries"
            )));
        }
        let log = self.options.semiring == EvalSemiring::Log;
        if log && theta.iter().any(|c| c.is_nan() || *c == f64::NEG_INFINITY) {
            return Err(Error::InvalidOperation(
                "a log weight is NaN or -inf (an infinite mass)".into(),
            ));
        }
        self.size(ws);
        gradient.iter_mut().for_each(|g| *g = 0.0);
        if let Some(c) = counts.as_deref_mut() {
            c.iter_mut().for_each(|x| *x = 0.0);
        }
        let zero = if log { f64::NEG_INFINITY } else { 0.0 };
        let one = if log { 0.0 } else { 1.0 };
        let empty = EvalTotals {
            total: if log { f64::INFINITY } else { 0.0 },
            log_total: f64::NEG_INFINITY,
            residual: 0.0,
        };
        let Some(start) = self.start else {
            return Ok(empty);
        };

        // arc and final weights (log: ln mass = -sum of costs).
        let slot = |s: u32| -> f64 {
            let v = theta[s as usize];
            if log { -v } else { v }
        };
        let prod = |slots: &[u32]| -> f64 {
            if log {
                slots.iter().map(|&s| slot(s)).sum()
            } else {
                slots.iter().map(|&s| slot(s)).product()
            }
        };
        for a in 0..self.arc_src.len() {
            let r = self.arc_slot_offsets[a] as usize..self.arc_slot_offsets[a + 1] as usize;
            ws.arc_w[a] = prod(&self.arc_slots[r]);
        }
        for q in 0..self.num_states {
            ws.final_w[q] = if self.is_final[q] {
                let r =
                    self.final_slot_offsets[q] as usize..self.final_slot_offsets[q + 1] as usize;
                prod(&self.final_slots[r])
            } else {
                zero
            };
        }

        let mut residual = 0.0f64;
        // forward: alpha(q) = [q = start] + sum over arcs into q.
        ws.alpha.iter_mut().for_each(|x| *x = zero);
        ws.alpha[start] = one;
        let k = self.comp_cyclic.len();
        for c in 0..k {
            residual = residual.max(self.close(ws, c, true)?);
        }
        // backward: beta(q) = rho(q) + sum over arcs out of q.
        ws.beta.copy_from_slice(&ws.final_w);
        for c in (0..k).rev() {
            residual = residual.max(self.close(ws, c, false)?);
        }

        let z = ws.beta[start];
        let (z_lin_zero, log_z) = if log {
            (z == f64::NEG_INFINITY, z)
        } else {
            (z == 0.0, z.abs().ln())
        };
        let totals = EvalTotals {
            total: if log { -z } else { z },
            log_total: log_z,
            residual,
        };
        if z_lin_zero {
            return Ok(totals);
        }

        // gradient and counts. log: d ln Z / d c_s = -(expected count);
        // count of an arc = exp(alpha + w + beta - ln Z), times multiplicity.
        // real: d ln Z / d theta_s = alpha * (product of the other factors) *
        // beta / Z; count = alpha * w * beta / Z.
        for a in 0..self.arc_src.len() {
            let (p, n) = (self.arc_src[a] as usize, self.arc_dst[a] as usize);
            let r = self.arc_slot_offsets[a] as usize..self.arc_slot_offsets[a + 1] as usize;
            let slots = &self.arc_slots[r];
            self.accumulate(
                ws.alpha[p],
                ws.arc_w[a],
                ws.beta[n],
                slots,
                z,
                theta,
                gradient,
                counts.as_deref_mut(),
            );
        }
        for q in 0..self.num_states {
            if !self.is_final[q] {
                continue;
            }
            let r = self.final_slot_offsets[q] as usize..self.final_slot_offsets[q + 1] as usize;
            let slots = &self.final_slots[r];
            self.accumulate(
                ws.alpha[q],
                ws.final_w[q],
                one,
                slots,
                z,
                theta,
                gradient,
                counts.as_deref_mut(),
            );
        }
        Ok(totals)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn accumulate(
        &self,
        alpha: f64,
        w: f64,
        beta: f64,
        slots: &[u32],
        z: f64,
        theta: &[f64],
        gradient: &mut [f64],
        counts: Option<&mut [f64]>,
    ) {
        if slots.is_empty() {
            return;
        }
        if self.options.semiring == EvalSemiring::Log {
            let e = alpha + w + beta - z;
            if e == f64::NEG_INFINITY || e.is_nan() {
                return;
            }
            let gamma = e.exp();
            for &s in slots {
                gradient[s as usize] -= gamma;
            }
            if let Some(c) = counts {
                for &s in slots {
                    c[s as usize] += gamma;
                }
            }
        } else {
            if alpha == 0.0 || beta == 0.0 {
                return;
            }
            let scale = alpha * beta / z;
            if let Some(c) = counts {
                let gamma = scale * w;
                for &s in slots {
                    c[s as usize] += gamma;
                }
            }
            // product of the other factors, by prefix and suffix products
            // (no division, so zero factors are handled).
            let n = slots.len();
            let mut prefix = 1.0;
            for i in 0..n {
                let mut suffix = 1.0;
                for &s in &slots[i + 1..] {
                    suffix *= theta[s as usize];
                }
                gradient[slots[i] as usize] += scale * prefix * suffix;
                prefix *= theta[slots[i] as usize];
            }
        }
    }

    /// Closes component `c` in the forward (`alpha`) or backward (`beta`)
    /// direction, given the contributions already in the vector from the
    /// components before it, and returns the residual (0 when exact).
    fn close(&self, ws: &mut EvalWorkspace, c: usize, forward: bool) -> Result<f64> {
        let log = self.options.semiring == EvalSemiring::Log;
        let zero = if log { f64::NEG_INFINITY } else { 0.0 };
        let r = self.comp_offsets[c] as usize..self.comp_offsets[c + 1] as usize;
        let members = &self.comp_states[r];
        let add = |a: f64, b: f64| if log { lse(a, b) } else { a + b };
        let mul = |a: f64, b: f64| if log { a + b } else { a * b };
        let comp = c as u32;
        // incoming contributions from other components are already summed
        // into the vector when the component is processed: forward pushes
        // after closing, backward pulls before closing.
        if !forward {
            for &q in members {
                let q = q as usize;
                let mut acc = ws.beta[q];
                for a in self.out_offsets[q] as usize..self.out_offsets[q + 1] as usize {
                    let n = self.arc_dst[a] as usize;
                    if self.comp_of[n] != comp {
                        acc = add(acc, mul(ws.arc_w[a], ws.beta[n]));
                    }
                }
                ws.beta[q] = acc;
            }
        }
        let mut residual = 0.0;
        if self.comp_cyclic[c] {
            let k = members.len();
            if k <= self.options.exact_threshold {
                self.close_exact(ws, members, forward, comp)?;
            } else {
                residual = self.close_iterative(ws, members, forward, comp)?;
            }
        }
        if forward {
            // push to later components.
            for &q in members {
                let q = q as usize;
                let aq = ws.alpha[q];
                if aq == zero {
                    continue;
                }
                for a in self.out_offsets[q] as usize..self.out_offsets[q + 1] as usize {
                    let n = self.arc_dst[a] as usize;
                    if self.comp_of[n] != comp {
                        ws.alpha[n] = add(ws.alpha[n], mul(aq, ws.arc_w[a]));
                    }
                }
            }
        }
        Ok(residual)
    }

    /// Exact closure of a cyclic component: `x = e M*` (forward) or
    /// `x = M* e` (backward) with `M*` by Kleene elimination, refusing a
    /// pivot whose star does not exist.
    fn close_exact(
        &self,
        ws: &mut EvalWorkspace,
        members: &[u32],
        forward: bool,
        comp: u32,
    ) -> Result<()> {
        let log = self.options.semiring == EvalSemiring::Log;
        let zero = if log { f64::NEG_INFINITY } else { 0.0 };
        let k = members.len();
        let mat = &mut ws.matrix[..k * k];
        mat.iter_mut().for_each(|x| *x = zero);
        let add = |a: f64, b: f64| if log { lse(a, b) } else { a + b };
        let mul = |a: f64, b: f64| if log { a + b } else { a * b };
        for &q in members {
            let i = self.local_index[q as usize] as usize;
            for a in
                self.out_offsets[q as usize] as usize..self.out_offsets[q as usize + 1] as usize
            {
                let n = self.arc_dst[a] as usize;
                if self.comp_of[n] == comp {
                    let j = self.local_index[n] as usize;
                    mat[i * k + j] = add(mat[i * k + j], ws.arc_w[a]);
                }
            }
        }
        // Lehmann's elimination: after step p, mat holds the sums over
        // paths of length >= 1 whose inner states are among 0..=p.
        for p in 0..k {
            let x = mat[p * k + p];
            let star = if log {
                if x >= 0.0 {
                    return Err(diverges());
                }
                -(-x.exp()).ln_1p()
            } else {
                if x.abs() >= 1.0 {
                    return Err(diverges());
                }
                1.0 / (1.0 - x)
            };
            for i in 0..k {
                let ip = mat[i * k + p];
                if ip == zero {
                    continue;
                }
                let ips = mul(ip, star);
                for j in 0..k {
                    let pj = mat[p * k + j];
                    if pj == zero || j == p || i == p {
                        continue;
                    }
                    mat[i * k + j] = add(mat[i * k + j], mul(ips, pj));
                }
            }
            for i in 0..k {
                if i != p {
                    mat[i * k + p] = mul(mat[i * k + p], star);
                    mat[p * k + i] = mul(star, mat[p * k + i]);
                }
            }
            mat[p * k + p] = mul(x, star);
        }
        // M* = I + M+; apply to the vector.
        let v = if forward { &mut ws.alpha } else { &mut ws.beta };
        let one = if log { 0.0 } else { 1.0 };
        for (i, &q) in members.iter().enumerate() {
            ws.vec_a[i] = v[q as usize];
        }
        for (j, &q) in members.iter().enumerate() {
            let mut acc = zero;
            for i in 0..k {
                let m = if forward {
                    mat[i * k + j]
                } else {
                    mat[j * k + i]
                };
                let m = if i == j { add(m, one) } else { m };
                acc = add(acc, mul(ws.vec_a[i], m));
            }
            v[q as usize] = acc;
        }
        Ok(())
    }

    /// Iterative closure: Jacobi sweeps `x = e + x M` until the largest
    /// relative change is at most the tolerance.
    fn close_iterative(
        &self,
        ws: &mut EvalWorkspace,
        members: &[u32],
        forward: bool,
        comp: u32,
    ) -> Result<f64> {
        let log = self.options.semiring == EvalSemiring::Log;
        let zero = if log { f64::NEG_INFINITY } else { 0.0 };
        let add = |a: f64, b: f64| if log { lse(a, b) } else { a + b };
        let mul = |a: f64, b: f64| if log { a + b } else { a * b };
        // e: the contributions from outside the component.
        for &q in members {
            ws.vec_a[q as usize] = if forward {
                ws.alpha[q as usize]
            } else {
                ws.beta[q as usize]
            };
        }
        let mut residual = f64::INFINITY;
        for _ in 0..self.options.max_iterations {
            residual = 0.0;
            for &q in members {
                let q = q as usize;
                let mut acc = ws.vec_a[q];
                if forward {
                    for &a in
                        &self.in_arcs[self.in_offsets[q] as usize..self.in_offsets[q + 1] as usize]
                    {
                        let p = self.arc_src[a as usize] as usize;
                        if self.comp_of[p] == comp {
                            acc = add(acc, mul(ws.alpha[p], ws.arc_w[a as usize]));
                        }
                    }
                } else {
                    for a in self.out_offsets[q] as usize..self.out_offsets[q + 1] as usize {
                        let n = self.arc_dst[a] as usize;
                        if self.comp_of[n] == comp {
                            acc = add(acc, mul(ws.arc_w[a], ws.beta[n]));
                        }
                    }
                }
                ws.vec_b[q] = acc;
            }
            for &q in members {
                let q = q as usize;
                let old = if forward { ws.alpha[q] } else { ws.beta[q] };
                let new = ws.vec_b[q];
                let change = if log {
                    if new == zero && old == zero {
                        0.0
                    } else {
                        (1.0 - (old - new).exp()).abs()
                    }
                } else if new == 0.0 && old == 0.0 {
                    0.0
                } else {
                    ((new - old) / new.abs().max(old.abs())).abs()
                };
                if !new.is_finite() && !(log && new == zero) {
                    return Err(diverges());
                }
                residual = f64::max(residual, change);
                if forward {
                    ws.alpha[q] = new;
                } else {
                    ws.beta[q] = new;
                }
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

    /// Evaluates the plan at each parameter vector; in parallel with the
    /// `parallel` feature. Results are in input order and do not depend on
    /// the thread count.
    pub fn evaluate_many(&self, thetas: &[&[f64]]) -> Vec<Result<Evaluation>> {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            thetas.par_iter().map(|t| self.evaluate(t)).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            thetas.iter().map(|t| self.evaluate(t)).collect()
        }
    }
}

pub(super) fn diverges() -> Error {
    Error::Precondition {
        algorithm: "plan evaluation",
        message: "a cyclic component diverges: a cycle weight has no closure".into(),
    }
}

/// Evaluates many plans, each at its own parameter vector; in parallel with
/// the `parallel` feature. Results are in input order and do not depend on
/// the thread count.
pub fn evaluate_batch(jobs: &[(&PlanEvaluator, &[f64])]) -> Vec<Result<Evaluation>> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        jobs.par_iter().map(|(e, t)| e.evaluate(t)).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        jobs.iter().map(|(e, t)| e.evaluate(t)).collect()
    }
}
