//! Structural plans: a recipe tree over input machines compiled into one trimmed machine
//! with provenance and components (`arcweight::plan`).

use arcweight::multitape::MultiTapeFst;
use std::sync::{Arc, Mutex};

use arcweight::interchange::MachineArrays;
use arcweight::plan::{
    EvalOptions, EvalSemiring, EvalTotals, EvalWorkspace, Plan, PlanEvaluator, PlanFilter,
    PlanOptions, Recipe, flatten_leaf_weights,
};
use arcweight::prelude::Semiring;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::errors::{SemiringError, eval_err, to_py_err};
use crate::multitape::{MultiMachine, PyMultiTapeFst};
use crate::provenance::PyProvenanceArrays;
use crate::structure::PyComposeStats;

/// One node of a plan's recipe (``arcweight::plan::Recipe``), built with the static
/// methods; inputs are referred to by their position in the ``inputs`` of
/// :func:`compile_plan`.
///
/// Examples
/// --------
/// >>> from arcweight import Recipe
/// >>> Recipe.trim(Recipe.compose([Recipe.leaf(0), Recipe.leaf(1)]))
/// Recipe(Trim(Compose([Leaf(0), Leaf(1)])))
#[pyclass(module = "arcweight", name = "Recipe", frozen)]
#[derive(Debug, Clone)]
pub struct PyRecipe {
    inner: Recipe,
}

fn children(items: Vec<PyRef<'_, PyRecipe>>) -> Vec<Recipe> {
    items.iter().map(|r| r.inner.clone()).collect()
}

fn boxed(r: &PyRecipe) -> Box<Recipe> {
    Box::new(r.inner.clone())
}

#[pymethods]
impl PyRecipe {
    /// Input machine ``index``.
    #[staticmethod]
    fn leaf(index: usize) -> Self {
        PyRecipe {
            inner: Recipe::Leaf(index),
        }
    }

    /// Composition, left to right: tape 1 of each two-tape operand matched with tape 0 of
    /// the next.
    #[staticmethod]
    fn compose(operands: Vec<PyRef<'_, PyRecipe>>) -> Self {
        PyRecipe {
            inner: Recipe::Compose(children(operands)),
        }
    }

    /// Intersection of operands with equal tape counts (tapes after the first matched by
    /// auto-intersection bounded by ``max_delay`` of :func:`compile_plan`).
    #[staticmethod]
    fn intersect(operands: Vec<PyRef<'_, PyRecipe>>) -> Self {
        PyRecipe {
            inner: Recipe::Intersect(children(operands)),
        }
    }

    /// Join on ``left_tape`` of ``left`` and ``right_tape`` of ``right``: the left
    /// operand's tapes, then the right operand's without ``right_tape``; with
    /// ``keep_shared`` false the shared tape is dropped too.
    #[staticmethod]
    #[pyo3(signature = (left, right, left_tape, right_tape, keep_shared = true))]
    fn join(
        left: &PyRecipe,
        right: &PyRecipe,
        left_tape: usize,
        right_tape: usize,
        keep_shared: bool,
    ) -> Self {
        PyRecipe {
            inner: Recipe::Join {
                left: boxed(left),
                right: boxed(right),
                left_tape,
                right_tape,
                keep_shared,
            },
        }
    }

    /// Union of operands with equal tape counts.
    #[staticmethod]
    fn union(operands: Vec<PyRef<'_, PyRecipe>>) -> Self {
        PyRecipe {
            inner: Recipe::Union(children(operands)),
        }
    }

    /// Concatenation of operands with equal tape counts, in order.
    #[staticmethod]
    fn concat(operands: Vec<PyRef<'_, PyRecipe>>) -> Self {
        PyRecipe {
            inner: Recipe::Concat(children(operands)),
        }
    }

    /// Kleene closure (star).
    #[staticmethod]
    fn closure(child: &PyRecipe) -> Self {
        PyRecipe {
            inner: Recipe::Closure(boxed(child)),
        }
    }

    /// The tapes ``tapes`` of the operand, in that order (no tape repeated).
    #[staticmethod]
    fn project(child: &PyRecipe, tapes: Vec<usize>) -> Self {
        PyRecipe {
            inner: Recipe::Project {
                child: boxed(child),
                tapes,
            },
        }
    }

    /// The operand with its tapes in reverse order.
    #[staticmethod]
    fn invert(child: &PyRecipe) -> Self {
        PyRecipe {
            inner: Recipe::Invert(boxed(child)),
        }
    }

    /// The tuples of the operand whose string on ``tape`` is ``word`` (no epsilon); with
    /// ``drop_tape`` true the result omits that tape (its string is ``word`` in every
    /// tuple), otherwise it keeps every tape of the operand.
    #[staticmethod]
    #[pyo3(signature = (child, tape, word, *, drop_tape = false))]
    fn condition(child: &PyRecipe, tape: usize, word: Vec<u32>, drop_tape: bool) -> Self {
        PyRecipe {
            inner: Recipe::Condition {
                child: boxed(child),
                tape,
                word,
                drop_tape,
            },
        }
    }

    /// The operand restricted to accessible and coaccessible states.
    #[staticmethod]
    fn trim(child: &PyRecipe) -> Self {
        PyRecipe {
            inner: Recipe::Trim(boxed(child)),
        }
    }

    /// The tuples of the operand whose strings on ``tape_a`` and ``tape_b`` are equal,
    /// with delays bounded by ``max_delay`` (refused beyond).
    #[staticmethod]
    fn auto_intersect(child: &PyRecipe, tape_a: usize, tape_b: usize, max_delay: usize) -> Self {
        PyRecipe {
            inner: Recipe::AutoIntersect {
                child: boxed(child),
                tape_a,
                tape_b,
                max_delay,
            },
        }
    }

    fn __repr__(&self) -> String {
        format!("Recipe({:?})", self.inner)
    }
}

/// A compiled plan (``arcweight::plan::Plan``).
///
/// Attributes
/// ----------
/// machine : MultiTapeFst
///     The trimmed machine: every state accessible and coaccessible.
/// provenance : ProvenanceArrays
///     Provenance over the provenance leaves. Leaves are *occurrences* of input machines
///     in the recipe, left to right, then the acceptors: an input used twice is two
///     leaves. Arc indices of a leaf are global indices in that input's ``arc_offsets``
///     order (for an acceptor, state ``k`` has one arc reading the ``k``-th symbol).
///     ``state_filters`` may hold ``-1`` where a node has no filter state.
/// leaf_inputs : numpy.ndarray
///     ``int64``, one entry per provenance leaf: the input it is an occurrence of, or
///     ``len(inputs) + k`` for the ``k``-th acceptor.
/// acceptors : tuple of (int, tuple of int)
///     The acceptors added for conditions and observations: (tape, word).
/// components : numpy.ndarray
///     ``int64``, the strongly connected component of every state, numbered in
///     topological order of the condensation.
/// num_components : int
/// component_cyclic : numpy.ndarray
///     ``bool``, whether each component contains a cycle.
/// stats : ComposeStats
///     The states created and moves examined by every expansion, before trimming.
#[pyclass(module = "arcweight", name = "Plan", frozen)]
pub struct PyPlan {
    #[pyo3(get)]
    machine: Py<PyMultiTapeFst>,
    #[pyo3(get)]
    provenance: Py<PyProvenanceArrays>,
    #[pyo3(get)]
    leaf_inputs: Py<PyAny>,
    #[pyo3(get)]
    acceptors: Py<PyTuple>,
    #[pyo3(get)]
    components: Py<PyAny>,
    #[pyo3(get)]
    num_components: usize,
    #[pyo3(get)]
    component_cyclic: Py<PyAny>,
    #[pyo3(get)]
    stats: PyComposeStats,
    /// Builds an evaluator over the compiled plan and its inputs (kept on the Rust side).
    evaluator: EvaluatorFactory,
    /// The inputs' leaf weights, flattened in the evaluator's parameter layout.
    leaf_weights: Arc<dyn Fn() -> Vec<f64> + Send + Sync>,
}

type EvaluatorFactory = Arc<dyn Fn(EvalOptions) -> arcweight::Result<PlanEvaluator> + Send + Sync>;

#[pymethods]
impl PyPlan {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let m = self.machine.borrow(py);
        Ok(format!(
            "Plan(num_states={}, num_tapes={}, num_components={})",
            m.num_states_pub(),
            m.num_tapes_pub(),
            self.num_components
        ))
    }

    /// Returns an evaluator of this plan's total weight and its gradient with respect to
    /// the inputs' weights. See :class:`PlanEvaluator`.
    #[pyo3(signature = (*, semiring = "log", exact_threshold = 64, tolerance = 1e-12, max_iterations = 10_000))]
    fn evaluator(
        &self,
        py: Python<'_>,
        semiring: &str,
        exact_threshold: usize,
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<PyPlanEvaluator> {
        let semiring = match semiring {
            "log" => EvalSemiring::Log,
            "real" => EvalSemiring::Real,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown evaluation semiring {other:?} (\"log\" or \"real\")"
                )));
            }
        };
        let options = EvalOptions {
            semiring,
            exact_threshold,
            tolerance,
            max_iterations,
        };
        let factory = self.evaluator.clone();
        let inner = py.detach(|| factory(options)).map_err(eval_err)?;
        let ws = inner.workspace();
        Ok(PyPlanEvaluator {
            inner: Arc::new(inner),
            ws: Mutex::new(ws),
            semiring,
        })
    }

    /// The inputs' own weights, flattened in the evaluator's parameter layout: for each
    /// input in order, its arc weights (``MachineArrays.arc_weights`` order) then its final
    /// weights per state. ``float64``.
    fn leaf_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let f = self.leaf_weights.clone();
        PyArray1::from_vec(py, py.detach(|| f()))
    }
}

fn compile_typed<W: Semiring + arcweight::interchange::ArrayWeight + 'static>(
    py: Python<'_>,
    inputs: Vec<MultiTapeFst<W>>,
    recipe: &Recipe,
    observation: &[Option<Vec<u32>>],
    options: &PlanOptions,
    wrap: impl Fn(MultiTapeFst<W>) -> MultiMachine,
) -> PyResult<PyPlan> {
    let plan = py
        .detach(|| arcweight::plan::compile_plan(&inputs, recipe, observation, options))
        .map_err(to_py_err)?;
    wrap_plan(py, plan, Arc::new(inputs), &wrap)
}

fn wrap_plan<W: Semiring + arcweight::interchange::ArrayWeight + 'static>(
    py: Python<'_>,
    plan: Plan<W>,
    inputs: Arc<Vec<MultiTapeFst<W>>>,
    wrap: &impl Fn(MultiTapeFst<W>) -> MultiMachine,
) -> PyResult<PyPlan> {
    let arrays = py
        .detach(|| plan.provenance_arrays(&inputs))
        .map_err(to_py_err)?;
    let core = Arc::new(plan.clone());
    let (core_inputs, weight_inputs) = (inputs.clone(), inputs);
    let evaluator: EvaluatorFactory =
        Arc::new(move |options| PlanEvaluator::new(&core, &core_inputs, options));
    let leaf_weights = Arc::new(move || {
        let arrays: Vec<MachineArrays> = weight_inputs.iter().map(|m| m.to_arrays()).collect();
        let refs: Vec<&MachineArrays> = arrays.iter().collect();
        flatten_leaf_weights(&refs)
    });
    let num_tapes = plan.machine.num_tapes();
    let machine = Py::new(
        py,
        PyMultiTapeFst::wrap(wrap(plan.machine), (0..num_tapes).map(|_| None).collect()),
    )?;
    let acceptors: Vec<Bound<'_, PyTuple>> = plan
        .acceptors
        .iter()
        .map(|(tape, word)| {
            let word = PyTuple::new(py, word.iter().copied())?;
            PyTuple::new(py, [tape.into_pyobject(py)?.into_any(), word.into_any()])
        })
        .collect::<PyResult<_>>()?;
    Ok(PyPlan {
        machine,
        provenance: Py::new(py, PyProvenanceArrays::from_core_pub(py, arrays)?)?,
        leaf_inputs: PyArray1::from_vec(
            py,
            plan.leaf_inputs
                .iter()
                .map(|&i| i as i64)
                .collect::<Vec<_>>(),
        )
        .into_any()
        .unbind(),
        acceptors: PyTuple::new(py, acceptors)?.unbind(),
        components: PyArray1::from_vec(
            py,
            plan.components
                .iter()
                .map(|&c| i64::from(c))
                .collect::<Vec<_>>(),
        )
        .into_any()
        .unbind(),
        num_components: plan.num_components,
        evaluator,
        leaf_weights,
        component_cyclic: PyArray1::from_vec(py, plan.component_cyclic)
            .into_any()
            .unbind(),
        stats: plan.stats.into(),
    })
}

/// Compiles a recipe over input machines into one trimmed machine with provenance and
/// components.
///
/// Parameters
/// ----------
/// inputs : sequence of MultiTapeFst or Fst
///     The input machines, all over one semiring (an :class:`Fst` is taken as a two-tape
///     machine).
/// recipe : Recipe
///     The recipe tree; ``Recipe.leaf(i)`` is ``inputs[i]``.
/// observation : sequence of (sequence of int or None), optional
///     One entry per tape of the result: a word the tape must read, or ``None``.
/// max_states, max_work : int, optional
///     State and work budgets, applied to every expansion and to the total over the
///     recipe (:class:`BudgetExceededError`, :class:`WorkBudgetExceededError`). ``None``
///     means the library's defaults (``plan::DEFAULT_MAX_STATES``, ``DEFAULT_MAX_WORK``),
///     not unlimited; pass a large integer to raise them.
/// max_delay : int, default 64
///     The delay bound of auto-intersections added for intersections of operands with
///     more than one tape.
/// filter : {"sequence", "alt_sequence", "match"}, default "sequence"
///     The exact composition filter used for every match on a shared tape.
///
/// Returns
/// -------
/// Plan
///
/// Notes
/// -----
/// Calls ``arcweight::plan::compile_plan`` and ``Plan::provenance_arrays``; the GIL is
/// released while they run.
///
/// Examples
/// --------
/// >>> import arcweight as aw
/// >>> a = aw.Fst("probability"); _ = a.add_states(2); a.start = 0
/// >>> a.add_arc(0, 1, 2, 0.5, 1); a.set_final(1, 1.0)
/// >>> b = aw.Fst("probability"); _ = b.add_states(2); b.start = 0
/// >>> b.add_arc(0, 2, 3, 0.4, 1); b.set_final(1, 1.0)
/// >>> plan = aw.compile_plan([a, b], aw.Recipe.compose([aw.Recipe.leaf(0), aw.Recipe.leaf(1)]))
/// >>> plan.machine.num_states, plan.leaf_inputs.tolist(), plan.num_components
/// (2, [0, 1], 2)
#[pyfunction]
#[pyo3(signature = (inputs, recipe, *, observation = None, max_states = None, max_work = None, max_delay = 64, filter = "sequence"))]
#[allow(clippy::too_many_arguments)]
pub fn compile_plan(
    py: Python<'_>,
    inputs: Vec<Bound<'_, PyAny>>,
    recipe: &PyRecipe,
    observation: Option<Vec<Option<Vec<u32>>>>,
    max_states: Option<usize>,
    max_work: Option<usize>,
    max_delay: usize,
    filter: &str,
) -> PyResult<PyPlan> {
    let filter = match filter {
        "sequence" => PlanFilter::Sequence,
        "alt_sequence" => PlanFilter::AltSequence,
        "match" => PlanFilter::Match,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown plan filter {other:?}"
            )));
        }
    };
    let options = PlanOptions {
        max_states,
        max_work,
        max_delay,
        filter,
    };
    let observation = observation.unwrap_or_default();
    let mut machines: Vec<MultiMachine> = Vec::with_capacity(inputs.len());
    for item in &inputs {
        if let Ok(m) = item.cast::<PyMultiTapeFst>() {
            machines.push(m.borrow().machine_pub().clone());
        } else if let Ok(f) = item.cast::<crate::fst::PyFst>() {
            machines.push(
                PyMultiTapeFst::from_fst_pub(py, &f.borrow())
                    .machine_pub()
                    .clone(),
            );
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "compile_plan inputs must be MultiTapeFst or Fst",
            ));
        }
    }
    macro_rules! typed {
        ($variant:ident) => {{
            let mut typed = Vec::with_capacity(machines.len());
            for m in machines {
                match m {
                    MultiMachine::$variant(f) => typed.push(f),
                    other => {
                        return Err(SemiringError::new_err(format!(
                            "compile_plan needs inputs over one semiring, got {} and {}",
                            stringify!($variant).to_lowercase(),
                            other.kind().name()
                        )));
                    }
                }
            }
            compile_typed(
                py,
                typed,
                &recipe.inner,
                &observation,
                &options,
                MultiMachine::$variant,
            )
        }};
    }
    match machines.first() {
        None => Err(PyValueError::new_err(
            "compile_plan needs at least one input",
        )),
        Some(MultiMachine::Tropical(_)) => typed!(Tropical),
        Some(MultiMachine::Log(_)) => typed!(Log),
        Some(MultiMachine::Probability(_)) => typed!(Probability),
        Some(MultiMachine::Real(_)) => typed!(Real),
        Some(MultiMachine::Boolean(_)) => typed!(Boolean),
        Some(MultiMachine::Integer(_)) => typed!(Integer),
        Some(MultiMachine::Min(_)) => typed!(Min),
        Some(MultiMachine::Max(_)) => typed!(Max),
    }
}

/// The result of one evaluation.
///
/// Attributes
/// ----------
/// total : float
///     The path sum in the weights' encoding: ``Z`` for ``"real"``, ``-ln Z`` for
///     ``"log"`` (``inf`` when no path accepts).
/// log_total : float
///     ``ln |Z|`` (``-inf`` when ``Z = 0``).
/// residual : float
///     The largest relative change of the last iterative closure sweep (0 when every
///     cyclic component was closed exactly).
/// gradient : numpy.ndarray
///     ``float64``, one entry per parameter: ``d ln Z / d theta``.
/// counts : numpy.ndarray
///     ``float64``, the expected number of uses of each parameter on an accepting path
///     (for the log semiring ``gradient == -counts``).
#[pyclass(module = "arcweight", name = "Evaluation", frozen)]
pub struct PyEvaluation {
    #[pyo3(get)]
    total: f64,
    #[pyo3(get)]
    log_total: f64,
    #[pyo3(get)]
    residual: f64,
    #[pyo3(get)]
    gradient: Py<PyAny>,
    #[pyo3(get)]
    counts: Py<PyAny>,
}

#[pymethods]
impl PyEvaluation {
    fn __repr__(&self) -> String {
        format!(
            "Evaluation(total={}, log_total={}, residual={})",
            self.total, self.log_total, self.residual
        )
    }
}

fn evaluation(py: Python<'_>, t: EvalTotals, gradient: Vec<f64>, counts: Vec<f64>) -> PyEvaluation {
    PyEvaluation {
        total: t.total,
        log_total: t.log_total,
        residual: t.residual,
        gradient: PyArray1::from_vec(py, gradient).into_any().unbind(),
        counts: PyArray1::from_vec(py, counts).into_any().unbind(),
    }
}

/// Copies a one-dimensional float64 NumPy array, holding the GIL.
fn copy_theta(theta: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let a: numpy::PyReadonlyArray1<'_, f64> = theta.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "weights must be a one-dimensional numpy array of dtype float64",
        )
    })?;
    Ok(a.as_array().to_vec())
}

/// Evaluates a compiled plan's total weight ``Z`` and the gradient of ``ln Z`` with
/// respect to every leaf weight, for weights given per call
/// (``arcweight::plan::PlanEvaluator``).
///
/// Built once per plan by :meth:`Plan.evaluator` and kept on the Rust side, with a
/// workspace reused across calls. Weights are a flat ``float64`` array in the layout of
/// :meth:`Plan.leaf_weights` (``num_params`` entries): negated natural logarithms for the
/// ``"log"`` semiring, values for ``"real"``. Each call copies the weights out of NumPy
/// holding the GIL, then evaluates with the GIL released.
///
/// Raises
/// ------
/// DivergenceError
///     If a cycle's closure diverges or does not converge within ``max_iterations``.
/// InvalidMachineError
///     If the weights have the wrong length, or a log weight is NaN or ``-inf``.
#[pyclass(module = "arcweight", name = "PlanEvaluator", frozen)]
pub struct PyPlanEvaluator {
    inner: Arc<PlanEvaluator>,
    ws: Mutex<EvalWorkspace>,
    semiring: EvalSemiring,
}

#[pymethods]
impl PyPlanEvaluator {
    /// The number of parameters (leaf weights).
    #[getter]
    fn num_params(&self) -> usize {
        self.inner.layout().len
    }

    /// The semiring of the weights, ``"log"`` or ``"real"``.
    #[getter]
    fn semiring(&self) -> &'static str {
        match self.semiring {
            EvalSemiring::Log => "log",
            EvalSemiring::Real => "real",
        }
    }

    /// The first parameter of each input's arc weights and final weights: two ``int64``
    /// arrays with one entry per input.
    fn layout<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>) {
        let l = self.inner.layout();
        (
            PyArray1::from_vec(py, l.arcs.iter().map(|&x| x as i64).collect()),
            PyArray1::from_vec(py, l.finals.iter().map(|&x| x as i64).collect()),
        )
    }

    /// Evaluates the plan at ``weights`` (``float64``, ``num_params`` entries).
    fn evaluate(&self, py: Python<'_>, weights: &Bound<'_, PyAny>) -> PyResult<PyEvaluation> {
        let theta = copy_theta(weights)?;
        let n = self.inner.layout().len;
        let (totals, gradient, counts) = py
            .detach(|| {
                let mut gradient = vec![0.0; n];
                let mut counts = vec![0.0; n];
                let mut ws = self.ws.lock().unwrap_or_else(|e| e.into_inner());
                let t =
                    self.inner
                        .evaluate_into(&mut ws, &theta, &mut gradient, Some(&mut counts))?;
                Ok::<_, arcweight::Error>((t, gradient, counts))
            })
            .map_err(eval_err)?;
        Ok(evaluation(py, totals, gradient, counts))
    }

    /// Evaluates the plan at every row of ``weights`` (``float64``, shape
    /// ``(B, num_params)``), in parallel, releasing the GIL once for the batch.
    ///
    /// Returns
    /// -------
    /// tuple of numpy.ndarray
    ///     ``(totals, log_totals, residuals, gradients, counts)``: three arrays of shape
    ///     ``(B,)`` and two of shape ``(B, num_params)``.
    #[allow(clippy::type_complexity)]
    fn evaluate_many<'py>(
        &self,
        py: Python<'py>,
        weights: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let a: numpy::PyReadonlyArray2<'_, f64> = weights.extract().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "weights must be a two-dimensional numpy array of dtype float64",
            )
        })?;
        let rows: Vec<Vec<f64>> = a.as_array().outer_iter().map(|r| r.to_vec()).collect();
        let inner = &self.inner;
        let results = py.detach(|| {
            let refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
            inner.evaluate_many(&refs)
        });
        stack(py, results, inner.layout().len)
    }
}

fn stack<'py>(
    py: Python<'py>,
    results: Vec<arcweight::Result<arcweight::plan::Evaluation>>,
    n: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let b = results.len();
    let (mut totals, mut logs, mut residuals) = (
        Vec::with_capacity(b),
        Vec::with_capacity(b),
        Vec::with_capacity(b),
    );
    let (mut grads, mut counts) = (Vec::with_capacity(b * n), Vec::with_capacity(b * n));
    for (k, r) in results.into_iter().enumerate() {
        let e = r.map_err(|e| {
            let err = eval_err(e);
            PyErr::from_type(err.get_type(py), format!("row {k}: {}", err.value(py)))
        })?;
        totals.push(e.totals.total);
        logs.push(e.totals.log_total);
        residuals.push(e.totals.residual);
        grads.extend_from_slice(&e.gradient);
        counts.extend_from_slice(&e.counts);
    }
    PyTuple::new(
        py,
        [
            PyArray1::from_vec(py, totals).into_any(),
            PyArray1::from_vec(py, logs).into_any(),
            PyArray1::from_vec(py, residuals).into_any(),
            PyArray1::from_vec(py, grads).reshape([b, n])?.into_any(),
            PyArray1::from_vec(py, counts).reshape([b, n])?.into_any(),
        ],
    )
}

/// Evaluates several plans, each at its own weights, in parallel, releasing the GIL once
/// for the batch (``arcweight::plan::evaluate_batch``).
///
/// Parameters
/// ----------
/// jobs : sequence of (PlanEvaluator, numpy.ndarray)
///
/// Returns
/// -------
/// list of Evaluation
///     In the order of ``jobs``.
#[pyfunction]
pub fn evaluate_batch(
    py: Python<'_>,
    jobs: Vec<(Bound<'_, PyPlanEvaluator>, Bound<'_, PyAny>)>,
) -> PyResult<Vec<PyEvaluation>> {
    let mut evaluators = Vec::with_capacity(jobs.len());
    let mut thetas = Vec::with_capacity(jobs.len());
    for (e, w) in &jobs {
        evaluators.push(e.get().inner.clone());
        thetas.push(copy_theta(w)?);
    }
    let results = py.detach(|| {
        let pairs: Vec<(&PlanEvaluator, &[f64])> = evaluators
            .iter()
            .zip(&thetas)
            .map(|(e, t)| (e.as_ref(), t.as_slice()))
            .collect();
        arcweight::plan::evaluate_batch(&pairs)
    });
    results
        .into_iter()
        .enumerate()
        .map(|(k, r)| {
            let e = r.map_err(|e| {
                let err = eval_err(e);
                PyErr::from_type(err.get_type(py), format!("job {k}: {}", err.value(py)))
            })?;
            Ok(evaluation(py, e.totals, e.gradient, e.counts))
        })
        .collect()
}

fn to_machines(py: Python<'_>, inputs: &[Bound<'_, PyAny>]) -> PyResult<Vec<MultiMachine>> {
    let mut machines = Vec::with_capacity(inputs.len());
    for item in inputs {
        if let Ok(m) = item.cast::<PyMultiTapeFst>() {
            machines.push(m.borrow().machine_pub().clone());
        } else if let Ok(f) = item.cast::<crate::fst::PyFst>() {
            machines.push(
                PyMultiTapeFst::from_fst_pub(py, &f.borrow())
                    .machine_pub()
                    .clone(),
            );
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "plan inputs must be MultiTapeFst or Fst",
            ));
        }
    }
    Ok(machines)
}

/// Compiles several plans in parallel (``arcweight::plan::compile_plan_batch``), releasing
/// the GIL once for the batch.
///
/// Parameters
/// ----------
/// jobs : sequence of (inputs, Recipe, observation)
///     As the arguments of :func:`compile_plan`; ``observation`` may be ``None``. Every
///     input of every job is over one semiring.
/// max_states, max_work, max_delay, filter
///     As for :func:`compile_plan`, applied to every job.
///
/// Returns
/// -------
/// list of Plan
#[pyfunction]
#[pyo3(signature = (jobs, *, max_states = None, max_work = None, max_delay = 64, filter = "sequence"))]
#[allow(clippy::type_complexity)]
pub fn compile_plan_batch(
    py: Python<'_>,
    jobs: Vec<(
        Vec<Bound<'_, PyAny>>,
        PyRef<'_, PyRecipe>,
        Option<Vec<Option<Vec<u32>>>>,
    )>,
    max_states: Option<usize>,
    max_work: Option<usize>,
    max_delay: usize,
    filter: &str,
) -> PyResult<Vec<PyPlan>> {
    let options = plan_options(max_states, max_work, max_delay, filter)?;
    let mut all = Vec::with_capacity(jobs.len());
    for (inputs, _, _) in &jobs {
        all.push(to_machines(py, inputs)?);
    }
    let recipes: Vec<Recipe> = jobs.iter().map(|(_, r, _)| r.inner.clone()).collect();
    let observations: Vec<Vec<Option<Vec<u32>>>> = jobs
        .iter()
        .map(|(_, _, o)| o.clone().unwrap_or_default())
        .collect();
    macro_rules! typed {
        ($variant:ident) => {{
            let mut typed: Vec<Vec<MultiTapeFst<_>>> = Vec::with_capacity(all.len());
            for machines in all {
                let mut v = Vec::with_capacity(machines.len());
                for m in machines {
                    match m {
                        MultiMachine::$variant(f) => v.push(f),
                        other => {
                            return Err(SemiringError::new_err(format!(
                                "compile_plan_batch needs inputs over one semiring, got {} and {}",
                                stringify!($variant).to_lowercase(),
                                other.kind().name()
                            )));
                        }
                    }
                }
                typed.push(v);
            }
            let results = py.detach(|| {
                let jobs: Vec<arcweight::plan::PlanJob<'_, _>> = typed
                    .iter()
                    .zip(&recipes)
                    .zip(&observations)
                    .map(|((i, r), o)| (i.as_slice(), r, o.as_slice()))
                    .collect();
                arcweight::plan::compile_plan_batch(&jobs, &options)
            });
            results
                .into_iter()
                .zip(typed)
                .enumerate()
                .map(|(k, (r, inputs))| {
                    let plan = r.map_err(|e| {
                        let err = to_py_err(e);
                        PyErr::from_type(err.get_type(py), format!("job {k}: {}", err.value(py)))
                    })?;
                    wrap_plan(py, plan, Arc::new(inputs), &MultiMachine::$variant)
                })
                .collect()
        }};
    }
    match all.first().and_then(|m| m.first()) {
        None => Ok(Vec::new()),
        Some(MultiMachine::Tropical(_)) => typed!(Tropical),
        Some(MultiMachine::Log(_)) => typed!(Log),
        Some(MultiMachine::Probability(_)) => typed!(Probability),
        Some(MultiMachine::Real(_)) => typed!(Real),
        Some(MultiMachine::Boolean(_)) => typed!(Boolean),
        Some(MultiMachine::Integer(_)) => typed!(Integer),
        Some(MultiMachine::Min(_)) => typed!(Min),
        Some(MultiMachine::Max(_)) => typed!(Max),
    }
}

fn plan_options(
    max_states: Option<usize>,
    max_work: Option<usize>,
    max_delay: usize,
    filter: &str,
) -> PyResult<PlanOptions> {
    let filter = match filter {
        "sequence" => PlanFilter::Sequence,
        "alt_sequence" => PlanFilter::AltSequence,
        "match" => PlanFilter::Match,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown plan filter {other:?}"
            )));
        }
    };
    Ok(PlanOptions {
        max_states,
        max_work,
        max_delay,
        filter,
    })
}

/// Evaluates a recipe with every tape observed, without building the plan
/// (``arcweight::plan::ObservedEvaluator``): one expansion of the recipe is shared by every
/// observation, and each call returns the same total, gradient and counts as
/// :func:`compile_plan` with that observation followed by :meth:`Plan.evaluator`.
///
/// Built once (the expansion and its workspace stay on the Rust side and are reused).
/// Weights use the layout of :meth:`leaf_weights`; each call copies the observation words
/// and the weights out of Python holding the GIL, then evaluates with the GIL released.
///
/// Parameters
/// ----------
/// inputs : sequence of MultiTapeFst or Fst
///     The input machines, all over one semiring.
/// recipe : Recipe
/// semiring : {"log", "real"}, default "log"
///     The encoding of the weights passed to :meth:`evaluate`.
/// max_states, max_work : int, optional
///     Budgets; ``None`` means the library's defaults (``plan::DEFAULT_MAX_STATES``,
///     ``DEFAULT_MAX_WORK``), not unlimited. The state budget bounds the product of the
///     expansion's states and the observation positions.
/// max_delay, filter
///     As for :func:`compile_plan`.
/// exact_threshold, tolerance, max_iterations
///     As for :meth:`Plan.evaluator`.
///
/// Raises
/// ------
/// InvalidMachineError
///     Wrong number of words, an epsilon (0) in a word, or wrong weight length.
/// BudgetExceededError
///     The product of states and positions exceeds the state budget.
/// DivergenceError
///     A live cycle diverges.
#[pyclass(module = "arcweight", name = "ObservedEvaluator", frozen)]
pub struct PyObservedEvaluator {
    inner: Arc<arcweight::plan::ObservedEvaluator>,
    ws: Mutex<arcweight::plan::ObservedWorkspace>,
    leaf_weights: Arc<dyn Fn() -> Vec<f64> + Send + Sync>,
}

fn observed_new<W: Semiring + arcweight::interchange::ArrayWeight + 'static>(
    py: Python<'_>,
    inputs: Vec<MultiTapeFst<W>>,
    recipe: &Recipe,
    plan_options: &PlanOptions,
    options: EvalOptions,
) -> PyResult<PyObservedEvaluator> {
    let inner = py
        .detach(|| arcweight::plan::ObservedEvaluator::new(&inputs, recipe, plan_options, options))
        .map_err(eval_err)?;
    let ws = inner.workspace();
    let inputs = Arc::new(inputs);
    let leaf_weights = Arc::new(move || {
        let arrays: Vec<MachineArrays> = inputs.iter().map(|m| m.to_arrays()).collect();
        let refs: Vec<&MachineArrays> = arrays.iter().collect();
        flatten_leaf_weights(&refs)
    });
    Ok(PyObservedEvaluator {
        inner: Arc::new(inner),
        ws: Mutex::new(ws),
        leaf_weights,
    })
}

fn eval_options(
    semiring: &str,
    exact_threshold: usize,
    tolerance: f64,
    max_iterations: usize,
) -> PyResult<EvalOptions> {
    let semiring = match semiring {
        "log" => EvalSemiring::Log,
        "real" => EvalSemiring::Real,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown evaluation semiring {other:?} (\"log\" or \"real\")"
            )));
        }
    };
    Ok(EvalOptions {
        semiring,
        exact_threshold,
        tolerance,
        max_iterations,
    })
}

#[pymethods]
impl PyObservedEvaluator {
    #[new]
    #[pyo3(signature = (inputs, recipe, *, semiring = "log", max_states = None, max_work = None, max_delay = 64, filter = "sequence", exact_threshold = 64, tolerance = 1e-12, max_iterations = 10_000))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        inputs: Vec<Bound<'_, PyAny>>,
        recipe: &PyRecipe,
        semiring: &str,
        max_states: Option<usize>,
        max_work: Option<usize>,
        max_delay: usize,
        filter: &str,
        exact_threshold: usize,
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Self> {
        let plan_options = plan_options(max_states, max_work, max_delay, filter)?;
        let options = eval_options(semiring, exact_threshold, tolerance, max_iterations)?;
        let machines = to_machines(py, &inputs)?;
        macro_rules! typed {
            ($variant:ident) => {{
                let mut typed = Vec::with_capacity(machines.len());
                for m in machines {
                    match m {
                        MultiMachine::$variant(f) => typed.push(f),
                        other => {
                            return Err(SemiringError::new_err(format!(
                                "ObservedEvaluator needs inputs over one semiring, got {} and {}",
                                stringify!($variant).to_lowercase(),
                                other.kind().name()
                            )));
                        }
                    }
                }
                observed_new(py, typed, &recipe.inner, &plan_options, options)
            }};
        }
        match machines.first() {
            None => Err(PyValueError::new_err(
                "ObservedEvaluator needs at least one input",
            )),
            Some(MultiMachine::Tropical(_)) => typed!(Tropical),
            Some(MultiMachine::Log(_)) => typed!(Log),
            Some(MultiMachine::Probability(_)) => typed!(Probability),
            Some(MultiMachine::Real(_)) => typed!(Real),
            Some(MultiMachine::Boolean(_)) => typed!(Boolean),
            Some(MultiMachine::Integer(_)) => typed!(Integer),
            Some(MultiMachine::Min(_)) => typed!(Min),
            Some(MultiMachine::Max(_)) => typed!(Max),
        }
    }

    /// The number of parameters (leaf weights).
    #[getter]
    fn num_params(&self) -> usize {
        self.inner.layout().len
    }

    /// The number of tapes of the recipe's result (one word per tape per observation).
    #[getter]
    fn num_tapes(&self) -> usize {
        self.inner.num_tapes()
    }

    /// The number of states of the shared expansion of the recipe.
    #[getter]
    fn num_states(&self) -> usize {
        self.inner.num_states()
    }

    /// What the shared expansion created and examined.
    #[getter]
    fn expansion_stats(&self) -> PyComposeStats {
        self.inner.expansion_stats().into()
    }

    /// The first parameter of each input's arc weights and final weights.
    fn layout<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>) {
        let l = self.inner.layout();
        (
            PyArray1::from_vec(py, l.arcs.iter().map(|&x| x as i64).collect()),
            PyArray1::from_vec(py, l.finals.iter().map(|&x| x as i64).collect()),
        )
    }

    /// The inputs' own weights in the parameter layout (``float64``).
    fn leaf_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let f = self.leaf_weights.clone();
        PyArray1::from_vec(py, py.detach(|| f()))
    }

    /// Evaluates one observation: ``words`` holds one word (sequence of labels) per tape.
    fn evaluate(
        &self,
        py: Python<'_>,
        words: Vec<Vec<u32>>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<PyEvaluation> {
        let theta = copy_theta(weights)?;
        let n = self.inner.layout().len;
        let (totals, gradient, counts) = py
            .detach(|| {
                let refs: Vec<&[u32]> = words.iter().map(Vec::as_slice).collect();
                let mut gradient = vec![0.0; n];
                let mut counts = vec![0.0; n];
                let mut ws = self.ws.lock().unwrap_or_else(|e| e.into_inner());
                let t = self.inner.evaluate_into(
                    &mut ws,
                    &refs,
                    &theta,
                    &mut gradient,
                    Some(&mut counts),
                )?;
                Ok::<_, arcweight::Error>((t, gradient, counts))
            })
            .map_err(eval_err)?;
        Ok(evaluation(py, totals, gradient, counts))
    }

    /// Evaluates many observations, each at its own weights, in parallel, releasing the
    /// GIL once for the batch.
    ///
    /// Parameters
    /// ----------
    /// jobs : sequence of (words, weights)
    ///
    /// Returns
    /// -------
    /// tuple of numpy.ndarray
    ///     ``(totals, log_totals, residuals, gradients, counts)`` as for
    ///     :meth:`PlanEvaluator.evaluate_many`.
    fn evaluate_many<'py>(
        &self,
        py: Python<'py>,
        jobs: Vec<(Vec<Vec<u32>>, Bound<'py, PyAny>)>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let mut words = Vec::with_capacity(jobs.len());
        let mut thetas = Vec::with_capacity(jobs.len());
        for (w, t) in jobs {
            words.push(w);
            thetas.push(copy_theta(&t)?);
        }
        let inner = &self.inner;
        let results = py.detach(|| {
            let pairs: Vec<(&[Vec<u32>], &[f64])> = words
                .iter()
                .zip(&thetas)
                .map(|(w, t)| (w.as_slice(), t.as_slice()))
                .collect();
            inner.evaluate_many(&pairs)
        });
        stack(py, results, inner.layout().len)
    }
}
