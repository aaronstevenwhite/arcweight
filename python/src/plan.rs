//! Structural plans: a recipe tree over input machines compiled into one trimmed machine
//! with provenance and components (`arcweight::plan`).

use arcweight::multitape::MultiTapeFst;
use std::sync::{Arc, Mutex};

use arcweight::plan::{
    EvalOptions, EvalSemiring, EvalTotals, EvalWorkspace, InputGradients, InputWeights,
    ParamLayout, Plan, PlanEvaluator, PlanFilter, PlanOptions, Recipe,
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
    /// The inputs' own weights, one (arc weights, final weights) pair per input.
    input_weights: InputWeightsFn,
}

type InputWeightsFn = Arc<dyn Fn() -> Vec<(Vec<f64>, Vec<f64>)> + Send + Sync>;

/// The (arc weights, final weights) pair of every input, in interchange order.
fn input_weights_of<W: Semiring + arcweight::interchange::ArrayWeight + 'static>(
    inputs: Arc<Vec<MultiTapeFst<W>>>,
) -> InputWeightsFn {
    Arc::new(move || {
        inputs
            .iter()
            .map(|m| {
                let a = m.to_arrays();
                (a.arc_weights, a.final_weights)
            })
            .collect()
    })
}

/// Concatenates per-input weights into the flat parameter layout.
fn flatten(pairs: Vec<(Vec<f64>, Vec<f64>)>) -> Vec<f64> {
    let mut theta = Vec::with_capacity(pairs.iter().map(|(a, f)| a.len() + f.len()).sum());
    for (a, f) in pairs {
        theta.extend_from_slice(&a);
        theta.extend_from_slice(&f);
    }
    theta
}

/// Moves per-input weight pairs into NumPy: a list of ``(arcs, finals)`` tuples.
fn pairs_to_py<'py>(
    py: Python<'py>,
    pairs: Vec<(Vec<f64>, Vec<f64>)>,
) -> PyResult<Bound<'py, PyTuple>> {
    let items: Vec<Bound<'py, PyTuple>> = pairs
        .into_iter()
        .map(|(a, f)| {
            PyTuple::new(
                py,
                [
                    PyArray1::from_vec(py, a).into_any(),
                    PyArray1::from_vec(py, f).into_any(),
                ],
            )
        })
        .collect::<PyResult<_>>()?;
    PyTuple::new(py, items)
}

type EvaluatorFactory = Arc<dyn Fn(EvalOptions) -> arcweight::Result<PlanEvaluator> + Send + Sync>;

#[pymethods]
impl PyPlan {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let m = self.machine.try_borrow(py)?;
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
        let f = self.input_weights.clone();
        PyArray1::from_vec(py, py.detach(|| flatten(f())))
    }

    /// The inputs' own weights, one ``(arcs, finals)`` pair of ``float64`` arrays per
    /// input machine (``MachineArrays.arc_weights`` and ``final_weights`` order): the
    /// layout of :meth:`PlanEvaluator.evaluate_inputs`.
    fn input_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let f = self.input_weights.clone();
        pairs_to_py(py, py.detach(|| f()))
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
    let input_weights = input_weights_of(weight_inputs);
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
        input_weights,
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
            machines.push(m.try_borrow()?.machine_pub().clone());
        } else if let Ok(f) = item.cast::<crate::fst::PyFst>() {
            machines.push(
                PyMultiTapeFst::from_fst_pub(py, &*f.try_borrow()?)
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

/// The result of one evaluation with weights given per input machine.
///
/// Attributes
/// ----------
/// total, log_total, residual : float
///     As for :class:`Evaluation`.
/// gradient : tuple of (numpy.ndarray, numpy.ndarray)
///     One ``(arcs, finals)`` pair of ``float64`` arrays per input machine:
///     ``d ln Z / d weight`` in the layout of the weights passed in.
/// counts : tuple of (numpy.ndarray, numpy.ndarray)
///     The expected number of uses of each weight on an accepting path, in the same
///     layout.
#[pyclass(module = "arcweight", name = "InputEvaluation", frozen)]
pub struct PyInputEvaluation {
    #[pyo3(get)]
    total: f64,
    #[pyo3(get)]
    log_total: f64,
    #[pyo3(get)]
    residual: f64,
    #[pyo3(get)]
    gradient: Py<PyTuple>,
    #[pyo3(get)]
    counts: Py<PyTuple>,
}

#[pymethods]
impl PyInputEvaluation {
    fn __repr__(&self) -> String {
        format!(
            "InputEvaluation(total={}, log_total={}, residual={})",
            self.total, self.log_total, self.residual
        )
    }
}

type Pairs = Vec<(Vec<f64>, Vec<f64>)>;

fn input_evaluation(
    py: Python<'_>,
    t: EvalTotals,
    gradient: Pairs,
    counts: Pairs,
) -> PyResult<PyInputEvaluation> {
    Ok(PyInputEvaluation {
        total: t.total,
        log_total: t.log_total,
        residual: t.residual,
        gradient: pairs_to_py(py, gradient)?.unbind(),
        counts: pairs_to_py(py, counts)?.unbind(),
    })
}

/// The number of arc weights and of final weights of every input of `layout`.
fn input_lens(layout: &ParamLayout) -> Vec<(usize, usize)> {
    (0..layout.arcs.len())
        .map(|i| {
            let next = layout.arcs.get(i + 1).copied().unwrap_or(layout.len);
            (layout.finals[i] - layout.arcs[i], next - layout.finals[i])
        })
        .collect()
}

fn zeroed(lens: &[(usize, usize)]) -> Pairs {
    lens.iter()
        .map(|&(a, f)| (vec![0.0; a], vec![0.0; f]))
        .collect()
}

fn input_views(pairs: &Pairs) -> Vec<InputWeights<'_>> {
    pairs
        .iter()
        .map(|(arcs, finals)| InputWeights { arcs, finals })
        .collect()
}

fn output_views(pairs: &mut Pairs) -> Vec<InputGradients<'_>> {
    pairs
        .iter_mut()
        .map(|(arcs, finals)| InputGradients { arcs, finals })
        .collect()
}

fn pair_items<'py>(
    weights: &Bound<'py, PyAny>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    weights.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "weights must be a sequence of (arcs, finals) pairs of numpy arrays of dtype \
             float64, one pair per input machine",
        )
    })
}

fn copy_1d(a: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let a: numpy::PyReadonlyArray1<'_, f64> = a.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "per-input weights must be one-dimensional numpy arrays of dtype float64",
        )
    })?;
    Ok(a.as_array().to_vec())
}

/// Copies per-input weight pairs out of NumPy, holding the GIL.
fn copy_input_pairs(weights: &Bound<'_, PyAny>) -> PyResult<Pairs> {
    pair_items(weights)?
        .iter()
        .map(|(a, f)| Ok((copy_1d(a)?, copy_1d(f)?)))
        .collect()
}

fn layout_error(lens: &[(usize, usize)], got: &[(usize, usize)]) -> Option<PyErr> {
    if got.len() != lens.len() {
        return Some(crate::errors::InvalidMachineError::new_err(format!(
            "plan evaluation needs weights for {} inputs, got {}",
            lens.len(),
            got.len()
        )));
    }
    for (i, (&(na, nf), &(ga, gf))) in lens.iter().zip(got).enumerate() {
        if (na, nf) != (ga, gf) {
            return Some(crate::errors::InvalidMachineError::new_err(format!(
                "input {i} needs {na} arc weights and {nf} final weights, got {ga} and {gf}"
            )));
        }
    }
    None
}

/// Copies one job's per-input weights out of NumPy into the flat parameter layout, holding
/// the GIL.
fn gather_job(weights: &Bound<'_, PyAny>, layout: &ParamLayout) -> PyResult<Vec<f64>> {
    let lens = input_lens(layout);
    let items = pair_items(weights)?;
    let mut arrays = Vec::with_capacity(items.len());
    for (a, f) in &items {
        let a: numpy::PyReadonlyArray1<'_, f64> = a.extract().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "per-input weights must be one-dimensional numpy arrays of dtype float64",
            )
        })?;
        let f: numpy::PyReadonlyArray1<'_, f64> = f.extract().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "per-input weights must be one-dimensional numpy arrays of dtype float64",
            )
        })?;
        arrays.push((a, f));
    }
    let got: Vec<(usize, usize)> = arrays
        .iter()
        .map(|(a, f)| (a.as_array().len(), f.as_array().len()))
        .collect();
    if let Some(e) = layout_error(&lens, &got) {
        return Err(e);
    }
    let mut theta = Vec::with_capacity(layout.len);
    for (a, f) in &arrays {
        theta.extend(a.as_array().iter().copied());
        theta.extend(f.as_array().iter().copied());
    }
    Ok(theta)
}

/// Copies a batch of per-input weights (one pair of two-dimensional arrays per input, one
/// row per batch element) out of NumPy into one flat parameter vector per row, holding the
/// GIL.
fn gather_rows(weights: &Bound<'_, PyAny>, layout: &ParamLayout) -> PyResult<Vec<Vec<f64>>> {
    let lens = input_lens(layout);
    let items = pair_items(weights)?;
    let mut arrays = Vec::with_capacity(items.len());
    for (a, f) in &items {
        let a: numpy::PyReadonlyArray2<'_, f64> = a.extract().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "batched per-input weights must be two-dimensional numpy arrays of dtype float64",
            )
        })?;
        let f: numpy::PyReadonlyArray2<'_, f64> = f.extract().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "batched per-input weights must be two-dimensional numpy arrays of dtype float64",
            )
        })?;
        arrays.push((a, f));
    }
    let shapes: Vec<([usize; 2], [usize; 2])> = arrays
        .iter()
        .map(|(a, f)| {
            let (sa, sf) = (a.as_array().dim(), f.as_array().dim());
            ([sa.0, sa.1], [sf.0, sf.1])
        })
        .collect();
    let got: Vec<(usize, usize)> = shapes.iter().map(|(a, f)| (a[1], f[1])).collect();
    if let Some(e) = layout_error(&lens, &got) {
        return Err(e);
    }
    let rows = shapes.first().map_or(0, |(a, _)| a[0]);
    if shapes.iter().any(|(a, f)| a[0] != rows || f[0] != rows) {
        return Err(crate::errors::InvalidMachineError::new_err(
            "batched per-input weights must all have the same number of rows",
        ));
    }
    let views: Vec<_> = arrays
        .iter()
        .map(|(a, f)| (a.as_array(), f.as_array()))
        .collect();
    Ok((0..rows)
        .map(|b| {
            let mut theta = Vec::with_capacity(layout.len);
            for (a, f) in &views {
                theta.extend(a.row(b).iter().copied());
                theta.extend(f.row(b).iter().copied());
            }
            theta
        })
        .collect())
}

fn in_job(py: Python<'_>, err: PyErr, what: &str, k: usize) -> PyErr {
    PyErr::from_type(err.get_type(py), format!("{what} {k}: {}", err.value(py)))
}

/// Batch results split into one ``(arcs, finals)`` pair of stacked arrays per input,
/// computed without the GIL.
struct Stacked {
    rows: usize,
    totals: Vec<f64>,
    logs: Vec<f64>,
    residuals: Vec<f64>,
    gradient: Pairs,
    counts: Pairs,
    lens: Vec<(usize, usize)>,
    error: Option<(usize, arcweight::Error)>,
}

impl Stacked {
    fn new(
        results: Vec<arcweight::Result<arcweight::plan::Evaluation>>,
        layout: &ParamLayout,
    ) -> Self {
        let lens = input_lens(layout);
        let rows = results.len();
        let alloc = |lens: &[(usize, usize)]| -> Pairs {
            lens.iter()
                .map(|&(a, f)| (Vec::with_capacity(rows * a), Vec::with_capacity(rows * f)))
                .collect()
        };
        let mut out = Stacked {
            rows,
            totals: Vec::with_capacity(rows),
            logs: Vec::with_capacity(rows),
            residuals: Vec::with_capacity(rows),
            gradient: alloc(&lens),
            counts: alloc(&lens),
            lens,
            error: None,
        };
        for (k, r) in results.into_iter().enumerate() {
            let e = match r {
                Ok(e) => e,
                Err(err) => {
                    out.error = Some((k, err));
                    return out;
                }
            };
            out.totals.push(e.totals.total);
            out.logs.push(e.totals.log_total);
            out.residuals.push(e.totals.residual);
            for (i, &(na, nf)) in out.lens.iter().enumerate() {
                let a = layout.arcs[i];
                out.gradient[i].0.extend_from_slice(&e.gradient[a..a + na]);
                out.gradient[i]
                    .1
                    .extend_from_slice(&e.gradient[a + na..a + na + nf]);
                out.counts[i].0.extend_from_slice(&e.counts[a..a + na]);
                out.counts[i]
                    .1
                    .extend_from_slice(&e.counts[a + na..a + na + nf]);
            }
        }
        out
    }

    fn into_py<'py>(self, py: Python<'py>, what: &str) -> PyResult<Bound<'py, PyTuple>> {
        if let Some((k, err)) = self.error {
            return Err(in_job(py, eval_err(err), what, k));
        }
        let b = self.rows;
        let pairs = |pairs: Pairs| -> PyResult<Bound<'py, PyTuple>> {
            let items: Vec<Bound<'py, PyTuple>> = pairs
                .into_iter()
                .zip(&self.lens)
                .map(|((a, f), &(na, nf))| {
                    PyTuple::new(
                        py,
                        [
                            PyArray1::from_vec(py, a).reshape([b, na])?.into_any(),
                            PyArray1::from_vec(py, f).reshape([b, nf])?.into_any(),
                        ],
                    )
                })
                .collect::<PyResult<_>>()?;
            PyTuple::new(py, items)
        };
        let gradient = pairs(self.gradient)?;
        let counts = pairs(self.counts)?;
        PyTuple::new(
            py,
            [
                PyArray1::from_vec(py, self.totals).into_any(),
                PyArray1::from_vec(py, self.logs).into_any(),
                PyArray1::from_vec(py, self.residuals).into_any(),
                gradient.into_any(),
                counts.into_any(),
            ],
        )
    }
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

    /// Evaluates the plan with the weights given per input machine: ``weights`` holds one
    /// ``(arcs, finals)`` pair of one-dimensional ``float64`` arrays per input (the layout
    /// of :meth:`Plan.input_weights`; occurrences of an input in the recipe share its
    /// pair). Returns the gradient and counts in the same layout
    /// (``arcweight::plan::PlanEvaluator::evaluate_inputs_into``); the result equals
    /// :meth:`evaluate` on the concatenated weights. To give two occurrences of one
    /// machine their own weights, list the machine twice in the inputs of
    /// :func:`compile_plan` and name each copy once in the recipe.
    ///
    /// Raises
    /// ------
    /// InvalidMachineError
    ///     Wrong number of pairs or of entries in an array; otherwise as :meth:`evaluate`.
    ///
    /// Examples
    /// --------
    /// >>> import numpy as np
    /// >>> import arcweight as aw
    /// >>> m = aw.MultiTapeFst(2, "real"); s, t = m.add_state(), m.add_state(); m.start = s
    /// >>> m.set_final(t, 1.0); m.add_arc(s, [1, 1], 1.0, t)
    /// >>> ev = aw.compile_plan([m], aw.Recipe.leaf(0)).evaluator(semiring="real")
    /// >>> # z = arc * final = 0.5 * 2.0; d ln z / d arc = 1 / 0.5, d ln z / d final = 1 / 2.0
    /// >>> r = ev.evaluate_inputs([(np.array([0.5]), np.array([0.0, 2.0]))])
    /// >>> r.total, r.gradient[0][0].tolist(), r.gradient[0][1].tolist()
    /// (1.0, [2.0], [0.0, 0.5])
    fn evaluate_inputs(
        &self,
        py: Python<'_>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<PyInputEvaluation> {
        let pairs = copy_input_pairs(weights)?;
        let lens = input_lens(self.inner.layout());
        let (totals, gradient, counts) = py
            .detach(|| {
                let w = input_views(&pairs);
                let (mut gradient, mut counts) = (zeroed(&lens), zeroed(&lens));
                let t = {
                    let mut gv = output_views(&mut gradient);
                    let mut cv = output_views(&mut counts);
                    let mut ws = self.ws.lock().unwrap_or_else(|e| e.into_inner());
                    self.inner
                        .evaluate_inputs_into(&mut ws, &w, &mut gv, Some(&mut cv))?
                };
                Ok::<_, arcweight::Error>((t, gradient, counts))
            })
            .map_err(eval_err)?;
        input_evaluation(py, totals, gradient, counts)
    }

    /// Evaluates the plan at a batch of weights given per input machine, in parallel,
    /// releasing the GIL once for the batch.
    ///
    /// Parameters
    /// ----------
    /// weights : sequence of (numpy.ndarray, numpy.ndarray)
    ///     One ``(arcs, finals)`` pair per input machine, of ``float64`` arrays of shapes
    ///     ``(B, num_arcs)`` and ``(B, num_states)``: row ``b`` of every pair is batch
    ///     element ``b``.
    ///
    /// Returns
    /// -------
    /// tuple
    ///     ``(totals, log_totals, residuals, gradients, counts)``: three ``float64``
    ///     arrays of shape ``(B,)``, then ``gradients`` and ``counts`` as one
    ///     ``(arcs, finals)`` pair per input machine, in the shapes of ``weights``.
    fn evaluate_inputs_many<'py>(
        &self,
        py: Python<'py>,
        weights: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let layout = self.inner.layout();
        let thetas = gather_rows(weights, layout)?;
        let inner = &self.inner;
        let stacked = py.detach(|| {
            let refs: Vec<&[f64]> = thetas.iter().map(Vec::as_slice).collect();
            Stacked::new(inner.evaluate_many(&refs), layout)
        });
        stacked.into_py(py, "row")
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
            machines.push(m.try_borrow()?.machine_pub().clone());
        } else if let Ok(f) = item.cast::<crate::fst::PyFst>() {
            machines.push(
                PyMultiTapeFst::from_fst_pub(py, &*f.try_borrow()?)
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
/// Weights are one flat array in the layout of :meth:`leaf_weights`, or one
/// ``(arcs, finals)`` pair per input machine (:meth:`input_weights`,
/// :meth:`evaluate_inputs`); each call copies the observation words and the weights out
/// of Python holding the GIL, then evaluates with the GIL released.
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
///     ``DEFAULT_MAX_WORK``), not unlimited. When the recipe's unobserved expansion
///     exceeds a budget or a delay bound, the evaluator compiles each observation into
///     the recipe instead (:attr:`shares_expansion` is then ``False``); when an
///     observation's dense product of states and positions exceeds the state budget,
///     that observation is compiled the same way. So an observation is refused exactly
///     when :func:`compile_plan` with that observation refuses it.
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
///     The plan compiled for an observation exceeds the state budget (raised by the
///     evaluation, as :func:`compile_plan` raises it).
/// DivergenceError
///     A live cycle diverges.
#[pyclass(module = "arcweight", name = "ObservedEvaluator", frozen)]
pub struct PyObservedEvaluator {
    inner: Arc<arcweight::plan::ObservedEvaluator>,
    ws: Mutex<arcweight::plan::ObservedWorkspace>,
    input_weights: InputWeightsFn,
}

fn observed_new<W: Semiring + arcweight::interchange::ArrayWeight + 'static>(
    py: Python<'_>,
    inputs: Vec<MultiTapeFst<W>>,
    recipe: &Recipe,
    plan_options: &PlanOptions,
    options: EvalOptions,
    pushed: bool,
) -> PyResult<PyObservedEvaluator> {
    let inner = py
        .detach(|| {
            if pushed {
                arcweight::plan::ObservedEvaluator::new_pushed(
                    &inputs,
                    recipe,
                    plan_options,
                    options,
                )
            } else {
                arcweight::plan::ObservedEvaluator::new(&inputs, recipe, plan_options, options)
            }
        })
        .map_err(eval_err)?;
    let ws = inner.workspace();
    Ok(PyObservedEvaluator {
        inner: Arc::new(inner),
        ws: Mutex::new(ws),
        input_weights: input_weights_of(Arc::new(inputs)),
    })
}

fn build_observed(
    py: Python<'_>,
    inputs: &[Bound<'_, PyAny>],
    recipe: &PyRecipe,
    plan_options: &PlanOptions,
    options: EvalOptions,
    pushed: bool,
) -> PyResult<PyObservedEvaluator> {
    let machines = to_machines(py, inputs)?;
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
            observed_new(py, typed, &recipe.inner, plan_options, options, pushed)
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
        build_observed(py, &inputs, recipe, &plan_options, options, false)
    }

    /// Returns an evaluator that compiles each observation into the recipe, as
    /// :func:`compile_plan` does, and evaluates that plan; nothing but the inputs is
    /// shared between evaluations (``arcweight::plan::ObservedEvaluator::new_pushed``).
    ///
    /// This form expands only what each observation allows. It is the faster form when
    /// the recipe's unobserved expansion is much larger than its observed part; the
    /// constructor is faster when the expansion is small and shared by many evaluations.
    /// Parameters and methods are those of the constructor. Only a malformed recipe is
    /// refused here; every other refusal is raised by the evaluation it concerns.
    ///
    /// Examples
    /// --------
    /// >>> import arcweight as aw
    /// >>> m = aw.MultiTapeFst(2, "log"); s = m.add_state(); m.start = s
    /// >>> m.set_final(s, 0.0); m.add_arc(s, [1, 1], 0.0, s)
    /// >>> ev = aw.ObservedEvaluator.new_pushed([m], aw.Recipe.leaf(0))
    /// >>> ev.shares_expansion, ev.evaluate([[1, 1], [1, 1]], ev.leaf_weights()).total
    /// (False, 0.0)
    #[staticmethod]
    #[pyo3(signature = (inputs, recipe, *, semiring = "log", max_states = None, max_work = None, max_delay = 64, filter = "sequence", exact_threshold = 64, tolerance = 1e-12, max_iterations = 10_000))]
    #[allow(clippy::too_many_arguments)]
    fn new_pushed(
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
        build_observed(py, &inputs, recipe, &plan_options, options, true)
    }

    /// Whether evaluations run over one expansion of the recipe shared by all of them
    /// (``True``), or compile each observation into the recipe (``False``: built by
    /// :meth:`new_pushed`, or by the constructor when the unobserved expansion exceeds a
    /// budget or a delay bound).
    #[getter]
    fn shares_expansion(&self) -> bool {
        self.inner.shares_expansion()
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
        let f = self.input_weights.clone();
        PyArray1::from_vec(py, py.detach(|| flatten(f())))
    }

    /// The inputs' own weights, one ``(arcs, finals)`` pair of ``float64`` arrays per
    /// input machine: the layout of :meth:`evaluate_inputs`.
    fn input_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let f = self.input_weights.clone();
        pairs_to_py(py, py.detach(|| f()))
    }

    /// Evaluates one observation with the weights given per input machine: ``weights``
    /// holds one ``(arcs, finals)`` pair of one-dimensional ``float64`` arrays per input
    /// (the layout of :meth:`input_weights`; occurrences of an input in the recipe share
    /// its pair). Returns the gradient and counts in the same layout
    /// (``arcweight::plan::ObservedEvaluator::evaluate_inputs_into``); the result equals
    /// :meth:`evaluate` on the concatenated weights.
    ///
    /// Raises
    /// ------
    /// InvalidMachineError
    ///     Wrong number of pairs or of entries in an array; otherwise as :meth:`evaluate`.
    fn evaluate_inputs(
        &self,
        py: Python<'_>,
        words: Vec<Vec<u32>>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<PyInputEvaluation> {
        let pairs = copy_input_pairs(weights)?;
        let lens = input_lens(self.inner.layout());
        let (totals, gradient, counts) = py
            .detach(|| {
                let refs: Vec<&[u32]> = words.iter().map(Vec::as_slice).collect();
                let w = input_views(&pairs);
                let (mut gradient, mut counts) = (zeroed(&lens), zeroed(&lens));
                let t = {
                    let mut gv = output_views(&mut gradient);
                    let mut cv = output_views(&mut counts);
                    let mut ws = self.ws.lock().unwrap_or_else(|e| e.into_inner());
                    self.inner
                        .evaluate_inputs_into(&mut ws, &refs, &w, &mut gv, Some(&mut cv))?
                };
                Ok::<_, arcweight::Error>((t, gradient, counts))
            })
            .map_err(eval_err)?;
        input_evaluation(py, totals, gradient, counts)
    }

    /// Evaluates many observations, each with its own weights given per input machine, in
    /// parallel, releasing the GIL once for the batch.
    ///
    /// Parameters
    /// ----------
    /// jobs : sequence of (words, weights)
    ///     ``weights`` as for :meth:`evaluate_inputs`.
    ///
    /// Returns
    /// -------
    /// tuple
    ///     ``(totals, log_totals, residuals, gradients, counts)``: three ``float64``
    ///     arrays of shape ``(B,)``, then ``gradients`` and ``counts`` as one
    ///     ``(arcs, finals)`` pair per input machine, of shapes ``(B, num_arcs)`` and
    ///     ``(B, num_states)``.
    fn evaluate_inputs_many<'py>(
        &self,
        py: Python<'py>,
        jobs: Vec<(Vec<Vec<u32>>, Bound<'py, PyAny>)>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let layout = self.inner.layout();
        let mut words = Vec::with_capacity(jobs.len());
        let mut thetas = Vec::with_capacity(jobs.len());
        for (k, (w, t)) in jobs.into_iter().enumerate() {
            words.push(w);
            thetas.push(gather_job(&t, layout).map_err(|e| in_job(py, e, "job", k))?);
        }
        let inner = &self.inner;
        let stacked = py.detach(|| {
            let pairs: Vec<(&[Vec<u32>], &[f64])> = words
                .iter()
                .zip(&thetas)
                .map(|(w, t)| (w.as_slice(), t.as_slice()))
                .collect();
            Stacked::new(inner.evaluate_many(&pairs), layout)
        });
        stacked.into_py(py, "job")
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
