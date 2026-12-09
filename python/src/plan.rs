//! Structural plans: a recipe tree over input machines compiled into one trimmed machine
//! with provenance and components (`arcweight::plan`).

use arcweight::multitape::MultiTapeFst;
use arcweight::plan::{PlanFilter, PlanOptions, Recipe};
use arcweight::prelude::Semiring;
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::errors::{SemiringError, to_py_err};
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

    /// The tuples of the operand whose string on ``tape`` is ``word`` (no epsilon).
    #[staticmethod]
    fn condition(child: &PyRecipe, tape: usize, word: Vec<u32>) -> Self {
        PyRecipe {
            inner: Recipe::Condition {
                child: boxed(child),
                tape,
                word,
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
}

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
}

fn compile_typed<W: Semiring + arcweight::interchange::ArrayWeight>(
    py: Python<'_>,
    inputs: Vec<MultiTapeFst<W>>,
    recipe: &Recipe,
    observation: &[Option<Vec<u32>>],
    options: &PlanOptions,
    wrap: impl Fn(MultiTapeFst<W>) -> MultiMachine,
) -> PyResult<PyPlan> {
    let (plan, arrays) = py
        .detach(|| {
            let plan = arcweight::plan::compile_plan(&inputs, recipe, observation, options)?;
            let arrays = plan.provenance_arrays(&inputs)?;
            Ok::<_, arcweight::Error>((plan, arrays))
        })
        .map_err(to_py_err)?;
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
///     recipe (:class:`BudgetExceededError`, :class:`WorkBudgetExceededError`).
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
