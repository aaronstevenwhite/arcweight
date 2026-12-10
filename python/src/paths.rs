//! Paths of a machine: enumeration and decoding of linear machines.

use arcweight::prelude::*;
use arcweight::utils::PathsIterator;
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::fst::PyFst;
use crate::weights::PyWeight;
use crate::{tagged_enum, with_machine, with_tagged};

tagged_enum!(
    /// An `FstPath` over one of the selectable semirings.
    PathValue,
    FstPath
);

/// An accepting path: the states it visits, its labels, and its weight.
///
/// Returned by :meth:`Fst.paths` and :func:`decode_linear_fst`.
#[pyclass(module = "arcweight", name = "FstPath", frozen)]
#[derive(Debug)]
pub struct PyFstPath {
    inner: PathValue,
}

impl PyFstPath {
    fn new(inner: PathValue) -> Self {
        PyFstPath { inner }
    }
}

fn weight_of<'py, W: PyWeight>(py: Python<'py>, p: &FstPath<W>) -> PyResult<Bound<'py, PyAny>> {
    p.weight.to_py(py)
}

#[pymethods]
impl PyFstPath {
    /// Returns the input label of every arc of the path, epsilons (0) included.
    fn input_labels(&self) -> Vec<u32> {
        with_tagged!(&self.inner, PathValue, p => p.input_labels())
    }

    /// Returns the output label of every arc of the path, epsilons (0) included.
    fn output_labels(&self) -> Vec<u32> {
        with_tagged!(&self.inner, PathValue, p => p.output_labels())
    }

    /// Returns the ``(ilabel, olabel)`` pair of every arc, epsilons included.
    fn io_pairs(&self) -> Vec<(u32, u32)> {
        with_tagged!(&self.inner, PathValue, p => p.io_pairs())
    }

    /// Returns the states the path visits, the start state first.
    fn states(&self) -> Vec<u32> {
        with_tagged!(&self.inner, PathValue, p => p.states.clone())
    }

    /// The path weight: the product of its arc weights and its final weight.
    #[getter]
    fn weight<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        with_tagged!(&self.inner, PathValue, p => weight_of(py, p))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "FstPath(input={:?}, output={:?}, weight={})",
            self.input_labels(),
            self.output_labels(),
            self.weight(py)?.repr()?
        ))
    }
}

macro_rules! paths_of {
    ($f:expr, $max:expr, $variant:ident) => {
        PathsIterator::new($f)
            .with_max_paths($max)
            .map(|p| PyFstPath::new(PathValue::$variant(p)))
            .collect::<Vec<_>>()
    };
}

/// Enumerates up to `max_paths` accepting paths of a machine.
pub fn paths(py: Python<'_>, fst: &PyFst, max_paths: usize) -> Vec<PyFstPath> {
    use crate::machine::Machine as M;
    let m = &fst.machine;
    let _ = py;
    match m {
        M::Tropical(f) => paths_of!(f, max_paths, Tropical),
        M::Log(f) => paths_of!(f, max_paths, Log),
        M::Probability(f) => paths_of!(f, max_paths, Probability),
        M::Real(f) => paths_of!(f, max_paths, Real),
        M::Boolean(f) => paths_of!(f, max_paths, Boolean),
        M::Integer(f) => paths_of!(f, max_paths, Integer),
        M::Min(f) => paths_of!(f, max_paths, Min),
        M::Max(f) => paths_of!(f, max_paths, Max),
    }
}

/// Returns the single path of a linear machine (one path from the start state to a
/// final state, no branching).
///
/// Calls ``arcweight::algorithms::decode_linear_fst``.
///
/// Raises
/// ------
/// InvalidMachineError, AlgorithmError
///     If the machine is not linear (as the library reports).
#[pyfunction]
pub fn decode_linear_fst(py: Python<'_>, fst: &PyFst) -> PyResult<PyFstPath> {
    use crate::machine::Machine as M;
    let m = &fst.machine;
    let r = py.detach(|| -> Result<PathValue> {
        Ok(match m {
            M::Tropical(f) => PathValue::Tropical(arcweight::algorithms::decode_linear_fst(f)?),
            M::Log(f) => PathValue::Log(arcweight::algorithms::decode_linear_fst(f)?),
            M::Probability(f) => {
                PathValue::Probability(arcweight::algorithms::decode_linear_fst(f)?)
            }
            M::Real(f) => PathValue::Real(arcweight::algorithms::decode_linear_fst(f)?),
            M::Boolean(f) => PathValue::Boolean(arcweight::algorithms::decode_linear_fst(f)?),
            M::Integer(f) => PathValue::Integer(arcweight::algorithms::decode_linear_fst(f)?),
            M::Min(f) => PathValue::Min(arcweight::algorithms::decode_linear_fst(f)?),
            M::Max(f) => PathValue::Max(arcweight::algorithms::decode_linear_fst(f)?),
        })
    });
    r.map(PyFstPath::new).map_err(to_py_err)
}

/// Returns the input labels of the single path of a linear machine.
#[pyfunction]
pub fn decode_linear_fst_input(py: Python<'_>, fst: &PyFst) -> PyResult<Vec<u32>> {
    let m = &fst.machine;
    py.detach(|| with_machine!(m, f => arcweight::algorithms::decode_linear_fst_input(f)))
        .map_err(to_py_err)
}

/// Returns the output labels of the single path of a linear machine.
#[pyfunction]
pub fn decode_linear_fst_output(py: Python<'_>, fst: &PyFst) -> PyResult<Vec<u32>> {
    let m = &fst.machine;
    py.detach(|| with_machine!(m, f => arcweight::algorithms::decode_linear_fst_output(f)))
        .map_err(to_py_err)
}
