//! Expectations over the path distribution of a machine
//! (``arcweight::algorithms::expectation``).
//!
//! A machine over a probability-like semiring (probability, log, real with non-negative
//! weights) defines a distribution over its accepting paths: a path's probability is its
//! weight divided by the total weight ``Z``. Arc-indexed arrays are in the interchange's
//! state-major arc order, so entry ``i`` belongs to the arc at global index ``i``
//! (``arc_offsets[s] + position`` in :meth:`Fst.to_arrays`).

use arcweight::algorithms::expectation;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::fst::PyFst;
use crate::with_machine;

/// Returns the total weight ``Z`` (the path sum over all accepting paths) as a
/// probability.
///
/// Raises
/// ------
/// SemiringError
///     For a semiring whose weights are not probabilities (tropical, boolean, integer,
///     min, max).
/// InvalidMachineError
///     For a negative weight or a divergent path sum.
///
/// Examples
/// --------
/// >>> import math
/// >>> from arcweight import Fst, total_weight
/// >>> fst = Fst("log")
/// >>> s, t = fst.add_states(2)
/// >>> fst.start = s
/// >>> fst.add_arc(s, 1, 1, -math.log(0.25), t)
/// >>> fst.add_arc(s, 2, 2, -math.log(0.5), t)
/// >>> fst.set_final(t)
/// >>> round(total_weight(fst), 12)
/// 0.75
#[pyfunction]
pub fn total_weight(py: Python<'_>, fst: &PyFst) -> PyResult<f64> {
    let m = &fst.machine;
    py.detach(|| with_machine!(m, f => expectation::total_weight(f)))
        .map_err(to_py_err)
}

/// Returns the posterior of every arc: the expected number of times a path drawn from the
/// path distribution uses it, ``alpha(p) * w * beta(q) / Z``.
///
/// Returns
/// -------
/// numpy.ndarray
///     ``float64``, shape ``(num_arcs,)``, aligned with ``to_arrays().arc_offsets``.
///
/// Raises
/// ------
/// InvalidMachineError
///     If ``Z`` is 0 (no accepting path), as well as the errors of :func:`total_weight`.
///
/// Examples
/// --------
/// >>> import math
/// >>> from arcweight import Fst, arc_posteriors
/// >>> fst = Fst("probability")
/// >>> s, t = fst.add_states(2)
/// >>> fst.start = s
/// >>> fst.add_arc(s, 1, 1, 0.25, t)
/// >>> fst.add_arc(s, 2, 2, 0.75, t)
/// >>> fst.set_final(t)
/// >>> arc_posteriors(fst).tolist()
/// [0.25, 0.75]
#[pyfunction]
pub fn arc_posteriors<'py>(py: Python<'py>, fst: &PyFst) -> PyResult<Bound<'py, PyAny>> {
    let m = &fst.machine;
    let p = py
        .detach(|| with_machine!(m, f => expectation::arc_posteriors(f)))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, p).into_any())
}

/// Returns the entropy, in nats, of the path distribution.
///
/// Calls ``arcweight::algorithms::expectation::entropy`` (first-order expectation
/// semiring of Eisner 2002).
///
/// Examples
/// --------
/// >>> import math
/// >>> from arcweight import Fst, entropy
/// >>> fst = Fst("probability")
/// >>> s, t = fst.add_states(2)
/// >>> fst.start = s
/// >>> fst.add_arc(s, 1, 1, 0.5, t)
/// >>> fst.add_arc(s, 2, 2, 0.5, t)
/// >>> fst.set_final(t)
/// >>> math.isclose(entropy(fst), math.log(2))
/// True
#[pyfunction]
pub fn entropy(py: Python<'_>, fst: &PyFst) -> PyResult<f64> {
    let m = &fst.machine;
    py.detach(|| with_machine!(m, f => expectation::entropy(f)))
        .map_err(to_py_err)
}

fn values_arg<'py>(
    values: &Bound<'py, PyAny>,
    num_arcs: usize,
) -> PyResult<PyReadonlyArray1<'py, f64>> {
    let array: PyReadonlyArray1<'py, f64> = values.extract().map_err(|_| {
        PyTypeError::new_err("values must be a one-dimensional numpy array of dtype float64")
    })?;
    if array.len()? != num_arcs {
        return Err(PyValueError::new_err(format!(
            "values has {} entries for {num_arcs} arcs",
            array.len()?
        )));
    }
    Ok(array)
}

/// Returns the expectation of an additive path value: a path's value is the sum of
/// ``values[i]`` over its arcs ``i`` (global arc indices).
///
/// ``values`` is copied once (``A`` floats) before the GIL is released, so that another
/// thread writing to the array during the computation cannot race with it.
///
/// Calls ``arcweight::algorithms::expectation::expectation``.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from arcweight import Fst, expectation
/// >>> fst = Fst("probability")
/// >>> s, t = fst.add_states(2)
/// >>> fst.start = s
/// >>> fst.add_arc(s, 1, 1, 0.25, t)
/// >>> fst.add_arc(s, 2, 2, 0.75, t)
/// >>> fst.set_final(t)
/// >>> # 0.25 * 4 + 0.75 * 8
/// >>> expectation(fst, np.array([4.0, 8.0]))
/// 7.0
#[pyfunction(name = "expectation")]
pub fn py_expectation(py: Python<'_>, fst: &PyFst, values: &Bound<'_, PyAny>) -> PyResult<f64> {
    let v = values_arg(values, fst.num_arcs_internal())?;
    // copied holding the GIL: NumPy does not lock its buffer while the GIL is released
    let owned: Vec<f64> = v.as_array().to_vec();
    let slice = owned.as_slice();
    let m = &fst.machine;
    py.detach(|| with_machine!(m, f => expectation::expectation(f, slice)))
        .map_err(to_py_err)
}

// a python docstring: the brackets of its doctests are python lists, not rustdoc links
#[allow(rustdoc::broken_intra_doc_links)]
/// Returns the variance of an additive path value (second-order expectation semiring of
/// Li and Eisner 2009); see :func:`expectation`.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from arcweight import Fst, variance
/// >>> fst = Fst("probability")
/// >>> s, t = fst.add_states(2)
/// >>> fst.start = s
/// >>> fst.add_arc(s, 1, 1, 0.25, t)
/// >>> fst.add_arc(s, 2, 2, 0.75, t)
/// >>> fst.set_final(t)
/// >>> # E[v^2] - E[v]^2 = (0.25 * 16 + 0.75 * 64) - 49
/// >>> variance(fst, np.array([4.0, 8.0]))
/// 3.0
#[pyfunction]
pub fn variance(py: Python<'_>, fst: &PyFst, values: &Bound<'_, PyAny>) -> PyResult<f64> {
    let v = values_arg(values, fst.num_arcs_internal())?;
    // copied holding the GIL: NumPy does not lock its buffer while the GIL is released
    let owned: Vec<f64> = v.as_array().to_vec();
    let slice = owned.as_slice();
    let m = &fst.machine;
    py.detach(|| with_machine!(m, f => expectation::variance(f, slice)))
        .map_err(to_py_err)
}
