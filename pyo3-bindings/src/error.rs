//! Error handling for Python bindings

use pyo3::prelude::*;
use pyo3::exceptions::PyRuntimeError;
use arcweight::Error;

/// Convert ArcWeight errors to Python exceptions
pub fn to_py_err(err: Error) -> PyErr {
    PyErr::new::<PyRuntimeError, _>(err.to_string())
}
