//! Mapping of library errors to the Python exception hierarchy.
//!
//! The exception classes are defined in Python (`arcweight/errors.py`), because each one
//! derives from both [`ArcWeightError`] and the built-in exception a Python caller expects
//! (`IndexError`, `TypeError`, `ValueError`, `RuntimeError`). This module imports them.

use pyo3::PyErr;

pyo3::import_exception!(arcweight.errors, ArcWeightError);
pyo3::import_exception!(arcweight.errors, StateError);
pyo3::import_exception!(arcweight.errors, SemiringError);
pyo3::import_exception!(arcweight.errors, InvalidMachineError);
pyo3::import_exception!(arcweight.errors, AlgorithmError);
pyo3::import_exception!(arcweight.errors, FormatError);
pyo3::import_exception!(arcweight.errors, SymbolTableError);
pyo3::import_exception!(arcweight.errors, BudgetExceededError);

/// Converts an [`arcweight::Error`] into the matching Python exception.
///
/// | Rust variant | Python exception |
/// |---|---|
/// | `Error::InvalidOperation` | `InvalidMachineError` (a `ValueError`) |
/// | `Error::Algorithm` | `AlgorithmError` (a `RuntimeError`) |
/// | `Error::Serialization` | `FormatError` (a `ValueError`) |
/// | `Error::Io` | the `OSError` subclass for the error kind (`FileNotFoundError`, ...) |
pub fn to_py_err(err: arcweight::Error) -> PyErr {
    match err {
        arcweight::Error::InvalidOperation(msg) => InvalidMachineError::new_err(msg),
        arcweight::Error::Algorithm(msg) => AlgorithmError::new_err(msg),
        arcweight::Error::Serialization(msg) => FormatError::new_err(msg),
        arcweight::Error::Io(io) => PyErr::from(io),
    }
}
