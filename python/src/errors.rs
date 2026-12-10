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
pyo3::import_exception!(arcweight.errors, IncompatibleSymbolsError);
pyo3::import_exception!(arcweight.errors, BudgetExceededError);
pyo3::import_exception!(arcweight.errors, WorkBudgetExceededError);
pyo3::import_exception!(arcweight.errors, DivergenceError);

/// Converts an [`arcweight::Error`] into the matching Python exception.
///
/// | Rust variant | Python exception |
/// |---|---|
/// | `Error::InvalidOperation` | `InvalidMachineError` (a `ValueError`) |
/// | `Error::Algorithm` | `AlgorithmError` (a `RuntimeError`) |
/// | `Error::Serialization` | `FormatError` (a `ValueError`) |
/// | `Error::SemiringRequirement` | `SemiringError` (a `TypeError`) |
/// | `Error::Precondition` | `InvalidMachineError` (a `ValueError`) |
/// | `Error::BudgetExceeded` | `BudgetExceededError` (an `AlgorithmError`) |
/// | `Error::WorkBudgetExceeded` | `WorkBudgetExceededError` (a `BudgetExceededError`) |
/// | `Error::IncompatibleSymbols` | `IncompatibleSymbolsError` (a `SymbolTableError`) |
/// | `Error::Io` | the `OSError` subclass for the error kind (`FileNotFoundError`, ...) |
pub fn to_py_err(err: arcweight::Error) -> PyErr {
    match err {
        arcweight::Error::InvalidOperation(msg) => InvalidMachineError::new_err(msg),
        arcweight::Error::Algorithm(msg) => AlgorithmError::new_err(msg),
        arcweight::Error::Serialization(msg) => FormatError::new_err(msg),
        arcweight::Error::Io(io) => PyErr::from(io),
        e @ arcweight::Error::SemiringRequirement { .. } => SemiringError::new_err(e.to_string()),
        e @ arcweight::Error::Precondition { .. } => InvalidMachineError::new_err(e.to_string()),
        e @ arcweight::Error::BudgetExceeded { .. } => BudgetExceededError::new_err(e.to_string()),
        e @ arcweight::Error::IncompatibleSymbols { .. } => {
            IncompatibleSymbolsError::new_err(e.to_string())
        }
        e @ arcweight::Error::WorkBudgetExceeded { .. } => {
            WorkBudgetExceededError::new_err(e.to_string())
        }
        // `arcweight::Error` is `#[non_exhaustive]`; a variant added later is an
        // `ArcWeightError` until it gets its own mapping
        e => ArcWeightError::new_err(e.to_string()),
    }
}

/// Like [`to_py_err`] for plan evaluation, where `Error::Precondition` means a divergent
/// or non-converging closure: `DivergenceError` (an `AlgorithmError`).
pub fn eval_err(err: arcweight::Error) -> PyErr {
    match err {
        e @ arcweight::Error::Precondition { .. } => DivergenceError::new_err(e.to_string()),
        e => to_py_err(e),
    }
}
