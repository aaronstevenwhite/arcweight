//! Error handling for Python bindings.
//!
//! This module provides utilities for converting Rust errors from the ArcWeight
//! library into Python exceptions.
//!
//! # Error Mapping
//!
//! | Rust Error Type | Python Exception |
//! |-----------------|------------------|
//! | `arcweight::Error` | `RuntimeError` |
//! | I/O errors | `RuntimeError` |
//! | Algorithm failures | `RuntimeError` |
//! | Invalid operations | `RuntimeError` |
//!
//! # Error Messages
//!
//! Error messages are preserved from the Rust side and made available in the
//! Python exception. The `to_string()` method is called on the Rust error to
//! generate a human-readable message.
//!
//! # Python Usage
//!
//! ```python
//! import arcweight
//!
//! try:
//!     # This might fail if the file doesn't exist
//!     fst = arcweight.read_openfst("nonexistent.fst")
//! except RuntimeError as e:
//!     print(f"Failed to read FST: {e}")
//!
//! try:
//!     # This might fail if the FST is not determinizable
//!     det = arcweight.determinize(non_functional_fst)
//! except RuntimeError as e:
//!     print(f"Determinization failed: {e}")
//! ```
//!
//! # Common Error Conditions
//!
//! ## I/O Errors
//! - File not found
//! - Permission denied
//! - Invalid file format
//! - Disk full
//!
//! ## Algorithm Errors
//! - FST has no start state
//! - FST is not determinizable
//! - FST is cyclic (when acyclic required)
//! - State explosion (too many states generated)
//!
//! ## Validation Errors
//! - Invalid state ID
//! - Invalid label
//! - Incompatible FSTs for operation

use pyo3::prelude::*;
use pyo3::exceptions::PyRuntimeError;
use arcweight::Error;

/// Converts an ArcWeight error to a Python exception.
///
/// This function takes a Rust `arcweight::Error` and converts it to a Python
/// `RuntimeError` with the error message preserved.
///
/// # Arguments
///
/// * `err` - The ArcWeight error to convert
///
/// # Returns
///
/// A `PyErr` that can be returned from a `PyResult` function.
///
/// # Example
///
/// ```rust,ignore
/// use crate::error::to_py_err;
///
/// fn some_operation() -> PyResult<PyVectorFst> {
///     some_rust_function()
///         .map(|result| PyVectorFst { inner: result })
///         .map_err(to_py_err)  // Convert Rust error to Python exception
/// }
/// ```
///
/// # Note
///
/// All errors are currently mapped to `RuntimeError`. In the future, this
/// could be extended to map specific error types to more specific Python
/// exceptions (e.g., `FileNotFoundError`, `ValueError`, etc.).
pub fn to_py_err(err: Error) -> PyErr {
    PyErr::new::<PyRuntimeError, _>(err.to_string())
}
