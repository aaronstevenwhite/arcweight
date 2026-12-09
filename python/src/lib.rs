//! Python bindings for ArcWeight - A high-performance Finite State Transducer library.
//!
//! This module provides PyO3 bindings to expose ArcWeight functionality to Python.
//! The bindings maintain a Pythonic API while leveraging the performance of the
//! underlying Rust implementation.
//!
//! # Module Structure
//!
//! The Python module is organized into several submodules:
//!
//! - **FST Types**: Core FST data structures (`VectorFst`, `ConstFst`, `FailureFst`)
//! - **Semiring Types**: Weight types for FST operations (`TropicalWeight`, `LogWeight`, etc.)
//! - **Arc Types**: Arc representation for FST transitions
//! - **Algorithms**: FST operations (compose, minimize, determinize, shortest_path, etc.)
//! - **I/O**: File operations for reading/writing FSTs in various formats
//! - **Utilities**: Helper types like `SymbolTable`, `FstPath`, and drawing functions
//!
//! # Python Usage
//!
//! ```python
//! import arcweight
//!
//! # Create a simple FST
//! fst = arcweight.VectorFst()
//! s0 = fst.add_state()
//! s1 = fst.add_state()
//! fst.set_start(s0)
//! fst.set_final(s1, 0.0)
//! fst.add_arc(s0, 1, 2, 0.5, s1)
//!
//! # Apply algorithms
//! det_fst = arcweight.determinize(fst)
//! min_fst = arcweight.minimize(det_fst)
//!
//! # Find shortest path
//! path_fst = arcweight.shortest_path(fst)
//! ```
//!
//! # Type Aliases
//!
//! For convenience, the module provides cleaner aliases without the `Py` prefix:
//!
//! | Python Name | Internal Type |
//! |-------------|---------------|
//! | `VectorFst` | `PyVectorFst` |
//! | `ConstFst` | `PyConstFst` |
//! | `Arc` | `PyArc` |
//! | `TropicalWeight` | `PyTropicalWeight` |
//! | ... | ... |
//!
//! # Error Handling
//!
//! Rust errors are converted to Python `RuntimeError` exceptions with descriptive
//! error messages. Operations that can fail return `PyResult` types.
//!
//! # Thread Safety
//!
//! Most FST operations are not thread-safe. The Python GIL provides synchronization
//! for single-threaded access. For parallel operations, use the parallel algorithm
//! variants when the `parallel` feature is enabled.
//!
//! # Features
//!
//! - `zero-copy`: Enables rkyv-based zero-copy serialization for fast I/O
//! - `parallel`: Enables parallel versions of algorithms using rayon

use pyo3::prelude::*;

mod error;
mod fst;
mod semiring;
mod arc;
mod algorithms;
mod utils;
mod io;

/// Python module for ArcWeight.
///
/// This is the main entry point for the Python bindings. It registers all
/// types, functions, and aliases that make up the arcweight Python API.
///
/// # Registered Components
///
/// - FST types: `VectorFst`, `ConstFst`, `FailureFst`, `FstProperties`
/// - Semiring types: `TropicalWeight`, `LogWeight`, `BooleanWeight`, etc.
/// - Arc type: `Arc`
/// - Utility types: `SymbolTable`, `FstPath`, `DrawingConfig`, `EncodeTable`
/// - I/O types: `FarReader`, `FarWriter`
/// - Algorithm functions: `compose`, `minimize`, `determinize`, etc.
/// - I/O functions: `read_text`, `write_text`, `read_openfst`, etc.
///
/// # Version
///
/// The module version is set from the Cargo package version and accessible
/// via `arcweight.__version__`.
#[pymodule]
fn _arcweight(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    // Register FST types
    fst::register_fst_types(m)?;

    // Register semiring types
    semiring::register_semiring_types(m)?;

    // Register arc types
    arc::register_arc_types(m)?;

    // Register utility types
    utils::register_utils_types(m)?;

    // Register algorithm functions
    algorithms::register_algorithms(m)?;

    // Register I/O types
    io::register_io_types(m)?;

    // Add cleaner aliases for types (without Py prefix)
    m.add("VectorFst", m.getattr("PyVectorFst")?)?;
    m.add("ConstFst", m.getattr("PyConstFst")?)?;
    m.add("FailureFst", m.getattr("PyFailureFst")?)?;
    m.add("FstProperties", m.getattr("PyFstProperties")?)?;
    m.add("Arc", m.getattr("PyArc")?)?;
    m.add("TropicalWeight", m.getattr("PyTropicalWeight")?)?;
    m.add("BooleanWeight", m.getattr("PyBooleanWeight")?)?;
    m.add("LogWeight", m.getattr("PyLogWeight")?)?;
    m.add("ProbabilityWeight", m.getattr("PyProbabilityWeight")?)?;
    m.add("RealWeight", m.getattr("PyRealWeight")?)?;
    m.add("IntegerWeight", m.getattr("PyIntegerWeight")?)?;
    m.add("StringWeight", m.getattr("PyStringWeight")?)?;
    m.add("MinWeight", m.getattr("PyMinWeight")?)?;
    m.add("MaxWeight", m.getattr("PyMaxWeight")?)?;
    m.add("SymbolTable", m.getattr("PySymbolTable")?)?;
    m.add("FstPath", m.getattr("PyFstPath")?)?;
    m.add("DrawingConfig", m.getattr("PyDrawingConfig")?)?;
    m.add("EncodeTable", m.getattr("PyEncodeTable")?)?;
    m.add("FarReader", m.getattr("PyFarReader")?)?;
    m.add("FarWriter", m.getattr("PyFarWriter")?)?;

    // Add cleaner aliases for I/O functions (without _py suffix)
    m.add("read_text", m.getattr("read_text_py")?)?;
    m.add("write_text", m.getattr("write_text_py")?)?;
    m.add("read_openfst", m.getattr("read_openfst_py")?)?;
    m.add("write_openfst", m.getattr("write_openfst_py")?)?;
    m.add("open_far", m.getattr("open_far_py")?)?;
    m.add("create_far", m.getattr("create_far_py")?)?;
    m.add("draw_fst", m.getattr("draw_fst_py")?)?;
    m.add("draw_fst_default", m.getattr("draw_fst_default_py")?)?;

    // Add rkyv aliases if feature enabled
    #[cfg(feature = "zero-copy")]
    {
        m.add("read_rkyv", m.getattr("read_rkyv_py")?)?;
        m.add("write_rkyv", m.getattr("write_rkyv_py")?)?;
        m.add("serialize_rkyv", m.getattr("serialize_rkyv_py")?)?;
        m.add("deserialize_rkyv", m.getattr("deserialize_rkyv_py")?)?;
    }

    Ok(())
}
