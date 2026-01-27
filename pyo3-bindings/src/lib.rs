//! Python bindings for ArcWeight
//!
//! This module provides PyO3 bindings to expose ArcWeight functionality
//! to Python. The bindings maintain a Pythonic API while leveraging
//! the performance of the underlying Rust implementation.

use pyo3::prelude::*;

mod error;
mod fst;
mod semiring;
mod arc;
mod algorithms;
mod utils;
mod io;

/// Python module for ArcWeight
#[pymodule]
fn arcweight(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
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
    
    Ok(())
}
