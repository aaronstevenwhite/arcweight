//! Utility type bindings for Python.
//!
//! This module provides Python bindings for utility types and functions:
//!
//! - [`PySymbolTable`]: Bidirectional mapping between symbols (strings) and label IDs
//! - [`PyFstPath`]: Represents a single path through an FST
//! - [`PyDrawingConfig`]: Configuration for FST visualization
//! - Drawing functions: Convert FSTs to GraphViz DOT format
//!
//! # Python Usage
//!
//! ## Symbol Tables
//!
//! ```python
//! import arcweight
//!
//! # Create symbol table for input labels
//! isyms = arcweight.SymbolTable()
//! eps_id = isyms.add_symbol("<eps>")  # Typically 0
//! a_id = isyms.add_symbol("a")
//! b_id = isyms.add_symbol("b")
//!
//! # Look up symbols
//! print(isyms.find(a_id))      # "a"
//! print(isyms.find_id("b"))    # 2
//! ```
//!
//! ## Path Iteration
//!
//! ```python
//! # Get all paths through an FST
//! for path in fst.paths_iter():
//!     print(f"Input: {path.input_labels()}")
//!     print(f"Output: {path.output_labels()}")
//!     print(f"Weight: {path.weight()}")
//! ```
//!
//! ## FST Visualization
//!
//! ```python
//! # Generate GraphViz DOT format
//! dot = arcweight.draw_fst_default(fst)
//!
//! # Save to file and render
//! with open("fst.dot", "w") as f:
//!     f.write(dot)
//! # Then: dot -Tpng fst.dot -o fst.png
//! ```

use pyo3::prelude::*;
use arcweight::utils::{SymbolTable, FstPath, DrawingConfig, draw_fst, draw_fst_default};
use arcweight::semiring::Semiring;
use crate::fst::PyVectorFst;

/// Registers all utility types and functions with the Python module.
///
/// # Arguments
///
/// * `m` - The Python module to register with
///
/// # Errors
///
/// Returns a `PyResult` error if registration fails.
pub fn register_utils_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySymbolTable>()?;
    m.add_class::<PyFstPath>()?;
    m.add_class::<PyDrawingConfig>()?;
    m.add_function(wrap_pyfunction!(draw_fst_py, m)?)?;
    m.add_function(wrap_pyfunction!(draw_fst_default_py, m)?)?;
    Ok(())
}

/// A bidirectional mapping between symbols and numeric label IDs.
///
/// Symbol tables are used to give human-readable names to the numeric labels
/// used in FST arcs. By convention:
/// - ID 0 is reserved for epsilon (empty symbol)
/// - IDs are assigned sequentially starting from 0
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Create a symbol table
/// syms = arcweight.SymbolTable()
///
/// # Add symbols (IDs are assigned automatically)
/// eps = syms.add_symbol("<eps>")   # Returns 0
/// a = syms.add_symbol("a")         # Returns 1
/// b = syms.add_symbol("b")         # Returns 2
///
/// # Look up by ID
/// print(syms.find(1))              # "a"
///
/// # Look up by symbol
/// print(syms.find_id("b"))         # 2
///
/// # Check membership
/// print(syms.contains_symbol("a")) # True
/// print(syms.contains_key(5))      # False
///
/// # Iterate
/// for symbol in syms.symbols():
///     print(f"{symbol}: {syms.find_id(symbol)}")
/// ```
#[pyclass]
pub struct PySymbolTable {
    inner: SymbolTable,
}

#[pymethods]
impl PySymbolTable {
    /// Creates a new empty symbol table.
    ///
    /// # Returns
    ///
    /// An empty `SymbolTable`.
    #[new]
    fn new() -> Self {
        PySymbolTable {
            inner: SymbolTable::new(),
        }
    }

    /// Adds a symbol to the table and returns its ID.
    ///
    /// If the symbol already exists, returns the existing ID.
    ///
    /// # Arguments
    ///
    /// * `symbol` - The symbol string to add
    ///
    /// # Returns
    ///
    /// The numeric ID assigned to the symbol.
    ///
    /// # Python Example
    ///
    /// ```python
    /// syms = arcweight.SymbolTable()
    /// a_id = syms.add_symbol("a")  # First call returns new ID
    /// a_id2 = syms.add_symbol("a") # Second call returns same ID
    /// assert a_id == a_id2
    /// ```
    fn add_symbol(&mut self, symbol: &str) -> u32 {
        self.inner.add_symbol(symbol)
    }

    /// Finds the ID for a given symbol.
    ///
    /// # Arguments
    ///
    /// * `symbol` - The symbol to look up
    ///
    /// # Returns
    ///
    /// The ID if the symbol exists, `None` otherwise.
    fn find_id(&self, symbol: &str) -> Option<u32> {
        self.inner.find_id(symbol)
    }

    /// Finds the symbol for a given ID.
    ///
    /// # Arguments
    ///
    /// * `id` - The ID to look up
    ///
    /// # Returns
    ///
    /// The symbol string if the ID exists, `None` otherwise.
    fn find(&self, id: u32) -> Option<String> {
        self.inner.find(id).map(|s| s.to_string())
    }

    /// Returns the number of symbols in the table.
    ///
    /// # Returns
    ///
    /// The count of symbols.
    fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns the number of symbols in the table.
    ///
    /// Alias for `len()`.
    fn size(&self) -> usize {
        self.inner.size()
    }

    /// Finds the ID for a given symbol.
    ///
    /// Alias for `find_id()`.
    fn find_symbol(&self, symbol: &str) -> Option<u32> {
        self.inner.find_symbol(symbol)
    }

    /// Finds the symbol for a given ID.
    ///
    /// Alias for `find()`.
    fn find_key(&self, id: u32) -> Option<String> {
        self.inner.find_key(id).map(|s| s.to_string())
    }

    /// Checks if a symbol exists in the table.
    ///
    /// # Arguments
    ///
    /// * `symbol` - The symbol to check
    ///
    /// # Returns
    ///
    /// `True` if the symbol exists.
    fn contains_symbol(&self, symbol: &str) -> bool {
        self.inner.contains_symbol(symbol)
    }

    /// Checks if an ID exists in the table.
    ///
    /// # Arguments
    ///
    /// * `id` - The ID to check
    ///
    /// # Returns
    ///
    /// `True` if the ID exists.
    fn contains_key(&self, id: u32) -> bool {
        self.inner.contains_key(id)
    }

    /// Removes all symbols from the table.
    fn clear(&mut self) {
        self.inner.clear();
    }

    /// Returns all symbols in the table.
    ///
    /// # Returns
    ///
    /// A list of all symbol strings.
    fn symbols(&self) -> Vec<String> {
        self.inner.symbols().map(|s| s.to_string()).collect()
    }

    /// Returns all IDs in the table.
    ///
    /// # Returns
    ///
    /// A list of all numeric IDs.
    fn keys(&self) -> Vec<u32> {
        self.inner.keys().collect()
    }

    /// Checks if the table is empty.
    ///
    /// # Returns
    ///
    /// `True` if the table has no symbols.
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns a string representation of the symbol table.
    fn __repr__(&self) -> String {
        format!("SymbolTable(size={})", self.inner.len())
    }
}

/// Represents a single accepting path through an FST.
///
/// An `FstPath` contains the sequence of states, arcs, and labels along a path
/// from the start state to a final state, along with the total path weight.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Get all paths through an FST
/// for path in fst.paths_iter():
///     # Get input/output label sequences
///     inputs = path.input_labels()    # e.g., [1, 2, 3]
///     outputs = path.output_labels()  # e.g., [4, 5, 6]
///
///     # Get input/output pairs
///     pairs = path.io_pairs()         # e.g., [(1,4), (2,5), (3,6)]
///
///     # Get state sequence
///     states = path.states()          # e.g., [0, 1, 2, 3]
///
///     # Get total path weight
///     weight = path.weight()          # e.g., 1.5
/// ```
#[pyclass]
pub struct PyFstPath {
    pub(crate) inner: FstPath<arcweight::semiring::TropicalWeight>,
}

#[pymethods]
impl PyFstPath {
    /// Returns the sequence of input labels along the path.
    ///
    /// Epsilon labels (0) may be included depending on the FST.
    ///
    /// # Returns
    ///
    /// A list of input label IDs.
    fn input_labels(&self) -> Vec<u32> {
        self.inner.input_labels()
    }

    /// Returns the sequence of output labels along the path.
    ///
    /// Epsilon labels (0) may be included depending on the FST.
    ///
    /// # Returns
    ///
    /// A list of output label IDs.
    fn output_labels(&self) -> Vec<u32> {
        self.inner.output_labels()
    }

    /// Returns paired input and output labels for each arc.
    ///
    /// # Returns
    ///
    /// A list of (input_label, output_label) tuples.
    ///
    /// # Python Example
    ///
    /// ```python
    /// for ilabel, olabel in path.io_pairs():
    ///     print(f"Read {ilabel}, wrote {olabel}")
    /// ```
    fn io_pairs(&self) -> Vec<(u32, u32)> {
        self.inner.io_pairs()
    }

    /// Returns the sequence of states along the path.
    ///
    /// The first element is the start state, and the last is a final state.
    ///
    /// # Returns
    ///
    /// A list of state IDs.
    fn states(&self) -> Vec<u32> {
        self.inner.states.clone()
    }

    /// Returns the total weight of the path.
    ///
    /// This is the semiring product of all arc weights along the path,
    /// plus the final state weight.
    ///
    /// # Returns
    ///
    /// The path weight (tropical semiring value).
    fn weight(&self) -> f32 {
        use arcweight::semiring::Semiring;
        *self.inner.weight.value()
    }

    /// Returns a string representation of the path.
    fn __repr__(&self) -> String {
        format!("FstPath(states={}, arcs={}, weight={})",
                self.inner.states.len(),
                self.inner.arcs.len(),
                *self.inner.weight.value())
    }
}

/// Draws an FST to GraphViz DOT format with custom configuration.
///
/// The DOT output can be rendered to various image formats using GraphViz tools:
/// ```bash
/// dot -Tpng fst.dot -o fst.png
/// dot -Tsvg fst.dot -o fst.svg
/// dot -Tpdf fst.dot -o fst.pdf
/// ```
///
/// # Arguments
///
/// * `fst` - The FST to draw
/// * `show_weights` - Whether to display arc weights (default: `True`)
/// * `show_state_ids` - Whether to display state IDs (default: `True`)
/// * `horizontal` - Layout direction, `True` for left-to-right (default: `True`)
/// * `input_symbols` - Optional symbol table for input labels
/// * `output_symbols` - Optional symbol table for output labels
///
/// # Returns
///
/// A string containing DOT format graph description.
///
/// # Errors
///
/// Returns `RuntimeError` if drawing fails.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Create symbol tables
/// isyms = arcweight.SymbolTable()
/// isyms.add_symbol("<eps>")
/// isyms.add_symbol("a")
/// isyms.add_symbol("b")
///
/// # Draw with symbols and no weights
/// dot = arcweight.draw_fst(
///     fst,
///     show_weights=False,
///     input_symbols=isyms,
///     output_symbols=isyms
/// )
///
/// # Save and render
/// with open("fst.dot", "w") as f:
///     f.write(dot)
/// ```
#[pyfunction]
#[pyo3(signature = (fst, show_weights=None, show_state_ids=None, horizontal=None, input_symbols=None, output_symbols=None))]
fn draw_fst_py(
    fst: &PyVectorFst,
    show_weights: Option<bool>,
    show_state_ids: Option<bool>,
    horizontal: Option<bool>,
    input_symbols: Option<&PySymbolTable>,
    output_symbols: Option<&PySymbolTable>,
) -> PyResult<String> {
    let config = DrawingConfig {
        show_weights: show_weights.unwrap_or(true),
        show_state_ids: show_state_ids.unwrap_or(true),
        show_final_weights: true,
        use_symbols: input_symbols.is_some() || output_symbols.is_some(),
        horizontal: horizontal.unwrap_or(true),
        node_shape: "circle".to_string(),
        node_color: "white".to_string(),
        start_color: "lightblue".to_string(),
        final_color: "lightgreen".to_string(),
    };

    let input_syms = input_symbols.map(|s| &s.inner);
    let output_syms = output_symbols.map(|s| &s.inner);

    draw_fst(&fst.inner, config, input_syms, output_syms)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))
}

/// Draws an FST to GraphViz DOT format with default settings.
///
/// Uses default configuration:
/// - Shows weights and state IDs
/// - Horizontal layout (left to right)
/// - No symbol tables (numeric labels)
///
/// # Arguments
///
/// * `fst` - The FST to draw
///
/// # Returns
///
/// A string containing DOT format graph description.
///
/// # Errors
///
/// Returns `RuntimeError` if drawing fails.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Quick visualization
/// dot = arcweight.draw_fst_default(fst)
/// print(dot)
/// ```
#[pyfunction]
fn draw_fst_default_py(fst: &PyVectorFst) -> PyResult<String> {
    draw_fst_default(&fst.inner)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))
}

/// Configuration for FST visualization.
///
/// Controls the appearance of FST drawings generated by `draw_fst`.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Create custom configuration
/// config = arcweight.DrawingConfig(
///     show_weights=True,
///     show_state_ids=True,
///     show_final_weights=True,
///     use_symbols=False,
///     horizontal=True,
///     node_shape="circle",
///     node_color="white",
///     start_color="lightblue",
///     final_color="lightgreen"
/// )
/// ```
///
/// # Configuration Options
///
/// - `show_weights`: Display arc weights
/// - `show_state_ids`: Display numeric state IDs
/// - `show_final_weights`: Display final state weights
/// - `use_symbols`: Use symbol tables for label display
/// - `horizontal`: `True` for left-to-right, `False` for top-to-bottom
/// - `node_shape`: GraphViz node shape (circle, box, ellipse, etc.)
/// - `node_color`: Fill color for regular states
/// - `start_color`: Fill color for the start state
/// - `final_color`: Fill color for final states
#[pyclass]
pub struct PyDrawingConfig {
    inner: DrawingConfig,
}

#[pymethods]
impl PyDrawingConfig {
    /// Creates a new drawing configuration.
    ///
    /// All parameters have sensible defaults.
    ///
    /// # Arguments
    ///
    /// * `show_weights` - Show arc weights (default: `True`)
    /// * `show_state_ids` - Show state IDs (default: `True`)
    /// * `show_final_weights` - Show final weights (default: `True`)
    /// * `use_symbols` - Use symbol tables (default: `True`)
    /// * `horizontal` - Left-to-right layout (default: `True`)
    /// * `node_shape` - GraphViz shape (default: "circle")
    /// * `node_color` - State fill color (default: "white")
    /// * `start_color` - Start state color (default: "lightblue")
    /// * `final_color` - Final state color (default: "lightgreen")
    #[new]
    #[pyo3(signature = (
        show_weights=true,
        show_state_ids=true,
        show_final_weights=true,
        use_symbols=true,
        horizontal=true,
        node_shape="circle",
        node_color="white",
        start_color="lightblue",
        final_color="lightgreen"
    ))]
    fn new(
        show_weights: bool,
        show_state_ids: bool,
        show_final_weights: bool,
        use_symbols: bool,
        horizontal: bool,
        node_shape: &str,
        node_color: &str,
        start_color: &str,
        final_color: &str,
    ) -> Self {
        PyDrawingConfig {
            inner: DrawingConfig {
                show_weights,
                show_state_ids,
                show_final_weights,
                use_symbols,
                horizontal,
                node_shape: node_shape.to_string(),
                node_color: node_color.to_string(),
                start_color: start_color.to_string(),
                final_color: final_color.to_string(),
            },
        }
    }

    /// Returns a string representation of the configuration.
    fn __repr__(&self) -> String {
        format!("DrawingConfig(show_weights={}, show_state_ids={}, horizontal={})",
                self.inner.show_weights,
                self.inner.show_state_ids,
                self.inner.horizontal)
    }
}
