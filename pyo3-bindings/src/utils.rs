//! Utility type bindings

use pyo3::prelude::*;
use arcweight::utils::{SymbolTable, FstPath, DrawingConfig, draw_fst, draw_fst_default};
use arcweight::semiring::Semiring;
use crate::fst::PyVectorFst;

pub fn register_utils_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySymbolTable>()?;
    m.add_class::<PyFstPath>()?;
    m.add_class::<PyDrawingConfig>()?;
    m.add_function(wrap_pyfunction!(draw_fst_py, m)?)?;
    m.add_function(wrap_pyfunction!(draw_fst_default_py, m)?)?;
    Ok(())
}

/// Python wrapper for SymbolTable
#[pyclass]
pub struct PySymbolTable {
    inner: SymbolTable,
}

#[pymethods]
impl PySymbolTable {
    #[new]
    fn new() -> Self {
        PySymbolTable {
            inner: SymbolTable::new(),
        }
    }
    
    fn add_symbol(&mut self, symbol: &str) -> u32 {
        self.inner.add_symbol(symbol)
    }
    
    fn find_id(&self, symbol: &str) -> Option<u32> {
        self.inner.find_id(symbol)
    }
    
    fn find(&self, id: u32) -> Option<String> {
        self.inner.find(id).map(|s| s.to_string())
    }
    
    fn len(&self) -> usize {
        self.inner.len()
    }
    
    fn size(&self) -> usize {
        self.inner.size()
    }
    
    fn find_symbol(&self, symbol: &str) -> Option<u32> {
        self.inner.find_symbol(symbol)
    }
    
    fn find_key(&self, id: u32) -> Option<String> {
        self.inner.find_key(id).map(|s| s.to_string())
    }
    
    // Note: find_symbol is an alias for find_id, find_key is an alias for find
    // These are provided for API completeness
    
    fn contains_symbol(&self, symbol: &str) -> bool {
        self.inner.contains_symbol(symbol)
    }
    
    fn contains_key(&self, id: u32) -> bool {
        self.inner.contains_key(id)
    }
    
    fn clear(&mut self) {
        self.inner.clear();
    }
    
    fn symbols(&self) -> Vec<String> {
        self.inner.symbols().map(|s| s.to_string()).collect()
    }
    
    fn keys(&self) -> Vec<u32> {
        self.inner.keys().collect()
    }
    
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    
    fn __repr__(&self) -> String {
        format!("SymbolTable(size={})", self.inner.len())
    }
}

/// Python wrapper for FstPath
#[pyclass]
pub struct PyFstPath {
    pub(crate) inner: FstPath<arcweight::semiring::TropicalWeight>,
}

#[pymethods]
impl PyFstPath {
    fn input_labels(&self) -> Vec<u32> {
        self.inner.input_labels()
    }
    
    fn output_labels(&self) -> Vec<u32> {
        self.inner.output_labels()
    }
    
    fn io_pairs(&self) -> Vec<(u32, u32)> {
        self.inner.io_pairs()
    }
    
    fn states(&self) -> Vec<u32> {
        self.inner.states.clone()
    }
    
    fn weight(&self) -> f32 {
        use arcweight::semiring::Semiring;
        *self.inner.weight.value()
    }
    
    fn __repr__(&self) -> String {
        format!("FstPath(states={}, arcs={}, weight={})", 
                self.inner.states.len(), 
                self.inner.arcs.len(),
                *self.inner.weight.value())
    }
}

/// Draw an FST to GraphViz DOT format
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

/// Draw an FST with default configuration
#[pyfunction]
fn draw_fst_default_py(fst: &PyVectorFst) -> PyResult<String> {
    draw_fst_default(&fst.inner)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))
}

/// Python wrapper for DrawingConfig
#[pyclass]
pub struct PyDrawingConfig {
    inner: DrawingConfig,
}

#[pymethods]
impl PyDrawingConfig {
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
    
    fn __repr__(&self) -> String {
        format!("DrawingConfig(show_weights={}, show_state_ids={}, horizontal={})",
                self.inner.show_weights,
                self.inner.show_state_ids,
                self.inner.horizontal)
    }
}
