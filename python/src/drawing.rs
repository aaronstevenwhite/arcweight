//! Graphviz DOT output.

use arcweight::utils::{DrawingConfig, draw_fst as rust_draw};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::fst::PyFst;
use crate::symbols::PySymbolTable;
use crate::with_machine;

/// Options of :func:`draw_fst` (the Rust ``arcweight::utils::DrawingConfig``).
///
/// Parameters
/// ----------
/// show_weights, show_state_ids, show_final_weights, use_symbols, horizontal : bool
///     What to print; all default to ``True``. ``horizontal`` lays the graph out left to
///     right.
/// node_shape, node_color, start_color, final_color : str
///     Graphviz attributes; defaults ``"circle"``, ``"white"``, ``"lightblue"``,
///     ``"lightgreen"``.
#[pyclass(module = "arcweight", name = "DrawingConfig", frozen)]
#[derive(Clone, Debug)]
pub struct PyDrawingConfig {
    inner: DrawingConfig,
}

#[pymethods]
impl PyDrawingConfig {
    #[new]
    #[pyo3(signature = (*, show_weights = true, show_state_ids = true, show_final_weights = true,
        use_symbols = true, horizontal = true, node_shape = "circle".to_string(),
        node_color = "white".to_string(), start_color = "lightblue".to_string(),
        final_color = "lightgreen".to_string()))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        show_weights: bool,
        show_state_ids: bool,
        show_final_weights: bool,
        use_symbols: bool,
        horizontal: bool,
        node_shape: String,
        node_color: String,
        start_color: String,
        final_color: String,
    ) -> Self {
        PyDrawingConfig {
            inner: DrawingConfig {
                show_weights,
                show_state_ids,
                show_final_weights,
                use_symbols,
                horizontal,
                node_shape,
                node_color,
                start_color,
                final_color,
            },
        }
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

/// Returns a Graphviz DOT description of a machine.
///
/// Parameters
/// ----------
/// fst : Fst
/// config : DrawingConfig, optional
///     Options; defaults to ``DrawingConfig()``.
/// input_symbols, output_symbols : SymbolTable, optional
///     Tables to print labels with; default to the machine's own tables.
///
/// Returns
/// -------
/// str
///     A ``digraph`` in the DOT language.
///
/// Examples
/// --------
/// >>> from arcweight import Fst, draw_fst
/// >>> fst = Fst()
/// >>> s = fst.add_state()
/// >>> fst.start = s
/// >>> draw_fst(fst).startswith("digraph")
/// True
#[pyfunction]
#[pyo3(signature = (fst, config = None, *, input_symbols = None, output_symbols = None))]
pub fn draw_fst(
    py: Python<'_>,
    fst: &PyFst,
    config: Option<&PyDrawingConfig>,
    input_symbols: Option<Py<PySymbolTable>>,
    output_symbols: Option<Py<PySymbolTable>>,
) -> PyResult<String> {
    let config = config.map_or_else(DrawingConfig::default, |c| c.inner.clone());
    let isyms = input_symbols
        .as_ref()
        .or(fst.input_symbols.as_ref())
        .map(|t| t.borrow(py).inner.clone());
    let osyms = output_symbols
        .as_ref()
        .or(fst.output_symbols.as_ref())
        .map(|t| t.borrow(py).inner.clone());
    let m = &fst.machine;
    py.detach(|| with_machine!(m, f => rust_draw(f, config, isyms.as_ref(), osyms.as_ref())))
        .map_err(|e| PyRuntimeError::new_err(format!("formatting the DOT output failed: {e}")))
}
