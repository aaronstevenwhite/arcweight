//! Arc type bindings

use pyo3::prelude::*;
use arcweight::prelude::*;

pub fn register_arc_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyArc>()?;
    Ok(())
}

/// Python wrapper for Arc
#[pyclass]
pub struct PyArc {
    pub(crate) inner: Arc<TropicalWeight>,
}

#[pymethods]
impl PyArc {
    #[new]
    fn new(ilabel: u32, olabel: u32, weight: f32, nextstate: u32) -> Self {
        PyArc {
            inner: Arc::new(ilabel, olabel, TropicalWeight::new(weight), nextstate),
        }
    }
    
    #[staticmethod]
    fn epsilon(weight: f32, nextstate: u32) -> Self {
        PyArc {
            inner: Arc::epsilon(TropicalWeight::new(weight), nextstate),
        }
    }
    
    fn ilabel(&self) -> u32 {
        self.inner.ilabel
    }
    
    fn olabel(&self) -> u32 {
        self.inner.olabel
    }
    
    fn weight(&self) -> f32 {
        use arcweight::semiring::Semiring;
        *self.inner.weight.value()
    }
    
    fn nextstate(&self) -> u32 {
        self.inner.nextstate
    }
    
    fn is_epsilon(&self) -> bool {
        self.inner.is_epsilon()
    }
    
    fn is_epsilon_input(&self) -> bool {
        self.inner.is_epsilon_input()
    }
    
    fn is_epsilon_output(&self) -> bool {
        self.inner.is_epsilon_output()
    }
    
    fn __repr__(&self) -> String {
        format!("Arc({}:{} / {} -> {})", 
                self.inner.ilabel,
                self.inner.olabel,
                *self.inner.weight.value(),
                self.inner.nextstate)
    }
}
