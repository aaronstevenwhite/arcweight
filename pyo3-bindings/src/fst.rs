//! FST type bindings

use pyo3::prelude::*;
use arcweight::prelude::*;
use arcweight::fst::FailureFst;

pub fn register_fst_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVectorFst>()?;
    m.add_class::<PyConstFst>()?;
    m.add_class::<PyFailureFst>()?;
    m.add_class::<PyFstProperties>()?;
    Ok(())
}

/// Python wrapper for VectorFst
#[pyclass]
pub struct PyVectorFst {
    pub(crate) inner: VectorFst<TropicalWeight>,
}

#[pymethods]
impl PyVectorFst {
    #[new]
    fn new() -> Self {
        PyVectorFst {
            inner: VectorFst::new(),
        }
    }
    
    fn add_state(&mut self) -> u32 {
        self.inner.add_state()
    }
    
    fn num_states(&self) -> usize {
        self.inner.num_states()
    }
    
    fn set_start(&mut self, state: u32) -> PyResult<()> {
        self.inner.set_start(state);
        Ok(())
    }
    
    fn start(&self) -> Option<u32> {
        self.inner.start()
    }
    
    fn set_final(&mut self, state: u32, weight: f32) -> PyResult<()> {
        self.inner.set_final(state, TropicalWeight::new(weight));
        Ok(())
    }
    
    fn is_final(&self, state: u32) -> bool {
        self.inner.is_final(state)
    }
    
    fn add_arc(&mut self, from_state: u32, ilabel: u32, olabel: u32, weight: f32, to_state: u32) -> PyResult<()> {
        let arc = Arc::new(ilabel, olabel, TropicalWeight::new(weight), to_state);
        self.inner.add_arc(from_state, arc);
        Ok(())
    }
    
    fn num_arcs(&self, state: u32) -> usize {
        self.inner.num_arcs(state)
    }
    
    fn compose(&self, other: &PyVectorFst) -> PyResult<PyVectorFst> {
        use arcweight::prelude::compose_default;
        use crate::error::to_py_err;
        compose_default(&self.inner, &other.inner)
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
    }
    
    fn minimize(&self) -> PyResult<PyVectorFst> {
        use arcweight::prelude::minimize as minimize_fst;
        use crate::error::to_py_err;
        minimize_fst(&self.inner)
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
    }
    
    fn determinize(&self) -> PyResult<PyVectorFst> {
        use arcweight::prelude::determinize as determinize_fst;
        use crate::error::to_py_err;
        determinize_fst(&self.inner)
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
    }
    
    fn paths_iter(&self) -> PyResult<Vec<crate::utils::PyFstPath>> {
        use crate::utils::PyFstPath;
        use arcweight::utils::PathIterExt;
        
        let paths: Vec<_> = self.inner.paths_iter()
            .map(|path| PyFstPath {
                inner: path,
            })
            .collect();
        Ok(paths)
    }
    
    fn arcs(&self, state: u32) -> PyResult<Vec<crate::arc::PyArc>> {
        use crate::arc::PyArc;
        let arcs: Vec<_> = self.inner.arcs(state)
            .map(|arc| PyArc {
                inner: arc,
            })
            .collect();
        Ok(arcs)
    }
    
    fn final_weight(&self, state: u32) -> Option<f32> {
        use arcweight::semiring::Semiring;
        self.inner.final_weight(state)
            .map(|w| *w.value())
    }
    
    fn num_arcs_total(&self) -> usize {
        self.inner.num_arcs_total()
    }
    
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    
    fn properties(&self) -> PyResult<PyFstProperties> {
        use arcweight::prelude::compute_properties;
        let props = compute_properties(&self.inner);
        Ok(PyFstProperties { inner: props })
    }
    
    fn __repr__(&self) -> String {
        format!("VectorFst(states={}, arcs={})", 
                self.inner.num_states(),
                self.inner.num_arcs_total())
    }
}


/// Python wrapper for ConstFst
#[pyclass]
pub struct PyConstFst {
    inner: ConstFst<TropicalWeight>,
}

#[pymethods]
impl PyConstFst {
    #[new]
    fn new(fst: &PyVectorFst) -> PyResult<Self> {
        use crate::error::to_py_err;
        ConstFst::from_fst(&fst.inner)
            .map(|const_fst| PyConstFst { inner: const_fst })
            .map_err(to_py_err)
    }
    
    fn num_states(&self) -> usize {
        self.inner.num_states()
    }
    
    fn start(&self) -> Option<u32> {
        self.inner.start()
    }
    
    fn is_final(&self, state: u32) -> bool {
        self.inner.is_final(state)
    }
    
    fn final_weight(&self, state: u32) -> Option<f32> {
        use arcweight::semiring::Semiring;
        self.inner.final_weight(state)
            .map(|w| *w.value())
    }
    
    fn num_arcs(&self, state: u32) -> usize {
        self.inner.num_arcs(state)
    }
    
    fn arcs(&self, state: u32) -> PyResult<Vec<crate::arc::PyArc>> {
        use crate::arc::PyArc;
        let arcs: Vec<_> = self.inner.arcs(state)
            .map(|arc| PyArc {
                inner: arc,
            })
            .collect();
        Ok(arcs)
    }
    
    fn num_arcs_total(&self) -> usize {
        self.inner.num_arcs_total()
    }
    
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    
    fn properties(&self) -> PyResult<PyFstProperties> {
        use arcweight::prelude::compute_properties;
        let props = compute_properties(&self.inner);
        Ok(PyFstProperties { inner: props })
    }
    
    fn __repr__(&self) -> String {
        format!("ConstFst(states={})", self.inner.num_states())
    }
}

/// Python wrapper for FstProperties
#[pyclass]
pub struct PyFstProperties {
    pub(crate) inner: arcweight::properties::FstProperties,
}

#[pymethods]
impl PyFstProperties {
    fn has_property(&self, property_name: &str) -> bool {
        use arcweight::properties::PropertyFlags;
        let flag = match property_name {
            "acceptor" => PropertyFlags::ACCEPTOR,
            "no_epsilons" => PropertyFlags::NO_EPSILONS,
            "epsilons" => PropertyFlags::EPSILONS,
            "input_deterministic" => PropertyFlags::INPUT_DETERMINISTIC,
            "output_deterministic" => PropertyFlags::OUTPUT_DETERMINISTIC,
            "functional" => PropertyFlags::FUNCTIONAL,
            "accessible" => PropertyFlags::ACCESSIBLE,
            "coaccessible" => PropertyFlags::COACCESSIBLE,
            "connected" => PropertyFlags::CONNECTED,
            "acyclic" => PropertyFlags::ACYCLIC,
            "cyclic" => PropertyFlags::CYCLIC,
            "top_sorted" => PropertyFlags::TOP_SORTED,
            "input_sorted" => PropertyFlags::INPUT_SORTED,
            "output_sorted" => PropertyFlags::OUTPUT_SORTED,
            "weighted" => PropertyFlags::WEIGHTED,
            "unweighted" => PropertyFlags::UNWEIGHTED,
            "string" => PropertyFlags::STRING,
            _ => return false,
        };
        self.inner.has_property(flag)
    }
    
    fn is_known(&self, property_name: &str) -> bool {
        use arcweight::properties::PropertyFlags;
        let flag = match property_name {
            "acceptor" => PropertyFlags::ACCEPTOR,
            "no_epsilons" => PropertyFlags::NO_EPSILONS,
            "epsilons" => PropertyFlags::EPSILONS,
            "input_deterministic" => PropertyFlags::INPUT_DETERMINISTIC,
            "output_deterministic" => PropertyFlags::OUTPUT_DETERMINISTIC,
            "functional" => PropertyFlags::FUNCTIONAL,
            "accessible" => PropertyFlags::ACCESSIBLE,
            "coaccessible" => PropertyFlags::COACCESSIBLE,
            "connected" => PropertyFlags::CONNECTED,
            "acyclic" => PropertyFlags::ACYCLIC,
            "cyclic" => PropertyFlags::CYCLIC,
            "top_sorted" => PropertyFlags::TOP_SORTED,
            "input_sorted" => PropertyFlags::INPUT_SORTED,
            "output_sorted" => PropertyFlags::OUTPUT_SORTED,
            "weighted" => PropertyFlags::WEIGHTED,
            "unweighted" => PropertyFlags::UNWEIGHTED,
            "string" => PropertyFlags::STRING,
            _ => return false,
        };
        self.inner.is_known(flag)
    }
    
    fn __repr__(&self) -> String {
        let mut props = Vec::new();
        if self.has_property("acceptor") { props.push("acceptor"); }
        if self.has_property("no_epsilons") { props.push("no_epsilons"); }
        if self.has_property("input_deterministic") { props.push("input_deterministic"); }
        if self.has_property("acyclic") { props.push("acyclic"); }
        if self.has_property("connected") { props.push("connected"); }
        format!("FstProperties({})", props.join(", "))
    }
}

/// Python wrapper for FailureFst
#[pyclass]
pub struct PyFailureFst {
    inner: FailureFst<VectorFst<TropicalWeight>, TropicalWeight>,
}

#[pymethods]
impl PyFailureFst {
    #[new]
    fn new(fst: &PyVectorFst) -> Self {
        PyFailureFst {
            inner: FailureFst::new(fst.inner.clone()),
        }
    }
    
    fn set_failure(&mut self, state: u32, failure_state: u32) {
        self.inner.set_failure(state, failure_state);
    }
    
    fn failure_state(&self, state: u32) -> Option<u32> {
        self.inner.failure_state(state)
    }
    
    fn num_states(&self) -> usize {
        self.inner.num_states()
    }
    
    fn start(&self) -> Option<u32> {
        self.inner.start()
    }
    
    fn is_final(&self, state: u32) -> bool {
        self.inner.is_final(state)
    }
    
    fn num_arcs(&self, state: u32) -> usize {
        self.inner.num_arcs(state)
    }
    
    fn arcs(&self, state: u32) -> PyResult<Vec<crate::arc::PyArc>> {
        use crate::arc::PyArc;
        let arcs: Vec<_> = self.inner.arcs(state)
            .map(|arc| {
                // Clone the arc to create PyArc
                PyArc {
                    inner: arc.clone(),
                }
            })
            .collect();
        Ok(arcs)
    }
    
    fn final_weight(&self, state: u32) -> Option<f32> {
        use arcweight::semiring::Semiring;
        self.inner.final_weight(state)
            .map(|w| *w.value())
    }
    
    fn num_arcs_total(&self) -> usize {
        self.inner.num_arcs_total()
    }
    
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    
    fn properties(&self) -> PyResult<PyFstProperties> {
        use arcweight::prelude::compute_properties;
        let props = compute_properties(&self.inner);
        Ok(PyFstProperties { inner: props })
    }
    
    fn __repr__(&self) -> String {
        format!("FailureFst(states={})", self.inner.num_states())
    }
}
