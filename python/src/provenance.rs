//! Provenance and index maps: where each output state, arc and final weight comes from.

use arcweight::algorithms::compose::{Provenance, ProvenanceArrays};
use arcweight::interchange::arc_offsets;
use arcweight::prelude::*;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;

use crate::errors::to_py_err;

/// The provenance of a machine computed from ``n`` leaf machines through ``m``
/// composition nodes, as NumPy arrays (``arcweight::algorithms::compose::ProvenanceArrays``,
/// interchange schema version 2).
///
/// With ``S`` output states and ``A`` output arcs:
///
/// - ``state_leaves``: ``int64``, shape ``(S, n)``; the leaf state each output state
///   stands for, ``-1`` where a leaf does not take part (for example the other operand of
///   a union).
/// - ``state_filters``: ``int64``, shape ``(S, m)``; the composition filter state per
///   node.
/// - ``final_offsets`` (``(S * n + 1,)``) and ``final_states``: CSR lists; row
///   ``s * n + l`` lists the states of leaf ``l`` whose final weights are factors of the
///   final weight of output state ``s``.
/// - ``final_arc_offsets`` (``(S * n + 1,)``) and ``final_arc_indices``: CSR lists; row
///   ``s * n + l`` lists the arcs of leaf ``l`` (by global arc index) whose weights are
///   factors of the final weight of output state ``s``, before the leaf final weights of
///   that row. These are the failure arcs a phi matcher followed to a final state (see
///   :class:`SpecialMatcher`); every row is empty for a composition without one.
/// - ``arc_source_offsets`` (``(A * n + 1,)``), ``arc_source_kinds`` (``uint8``) and
///   ``arc_source_indices``: CSR lists; row ``a * n + l`` lists the factors leaf ``l``
///   contributes to the weight of output arc ``a``: kind 0 is a leaf arc (by global arc
///   index, ``arc_offsets[state] + position``), kind 1 a leaf final weight (by state).
/// - ``reweighted``: whether a filter moved weight (weight pushing); when false, every
///   output weight is the product of its listed factors in order: an arc weight the
///   product over leaves of the row's sources, and a final weight the product over
///   leaves of the row's final arcs and then the row's final weights.
///
/// The arrays are moved from the core crate into NumPy without a copy.
#[pyclass(module = "arcweight", name = "ProvenanceArrays", frozen)]
#[derive(Debug)]
pub struct PyProvenanceArrays {
    #[pyo3(get)]
    num_leaves: i64,
    #[pyo3(get)]
    num_nodes: i64,
    #[pyo3(get)]
    num_states: i64,
    #[pyo3(get)]
    num_arcs: i64,
    #[pyo3(get)]
    reweighted: bool,
    #[pyo3(get)]
    state_leaves: Py<PyAny>,
    #[pyo3(get)]
    state_filters: Py<PyAny>,
    #[pyo3(get)]
    final_offsets: Py<PyAny>,
    #[pyo3(get)]
    final_states: Py<PyAny>,
    #[pyo3(get)]
    final_arc_offsets: Py<PyAny>,
    #[pyo3(get)]
    final_arc_indices: Py<PyAny>,
    #[pyo3(get)]
    arc_source_offsets: Py<PyAny>,
    #[pyo3(get)]
    arc_source_kinds: Py<PyAny>,
    #[pyo3(get)]
    arc_source_indices: Py<PyAny>,
}

impl PyProvenanceArrays {
    fn from_core(py: Python<'_>, p: ProvenanceArrays) -> PyResult<Self> {
        let (s, n, m) = (
            p.num_states as usize,
            p.num_leaves as usize,
            p.num_nodes as usize,
        );
        Ok(PyProvenanceArrays {
            num_leaves: p.num_leaves,
            num_nodes: p.num_nodes,
            num_states: p.num_states,
            num_arcs: p.num_arcs,
            reweighted: p.reweighted,
            state_leaves: PyArray1::from_vec(py, p.state_leaves)
                .reshape([s, n])?
                .into_any()
                .unbind(),
            state_filters: PyArray1::from_vec(py, p.state_filters)
                .reshape([s, m])?
                .into_any()
                .unbind(),
            final_offsets: PyArray1::from_vec(py, p.final_offsets).into_any().unbind(),
            final_states: PyArray1::from_vec(py, p.final_states).into_any().unbind(),
            final_arc_offsets: PyArray1::from_vec(py, p.final_arc_offsets)
                .into_any()
                .unbind(),
            final_arc_indices: PyArray1::from_vec(py, p.final_arc_indices)
                .into_any()
                .unbind(),
            arc_source_offsets: PyArray1::from_vec(py, p.arc_source_offsets)
                .into_any()
                .unbind(),
            arc_source_kinds: PyArray1::from_vec(py, p.arc_source_kinds)
                .into_any()
                .unbind(),
            arc_source_indices: PyArray1::from_vec(py, p.arc_source_indices)
                .into_any()
                .unbind(),
        })
    }

    /// Converts core provenance arrays.
    pub fn from_core_pub(py: Python<'_>, p: ProvenanceArrays) -> PyResult<Self> {
        Self::from_core(py, p)
    }

    /// Converts a core provenance whose leaves are `leaves`, in order.
    pub fn build<W: Semiring>(
        py: Python<'_>,
        prov: &Provenance,
        leaves: &[&VectorFst<W>],
    ) -> PyResult<Self> {
        let offsets: Vec<Vec<i64>> = leaves.iter().map(|f| arc_offsets(*f)).collect();
        let refs: Vec<&[i64]> = offsets.iter().map(Vec::as_slice).collect();
        let arrays = prov.to_arrays(&refs).map_err(to_py_err)?;
        Self::from_core(py, arrays)
    }
}

#[pymethods]
impl PyProvenanceArrays {
    /// The interchange schema version (2).
    #[classattr]
    fn schema_version() -> u32 {
        arcweight::interchange::SCHEMA_VERSION
    }

    fn __repr__(&self) -> String {
        format!(
            "ProvenanceArrays(num_leaves={}, num_nodes={}, num_states={}, num_arcs={}, reweighted={})",
            self.num_leaves, self.num_nodes, self.num_states, self.num_arcs, self.reweighted
        )
    }
}

/// The renumbering of states by a structure pass: ``old_to_new[q]`` is the new number of
/// old state ``q`` (``-1`` if it was removed) and ``new_to_old[r]`` the old number of new
/// state ``r`` (``arcweight::algorithms::structure::StateMap``).
#[pyclass(module = "arcweight", name = "StateMap", frozen)]
#[derive(Debug)]
pub struct PyStateMap {
    #[pyo3(get)]
    old_to_new: Py<PyAny>,
    #[pyo3(get)]
    new_to_old: Py<PyAny>,
}

impl PyStateMap {
    /// Converts a core state map.
    pub fn from_core(py: Python<'_>, m: arcweight::algorithms::structure::StateMap) -> Self {
        PyStateMap {
            old_to_new: PyArray1::from_vec(py, m.old_to_new).into_any().unbind(),
            new_to_old: PyArray1::from_vec(py, m.new_to_old).into_any().unbind(),
        }
    }
}

#[pymethods]
impl PyStateMap {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "StateMap(old={}, new={})",
            self.old_to_new.bind(py).len()?,
            self.new_to_old.bind(py).len()?
        ))
    }
}

/// The strongly connected components of a machine
/// (``arcweight::algorithms::structure::Components``).
///
/// ``component[q]`` is the component of state ``q``; components are numbered in a
/// topological order of the component graph, so every arc goes from a component to itself
/// or to a larger one. ``condensation`` lists the distinct component pairs ``(c, d)``,
/// ``c != d``, joined by an arc, sorted, as an ``int64`` array of shape ``(E, 2)``.
#[pyclass(module = "arcweight", name = "Components", frozen)]
#[derive(Debug)]
pub struct PyComponents {
    #[pyo3(get)]
    component: Py<PyAny>,
    #[pyo3(get)]
    num_components: usize,
    #[pyo3(get)]
    condensation: Py<PyAny>,
}

impl PyComponents {
    /// Converts core components of `fst`.
    pub fn build<W: Semiring>(
        py: Python<'_>,
        comps: arcweight::algorithms::structure::Components,
        fst: &VectorFst<W>,
    ) -> PyResult<Self> {
        let edges = comps.condensation(fst);
        let flat: Vec<i64> = edges
            .iter()
            .flat_map(|&(c, d)| [i64::from(c), i64::from(d)])
            .collect();
        let n = edges.len();
        Ok(PyComponents {
            num_components: comps.num_components,
            component: PyArray1::from_vec(
                py,
                comps
                    .component
                    .into_iter()
                    .map(i64::from)
                    .collect::<Vec<_>>(),
            )
            .into_any()
            .unbind(),
            condensation: PyArray1::from_vec(py, flat)
                .reshape([n, 2])?
                .into_any()
                .unbind(),
        })
    }
}

#[pymethods]
impl PyComponents {
    fn __repr__(&self) -> String {
        format!("Components(num_components={})", self.num_components)
    }
}
