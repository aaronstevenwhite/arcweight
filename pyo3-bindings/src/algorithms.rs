//! Algorithm bindings

use pyo3::prelude::*;
use crate::error::to_py_err;
use crate::fst::PyVectorFst;

pub fn register_algorithms(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Core operations
    m.add_function(wrap_pyfunction!(compose, m)?)?;
    m.add_function(wrap_pyfunction!(union, m)?)?;
    m.add_function(wrap_pyfunction!(concat, m)?)?;
    // Note: closure and closure_plus require StarSemiring which TropicalWeight doesn't implement
    // m.add_function(wrap_pyfunction!(closure, m)?)?;
    // m.add_function(wrap_pyfunction!(closure_plus, m)?)?;
    m.add_function(wrap_pyfunction!(intersect, m)?)?;
    m.add_function(wrap_pyfunction!(difference, m)?)?;
    
    // Optimization algorithms
    m.add_function(wrap_pyfunction!(minimize, m)?)?;
    m.add_function(wrap_pyfunction!(determinize, m)?)?;
    m.add_function(wrap_pyfunction!(remove_epsilons, m)?)?;
    m.add_function(wrap_pyfunction!(connect, m)?)?;
    
    // Path algorithms
    m.add_function(wrap_pyfunction!(shortest_path, m)?)?;
    m.add_function(wrap_pyfunction!(shortest_path_single, m)?)?;
    m.add_function(wrap_pyfunction!(shortest_distance, m)?)?;
    m.add_function(wrap_pyfunction!(randgen, m)?)?;
    
    // Transformation algorithms
    m.add_function(wrap_pyfunction!(reverse, m)?)?;
    m.add_function(wrap_pyfunction!(project_input, m)?)?;
    m.add_function(wrap_pyfunction!(project_output, m)?)?;
    m.add_function(wrap_pyfunction!(synchronize, m)?)?;
    m.add_function(wrap_pyfunction!(push_weights, m)?)?;
    m.add_function(wrap_pyfunction!(push_labels, m)?)?;
    
    // Utility algorithms
    m.add_function(wrap_pyfunction!(prune, m)?)?;
    m.add_function(wrap_pyfunction!(state_sort, m)?)?;
    m.add_function(wrap_pyfunction!(topsort, m)?)?;
    m.add_function(wrap_pyfunction!(weight_convert, m)?)?;
    m.add_function(wrap_pyfunction!(arc_sort, m)?)?;
    m.add_function(wrap_pyfunction!(arc_sum, m)?)?;
    m.add_function(wrap_pyfunction!(arc_unique, m)?)?;
    
    // Advanced algorithms
    m.add_function(wrap_pyfunction!(reweight, m)?)?;
    m.add_function(wrap_pyfunction!(condense, m)?)?;
    m.add_function(wrap_pyfunction!(partition, m)?)?;
    m.add_function(wrap_pyfunction!(isomorphic, m)?)?;
    m.add_function(wrap_pyfunction!(replace, m)?)?;
    
    // Encoding/decoding
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(decode_linear_fst, m)?)?;
    m.add_function(wrap_pyfunction!(decode_linear_fst_input, m)?)?;
    m.add_function(wrap_pyfunction!(decode_linear_fst_output, m)?)?;
    
    // Lookahead composition
    m.add_function(wrap_pyfunction!(compose_with_lookahead, m)?)?;
    
    // Streaming algorithms
    m.add_function(wrap_pyfunction!(compose_bounded, m)?)?;
    
    // Register EncodeTable class
    m.add_class::<PyEncodeTable>()?;
    
    Ok(())
}

#[pyfunction]
fn compose(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::compose_default;
    compose_default(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn minimize(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::minimize;
    minimize(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn determinize(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::determinize;
    determinize(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn union(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::union;
    union(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn concat(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::concat;
    concat(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn reverse(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::reverse;
    reverse(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (fst, nshortest=None, unique=None))]
fn shortest_path(fst: &PyVectorFst, nshortest: Option<usize>, unique: Option<bool>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{shortest_path, ShortestPathConfig};
    let config = ShortestPathConfig {
        nshortest: nshortest.unwrap_or(1),
        unique: unique.unwrap_or(false),
    };
    shortest_path(&fst.inner, config)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn shortest_path_single(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::shortest_path_single;
    shortest_path_single(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

// Note: closure and closure_plus require StarSemiring trait
// TropicalWeight doesn't implement StarSemiring, so these will fail at runtime
// For now, we'll skip these or use a workaround
// #[pyfunction]
// fn closure(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
//     use arcweight::prelude::closure;
//     closure(&fst.inner)
//         .map(|result| PyVectorFst { inner: result })
//         .map_err(to_py_err)
// }

// #[pyfunction]
// fn closure_plus(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
//     use arcweight::prelude::closure_plus;
//     closure_plus(&fst.inner)
//         .map(|result| PyVectorFst { inner: result })
//         .map_err(to_py_err)
// }

#[pyfunction]
fn intersect(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::intersect;
    intersect(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn difference(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::difference;
    difference(&fst1.inner, &fst2.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn remove_epsilons(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    // remove_epsilons requires StarSemiring, which TropicalWeight now implements.
    // The star operation for tropical semiring is well-defined and idempotent:
    // - For w >= 0: w* = 0 (identity)
    // - For w < 0: w* = w
    // - For w = ∞: w* = ∞
    // This allows epsilon removal to preserve weight semantics correctly.
    use arcweight::prelude::remove_epsilons;
    
    remove_epsilons(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn connect(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::connect;
    connect(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn shortest_distance(fst: &PyVectorFst) -> PyResult<Vec<f32>> {
    use arcweight::prelude::shortest_distance;
    use arcweight::semiring::Semiring;
    let distances = shortest_distance(&fst.inner)
        .map_err(to_py_err)?;
    Ok(distances.iter()
        .map(|w| *w.value())
        .collect())
}

#[pyfunction]
#[pyo3(signature = (fst, n=None))]
fn randgen(fst: &PyVectorFst, n: Option<usize>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{randgen, RandGenConfig};
    let config = RandGenConfig {
        npath: n.unwrap_or(1),
        max_length: 100,
        weighted: false,
        seed: None,
    };
    randgen(&fst.inner, config)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn project_input(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::project_input;
    project_input(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn project_output(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::project_output;
    project_output(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn synchronize(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::synchronize;
    synchronize(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn push_weights(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::push_weights;
    push_weights(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn push_labels(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::push_labels;
    push_labels(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (fst, threshold=None))]
fn prune(fst: &PyVectorFst, threshold: Option<f32>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{prune, PruneConfig};
    let mut config = PruneConfig::default();
    if let Some(t) = threshold {
        config.weight_threshold = t as f64;
    }
    prune(&fst.inner, config)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (fst, sort_type=None))]
fn state_sort(fst: &PyVectorFst, sort_type: Option<&str>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{state_sort, StateSortType};
    let sort = match sort_type {
        Some("bfs") | Some("breadth_first") => StateSortType::BreadthFirst,
        Some("dfs") | Some("depth_first") => StateSortType::DepthFirst,
        Some("topological") => StateSortType::Topological,
        _ => StateSortType::BreadthFirst,
    };
    state_sort(&fst.inner, sort)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn topsort(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::topsort;
    topsort(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (fst, converter_type=None))]
fn weight_convert(fst: &PyVectorFst, converter_type: Option<&str>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::weight_convert;
    use arcweight::semiring::Semiring;
    
    // For now, support identity conversion and simple transformations
    // Full converter functions from Python would require more complex FFI
    match converter_type {
        Some("identity") | None => {
            // Identity conversion - just clone
            Ok(PyVectorFst { inner: fst.inner.clone() })
        }
        Some("negate") => {
            // Negate all weights
            weight_convert(&fst.inner, |w| {
                use arcweight::prelude::TropicalWeight;
                TropicalWeight::new(-*w.value())
            })
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
        }
        Some("double") => {
            // Double all weights
            weight_convert(&fst.inner, |w| {
                use arcweight::prelude::TropicalWeight;
                TropicalWeight::new(*w.value() * 2.0)
            })
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
        }
        Some("abs") => {
            // Absolute value of weights
            weight_convert(&fst.inner, |w| {
                use arcweight::prelude::TropicalWeight;
                TropicalWeight::new(w.value().abs())
            })
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
        }
        _ => {
            // Unknown converter type, use identity
            Ok(PyVectorFst { inner: fst.inner.clone() })
        }
    }
}

#[pyfunction]
#[pyo3(signature = (fst, potentials, reweight_type=None))]
fn reweight(fst: &PyVectorFst, potentials: Vec<f32>, reweight_type: Option<&str>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{reweight, ReweightType};
    use arcweight::semiring::TropicalWeight;
    let rtype = match reweight_type {
        Some("to_final") => ReweightType::ToFinal,
        _ => ReweightType::ToInitial,
    };
    let pot: Vec<TropicalWeight> = potentials.iter()
        .map(|&p| TropicalWeight::new(p))
        .collect();
    reweight(&fst.inner, &pot, rtype)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn condense(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::condense;
    condense(&fst.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn partition(fst: &PyVectorFst) -> PyResult<Vec<u32>> {
    use arcweight::prelude::partition;
    partition(&fst.inner)
        .map_err(to_py_err)
}

#[pyfunction]
fn encode(fst: &PyVectorFst) -> PyResult<(PyVectorFst, PyEncodeTable)> {
    use arcweight::prelude::encode;
    encode(&fst.inner)
        .map(|(encoded, table)| {
            (PyVectorFst { inner: encoded }, PyEncodeTable { inner: table })
        })
        .map_err(to_py_err)
}

#[pyfunction]
fn decode(fst: &PyVectorFst, encode_table: &PyEncodeTable) -> PyResult<PyVectorFst> {
    use arcweight::prelude::decode;
    decode(&fst.inner, &encode_table.inner)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

/// Python wrapper for EncodeTable
#[pyclass]
pub struct PyEncodeTable {
    inner: arcweight::algorithms::EncodeTable<arcweight::semiring::TropicalWeight>,
}

#[pymethods]
impl PyEncodeTable {
    fn encode(&mut self, ilabel: u32, olabel: u32, weight: f32) -> u32 {
        use arcweight::prelude::TropicalWeight;
        self.inner.encode(ilabel, olabel, TropicalWeight::new(weight))
    }
    
    fn decode(&self, label: u32) -> Option<(u32, u32, f32)> {
        use arcweight::semiring::Semiring;
        self.inner.decode(label).map(|(il, ol, w)| {
            (il, ol, *w.value())
        })
    }
    
    fn size(&self) -> usize {
        self.inner.size()
    }
    
    fn __repr__(&self) -> String {
        format!("EncodeTable(size={})", self.inner.size())
    }
}

#[pyfunction]
fn decode_linear_fst(fst: &PyVectorFst) -> PyResult<crate::utils::PyFstPath> {
    use crate::utils::PyFstPath;
    use arcweight::prelude::decode_linear_fst;
    decode_linear_fst(&fst.inner)
        .map(|path| PyFstPath { inner: path })
        .map_err(to_py_err)
}

#[pyfunction]
fn decode_linear_fst_input(fst: &PyVectorFst) -> PyResult<Vec<u32>> {
    use arcweight::prelude::decode_linear_fst_input;
    decode_linear_fst_input(&fst.inner)
        .map_err(to_py_err)
}

#[pyfunction]
fn decode_linear_fst_output(fst: &PyVectorFst) -> PyResult<Vec<u32>> {
    use arcweight::prelude::decode_linear_fst_output;
    decode_linear_fst_output(&fst.inner)
        .map_err(to_py_err)
}

#[pyfunction]
fn compose_with_lookahead(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{compose_with_lookahead, LabelLookaheadFilter};
    let filter = LabelLookaheadFilter;
    compose_with_lookahead(&fst1.inner, &fst2.inner, filter)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
fn compose_bounded(fst1: &PyVectorFst, fst2: &PyVectorFst, max_states: usize) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::compose_bounded;
    compose_bounded(&fst1.inner, &fst2.inner, max_states)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (fst, sort_type=None))]
fn arc_sort(fst: &PyVectorFst, sort_type: Option<&str>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{arc_sort, ArcSortType};
    let sort = match sort_type {
        Some("input") | Some("by_input") => ArcSortType::ByInput,
        Some("output") | Some("by_output") => ArcSortType::ByOutput,
        Some("ilabel") => ArcSortType::ByInput,
        Some("olabel") => ArcSortType::ByOutput,
        Some("both") | Some("iolabel") | Some("io") | Some("input_output") => ArcSortType::ByInputOutput,
        Some("output_input") | Some("olabel_ilabel") => ArcSortType::ByOutputInput,
        _ => ArcSortType::ByInputOutput,
    };
    let mut result = fst.inner.clone();
    arc_sort(&mut result, sort)
        .map_err(to_py_err)?;
    Ok(PyVectorFst { inner: result })
}

#[pyfunction]
fn arc_sum(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::arc_sum;
    let mut result = fst.inner.clone();
    arc_sum(&mut result)
        .map_err(to_py_err)?;
    Ok(PyVectorFst { inner: result })
}

#[pyfunction]
fn arc_unique(fst: &PyVectorFst) -> PyResult<PyVectorFst> {
    use arcweight::prelude::arc_unique;
    let mut result = fst.inner.clone();
    arc_unique(&mut result)
        .map_err(to_py_err)?;
    Ok(PyVectorFst { inner: result })
}

#[pyfunction]
fn isomorphic(fst1: &PyVectorFst, fst2: &PyVectorFst) -> PyResult<bool> {
    use arcweight::prelude::isomorphic;
    isomorphic(&fst1.inner, &fst2.inner)
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (root, rules_dict, max_depth=None))]
fn replace(root: u32, rules_dict: &Bound<'_, pyo3::types::PyDict>, max_depth: Option<usize>) -> PyResult<PyVectorFst> {
    use arcweight::algorithms::{replace, ReplaceFst};
    use crate::fst::PyVectorFst;
    use std::collections::HashMap;
    
    let mut rules_map: HashMap<u32, arcweight::fst::VectorFst<arcweight::semiring::TropicalWeight>> = HashMap::new();
    
    for (key, value) in rules_dict.iter() {
        let label: u32 = key.extract()?;
        let fst: &Bound<'_, PyVectorFst> = value.downcast()?;
        rules_map.insert(label, fst.borrow().inner.clone());
    }
    
    // Use ReplaceFst::new which creates with default config
    // Note: max_depth parameter is accepted but not used since ReplaceConfig is not exported
    // To support full config, ReplaceConfig and ReturnArcType would need to be exported from algorithms module
    let _max_depth = max_depth; // Acknowledge parameter for future use
    let replace_fst = ReplaceFst::new(root, rules_map);
    
    replace(&replace_fst)
        .map(|result| PyVectorFst { inner: result })
        .map_err(to_py_err)
}
