//! Python bindings for ArcWeight.
//!
//! The extension module `arcweight._arcweight` defines the classes and functions that the
//! Python package `arcweight` re-exports. The modules of this crate map one-to-one onto
//! parts of the Python API:
//!
//! | module | Python API |
//! |---|---|
//! | [`weights`] | semiring names, weight conversion and NumPy dtypes |
//! | [`machine`] | the semiring-tagged machine inside `Fst` |
//! | [`fst`] | `Fst` |
//! | [`symbols`] | `SymbolTable` |
//! | [`arrays`] | `MachineArrays`, `Fst.to_arrays`, `Fst.from_arrays` |
//! | [`algorithms`] | `compose`, `determinize`, `shortest_distance`, ... |
//! | [`lazy`] | `LazyComposition` |
//! | [`io`] | `read_text`, `write_openfst`, ... |
//! | [`errors`] | the mapping of `arcweight::Error` onto `arcweight.errors` |
//!
//! The crate contains no `unsafe` code of its own.

#![forbid(unsafe_code)]

// The `fast-alloc` feature makes the extension's Rust allocations use mimalloc.
#[cfg(feature = "fast-alloc")]
#[global_allocator]
static ALLOCATOR: arcweight::FastAlloc = arcweight::FastAlloc;

use pyo3::prelude::*;

pub mod algorithms;
pub mod arrays;
pub mod const_fst;
pub mod convert;
pub mod drawing;
pub mod encode;
pub mod errors;
pub mod expectation;
pub mod failure;
pub mod fst;
pub mod io;
pub mod lazy;
pub mod lazy_replace;
pub mod machine;
pub mod multitape;
pub mod paths;
pub mod plan;
pub mod properties;
pub mod provenance;
pub mod special;
pub mod structure;
pub mod symbols;
pub mod weight_classes;
pub mod weights;

/// Registers the classes and functions of the extension module.
#[pymodule(gil_used = false)]
fn _arcweight(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add(
        "ARRAY_SCHEMA_VERSION",
        arcweight::interchange::SCHEMA_VERSION,
    )?;
    m.add(
        "SEMIRINGS",
        weights::SemiringKind::ALL
            .iter()
            .map(|k| (k.name(), k.dtype()))
            .collect::<Vec<_>>(),
    )?;
    m.add_class::<fst::PyFst>()?;
    m.add_class::<symbols::PySymbolTable>()?;
    m.add_class::<arrays::PyMachineArrays>()?;
    m.add_class::<lazy::PyLazyComposition>()?;
    m.add_class::<lazy_replace::PyLazyReplace>()?;
    m.add_class::<const_fst::PyConstFst>()?;
    m.add_class::<provenance::PyProvenanceArrays>()?;
    m.add_class::<provenance::PyStateMap>()?;
    m.add_class::<special::PySpecialMatcher>()?;
    m.add_class::<structure::PyComposeStats>()?;
    m.add_class::<plan::PyRecipe>()?;
    m.add_class::<plan::PyPlan>()?;
    m.add_class::<plan::PyPlanEvaluator>()?;
    m.add_class::<plan::PyObservedEvaluator>()?;
    m.add_class::<plan::PyEvaluation>()?;
    m.add_class::<plan::PyInputEvaluation>()?;
    m.add_class::<provenance::PyComponents>()?;
    m.add_class::<multitape::PyMultiTapeFst>()?;
    m.add_class::<failure::PyFailureFst>()?;
    m.add_class::<properties::PyFstProperties>()?;
    m.add_class::<paths::PyFstPath>()?;
    m.add_class::<drawing::PyDrawingConfig>()?;
    m.add_class::<encode::PyEncodeTable>()?;
    m.add_class::<io::PyFarReader>()?;
    m.add_class::<io::PyFarWriter>()?;
    m.add_class::<weight_classes::PyTropicalWeight>()?;
    m.add_class::<weight_classes::PyLogWeight>()?;
    m.add_class::<weight_classes::PyProbabilityWeight>()?;
    m.add_class::<weight_classes::PyRealWeight>()?;
    m.add_class::<weight_classes::PyBooleanWeight>()?;
    m.add_class::<weight_classes::PyIntegerWeight>()?;
    m.add_class::<weight_classes::PyMinWeight>()?;
    m.add_class::<weight_classes::PyMaxWeight>()?;
    m.add_class::<weight_classes::PyStringWeight>()?;
    for f in [
        wrap_pyfunction!(algorithms::compose, m)?,
        wrap_pyfunction!(algorithms::union, m)?,
        wrap_pyfunction!(algorithms::concat, m)?,
        wrap_pyfunction!(algorithms::intersect, m)?,
        wrap_pyfunction!(algorithms::difference, m)?,
        wrap_pyfunction!(algorithms::closure, m)?,
        wrap_pyfunction!(algorithms::determinize, m)?,
        wrap_pyfunction!(algorithms::minimize, m)?,
        wrap_pyfunction!(algorithms::remove_epsilons, m)?,
        wrap_pyfunction!(algorithms::connect, m)?,
        wrap_pyfunction!(algorithms::reverse, m)?,
        wrap_pyfunction!(algorithms::topsort, m)?,
        wrap_pyfunction!(algorithms::synchronize, m)?,
        wrap_pyfunction!(algorithms::push_weights, m)?,
        wrap_pyfunction!(algorithms::project, m)?,
        wrap_pyfunction!(algorithms::arc_sort, m)?,
        wrap_pyfunction!(algorithms::shortest_path, m)?,
        wrap_pyfunction!(algorithms::n_best_strings, m)?,
        wrap_pyfunction!(algorithms::most_probable_path, m)?,
        wrap_pyfunction!(algorithms::shortest_distance, m)?,
        wrap_pyfunction!(algorithms::prune, m)?,
        wrap_pyfunction!(algorithms::randgen, m)?,
        wrap_pyfunction!(algorithms::py_isomorphic, m)?,
        wrap_pyfunction!(io::read_text, m)?,
        wrap_pyfunction!(io::write_text, m)?,
        wrap_pyfunction!(io::read_openfst, m)?,
        wrap_pyfunction!(io::write_openfst, m)?,
        wrap_pyfunction!(io::read_binary, m)?,
        wrap_pyfunction!(io::write_binary, m)?,
        wrap_pyfunction!(io::read_rkyv, m)?,
        wrap_pyfunction!(io::write_rkyv, m)?,
        wrap_pyfunction!(io::read_far, m)?,
        wrap_pyfunction!(io::write_far, m)?,
        wrap_pyfunction!(io::serialize_rkyv, m)?,
        wrap_pyfunction!(io::deserialize_rkyv, m)?,
        wrap_pyfunction!(io::open_far, m)?,
        wrap_pyfunction!(io::create_far, m)?,
        wrap_pyfunction!(algorithms::is_acyclic, m)?,
        wrap_pyfunction!(algorithms::push_labels, m)?,
        wrap_pyfunction!(algorithms::push_labels_to_final, m)?,
        wrap_pyfunction!(algorithms::state_sort, m)?,
        wrap_pyfunction!(algorithms::arc_sum, m)?,
        wrap_pyfunction!(algorithms::arc_unique, m)?,
        wrap_pyfunction!(algorithms::reweight, m)?,
        wrap_pyfunction!(algorithms::condense, m)?,
        wrap_pyfunction!(algorithms::partition, m)?,
        wrap_pyfunction!(algorithms::replace, m)?,
        wrap_pyfunction!(convert::convert_semiring, m)?,
        wrap_pyfunction!(io::read_openfst_far, m)?,
        wrap_pyfunction!(io::write_openfst_far, m)?,
        wrap_pyfunction!(paths::decode_linear_fst, m)?,
        wrap_pyfunction!(paths::decode_linear_fst_input, m)?,
        wrap_pyfunction!(paths::decode_linear_fst_output, m)?,
        wrap_pyfunction!(drawing::draw_fst, m)?,
        wrap_pyfunction!(encode::encode, m)?,
        wrap_pyfunction!(encode::decode, m)?,
        wrap_pyfunction!(structure::compose_with_provenance, m)?,
        wrap_pyfunction!(structure::compose_with_provenance_stats, m)?,
        wrap_pyfunction!(structure::compose_bounded, m)?,
        wrap_pyfunction!(plan::compile_plan, m)?,
        wrap_pyfunction!(plan::compile_plan_batch, m)?,
        wrap_pyfunction!(plan::evaluate_batch, m)?,
        wrap_pyfunction!(structure::compose_chain, m)?,
        wrap_pyfunction!(structure::compose_three, m)?,
        wrap_pyfunction!(structure::union_with_provenance, m)?,
        wrap_pyfunction!(structure::concat_with_provenance, m)?,
        wrap_pyfunction!(structure::closure_with_provenance, m)?,
        wrap_pyfunction!(structure::project_with_provenance, m)?,
        wrap_pyfunction!(structure::invert, m)?,
        wrap_pyfunction!(structure::invert_with_provenance, m)?,
        wrap_pyfunction!(structure::reverse_with_provenance, m)?,
        wrap_pyfunction!(structure::topsort_with_provenance, m)?,
        wrap_pyfunction!(structure::connect_with_provenance, m)?,
        wrap_pyfunction!(structure::components, m)?,
        wrap_pyfunction!(structure::epsilon_components, m)?,
        wrap_pyfunction!(structure::topological_order, m)?,
        wrap_pyfunction!(multitape::join, m)?,
        wrap_pyfunction!(multitape::auto_intersect, m)?,
        wrap_pyfunction!(multitape::join_on, m)?,
        wrap_pyfunction!(algorithms::shortest_distance_f64, m)?,
        wrap_pyfunction!(expectation::total_weight, m)?,
        wrap_pyfunction!(expectation::arc_posteriors, m)?,
        wrap_pyfunction!(expectation::entropy, m)?,
        wrap_pyfunction!(expectation::py_expectation, m)?,
        wrap_pyfunction!(expectation::variance, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
