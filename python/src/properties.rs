//! The Python `FstProperties`: structural properties computed from a machine.

use arcweight::prelude::*;
use arcweight::properties::PropertyFlags;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The property names and their flags, in the order of the Rust ``PropertyFlags``.
const NAMES: [(&str, PropertyFlags); 23] = [
    ("acceptor", PropertyFlags::ACCEPTOR),
    ("no_epsilons", PropertyFlags::NO_EPSILONS),
    ("epsilons", PropertyFlags::EPSILONS),
    ("no_input_epsilons", PropertyFlags::NO_INPUT_EPSILONS),
    ("input_epsilons", PropertyFlags::INPUT_EPSILONS),
    ("no_output_epsilons", PropertyFlags::NO_OUTPUT_EPSILONS),
    ("output_epsilons", PropertyFlags::OUTPUT_EPSILONS),
    ("input_deterministic", PropertyFlags::INPUT_DETERMINISTIC),
    ("output_deterministic", PropertyFlags::OUTPUT_DETERMINISTIC),
    ("functional", PropertyFlags::FUNCTIONAL),
    ("unambiguous", PropertyFlags::UNAMBIGUOUS),
    ("accessible", PropertyFlags::ACCESSIBLE),
    ("coaccessible", PropertyFlags::COACCESSIBLE),
    ("connected", PropertyFlags::CONNECTED),
    ("cyclic", PropertyFlags::CYCLIC),
    ("acyclic", PropertyFlags::ACYCLIC),
    ("initial_acyclic", PropertyFlags::INITIAL_ACYCLIC),
    ("top_sorted", PropertyFlags::TOP_SORTED),
    ("input_sorted", PropertyFlags::INPUT_SORTED),
    ("output_sorted", PropertyFlags::OUTPUT_SORTED),
    ("weighted", PropertyFlags::WEIGHTED),
    ("unweighted", PropertyFlags::UNWEIGHTED),
    ("string", PropertyFlags::STRING),
];

fn flag(name: &str) -> PyResult<PropertyFlags> {
    NAMES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, f)| *f)
        .ok_or_else(|| {
            let names: Vec<_> = NAMES.iter().map(|(n, _)| *n).collect();
            PyValueError::new_err(format!(
                "unknown property {name:?}; expected one of {}",
                names.join(", ")
            ))
        })
}

/// Structural properties of a machine, as computed by the Rust
/// ``arcweight::properties::compute_properties``.
///
/// A property is *known* when the computation decided it, and *true* when it holds. The
/// names are those of ``PropertyFlags`` in lower case: ``acceptor``, ``no_epsilons``,
/// ``epsilons``, ``no_input_epsilons``, ``input_epsilons``, ``no_output_epsilons``,
/// ``output_epsilons``, ``input_deterministic``, ``output_deterministic``,
/// ``functional``, ``unambiguous``, ``accessible``, ``coaccessible``, ``connected``,
/// ``cyclic``, ``acyclic``, ``initial_acyclic``, ``top_sorted``, ``input_sorted``,
/// ``output_sorted``, ``weighted``, ``unweighted``, ``string``.
///
/// Examples
/// --------
/// >>> from arcweight import Fst
/// >>> fst = Fst()
/// >>> s, t = fst.add_states(2)
/// >>> fst.start = s
/// >>> fst.add_arc(s, 1, 1, 0.0, t)
/// >>> fst.set_final(t)
/// >>> props = fst.properties()
/// >>> props.has_property("acceptor"), props.has_property("acyclic")
/// (True, True)
#[pyclass(module = "arcweight", name = "FstProperties", frozen)]
#[derive(Debug)]
pub struct PyFstProperties {
    inner: FstProperties,
}

impl PyFstProperties {
    /// Computes the properties of a machine.
    pub fn of<W: Semiring, F: Fst<W>>(fst: &F) -> Self {
        PyFstProperties {
            inner: compute_properties(fst),
        }
    }
}

#[pymethods]
impl PyFstProperties {
    /// Returns whether a property is known and true.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the name is not a property name.
    fn has_property(&self, name: &str) -> PyResult<bool> {
        Ok(self.inner.has_property(flag(name)?))
    }

    /// Returns whether a property was decided by the computation.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the name is not a property name.
    fn is_known(&self, name: &str) -> PyResult<bool> {
        Ok(self.inner.is_known(flag(name)?))
    }

    /// Returns the names of the properties that are known and true.
    fn true_properties(&self) -> Vec<&'static str> {
        NAMES
            .iter()
            .filter(|(_, f)| self.inner.has_property(*f))
            .map(|(n, _)| *n)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("FstProperties({:?})", self.true_properties())
    }
}
