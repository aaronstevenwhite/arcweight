//! NumPy import and export of machines and provenance, through the core crate's
//! versioned interchange schema (`arcweight::interchange`, `SCHEMA_VERSION` 1).
//!
//! # Copies
//!
//! Export calls `interchange::to_arrays`, which fills owned vectors in one pass, and moves
//! each vector into a NumPy array without a further copy; the arrays do not alias the
//! machine. `arc_labels` is a `(T, A)` view of one buffer (a reshape, not a copy).
//!
//! Import copies each NumPy array once into the core crate's `MachineArrays` (whose
//! fields are owned vectors), validates it there, and `interchange::from_arrays` builds the
//! machine's own storage: two copies of the arc data. A borrowed form of the core struct
//! would remove the first (KW-25 in the tooling progress log).

use std::sync::OnceLock;

use arcweight::interchange::{self, MachineArrays, SCHEMA_VERSION, WeightEncoding};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::errors::to_py_err;
use crate::fst::PyFst;
use crate::machine::Machine;
use crate::symbols::PySymbolTable;
use crate::weights::SemiringKind;

/// The name of an encoding in Python.
pub fn encoding_name(e: WeightEncoding) -> &'static str {
    match e {
        WeightEncoding::Tropical => "tropical",
        WeightEncoding::NegativeLog => "negative_log",
        WeightEncoding::Probability => "probability",
        WeightEncoding::Real => "real",
        WeightEncoding::Boolean => "boolean",
        WeightEncoding::Integer => "integer",
        WeightEncoding::Min => "min",
        WeightEncoding::Max => "max",
        _ => "unknown",
    }
}

fn parse_encoding(name: &str) -> PyResult<WeightEncoding> {
    Ok(match name {
        "tropical" => WeightEncoding::Tropical,
        "negative_log" => WeightEncoding::NegativeLog,
        "probability" => WeightEncoding::Probability,
        "real" => WeightEncoding::Real,
        "boolean" => WeightEncoding::Boolean,
        "integer" => WeightEncoding::Integer,
        "min" => WeightEncoding::Min,
        "max" => WeightEncoding::Max,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown weight encoding {other:?}; expected tropical, negative_log, probability, \
                 real, boolean, integer, min or max"
            )));
        }
    })
}

/// The semiring whose weights an encoding stores.
pub fn kind_of(e: WeightEncoding) -> PyResult<SemiringKind> {
    Ok(match e {
        WeightEncoding::Tropical => SemiringKind::Tropical,
        WeightEncoding::NegativeLog => SemiringKind::Log,
        WeightEncoding::Probability => SemiringKind::Probability,
        WeightEncoding::Real => SemiringKind::Real,
        WeightEncoding::Boolean => SemiringKind::Boolean,
        WeightEncoding::Integer => SemiringKind::Integer,
        WeightEncoding::Min => SemiringKind::Min,
        WeightEncoding::Max => SemiringKind::Max,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported encoding {other:?}"
            )));
        }
    })
}

/// A machine as flat NumPy arrays, in the interchange schema of the core crate
/// (``arcweight::interchange``, schema version 1).
///
/// A machine with ``S`` states, ``A`` arcs and ``T`` tapes is:
///
/// - ``final_weights``: ``float64``, shape ``(S,)``; the semiring's zero for a non-final
///   state.
/// - ``arc_offsets``: ``int64``, shape ``(S + 1,)``; the arcs of state ``s`` are
///   ``arc_offsets[s]:arc_offsets[s + 1]`` (CSR, state-major).
/// - ``arc_targets``: ``int64``, shape ``(A,)``.
/// - ``arc_labels``: ``int64``, shape ``(T, A)``; row ``t`` holds the labels of tape
///   ``t`` (0 is the input tape, 1 the output tape). Label 0 is epsilon.
/// - ``arc_weights``: ``float64``, shape ``(A,)``.
/// - ``start``: the start state, or ``-1``.
/// - ``encoding``: the convention of every weight value: ``"tropical"`` (costs),
///   ``"negative_log"`` (``-ln p``, the log semiring), ``"probability"``, ``"real"``,
///   ``"boolean"`` (``0``/``1``), ``"integer"``, ``"min"``, ``"max"``.
/// - ``symbols``: one :class:`SymbolTable` or ``None`` per tape.
///
/// Import refuses arrays whose encoding differs from the target semiring's, so a value is
/// never reinterpreted under another convention, and refuses a value the semiring cannot
/// hold exactly (NaN, a negative probability, a non-integer integer weight).
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from arcweight import Fst, MachineArrays
/// >>> arrays = MachineArrays.from_numpy(
/// ...     "tropical", start=0,
/// ...     final_weights=np.array([np.inf, 0.0]),
/// ...     arc_offsets=np.array([0, 1, 1]),
/// ...     arc_targets=np.array([1]),
/// ...     arc_labels=np.array([[3], [4]]),
/// ...     arc_weights=np.array([0.5]))
/// >>> fst = Fst.from_arrays(arrays)
/// >>> fst.arcs(0)
/// [Arc(ilabel=3, olabel=4, weight=0.5, nextstate=1)]
/// >>> fst.to_arrays().arc_labels.tolist()
/// [[3], [4]]
#[pyclass(module = "arcweight", name = "MachineArrays", frozen)]
#[derive(Debug)]
pub struct PyMachineArrays {
    #[pyo3(get)]
    start: i64,
    #[pyo3(get)]
    num_tapes: usize,
    encoding: WeightEncoding,
    #[pyo3(get)]
    final_weights: Py<PyAny>,
    #[pyo3(get)]
    arc_offsets: Py<PyAny>,
    #[pyo3(get)]
    arc_targets: Py<PyAny>,
    #[pyo3(get)]
    arc_labels: Py<PyAny>,
    #[pyo3(get)]
    arc_weights: Py<PyAny>,
    symbols: Vec<Option<Py<PySymbolTable>>>,
    /// The validated core-crate arrays, built on first use.
    core: OnceLock<MachineArrays>,
}

fn take1<'py, T: numpy::Element + Copy>(
    name: &str,
    value: &Bound<'py, PyAny>,
    dtype: &str,
) -> PyResult<Vec<T>> {
    let array: PyReadonlyArray1<'py, T> = value.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a one-dimensional numpy array of dtype {dtype}"
        ))
    })?;
    Ok(array.as_array().iter().copied().collect())
}

impl PyMachineArrays {
    /// Returns the validated core arrays (copying from NumPy on first use).
    pub fn core(&self, py: Python<'_>) -> PyResult<&MachineArrays> {
        if let Some(core) = self.core.get() {
            return Ok(core);
        }
        let labels: PyReadonlyArray2<'_, i64> =
            self.arc_labels.bind(py).extract().map_err(|_| {
                PyTypeError::new_err("arc_labels must be a two-dimensional int64 array")
            })?;
        let core = MachineArrays {
            schema_version: SCHEMA_VERSION,
            encoding: self.encoding,
            num_tapes: self.num_tapes,
            start: self.start,
            final_weights: take1("final_weights", self.final_weights.bind(py), "float64")?,
            arc_offsets: take1("arc_offsets", self.arc_offsets.bind(py), "int64")?,
            arc_targets: take1("arc_targets", self.arc_targets.bind(py), "int64")?,
            arc_labels: labels.as_array().iter().copied().collect(),
            arc_weights: take1("arc_weights", self.arc_weights.bind(py), "float64")?,
            symbols: self
                .symbols
                .iter()
                .map(|t| t.as_ref().map(|t| t.borrow(py).inner.clone()))
                .collect(),
        };
        core.validate().map_err(to_py_err)?;
        let _ = self.core.set(core);
        Ok(self.core.get().expect("set above"))
    }

    /// Wraps core arrays, moving each vector into NumPy.
    pub fn from_core(
        py: Python<'_>,
        core: MachineArrays,
        symbols: Vec<Option<Py<PySymbolTable>>>,
    ) -> PyResult<Self> {
        let MachineArrays {
            encoding,
            num_tapes,
            start,
            final_weights,
            arc_offsets,
            arc_targets,
            arc_labels,
            arc_weights,
            ..
        } = core;
        let num_arcs = arc_targets.len();
        let labels = PyArray1::from_vec(py, arc_labels).reshape([num_tapes, num_arcs])?;
        Ok(PyMachineArrays {
            start,
            num_tapes,
            encoding,
            final_weights: PyArray1::from_vec(py, final_weights).into_any().unbind(),
            arc_offsets: PyArray1::from_vec(py, arc_offsets).into_any().unbind(),
            arc_targets: PyArray1::from_vec(py, arc_targets).into_any().unbind(),
            arc_labels: labels.into_any().unbind(),
            arc_weights: PyArray1::from_vec(py, arc_weights).into_any().unbind(),
            symbols,
            core: OnceLock::new(),
        })
    }

    /// The semiring the encoding stores.
    pub fn kind(&self) -> PyResult<SemiringKind> {
        kind_of(self.encoding)
    }

    /// The symbol tables, one per tape.
    pub fn symbol_tables(&self, py: Python<'_>) -> Vec<Option<Py<PySymbolTable>>> {
        self.symbols
            .iter()
            .map(|t| t.as_ref().map(|t| t.clone_ref(py)))
            .collect()
    }
}

#[pymethods]
impl PyMachineArrays {
    /// Validates raw arrays against the schema and wraps them.
    ///
    /// Parameters
    /// ----------
    /// encoding : str
    ///     The weight encoding; a semiring name is accepted for every semiring except log,
    ///     whose encoding is ``"negative_log"`` (``"log"`` is also accepted).
    /// start : int
    ///     The start state, or ``-1``.
    /// final_weights, arc_weights : array_like of float64
    /// arc_offsets, arc_targets : array_like of int64
    /// arc_labels : array_like of int64, shape (T, A)
    /// symbols : sequence of SymbolTable or None, optional
    ///     One per tape; all ``None`` when omitted.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If an array has the wrong dtype or number of dimensions (no conversion is made).
    /// InvalidMachineError
    ///     If the arrays violate the schema (lengths, offsets, targets, start state).
    #[staticmethod]
    #[pyo3(signature = (encoding, *, start, final_weights, arc_offsets, arc_targets, arc_labels, arc_weights, symbols = None))]
    #[allow(clippy::too_many_arguments)]
    fn from_numpy(
        py: Python<'_>,
        encoding: &str,
        start: i64,
        final_weights: &Bound<'_, PyAny>,
        arc_offsets: &Bound<'_, PyAny>,
        arc_targets: &Bound<'_, PyAny>,
        arc_labels: &Bound<'_, PyAny>,
        arc_weights: &Bound<'_, PyAny>,
        symbols: Option<Vec<Option<Py<PySymbolTable>>>>,
    ) -> PyResult<Self> {
        let encoding = if encoding == "log" {
            WeightEncoding::NegativeLog
        } else {
            parse_encoding(encoding)?
        };
        let labels: PyReadonlyArray2<'_, i64> = arc_labels.extract().map_err(|_| {
            PyTypeError::new_err("arc_labels must be a two-dimensional numpy array of dtype int64")
        })?;
        let num_tapes = labels.shape()[0];
        let symbols = symbols.unwrap_or_else(|| (0..num_tapes).map(|_| None).collect());
        let arrays = PyMachineArrays {
            start,
            num_tapes,
            encoding,
            final_weights: final_weights.clone().unbind(),
            arc_offsets: arc_offsets.clone().unbind(),
            arc_targets: arc_targets.clone().unbind(),
            arc_labels: arc_labels.clone().unbind(),
            arc_weights: arc_weights.clone().unbind(),
            symbols,
            core: OnceLock::new(),
        };
        arrays.core(py)?;
        Ok(arrays)
    }

    /// The interchange schema version (1).
    #[classattr]
    fn schema_version() -> u32 {
        SCHEMA_VERSION
    }

    /// The weight encoding.
    #[getter]
    fn encoding(&self) -> &'static str {
        encoding_name(self.encoding)
    }

    /// The semiring that stores weights in this encoding.
    #[getter]
    fn semiring(&self) -> PyResult<&'static str> {
        Ok(self.kind()?.name())
    }

    /// The symbol tables, one per tape (``None`` where a tape has none).
    #[getter]
    fn symbols<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.symbol_tables(py))
    }

    /// The number of states.
    #[getter]
    fn num_states(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.arc_offsets.bind(py).len()? - 1)
    }

    /// The number of arcs.
    #[getter]
    fn num_arcs(&self, py: Python<'_>) -> PyResult<usize> {
        self.arc_targets.bind(py).len()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "MachineArrays(encoding={:?}, num_tapes={}, num_states={}, num_arcs={}, start={})",
            encoding_name(self.encoding),
            self.num_tapes,
            self.num_states(py)?,
            self.num_arcs(py)?,
            self.start
        ))
    }
}

/// Exports a two-tape machine.
pub fn export(py: Python<'_>, fst: &PyFst) -> PyResult<PyMachineArrays> {
    let m = &fst.machine;
    let core = py.detach(|| crate::with_machine!(m, f => interchange::to_arrays(f)));
    let symbols = vec![
        fst.input_symbols.as_ref().map(|t| t.clone_ref(py)),
        fst.output_symbols.as_ref().map(|t| t.clone_ref(py)),
    ];
    PyMachineArrays::from_core(py, core, symbols)
}

/// Imports a two-tape machine.
pub fn import(py: Python<'_>, a: &PyMachineArrays) -> PyResult<Machine> {
    use interchange::from_arrays;
    let core = a.core(py)?;
    let kind = a.kind()?;
    py.detach(|| {
        Ok(match kind {
            SemiringKind::Tropical => Machine::Tropical(from_arrays(core)?),
            SemiringKind::Log => Machine::Log(from_arrays(core)?),
            SemiringKind::Probability => Machine::Probability(from_arrays(core)?),
            SemiringKind::Real => Machine::Real(from_arrays(core)?),
            SemiringKind::Boolean => Machine::Boolean(from_arrays(core)?),
            SemiringKind::Integer => Machine::Integer(from_arrays(core)?),
            SemiringKind::Min => Machine::Min(from_arrays(core)?),
            SemiringKind::Max => Machine::Max(from_arrays(core)?),
        })
    })
    .map_err(to_py_err)
}
