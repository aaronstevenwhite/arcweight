//! NumPy import and export of machines and provenance, through the core crate's
//! versioned interchange schema (`arcweight::interchange`, `SCHEMA_VERSION` 2).
//!
//! # Copies
//!
//! Export calls `interchange::to_arrays`, which fills owned vectors in one pass, and moves
//! each vector into a NumPy array without a further copy; the arrays do not alias the
//! machine. `arc_labels` is a `(T, A)` view of one buffer (a reshape, not a copy).
//!
//! Import borrows the NumPy buffers as slices (`interchange::MachineArraysRef`), validates
//! them in place, and `interchange::from_arrays_ref` builds the machine's own storage: one
//! copy of the arc data, made holding the GIL so that no other Python thread writes to the
//! buffers meanwhile. An array that is not C-contiguous is copied into a contiguous buffer
//! first.

use arcweight::interchange::{
    self, MachineArrays, MachineArraysRef, SCHEMA_VERSION, WeightEncoding,
};
use arcweight::utils::SymbolTable;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::errors::to_py_err;
use crate::fst::PyFst;
use crate::machine::Machine;
use crate::symbols::{PySymbolTable, attach_opt, handle_opt};
use crate::weights::SemiringKind;
use std::sync::Arc;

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

// a python docstring: the brackets of its doctests are python lists, not rustdoc links
#[allow(rustdoc::broken_intra_doc_links)]
/// A machine as flat NumPy arrays, in the interchange schema of the core crate
/// (``arcweight::interchange``, schema version 2).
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
    /// The tapes' table snapshots.
    symbols: Vec<Option<Arc<SymbolTable>>>,
}

fn read1<'py, T: numpy::Element>(
    name: &str,
    value: &Bound<'py, PyAny>,
    dtype: &str,
) -> PyResult<PyReadonlyArray1<'py, T>> {
    value.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a one-dimensional numpy array of dtype {dtype}"
        ))
    })
}

/// A slice of a NumPy array: the buffer itself when it is contiguous, a copy otherwise.
enum Slice<'a, T> {
    Borrowed(&'a [T]),
    Owned(Vec<T>),
}

impl<T> Slice<'_, T> {
    fn get(&self) -> &[T] {
        match self {
            Slice::Borrowed(s) => s,
            Slice::Owned(v) => v,
        }
    }
}

fn slice1<'a, T: numpy::Element + Copy>(a: &'a PyReadonlyArray1<'_, T>) -> Slice<'a, T> {
    match a.as_slice() {
        Ok(s) => Slice::Borrowed(s),
        Err(_) => Slice::Owned(a.as_array().iter().copied().collect()),
    }
}

impl PyMachineArrays {
    /// Calls `f` with a validated borrowed view of the arrays (no copy of contiguous
    /// arrays).
    pub fn with_view<R>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(MachineArraysRef<'_>) -> PyResult<R>,
    ) -> PyResult<R> {
        self.with_view_at(py, SCHEMA_VERSION, f)
    }

    /// Calls `f` with a borrowed view of the arrays declared to be in schema version
    /// `schema_version`, validated by the core crate (which refuses every version but its
    /// own).
    fn with_view_at<R>(
        &self,
        py: Python<'_>,
        schema_version: u32,
        f: impl FnOnce(MachineArraysRef<'_>) -> PyResult<R>,
    ) -> PyResult<R> {
        let labels: PyReadonlyArray2<'_, i64> =
            self.arc_labels.bind(py).extract().map_err(|_| {
                PyTypeError::new_err("arc_labels must be a two-dimensional int64 array")
            })?;
        let finals = read1::<f64>("final_weights", self.final_weights.bind(py), "float64")?;
        let offsets = read1::<i64>("arc_offsets", self.arc_offsets.bind(py), "int64")?;
        let targets = read1::<i64>("arc_targets", self.arc_targets.bind(py), "int64")?;
        let weights = read1::<f64>("arc_weights", self.arc_weights.bind(py), "float64")?;
        let label_slice = match labels.as_slice() {
            Ok(s) => Slice::Borrowed(s),
            Err(_) => Slice::Owned(labels.as_array().iter().copied().collect()),
        };
        let (finals, offsets, targets, weights) = (
            slice1(&finals),
            slice1(&offsets),
            slice1(&targets),
            slice1(&weights),
        );
        let symbols: Vec<Option<SymbolTable>> = crate::symbols::owned(&self.symbols);
        let view = MachineArraysRef {
            schema_version,
            encoding: self.encoding,
            num_tapes: self.num_tapes,
            start: self.start,
            final_weights: finals.get(),
            arc_offsets: offsets.get(),
            arc_targets: targets.get(),
            arc_labels: label_slice.get(),
            arc_weights: weights.get(),
            symbols: &symbols,
        };
        view.validate().map_err(to_py_err)?;
        f(view)
    }

    /// Wraps core arrays, moving each vector into NumPy. `symbols` are the snapshots the
    /// machine holds (so a table read back is the attached object); a tape without one
    /// takes the core arrays' table, if any.
    pub fn from_core(
        py: Python<'_>,
        core: MachineArrays,
        symbols: Vec<Option<Arc<SymbolTable>>>,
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
            symbols: core_symbols,
            ..
        } = core;
        let mut symbols = symbols;
        symbols.resize_with(num_tapes, || None);
        for (snapshot, table) in symbols.iter_mut().zip(core_symbols) {
            if snapshot.is_none() {
                *snapshot = table.map(Arc::new);
            }
        }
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
        })
    }

    /// The semiring the encoding stores.
    pub fn kind(&self) -> PyResult<SemiringKind> {
        kind_of(self.encoding)
    }

    /// The table snapshots, one per tape.
    pub fn tables(&self) -> &[Option<Arc<SymbolTable>>] {
        &self.symbols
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
    /// schema_version : int, default ARRAY_SCHEMA_VERSION
    ///     The schema version the arrays were written in, for arrays read back from
    ///     storage with their version. Only :data:`ARRAY_SCHEMA_VERSION` is read.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If an array has the wrong dtype or number of dimensions (no conversion is made).
    /// InvalidMachineError
    ///     If the arrays violate the schema (lengths, offsets, targets, start state), or
    ///     ``schema_version`` is not :data:`ARRAY_SCHEMA_VERSION` (the message names the
    ///     version).
    #[staticmethod]
    #[pyo3(signature = (encoding, *, start, final_weights, arc_offsets, arc_targets, arc_labels, arc_weights, symbols = None, schema_version = SCHEMA_VERSION))]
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
        symbols: Option<Vec<Option<Bound<'_, PySymbolTable>>>>,
        schema_version: u32,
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
        let symbols = match symbols {
            Some(tables) => tables
                .iter()
                .map(|t| attach_opt(t.as_ref()))
                .collect::<PyResult<_>>()?,
            None => vec![None; num_tapes],
        };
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
        };
        arrays.with_view_at(py, schema_version, |_| Ok(()))?;
        Ok(arrays)
    }

    /// The interchange schema version (2).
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
        let tables = self
            .symbols
            .iter()
            .map(|t| handle_opt(py, t.as_ref()))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, tables)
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

/// Exports a two-tape machine with `interchange::to_arrays`; the arrays keep the machine's
/// table snapshots.
pub fn export(py: Python<'_>, fst: &PyFst) -> PyResult<PyMachineArrays> {
    let tables = vec![fst.input_table(), fst.output_table()];
    let m = &fst.machine;
    let core = py.detach(|| crate::with_machine!(m, f => interchange::to_arrays(f)));
    PyMachineArrays::from_core(py, core, tables)
}

/// Runs `f` without releasing the GIL. Used while reading borrowed NumPy buffers: with the
/// GIL released another Python thread could write to a buffer while it is read (NumPy does
/// not lock its data), so the one copy from the buffers into the machine is made holding
/// the GIL. On a free-threaded interpreter this protection does not exist (see the
/// free-threading audit in the tooling log).
pub fn holding_gil<R>(f: impl FnOnce() -> R) -> R {
    f()
}

/// Imports a two-tape machine (one copy: from the NumPy buffers into the machine, made
/// holding the GIL; see [`holding_gil`]). The machine's tables are the arrays' snapshots.
pub fn import(py: Python<'_>, a: &PyMachineArrays) -> PyResult<Machine> {
    use interchange::from_arrays_ref as build;
    let kind = a.kind()?;
    let machine = a.with_view(py, |view| {
        holding_gil(|| {
            Ok(match kind {
                SemiringKind::Tropical => Machine::Tropical(build(view)?),
                SemiringKind::Log => Machine::Log(build(view)?),
                SemiringKind::Probability => Machine::Probability(build(view)?),
                SemiringKind::Real => Machine::Real(build(view)?),
                SemiringKind::Boolean => Machine::Boolean(build(view)?),
                SemiringKind::Integer => Machine::Integer(build(view)?),
                SemiringKind::Min => Machine::Min(build(view)?),
                SemiringKind::Max => Machine::Max(build(view)?),
            })
        })
        .map_err(to_py_err)
    })?;
    let mut fst = PyFst::wrap(machine);
    let mut tables = a.symbols.iter().cloned();
    fst.set_tables(tables.next().flatten(), tables.next().flatten());
    Ok(fst.machine)
}
