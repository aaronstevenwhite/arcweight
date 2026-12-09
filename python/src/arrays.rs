//! NumPy import and export of machines.
//!
//! # Schema `arcweight.machine/0-draft`
//!
//! A machine with `n` states and `m` arcs is the following arrays (index base 0, label 0
//! is epsilon, arcs of a state are contiguous and in the machine's stored order):
//!
//! | field | dtype | shape | meaning |
//! |---|---|---|---|
//! | `final_weights` | weight dtype | `(n,)` | final weight; the semiring's zero if not final |
//! | `arc_offsets` | `int64` | `(n + 1,)` | arcs of state `s` are `arc_offsets[s]..arc_offsets[s+1]` |
//! | `ilabels` | `uint32` | `(m,)` | input label |
//! | `olabels` | `uint32` | `(m,)` | output label |
//! | `weights` | weight dtype | `(m,)` | arc weight |
//! | `nextstates` | `uint32` | `(m,)` | target state |
//!
//! plus the scalars `semiring` (name) and `start` (`-1` when there is no start state).
//! The weight dtype is fixed per semiring ([`crate::weights::SemiringKind::dtype`]).
//!
//! The schema is a draft: the kernel workstream defines the versioned interchange schema
//! in the core crate (plan item A1.10/A1.11). When it lands, this module wraps those
//! functions and the version string changes.
//!
//! # Copies
//!
//! Export fills fresh vectors in one pass over the machine and moves them into NumPy
//! arrays without a further copy; the arrays do not alias the machine, because the
//! machine's storage (per-state arc vectors) has no flat layout to alias. Import reads
//! the caller's arrays in place (no copy of the input buffers) and builds the machine's
//! own storage from them, which is one copy, unavoidable for the same reason.

use arcweight::prelude::*;
use numpy::{PyArray1, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::errors::InvalidMachineError;
use crate::fst::PyFst;
use crate::machine::Machine;
use crate::weights::{PyWeight, SemiringKind, semiring_arg};

/// The version string of the array schema.
pub const SCHEMA: &str = "arcweight.machine/0-draft";

/// A machine as flat NumPy arrays (schema ``arcweight.machine/0-draft``).
///
/// A machine with ``n`` states and ``m`` arcs is stored as ``final_weights`` (shape
/// ``(n,)``, the semiring's zero for a non-final state), ``arc_offsets`` (``int64``,
/// shape ``(n + 1,)``; the arcs of state ``s`` occupy positions
/// ``arc_offsets[s]:arc_offsets[s + 1]``), and the per-arc arrays ``ilabels``,
/// ``olabels``, ``nextstates`` (``uint32``) and ``weights``. Weight arrays have the
/// semiring's dtype: ``float32`` for tropical, min and max; ``float64`` for log,
/// probability and real; ``bool`` for boolean; ``int64`` for integer. Label 0 is epsilon.
/// ``start`` is ``-1`` when the machine has no start state.
///
/// Instances are immutable. They hold references to the arrays they were built from, so
/// :meth:`from_numpy` does not copy, and :meth:`Fst.from_arrays` reads the arrays in place.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from arcweight import Fst, MachineArrays
/// >>> arrays = MachineArrays.from_numpy(
/// ...     "tropical", start=0,
/// ...     final_weights=np.array([np.inf, 0.0], dtype=np.float32),
/// ...     arc_offsets=np.array([0, 1, 1], dtype=np.int64),
/// ...     ilabels=np.array([3], dtype=np.uint32),
/// ...     olabels=np.array([4], dtype=np.uint32),
/// ...     weights=np.array([0.5], dtype=np.float32),
/// ...     nextstates=np.array([1], dtype=np.uint32))
/// >>> fst = Fst.from_arrays(arrays)
/// >>> fst.arcs(0)
/// [Arc(ilabel=3, olabel=4, weight=0.5, nextstate=1)]
/// >>> fst.to_arrays().ilabels.tolist()
/// [3]
#[pyclass(module = "arcweight", name = "MachineArrays", frozen)]
#[derive(Debug)]
pub struct PyMachineArrays {
    kind: SemiringKind,
    #[pyo3(get)]
    start: i64,
    #[pyo3(get)]
    final_weights: Py<PyAny>,
    #[pyo3(get)]
    arc_offsets: Py<PyAny>,
    #[pyo3(get)]
    ilabels: Py<PyAny>,
    #[pyo3(get)]
    olabels: Py<PyAny>,
    #[pyo3(get)]
    weights: Py<PyAny>,
    #[pyo3(get)]
    nextstates: Py<PyAny>,
}

fn require<'py, T: numpy::Element>(
    name: &str,
    value: &Bound<'py, PyAny>,
    dtype: &str,
) -> PyResult<PyReadonlyArray1<'py, T>> {
    let array: PyReadonlyArray1<'py, T> = value.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a one-dimensional numpy array of dtype {dtype}; convert with \
             numpy.ascontiguousarray(x, dtype=numpy.{dtype}) (that call copies)"
        ))
    })?;
    if !array.is_c_contiguous() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be C-contiguous; convert with numpy.ascontiguousarray (that call copies)"
        )));
    }
    Ok(array)
}

fn check_weights<W: PyWeight>(
    py: Python<'_>,
    final_weights: &Bound<'_, PyAny>,
    weights: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize)> {
    let _ = py;
    let fw = require::<W::Elem>("final_weights", final_weights, W::KIND.dtype())?;
    let w = require::<W::Elem>("weights", weights, W::KIND.dtype())?;
    Ok((fw.len(), w.len()))
}

#[pymethods]
impl PyMachineArrays {
    /// Validates raw arrays against the schema and wraps them without copying.
    ///
    /// Parameters
    /// ----------
    /// semiring : Semiring or str
    ///     The semiring of the weights.
    /// start : int
    ///     The start state, or ``-1`` for none.
    /// final_weights, arc_offsets, ilabels, olabels, weights, nextstates : numpy.ndarray
    ///     One-dimensional C-contiguous arrays with the schema's dtypes.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If an array has the wrong dtype, dimension or layout. No conversion is made,
    ///     because a conversion would copy.
    /// InvalidMachineError
    ///     If the shapes disagree, the offsets are not non-decreasing from 0 to ``m``, a
    ///     next state or the start state is out of range.
    #[staticmethod]
    #[pyo3(signature = (semiring, *, start, final_weights, arc_offsets, ilabels, olabels, weights, nextstates))]
    #[allow(clippy::too_many_arguments)]
    fn from_numpy(
        py: Python<'_>,
        semiring: &Bound<'_, PyAny>,
        start: i64,
        final_weights: &Bound<'_, PyAny>,
        arc_offsets: &Bound<'_, PyAny>,
        ilabels: &Bound<'_, PyAny>,
        olabels: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        nextstates: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let kind = semiring_arg(semiring)?;
        let (n, m) = match kind {
            SemiringKind::Tropical => check_weights::<TropicalWeight>(py, final_weights, weights)?,
            SemiringKind::Log => check_weights::<LogWeight>(py, final_weights, weights)?,
            SemiringKind::Probability => {
                check_weights::<ProbabilityWeight>(py, final_weights, weights)?
            }
            SemiringKind::Real => check_weights::<RealWeight>(py, final_weights, weights)?,
            SemiringKind::Boolean => check_weights::<BooleanWeight>(py, final_weights, weights)?,
            SemiringKind::Integer => check_weights::<IntegerWeight>(py, final_weights, weights)?,
            SemiringKind::Min => check_weights::<MinWeight>(py, final_weights, weights)?,
            SemiringKind::Max => check_weights::<MaxWeight>(py, final_weights, weights)?,
        };
        let offsets = require::<i64>("arc_offsets", arc_offsets, "int64")?;
        let il = require::<u32>("ilabels", ilabels, "uint32")?;
        let ol = require::<u32>("olabels", olabels, "uint32")?;
        let ns = require::<u32>("nextstates", nextstates, "uint32")?;
        let invalid = |msg: String| Err(InvalidMachineError::new_err(msg));
        if offsets.len() != n + 1 {
            return invalid(format!(
                "arc_offsets has length {}, expected num_states + 1 = {}",
                offsets.len(),
                n + 1
            ));
        }
        if il.len() != m || ol.len() != m || ns.len() != m {
            return invalid(format!(
                "ilabels, olabels, weights and nextstates must have one length; got {}, {}, {}, {}",
                il.len(),
                ol.len(),
                m,
                ns.len()
            ));
        }
        let offsets = offsets.as_slice()?;
        if offsets[0] != 0 || offsets[n] != m as i64 || offsets.windows(2).any(|w| w[0] > w[1]) {
            return invalid(format!(
                "arc_offsets must be non-decreasing from 0 to the number of arcs ({m})"
            ));
        }
        if let Some(bad) = ns.as_slice()?.iter().find(|&&t| t as usize >= n) {
            return invalid(format!("next state {bad} is out of range for {n} states"));
        }
        if start < -1 || start >= n as i64 {
            return invalid(format!(
                "start state {start} is out of range for {n} states"
            ));
        }
        Ok(PyMachineArrays {
            kind,
            start,
            final_weights: final_weights.clone().unbind(),
            arc_offsets: arc_offsets.clone().unbind(),
            ilabels: ilabels.clone().unbind(),
            olabels: olabels.clone().unbind(),
            weights: weights.clone().unbind(),
            nextstates: nextstates.clone().unbind(),
        })
    }

    /// The semiring of the weights, as its name.
    #[getter]
    fn semiring(&self) -> &'static str {
        self.kind.name()
    }

    /// The schema version string, ``"arcweight.machine/0-draft"``.
    #[classattr]
    fn schema() -> &'static str {
        SCHEMA
    }

    /// The number of states.
    #[getter]
    fn num_states(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.arc_offsets.bind(py).len()? - 1)
    }

    /// The number of arcs.
    #[getter]
    fn num_arcs(&self, py: Python<'_>) -> PyResult<usize> {
        self.ilabels.bind(py).len()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "MachineArrays(semiring={:?}, num_states={}, num_arcs={}, start={})",
            self.kind.name(),
            self.num_states(py)?,
            self.num_arcs(py)?,
            self.start
        ))
    }
}

struct Flat<E> {
    final_weights: Vec<E>,
    offsets: Vec<i64>,
    ilabels: Vec<u32>,
    olabels: Vec<u32>,
    weights: Vec<E>,
    nextstates: Vec<u32>,
    start: i64,
}

fn flatten<W: PyWeight>(f: &VectorFst<W>) -> Flat<W::Elem> {
    let n = f.num_states();
    let m = f.num_arcs_total();
    let mut flat = Flat {
        final_weights: Vec::with_capacity(n),
        offsets: Vec::with_capacity(n + 1),
        ilabels: Vec::with_capacity(m),
        olabels: Vec::with_capacity(m),
        weights: Vec::with_capacity(m),
        nextstates: Vec::with_capacity(m),
        start: f.start().map_or(-1, i64::from),
    };
    flat.offsets.push(0);
    for s in f.states() {
        flat.final_weights.push(
            f.final_weight(s)
                .map_or_else(|| W::zero().to_elem(), |w| w.to_elem()),
        );
        for a in f.arcs(s) {
            flat.ilabels.push(a.ilabel);
            flat.olabels.push(a.olabel);
            flat.weights.push(a.weight.to_elem());
            flat.nextstates.push(a.nextstate);
        }
        flat.offsets.push(flat.ilabels.len() as i64);
    }
    flat
}

fn export_typed<W: PyWeight>(py: Python<'_>, f: &VectorFst<W>) -> PyMachineArrays {
    let flat = py.detach(|| flatten(f));
    PyMachineArrays {
        kind: W::KIND,
        start: flat.start,
        final_weights: PyArray1::from_vec(py, flat.final_weights)
            .into_any()
            .unbind(),
        arc_offsets: PyArray1::from_vec(py, flat.offsets).into_any().unbind(),
        ilabels: PyArray1::from_vec(py, flat.ilabels).into_any().unbind(),
        olabels: PyArray1::from_vec(py, flat.olabels).into_any().unbind(),
        weights: PyArray1::from_vec(py, flat.weights).into_any().unbind(),
        nextstates: PyArray1::from_vec(py, flat.nextstates).into_any().unbind(),
    }
}

/// Exports a machine (see the module documentation for the copy behaviour).
pub fn export(py: Python<'_>, fst: &PyFst) -> PyResult<PyMachineArrays> {
    Ok(crate::with_machine!(&fst.machine, f => export_typed(py, f)))
}

fn import_typed<W: PyWeight>(py: Python<'_>, a: &PyMachineArrays) -> PyResult<VectorFst<W>> {
    let fw = a
        .final_weights
        .bind(py)
        .extract::<PyReadonlyArray1<'_, W::Elem>>()?;
    let w = a
        .weights
        .bind(py)
        .extract::<PyReadonlyArray1<'_, W::Elem>>()?;
    let off = a
        .arc_offsets
        .bind(py)
        .extract::<PyReadonlyArray1<'_, i64>>()?;
    let il = a.ilabels.bind(py).extract::<PyReadonlyArray1<'_, u32>>()?;
    let ol = a.olabels.bind(py).extract::<PyReadonlyArray1<'_, u32>>()?;
    let ns = a
        .nextstates
        .bind(py)
        .extract::<PyReadonlyArray1<'_, u32>>()?;
    let (fw, w, off, il, ol, ns) = (
        fw.as_slice()?,
        w.as_slice()?,
        off.as_slice()?,
        il.as_slice()?,
        ol.as_slice()?,
        ns.as_slice()?,
    );
    // the arrays were validated by `from_numpy`, but they are mutable numpy arrays and
    // may have changed since: re-check what indexing depends on
    let n = fw.len();
    let m = w.len();
    if off.len() != n + 1
        || off[0] != 0
        || off[n] != m as i64
        || off.windows(2).any(|p| p[0] > p[1])
        || il.len() != m
        || ol.len() != m
        || ns.len() != m
        || ns.iter().any(|&t| t as usize >= n)
        || a.start >= n as i64
    {
        return Err(InvalidMachineError::new_err(
            "the arrays no longer satisfy the schema (were they modified after validation?)",
        ));
    }
    let mut fst = VectorFst::<W>::new();
    fst.reserve_states(n);
    for _ in 0..n {
        fst.add_state();
    }
    let zero = W::zero();
    for s in 0..n {
        let fwt = W::from_elem(fw[s]).map_err(InvalidMachineError::new_err)?;
        if fwt != zero {
            fst.set_final(s as u32, fwt);
        }
        let (lo, hi) = (off[s] as usize, off[s + 1] as usize);
        fst.reserve_arcs(s as u32, hi - lo);
        for i in lo..hi {
            let wt = W::from_elem(w[i]).map_err(InvalidMachineError::new_err)?;
            fst.add_arc(s as u32, Arc::new(il[i], ol[i], wt, ns[i]));
        }
    }
    if a.start >= 0 {
        fst.set_start(a.start as u32);
    }
    Ok(fst)
}

/// Imports a machine from validated arrays.
pub fn import(py: Python<'_>, a: &PyMachineArrays) -> PyResult<Machine> {
    Ok(match a.kind {
        SemiringKind::Tropical => Machine::Tropical(import_typed(py, a)?),
        SemiringKind::Log => Machine::Log(import_typed(py, a)?),
        SemiringKind::Probability => Machine::Probability(import_typed(py, a)?),
        SemiringKind::Real => Machine::Real(import_typed(py, a)?),
        SemiringKind::Boolean => Machine::Boolean(import_typed(py, a)?),
        SemiringKind::Integer => Machine::Integer(import_typed(py, a)?),
        SemiringKind::Min => Machine::Min(import_typed(py, a)?),
        SemiringKind::Max => Machine::Max(import_typed(py, a)?),
    })
}
