//! The Python `ConstFst`: an immutable machine in contiguous storage.

use arcweight::fst::ConstFst;
use arcweight::prelude::*;
use pyo3::prelude::*;

use crate::errors::{StateError, to_py_err};
use crate::fst::{PyFst, arcs_typed, final_weight_typed};
use crate::machine::Machine;
use crate::properties::PyFstProperties;
use crate::symbols::PySymbolTable;
use crate::{convert_tagged, tagged_enum, with_tagged};

tagged_enum!(
    /// A `ConstFst` over one of the selectable semirings.
    ConstMachine,
    ConstFst
);

/// An immutable machine stored in contiguous arrays (the Rust
/// ``arcweight::fst::ConstFst``).
///
/// A ``ConstFst`` is built from an :class:`Fst` with :meth:`Fst.to_const` or by passing
/// one to the constructor, and converts back with :meth:`to_fst`. It has the read
/// interface of :class:`Fst` and no mutating methods; its arcs are stored in one array
/// for all states, which uses less memory than per-state vectors.
///
/// Examples
/// --------
/// >>> from arcweight import ConstFst, Fst
/// >>> fst = Fst("log")
/// >>> s, t = fst.add_states(2)
/// >>> fst.start = s
/// >>> fst.add_arc(s, 1, 1, 0.5, t)
/// >>> frozen = ConstFst(fst)
/// >>> frozen.semiring, frozen.num_states, frozen.arcs(0)
/// ('log', 2, [Arc(ilabel=1, olabel=1, weight=0.5, nextstate=1)])
/// >>> frozen.to_fst() == fst
/// True
#[pyclass(module = "arcweight", name = "ConstFst", frozen)]
#[derive(Debug)]
pub struct PyConstFst {
    machine: ConstMachine,
    input_symbols: Option<Py<PySymbolTable>>,
    output_symbols: Option<Py<PySymbolTable>>,
}

impl PyConstFst {
    /// Freezes a machine.
    pub fn from_fst(py: Python<'_>, fst: &PyFst) -> PyResult<Self> {
        let m = &fst.machine;
        let machine = py.detach(|| -> Result<ConstMachine> {
            Ok(convert_tagged!(m, Machine, ConstMachine, f => ConstFst::from_fst(f)?))
        });
        Ok(PyConstFst {
            machine: machine.map_err(to_py_err)?,
            input_symbols: fst.input_symbols.as_ref().map(|t| t.clone_ref(py)),
            output_symbols: fst.output_symbols.as_ref().map(|t| t.clone_ref(py)),
        })
    }

    fn check_state(&self, state: u32) -> PyResult<()> {
        let n = with_tagged!(&self.machine, ConstMachine, f => f.num_states());
        if (state as usize) < n {
            Ok(())
        } else {
            Err(StateError::new_err(format!(
                "state {state} does not exist (the machine has {n} states)"
            )))
        }
    }
}

fn thaw<W: Semiring>(f: &ConstFst<W>) -> VectorFst<W> {
    let mut out = VectorFst::new();
    out.reserve_states(f.num_states());
    for _ in 0..f.num_states() {
        out.add_state();
    }
    if let Some(s) = f.start() {
        out.set_start(s);
    }
    for s in f.states() {
        if let Some(w) = f.final_weight(s) {
            out.set_final(s, w.clone());
        }
        for a in f.arcs(s) {
            out.add_arc(s, a.clone());
        }
    }
    out
}

#[pymethods]
impl PyConstFst {
    #[new]
    fn new(py: Python<'_>, fst: &PyFst) -> PyResult<Self> {
        PyConstFst::from_fst(py, fst)
    }

    /// The semiring of the machine's weights, as its name.
    #[getter]
    fn semiring(&self) -> &'static str {
        self.machine.kind().name()
    }

    /// The number of states.
    #[getter]
    fn num_states(&self) -> usize {
        with_tagged!(&self.machine, ConstMachine, f => f.num_states())
    }

    /// The number of arcs, summed over all states.
    #[getter]
    fn num_arcs(&self) -> usize {
        with_tagged!(&self.machine, ConstMachine, f => f.num_arcs_total())
    }

    /// The start state, or ``None``.
    #[getter]
    fn start(&self) -> Option<u32> {
        with_tagged!(&self.machine, ConstMachine, f => f.start())
    }

    /// The symbol table of the input tape, or ``None``.
    #[getter]
    fn input_symbols(&self, py: Python<'_>) -> Option<Py<PySymbolTable>> {
        self.input_symbols.as_ref().map(|t| t.clone_ref(py))
    }

    /// The symbol table of the output tape, or ``None``.
    #[getter]
    fn output_symbols(&self, py: Python<'_>) -> Option<Py<PySymbolTable>> {
        self.output_symbols.as_ref().map(|t| t.clone_ref(py))
    }

    /// Returns ``range(num_states)``.
    fn states<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("builtins")?
            .getattr("range")?
            .call1((self.num_states(),))
    }

    /// Returns whether the machine has no states.
    fn is_empty(&self) -> bool {
        self.num_states() == 0
    }

    /// Returns the final weight of a state; the semiring's zero if it is not final.
    fn final_weight<'py>(&self, py: Python<'py>, state: u32) -> PyResult<Bound<'py, PyAny>> {
        self.check_state(state)?;
        with_tagged!(&self.machine, ConstMachine, f => final_weight_typed(py, f, state))
    }

    /// Returns whether a state is final.
    fn is_final(&self, state: u32) -> PyResult<bool> {
        self.check_state(state)?;
        Ok(with_tagged!(&self.machine, ConstMachine, f => f.is_final(state)))
    }

    /// Returns the arcs leaving a state.
    fn arcs<'py>(&self, py: Python<'py>, state: u32) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.check_state(state)?;
        with_tagged!(&self.machine, ConstMachine, f => arcs_typed(py, f, state))
    }

    /// Returns the number of arcs leaving a state.
    fn num_arcs_of(&self, state: u32) -> PyResult<usize> {
        self.check_state(state)?;
        Ok(with_tagged!(&self.machine, ConstMachine, f => f.num_arcs(state)))
    }

    /// Computes the machine's structural properties (see :class:`FstProperties`).
    fn properties(&self) -> PyFstProperties {
        with_tagged!(&self.machine, ConstMachine, f => PyFstProperties::of(f))
    }

    /// Returns a mutable copy as an :class:`Fst` with the same symbol tables.
    fn to_fst(&self, py: Python<'_>) -> PyFst {
        let machine = convert_tagged!(&self.machine, ConstMachine, Machine, f => thaw(f));
        PyFst::wrap(
            machine,
            self.input_symbols.as_ref().map(|t| t.clone_ref(py)),
            self.output_symbols.as_ref().map(|t| t.clone_ref(py)),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "ConstFst(semiring={:?}, num_states={}, num_arcs={})",
            self.semiring(),
            self.num_states(),
            self.num_arcs()
        )
    }
}
