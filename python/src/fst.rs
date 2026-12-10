//! The Python `Fst` class: a mutable weighted machine over a selectable semiring.

use arcweight::prelude::*;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::errors::{SemiringError, StateError};
use crate::machine::Machine;
use crate::symbols::{PySymbolTable, attach_opt, handle_opt};
use crate::weights::{PyWeight, SemiringKind, semiring_arg};
use crate::with_machine;
use arcweight::utils::SymbolTable;

/// A mutable weighted finite-state machine with two tapes over one semiring.
///
/// A machine has states numbered ``0, 1, ...`` in creation order, an optional start
/// state, a final weight per state (the semiring's zero when the state is not final),
/// and arcs. An arc leaves a state, reads an input label, writes an output label, carries
/// a weight, and enters a next state. Label 0 is epsilon on either tape. When every arc
/// has equal input and output labels the machine is an acceptor.
///
/// The semiring is fixed at construction. Weights are Python scalars whose meaning is the
/// semiring's value convention (see :class:`arcweight.Semiring`). Each tape may carry a
/// :class:`SymbolTable`, kept as it was when attached (see :class:`SymbolTable`);
/// algorithms pass the tables to their results and refuse operands whose identified
/// tapes carry incompatible tables, by OpenFst's rules.
///
/// The machine is the Rust ``arcweight::fst::VectorFst``: per-state arc vectors, with
/// amortized constant-time state and arc insertion.
///
/// Parameters
/// ----------
/// semiring : Semiring or str, default "tropical"
///     The semiring of the machine's weights.
/// input_symbols, output_symbols : SymbolTable, optional
///     Symbol tables of the input and output tapes.
///
/// Raises
/// ------
/// ValueError
///     If the semiring name is unknown.
///
/// Examples
/// --------
/// A two-state acceptor of the single string ``1 2`` with path weight 1.5:
///
/// >>> from arcweight import Fst
/// >>> fst = Fst("tropical")
/// >>> s0, s1, s2 = fst.add_state(), fst.add_state(), fst.add_state()
/// >>> fst.start = s0
/// >>> fst.add_arc(s0, 1, 1, 0.5, s1)
/// >>> fst.add_arc(s1, 2, 2, 1.0, s2)
/// >>> fst.set_final(s2)
/// >>> fst.num_states, fst.num_arcs, fst.final_weight(s2)
/// (3, 2, 0.0)
#[pyclass(module = "arcweight", name = "Fst")]
#[derive(Debug)]
pub struct PyFst {
    /// The machine, with its symbol tables (the core crate's `TapeSymbols`).
    pub(crate) machine: Machine,
}

impl PyFst {
    /// Wraps a machine; its symbol tables are the core machine's.
    pub fn wrap(machine: Machine) -> Self {
        PyFst { machine }
    }

    /// The snapshot of the input tape's table.
    pub(crate) fn input_table(&self) -> Option<std::sync::Arc<SymbolTable>> {
        with_machine!(&self.machine, f => f.input_symbols().cloned())
    }

    /// The snapshot of the output tape's table.
    pub(crate) fn output_table(&self) -> Option<std::sync::Arc<SymbolTable>> {
        with_machine!(&self.machine, f => f.output_symbols().cloned())
    }

    /// Sets the snapshots of both tapes' tables.
    pub(crate) fn set_tables(
        &mut self,
        input: Option<std::sync::Arc<SymbolTable>>,
        output: Option<std::sync::Arc<SymbolTable>>,
    ) {
        with_machine!(&mut self.machine, f => {
            f.set_input_symbols(input);
            f.set_output_symbols(output);
        });
    }

    /// Returns `StateError` unless `state` names an existing state.
    pub fn check_state(&self, state: u32) -> PyResult<()> {
        let n = with_machine!(&self.machine, f => f.num_states());
        if (state as usize) < n {
            Ok(())
        } else {
            Err(StateError::new_err(format!(
                "state {state} does not exist (the machine has {n} states)"
            )))
        }
    }

    /// Returns the number of arcs.
    pub fn num_arcs_internal(&self) -> usize {
        with_machine!(&self.machine, f => f.num_arcs_total())
    }

    /// Returns the number of states.
    pub fn num_states_internal(&self) -> usize {
        with_machine!(&self.machine, f => f.num_states())
    }
}

fn set_final_typed<W: PyWeight>(
    f: &mut VectorFst<W>,
    state: u32,
    weight: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let w = match weight {
        Some(w) => W::from_py(w)?,
        None => W::one(),
    };
    f.set_final(state, w);
    Ok(())
}

fn add_arc_typed<W: PyWeight>(
    f: &mut VectorFst<W>,
    state: u32,
    ilabel: u32,
    olabel: u32,
    weight: &Bound<'_, PyAny>,
    nextstate: u32,
) -> PyResult<()> {
    f.add_arc(
        state,
        Arc::new(ilabel, olabel, W::from_py(weight)?, nextstate),
    );
    Ok(())
}

/// Returns the final weight of `state` as a Python scalar (zero when not final).
pub fn final_weight_typed<'py, W: PyWeight, F: Fst<W>>(
    py: Python<'py>,
    f: &F,
    state: u32,
) -> PyResult<Bound<'py, PyAny>> {
    match f.final_weight(state) {
        Some(w) => w.to_py(py),
        None => W::zero().to_py(py),
    }
}

/// Returns the arcs of `state` as `arcweight.Arc` named tuples.
pub fn arcs_typed<'py, W: PyWeight, F: Fst<W>>(
    py: Python<'py>,
    f: &F,
    state: u32,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let arc_type = py.import("arcweight._types")?.getattr("Arc")?;
    f.arcs(state)
        .map(|a| {
            let args = PyTuple::new(
                py,
                [
                    a.ilabel.into_pyobject(py)?.into_any(),
                    a.olabel.into_pyobject(py)?.into_any(),
                    a.weight.to_py(py)?,
                    a.nextstate.into_pyobject(py)?.into_any(),
                ],
            )?;
            arc_type.call1(args)
        })
        .collect()
}

#[pymethods]
impl PyFst {
    #[new]
    #[pyo3(signature = (semiring = None, *, input_symbols = None, output_symbols = None))]
    fn new(
        semiring: Option<&Bound<'_, PyAny>>,
        input_symbols: Option<Bound<'_, PySymbolTable>>,
        output_symbols: Option<Bound<'_, PySymbolTable>>,
    ) -> PyResult<Self> {
        let kind = match semiring {
            Some(s) => semiring_arg(s)?,
            None => SemiringKind::Tropical,
        };
        let mut fst = PyFst::wrap(Machine::new(kind));
        fst.set_tables(
            attach_opt(input_symbols.as_ref())?,
            attach_opt(output_symbols.as_ref())?,
        );
        Ok(fst)
    }

    /// The semiring of the machine's weights, as its name.
    #[getter]
    fn semiring(&self) -> &'static str {
        self.machine.kind().name()
    }

    /// The number of states.
    #[getter]
    fn num_states(&self) -> usize {
        with_machine!(&self.machine, f => f.num_states())
    }

    /// The number of arcs, summed over all states.
    #[getter]
    fn num_arcs(&self) -> usize {
        with_machine!(&self.machine, f => f.num_arcs_total())
    }

    /// The start state, or ``None`` when the machine has none.
    ///
    /// Assigning a state that does not exist raises :class:`StateError`.
    #[getter]
    fn get_start(&self) -> Option<u32> {
        with_machine!(&self.machine, f => f.start())
    }

    #[setter]
    fn set_start(&mut self, state: u32) -> PyResult<()> {
        self.check_state(state)?;
        with_machine!(&mut self.machine, f => f.set_start(state));
        Ok(())
    }

    /// The symbol table of the input tape, or ``None``.
    ///
    /// Assigning a table attaches it as it is now; a later change to the assigned table
    /// does not change the machine's table (see :class:`SymbolTable`).
    #[getter]
    fn get_input_symbols(&self, py: Python<'_>) -> PyResult<Option<Py<PySymbolTable>>> {
        handle_opt(py, self.input_table().as_ref())
    }

    #[setter]
    fn set_input_symbols(&mut self, table: Option<Bound<'_, PySymbolTable>>) -> PyResult<()> {
        let table = attach_opt(table.as_ref())?;
        with_machine!(&mut self.machine, f => f.set_input_symbols(table));
        Ok(())
    }

    /// The symbol table of the output tape, or ``None``.
    ///
    /// Assigning a table attaches it as it is now (see :attr:`input_symbols`).
    #[getter]
    fn get_output_symbols(&self, py: Python<'_>) -> PyResult<Option<Py<PySymbolTable>>> {
        handle_opt(py, self.output_table().as_ref())
    }

    #[setter]
    fn set_output_symbols(&mut self, table: Option<Bound<'_, PySymbolTable>>) -> PyResult<()> {
        let table = attach_opt(table.as_ref())?;
        with_machine!(&mut self.machine, f => f.set_output_symbols(table));
        Ok(())
    }

    /// Adds a state and returns its number.
    ///
    /// Returns
    /// -------
    /// int
    ///     The new state's number, equal to the previous ``num_states``.
    fn add_state(&mut self) -> u32 {
        with_machine!(&mut self.machine, f => f.add_state())
    }

    /// Adds ``n`` states and returns the range of their numbers.
    ///
    /// Examples
    /// --------
    /// >>> from arcweight import Fst
    /// >>> Fst().add_states(3)
    /// range(0, 3)
    fn add_states<'py>(&mut self, py: Python<'py>, n: u32) -> PyResult<Bound<'py, PyAny>> {
        let first = with_machine!(&mut self.machine, f => {
            let first = f.num_states() as u32;
            f.reserve_states(n as usize);
            for _ in 0..n {
                f.add_state();
            }
            first
        });
        py.import("builtins")?
            .getattr("range")?
            .call1((first, first + n))
    }

    /// Returns the range of state numbers, ``range(num_states)``.
    fn states<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("builtins")?
            .getattr("range")?
            .call1((self.num_states(),))
    }

    /// Makes a state final with the given final weight.
    ///
    /// Parameters
    /// ----------
    /// state : int
    ///     An existing state.
    /// weight : float, bool or int, optional
    ///     The final weight; the semiring's one when omitted.
    ///
    /// Raises
    /// ------
    /// StateError
    ///     If the state does not exist.
    /// ValueError
    ///     If the weight is not in the semiring's set (NaN, or a negative probability).
    #[pyo3(signature = (state, weight = None))]
    fn set_final(&mut self, state: u32, weight: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.check_state(state)?;
        with_machine!(&mut self.machine, f => set_final_typed(f, state, weight))
    }

    /// Makes a state non-final (its final weight becomes the semiring's zero).
    fn remove_final(&mut self, state: u32) -> PyResult<()> {
        self.check_state(state)?;
        with_machine!(&mut self.machine, f => f.remove_final(state));
        Ok(())
    }

    /// Returns the final weight of a state; the semiring's zero if the state is not final.
    fn final_weight<'py>(&self, py: Python<'py>, state: u32) -> PyResult<Bound<'py, PyAny>> {
        self.check_state(state)?;
        with_machine!(&self.machine, f => final_weight_typed(py, f, state))
    }

    /// Returns whether a state is final.
    fn is_final(&self, state: u32) -> PyResult<bool> {
        self.check_state(state)?;
        Ok(with_machine!(&self.machine, f => f.is_final(state)))
    }

    /// Adds an arc.
    ///
    /// Parameters
    /// ----------
    /// state : int
    ///     The state the arc leaves.
    /// ilabel, olabel : int
    ///     Input and output labels; 0 is epsilon.
    /// weight : float, bool or int
    ///     The arc weight.
    /// nextstate : int
    ///     The state the arc enters.
    ///
    /// Raises
    /// ------
    /// StateError
    ///     If ``state`` or ``nextstate`` does not exist.
    /// ValueError
    ///     If the weight is not in the semiring's set.
    /// OverflowError
    ///     If a label is negative or does not fit in 32 bits.
    fn add_arc(
        &mut self,
        state: u32,
        ilabel: u32,
        olabel: u32,
        weight: &Bound<'_, PyAny>,
        nextstate: u32,
    ) -> PyResult<()> {
        self.check_state(state)?;
        self.check_state(nextstate)?;
        with_machine!(&mut self.machine, f => add_arc_typed(f, state, ilabel, olabel, weight, nextstate))
    }

    /// Returns the arcs leaving a state, in stored order.
    ///
    /// Returns
    /// -------
    /// list of Arc
    ///     ``Arc(ilabel, olabel, weight, nextstate)`` named tuples.
    fn arcs<'py>(&self, py: Python<'py>, state: u32) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.check_state(state)?;
        with_machine!(&self.machine, f => arcs_typed(py, f, state))
    }

    /// Returns the number of arcs leaving a state.
    fn num_arcs_of(&self, state: u32) -> PyResult<usize> {
        self.check_state(state)?;
        Ok(with_machine!(&self.machine, f => f.num_arcs(state)))
    }

    /// Deletes every arc leaving a state.
    fn delete_arcs(&mut self, state: u32) -> PyResult<()> {
        self.check_state(state)?;
        with_machine!(&mut self.machine, f => f.delete_arcs(state));
        Ok(())
    }

    /// Deletes the arc at position ``index`` among the arcs leaving ``state``.
    ///
    /// Raises
    /// ------
    /// StateError
    ///     If the state does not exist.
    /// IndexError
    ///     If the state has no arc at that position.
    fn delete_arc(&mut self, state: u32, index: usize) -> PyResult<()> {
        self.check_state(state)?;
        let n = with_machine!(&self.machine, f => f.num_arcs(state));
        if index >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "state {state} has {n} arcs, no arc {index}"
            )));
        }
        with_machine!(&mut self.machine, f => f.delete_arc(state, index));
        Ok(())
    }

    /// Reserves capacity for ``n`` more states.
    fn reserve_states(&mut self, n: usize) {
        with_machine!(&mut self.machine, f => f.reserve_states(n));
    }

    /// Reserves capacity for ``n`` more arcs leaving ``state``.
    fn reserve_arcs(&mut self, state: u32, n: usize) -> PyResult<()> {
        self.check_state(state)?;
        with_machine!(&mut self.machine, f => f.reserve_arcs(state, n));
        Ok(())
    }

    /// Returns whether the machine has no states.
    fn is_empty(&self) -> bool {
        self.num_states() == 0
    }

    /// Computes the machine's structural properties (see :class:`FstProperties`).
    fn properties(&self, py: Python<'_>) -> crate::properties::PyFstProperties {
        let m = &self.machine;
        py.detach(|| with_machine!(m, f => crate::properties::PyFstProperties::of(f)))
    }

    /// Returns an immutable copy (see :class:`ConstFst`).
    fn to_const(&self, py: Python<'_>) -> PyResult<crate::const_fst::PyConstFst> {
        crate::const_fst::PyConstFst::from_fst(py, self)
    }

    /// Returns up to ``max_paths`` accepting paths (see :class:`FstPath`).
    ///
    /// Paths are enumerated by the Rust ``arcweight::utils::PathsIterator``; on a cyclic
    /// machine the enumeration is infinite, so ``max_paths`` bounds it.
    #[pyo3(signature = (max_paths = 1000))]
    fn paths(&self, py: Python<'_>, max_paths: usize) -> Vec<crate::paths::PyFstPath> {
        crate::paths::paths(py, self, max_paths)
    }

    /// Returns a copy of the machine with the same symbol tables.
    fn copy(&self) -> Self {
        PyFst::wrap(self.machine.clone())
    }

    fn __copy__(&self) -> Self {
        self.copy()
    }

    /// Exports the machine as NumPy arrays (see :class:`MachineArrays`).
    ///
    /// The arrays are filled in one pass over the machine (``interchange::to_arrays``) and
    /// moved into NumPy without a further copy; they do not alias the machine. The input
    /// and output symbol tables become the tables of tapes 0 and 1.
    fn to_arrays(&self, py: Python<'_>) -> PyResult<crate::arrays::PyMachineArrays> {
        crate::arrays::export(py, self)
    }

    /// Builds a machine from NumPy arrays (see :class:`MachineArrays`).
    ///
    /// The semiring is the one the arrays' encoding names (``"negative_log"`` is the log
    /// semiring). The symbol tables of tapes 0 and 1 become the input and output tables.
    ///
    /// Raises
    /// ------
    /// InvalidMachineError
    ///     If the arrays do not have two tapes, or hold a value the semiring cannot hold
    ///     exactly.
    #[staticmethod]
    fn from_arrays(py: Python<'_>, arrays: &crate::arrays::PyMachineArrays) -> PyResult<Self> {
        Ok(PyFst::wrap(crate::arrays::import(py, arrays)?))
    }

    /// Structural equality: same semiring, states, start state, final weights, and arcs in
    /// the same order with equal labels, weights and next states. Symbol tables are not
    /// compared. This is not equivalence of the weighted relations.
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.cast::<PyFst>() else {
            return Ok(false);
        };
        let other = other.try_borrow()?;
        Ok(structurally_equal(&self.machine, &other.machine))
    }

    fn __repr__(&self) -> String {
        format!(
            "Fst(semiring={:?}, num_states={}, num_arcs={}, start={:?})",
            self.semiring(),
            self.num_states(),
            self.num_arcs(),
            self.get_start()
        )
    }
}

fn same_typed<W: Semiring + PartialEq>(a: &VectorFst<W>, b: &VectorFst<W>) -> bool {
    if a.num_states() != b.num_states() || a.start() != b.start() {
        return false;
    }
    a.states().all(|s| {
        a.final_weight(s) == b.final_weight(s)
            && a.num_arcs(s) == b.num_arcs(s)
            && a.arcs(s).zip(b.arcs(s)).all(|(x, y)| {
                x.ilabel == y.ilabel
                    && x.olabel == y.olabel
                    && x.weight == y.weight
                    && x.nextstate == y.nextstate
            })
    })
}

fn structurally_equal(a: &Machine, b: &Machine) -> bool {
    use Machine::*;
    match (a, b) {
        (Tropical(x), Tropical(y)) => same_typed(x, y),
        (Log(x), Log(y)) => same_typed(x, y),
        (Probability(x), Probability(y)) => same_typed(x, y),
        (Real(x), Real(y)) => same_typed(x, y),
        (Boolean(x), Boolean(y)) => same_typed(x, y),
        (Integer(x), Integer(y)) => same_typed(x, y),
        (Min(x), Min(y)) => same_typed(x, y),
        (Max(x), Max(y)) => same_typed(x, y),
        _ => false,
    }
}

/// Returns the machine of an `Fst` argument after checking it has semiring `kind`.
pub fn expect_kind(fst: &PyFst, kind: SemiringKind, op: &str) -> PyResult<()> {
    if fst.machine.kind() == kind {
        Ok(())
    } else {
        Err(SemiringError::new_err(format!(
            "{op} requires a {} machine, got {}",
            kind.name(),
            fst.machine.kind().name()
        )))
    }
}
