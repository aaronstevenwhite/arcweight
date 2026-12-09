//! The Python `FailureFst`: a machine with failure transitions.

use arcweight::fst::FailureFst;
use arcweight::prelude::*;
use pyo3::prelude::*;

use crate::errors::StateError;
use crate::fst::{PyFst, arcs_typed, final_weight_typed};
use crate::machine::Machine;
use crate::properties::PyFstProperties;
use crate::{tagged_enum, with_tagged};

type VectorFailure<W> = FailureFst<VectorFst<W>, W>;

tagged_enum!(
    /// A `FailureFst` over a `VectorFst` of one of the selectable semirings.
    FailureMachine,
    VectorFailure
);

/// A machine with failure transitions (the Rust ``arcweight::fst::FailureFst``).
///
/// A failure transition from state ``q`` to state ``r`` is followed, without consuming
/// input, when no arc of ``q`` matches the next input label; it is the transition of an
/// Aho-Corasick automaton or a back-off language model. :meth:`arcs` returns the arcs of a
/// state as the library's ``FailureFst`` reports them; :meth:`failure_state` returns the
/// failure target.
///
/// Parameters
/// ----------
/// fst : Fst
///     The underlying machine; it is copied.
///
/// Examples
/// --------
/// >>> from arcweight import FailureFst, Fst
/// >>> fst = Fst("log")
/// >>> fst.add_states(2)
/// range(0, 2)
/// >>> failure = FailureFst(fst)
/// >>> failure.set_failure(1, 0)
/// >>> failure.failure_state(1), failure.failure_state(0), failure.semiring
/// (0, None, 'log')
#[pyclass(module = "arcweight", name = "FailureFst")]
#[derive(Debug)]
pub struct PyFailureFst {
    machine: FailureMachine,
}

impl PyFailureFst {
    fn check_state(&self, state: u32) -> PyResult<()> {
        let n = with_tagged!(&self.machine, FailureMachine, f => f.num_states());
        if (state as usize) < n {
            Ok(())
        } else {
            Err(StateError::new_err(format!(
                "state {state} does not exist (the machine has {n} states)"
            )))
        }
    }
}

#[pymethods]
impl PyFailureFst {
    #[new]
    fn new(fst: &PyFst) -> Self {
        let machine = crate::convert_tagged!(&fst.machine, Machine, FailureMachine, f => FailureFst::new(f.clone()));
        PyFailureFst { machine }
    }

    /// The semiring of the machine's weights, as its name.
    #[getter]
    fn semiring(&self) -> &'static str {
        self.machine.kind().name()
    }

    /// Sets the failure transition of ``state`` to ``failure_state``.
    ///
    /// Raises
    /// ------
    /// StateError
    ///     If either state does not exist.
    fn set_failure(&mut self, state: u32, failure_state: u32) -> PyResult<()> {
        self.check_state(state)?;
        self.check_state(failure_state)?;
        with_tagged!(&mut self.machine, FailureMachine, f => f.set_failure(state, failure_state));
        Ok(())
    }

    /// Returns the failure target of a state, or ``None`` when it has none.
    fn failure_state(&self, state: u32) -> PyResult<Option<u32>> {
        self.check_state(state)?;
        Ok(with_tagged!(&self.machine, FailureMachine, f => f.failure_state(state)))
    }

    /// The number of states.
    #[getter]
    fn num_states(&self) -> usize {
        with_tagged!(&self.machine, FailureMachine, f => f.num_states())
    }

    /// The number of arcs, summed over all states.
    #[getter]
    fn num_arcs(&self) -> usize {
        with_tagged!(&self.machine, FailureMachine, f => f.num_arcs_total())
    }

    /// The start state, or ``None``.
    #[getter]
    fn start(&self) -> Option<u32> {
        with_tagged!(&self.machine, FailureMachine, f => f.start())
    }

    /// Returns whether the machine has no states.
    fn is_empty(&self) -> bool {
        self.num_states() == 0
    }

    /// Returns whether a state is final.
    fn is_final(&self, state: u32) -> PyResult<bool> {
        self.check_state(state)?;
        Ok(with_tagged!(&self.machine, FailureMachine, f => f.is_final(state)))
    }

    /// Returns the final weight of a state; the semiring's zero if it is not final.
    fn final_weight<'py>(&self, py: Python<'py>, state: u32) -> PyResult<Bound<'py, PyAny>> {
        self.check_state(state)?;
        with_tagged!(&self.machine, FailureMachine, f => final_weight_typed(py, f, state))
    }

    /// Returns the arcs of a state.
    fn arcs<'py>(&self, py: Python<'py>, state: u32) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.check_state(state)?;
        with_tagged!(&self.machine, FailureMachine, f => arcs_typed(py, f, state))
    }

    /// Returns the number of arcs of a state.
    fn num_arcs_of(&self, state: u32) -> PyResult<usize> {
        self.check_state(state)?;
        Ok(with_tagged!(&self.machine, FailureMachine, f => f.num_arcs(state)))
    }

    /// Computes the machine's structural properties.
    fn properties(&self) -> PyFstProperties {
        with_tagged!(&self.machine, FailureMachine, f => PyFstProperties::of(f))
    }

    fn __repr__(&self) -> String {
        format!(
            "FailureFst(semiring={:?}, num_states={})",
            self.semiring(),
            self.num_states()
        )
    }
}
