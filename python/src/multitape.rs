//! The Python `MultiTapeFst`: weighted machines with any number of tapes.

use arcweight::interchange::{ArrayWeight, MachineArrays, SCHEMA_VERSION};
use arcweight::multitape::{self, MultiTapeFst};
use arcweight::prelude::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::arrays::PyMachineArrays;
use crate::errors::{SemiringError, StateError, to_py_err};
use crate::fst::PyFst;
use crate::machine::Machine;
use crate::provenance::PyProvenanceArrays;
use crate::symbols::PySymbolTable;
use crate::weights::{PyWeight, SemiringKind, semiring_arg};
use crate::{convert_tagged, tagged_enum, with_tagged};

tagged_enum!(
    /// A `MultiTapeFst` over one of the selectable semirings.
    MultiMachine,
    MultiTapeFst
);

impl Clone for MultiMachine {
    fn clone(&self) -> Self {
        convert_tagged!(self, MultiMachine, MultiMachine, f => f.clone())
    }
}

/// A weighted machine with ``num_tapes`` tapes (the Rust
/// ``arcweight::multitape::MultiTapeFst``).
///
/// An arc carries one label per tape (0 is epsilon on that tape), a weight and a next
/// state. A two-tape machine is a transducer: :meth:`from_fst` and :meth:`to_fst` convert.
/// Tapes may each carry a :class:`SymbolTable` (``symbols``).
///
/// Parameters
/// ----------
/// num_tapes : int
/// semiring : Semiring or str, default "tropical"
/// symbols : sequence of SymbolTable or None, optional
///     One per tape.
///
/// Examples
/// --------
/// >>> from arcweight import MultiTapeFst
/// >>> m = MultiTapeFst(3)
/// >>> s, t = m.add_state(), m.add_state()
/// >>> m.start = s
/// >>> m.add_arc(s, [1, 2, 3], 0.5, t)
/// >>> m.set_final(t)
/// >>> m.arcs(s)
/// [((1, 2, 3), 0.5, 1)]
/// >>> m.select_tapes([2, 0]).arcs(0)
/// [((3, 1), 0.5, 1)]
#[pyclass(module = "arcweight", name = "MultiTapeFst")]
#[derive(Debug)]
pub struct PyMultiTapeFst {
    machine: MultiMachine,
    symbols: Vec<Option<Py<PySymbolTable>>>,
}

impl PyMultiTapeFst {
    fn check_state(&self, state: u32) -> PyResult<()> {
        let n = with_tagged!(&self.machine, MultiMachine, f => f.num_states());
        if (state as usize) < n {
            Ok(())
        } else {
            Err(StateError::new_err(format!(
                "state {state} does not exist (the machine has {n} states)"
            )))
        }
    }

    fn tapes(&self) -> usize {
        with_tagged!(&self.machine, MultiMachine, f => f.num_tapes())
    }

    fn with(
        &self,
        py: Python<'_>,
        machine: MultiMachine,
        symbols: Option<Vec<Option<Py<PySymbolTable>>>>,
    ) -> Self {
        let symbols = symbols.unwrap_or_else(|| {
            self.symbols
                .iter()
                .map(|t| t.as_ref().map(|t| t.clone_ref(py)))
                .collect()
        });
        PyMultiTapeFst { machine, symbols }
    }
}

fn new_multi(kind: SemiringKind, tapes: usize) -> MultiMachine {
    use SemiringKind as K;
    match kind {
        K::Tropical => MultiMachine::Tropical(MultiTapeFst::new(tapes)),
        K::Log => MultiMachine::Log(MultiTapeFst::new(tapes)),
        K::Probability => MultiMachine::Probability(MultiTapeFst::new(tapes)),
        K::Real => MultiMachine::Real(MultiTapeFst::new(tapes)),
        K::Boolean => MultiMachine::Boolean(MultiTapeFst::new(tapes)),
        K::Integer => MultiMachine::Integer(MultiTapeFst::new(tapes)),
        K::Min => MultiMachine::Min(MultiTapeFst::new(tapes)),
        K::Max => MultiMachine::Max(MultiTapeFst::new(tapes)),
    }
}

fn add_arc_typed<W: PyWeight>(
    f: &mut MultiTapeFst<W>,
    state: u32,
    labels: &[u32],
    weight: &Bound<'_, PyAny>,
    next: u32,
) -> PyResult<()> {
    f.add_arc(state, labels, W::from_py(weight)?, next)
        .map_err(to_py_err)
}

fn arcs_typed<'py, W: PyWeight>(
    py: Python<'py>,
    f: &MultiTapeFst<W>,
    state: u32,
) -> PyResult<Vec<Bound<'py, PyTuple>>> {
    f.arcs(state)
        .iter()
        .map(|a| {
            let labels = PyTuple::new(py, a.labels.iter().copied())?;
            PyTuple::new(
                py,
                [
                    labels.into_any(),
                    a.weight.to_py(py)?,
                    a.nextstate.into_pyobject(py)?.into_any(),
                ],
            )
        })
        .collect()
}

fn multi_final<'py, W: PyWeight>(
    py: Python<'py>,
    f: &MultiTapeFst<W>,
    state: u32,
) -> PyResult<Bound<'py, PyAny>> {
    match f.final_weight(state) {
        Some(w) => w.to_py(py),
        None => W::zero().to_py(py),
    }
}

fn set_final_typed<W: PyWeight>(
    f: &mut MultiTapeFst<W>,
    state: u32,
    w: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let w = match w {
        Some(w) => W::from_py(w)?,
        None => W::one(),
    };
    f.set_final(state, w);
    Ok(())
}

fn to_core<W: ArrayWeight>(f: &MultiTapeFst<W>) -> MachineArrays {
    let t = f.num_tapes();
    let n = f.num_states();
    let mut offsets = Vec::with_capacity(n + 1);
    let mut targets = Vec::new();
    let mut weights = Vec::new();
    let mut per_tape: Vec<Vec<i64>> = vec![Vec::new(); t];
    let mut finals = Vec::with_capacity(n);
    offsets.push(0);
    for q in 0..n as u32 {
        finals.push(
            f.final_weight(q)
                .map_or_else(|| W::zero().to_f64(), ArrayWeight::to_f64),
        );
        for a in f.arcs(q) {
            targets.push(i64::from(a.nextstate));
            weights.push(a.weight.to_f64());
            for (k, l) in a.labels.iter().enumerate() {
                per_tape[k].push(i64::from(*l));
            }
        }
        offsets.push(targets.len() as i64);
    }
    MachineArrays {
        schema_version: SCHEMA_VERSION,
        encoding: W::ENCODING,
        num_tapes: t,
        start: f.start().map_or(-1, i64::from),
        final_weights: finals,
        arc_offsets: offsets,
        arc_targets: targets,
        arc_labels: per_tape.concat(),
        arc_weights: weights,
        symbols: vec![None; t],
    }
}

fn from_core<W: ArrayWeight>(a: &MachineArrays) -> Result<MultiTapeFst<W>> {
    a.validate()?;
    if a.encoding != W::ENCODING {
        return Err(arcweight::Error::InvalidOperation(format!(
            "arrays hold {:?} weights; the target semiring stores {:?}",
            a.encoding,
            W::ENCODING
        )));
    }
    let mut m = MultiTapeFst::new(a.num_tapes);
    let n = a.num_states();
    for _ in 0..n {
        m.add_state();
    }
    let zero = W::zero();
    for q in 0..n {
        let w = W::from_f64(a.final_weights[q])?;
        if w != zero {
            m.set_final(q as u32, w);
        }
        for i in a.arc_offsets[q] as usize..a.arc_offsets[q + 1] as usize {
            let labels: Vec<u32> = (0..a.num_tapes)
                .map(|t| a.tape_labels(t)[i] as u32)
                .collect();
            m.add_arc(
                q as u32,
                &labels,
                W::from_f64(a.arc_weights[i])?,
                a.arc_targets[i] as u32,
            )?;
        }
    }
    if a.start >= 0 {
        m.set_start(a.start as u32);
    }
    Ok(m)
}

#[pymethods]
impl PyMultiTapeFst {
    #[new]
    #[pyo3(signature = (num_tapes, semiring = None, *, symbols = None))]
    fn new(
        num_tapes: usize,
        semiring: Option<&Bound<'_, PyAny>>,
        symbols: Option<Vec<Option<Py<PySymbolTable>>>>,
    ) -> PyResult<Self> {
        let kind = semiring.map_or(Ok(SemiringKind::Tropical), semiring_arg)?;
        let symbols = symbols.unwrap_or_else(|| (0..num_tapes).map(|_| None).collect());
        if symbols.len() != num_tapes {
            return Err(PyValueError::new_err(format!(
                "{} symbol tables for {num_tapes} tapes",
                symbols.len()
            )));
        }
        Ok(PyMultiTapeFst {
            machine: new_multi(kind, num_tapes),
            symbols,
        })
    }

    /// Converts a two-tape :class:`Fst` (tape 0 is its input tape, tape 1 its output tape).
    #[staticmethod]
    fn from_fst(py: Python<'_>, fst: &PyFst) -> Self {
        let machine =
            convert_tagged!(&fst.machine, Machine, MultiMachine, f => MultiTapeFst::from_fst(f));
        PyMultiTapeFst {
            machine,
            symbols: vec![
                fst.input_symbols.as_ref().map(|t| t.clone_ref(py)),
                fst.output_symbols.as_ref().map(|t| t.clone_ref(py)),
            ],
        }
    }

    /// Converts a machine of one or two tapes to an :class:`Fst` (one tape becomes an
    /// acceptor).
    ///
    /// Raises
    /// ------
    /// InvalidMachineError
    ///     If the machine has more than two tapes; select tapes first.
    fn to_fst(&self, py: Python<'_>) -> PyResult<PyFst> {
        let m = &self.machine;
        let machine = py
            .detach(|| -> Result<Machine> {
                Ok(convert_tagged!(m, MultiMachine, Machine, f => f.to_fst()?))
            })
            .map_err(to_py_err)?;
        let first = self
            .symbols
            .first()
            .and_then(|t| t.as_ref())
            .map(|t| t.clone_ref(py));
        let last = self
            .symbols
            .last()
            .and_then(|t| t.as_ref())
            .map(|t| t.clone_ref(py));
        Ok(PyFst::wrap(machine, first, last))
    }

    /// The semiring of the weights, as its name.
    #[getter]
    fn semiring(&self) -> &'static str {
        self.machine.kind().name()
    }

    /// The number of tapes.
    #[getter]
    fn num_tapes(&self) -> usize {
        self.tapes()
    }

    /// The number of states.
    #[getter]
    fn num_states(&self) -> usize {
        with_tagged!(&self.machine, MultiMachine, f => f.num_states())
    }

    /// The number of arcs.
    #[getter]
    fn num_arcs(&self) -> usize {
        with_tagged!(&self.machine, MultiMachine, f => f.num_arcs_total())
    }

    /// The symbol tables, one per tape.
    #[getter]
    fn symbols<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.symbols
                .iter()
                .map(|t| t.as_ref().map(|t| t.clone_ref(py))),
        )
    }

    /// The start state, or ``None``; assigning a state that does not exist raises
    /// :class:`StateError`.
    #[getter]
    fn get_start(&self) -> Option<u32> {
        with_tagged!(&self.machine, MultiMachine, f => f.start())
    }

    #[setter]
    fn set_start(&mut self, state: u32) -> PyResult<()> {
        self.check_state(state)?;
        with_tagged!(&mut self.machine, MultiMachine, f => f.set_start(state));
        Ok(())
    }

    /// Adds a state and returns its number.
    fn add_state(&mut self) -> u32 {
        with_tagged!(&mut self.machine, MultiMachine, f => f.add_state())
    }

    /// Makes a state final with ``weight`` (the semiring's one when omitted).
    #[pyo3(signature = (state, weight = None))]
    fn set_final(&mut self, state: u32, weight: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.check_state(state)?;
        with_tagged!(&mut self.machine, MultiMachine, f => set_final_typed(f, state, weight))
    }

    /// Returns the final weight of a state (the semiring's zero if it is not final).
    fn final_weight<'py>(&self, py: Python<'py>, state: u32) -> PyResult<Bound<'py, PyAny>> {
        self.check_state(state)?;
        with_tagged!(&self.machine, MultiMachine, f => multi_final(py, f, state))
    }

    /// Adds an arc with one label per tape.
    ///
    /// Raises
    /// ------
    /// StateError
    ///     If a state does not exist.
    /// InvalidMachineError
    ///     If ``labels`` does not have one label per tape.
    fn add_arc(
        &mut self,
        state: u32,
        labels: Vec<u32>,
        weight: &Bound<'_, PyAny>,
        nextstate: u32,
    ) -> PyResult<()> {
        self.check_state(state)?;
        self.check_state(nextstate)?;
        with_tagged!(&mut self.machine, MultiMachine, f => add_arc_typed(f, state, &labels, weight, nextstate))
    }

    /// Returns the arcs of a state as ``(labels, weight, nextstate)`` tuples.
    fn arcs<'py>(&self, py: Python<'py>, state: u32) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        self.check_state(state)?;
        with_tagged!(&self.machine, MultiMachine, f => arcs_typed(py, f, state))
    }

    /// Returns the machine restricted to the given tapes, in the given order.
    ///
    /// Raises
    /// ------
    /// InvalidMachineError
    ///     If a tape is out of range or repeated.
    fn select_tapes(&self, py: Python<'_>, tapes: Vec<usize>) -> PyResult<Self> {
        let m = &self.machine;
        let out = py
            .detach(|| -> Result<MultiMachine> {
                Ok(convert_tagged!(m, MultiMachine, MultiMachine, f => f.select_tapes(&tapes)?))
            })
            .map_err(to_py_err)?;
        let symbols = tapes
            .iter()
            .map(|&t| self.symbols[t].as_ref().map(|s| s.clone_ref(py)))
            .collect();
        Ok(self.with(py, out, Some(symbols)))
    }

    /// Exports the machine as :class:`MachineArrays` with ``num_tapes`` label rows.
    fn to_arrays(&self, py: Python<'_>) -> PyResult<PyMachineArrays> {
        let m = &self.machine;
        let core = py.detach(|| with_tagged!(m, MultiMachine, f => to_core(f)));
        PyMachineArrays::from_core(
            py,
            core,
            self.symbols
                .iter()
                .map(|t| t.as_ref().map(|t| t.clone_ref(py)))
                .collect(),
        )
    }

    /// Builds a machine from :class:`MachineArrays` with any number of tapes.
    #[staticmethod]
    fn from_arrays(py: Python<'_>, arrays: &PyMachineArrays) -> PyResult<Self> {
        let core = arrays.core(py)?;
        use SemiringKind as K;
        let machine = py
            .detach(|| -> Result<MultiMachine> {
                Ok(
                    match crate::arrays::kind_of(core.encoding).expect("validated") {
                        K::Tropical => MultiMachine::Tropical(from_core(core)?),
                        K::Log => MultiMachine::Log(from_core(core)?),
                        K::Probability => MultiMachine::Probability(from_core(core)?),
                        K::Real => MultiMachine::Real(from_core(core)?),
                        K::Boolean => MultiMachine::Boolean(from_core(core)?),
                        K::Integer => MultiMachine::Integer(from_core(core)?),
                        K::Min => MultiMachine::Min(from_core(core)?),
                        K::Max => MultiMachine::Max(from_core(core)?),
                    },
                )
            })
            .map_err(to_py_err)?;
        Ok(PyMultiTapeFst {
            machine,
            symbols: arrays.symbol_tables(py),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "MultiTapeFst(num_tapes={}, semiring={:?}, num_states={}, num_arcs={})",
            self.tapes(),
            self.semiring(),
            self.num_states(),
            self.num_arcs()
        )
    }
}

macro_rules! pair {
    ($a:expr, $b:expr, $op:literal, $x:ident, $y:ident => $body:expr) => {{
        use MultiMachine as M;
        match (&$a.machine, &$b.machine) {
            (M::Tropical($x), M::Tropical($y)) => {
                $body.map(|(m, p)| (M::Tropical(m), p)).map_err(to_py_err)
            }
            (M::Log($x), M::Log($y)) => $body.map(|(m, p)| (M::Log(m), p)).map_err(to_py_err),
            (M::Probability($x), M::Probability($y)) => $body
                .map(|(m, p)| (M::Probability(m), p))
                .map_err(to_py_err),
            (M::Real($x), M::Real($y)) => $body.map(|(m, p)| (M::Real(m), p)).map_err(to_py_err),
            (M::Boolean($x), M::Boolean($y)) => {
                $body.map(|(m, p)| (M::Boolean(m), p)).map_err(to_py_err)
            }
            (M::Integer($x), M::Integer($y)) => {
                $body.map(|(m, p)| (M::Integer(m), p)).map_err(to_py_err)
            }
            (M::Min($x), M::Min($y)) => $body.map(|(m, p)| (M::Min(m), p)).map_err(to_py_err),
            (M::Max($x), M::Max($y)) => $body.map(|(m, p)| (M::Max(m), p)).map_err(to_py_err),
            (x, y) => Err(SemiringError::new_err(format!(
                "{} needs operands over one semiring, got {} and {}",
                $op,
                x.kind().name(),
                y.kind().name()
            ))),
        }
    }};
}

/// Joins two multi-tape machines on one tape each: the result has the tapes of ``a``
/// followed by the tapes of ``b`` except ``b``'s joined tape, and accepts a tuple when
/// ``a`` and ``b`` accept its parts with equal strings on the joined tapes, with weight the
/// product. Epsilons on the joined tapes are handled exactly (as by an epsilon filter).
///
/// Returns
/// -------
/// tuple of (MultiTapeFst, ProvenanceArrays)
///
/// Notes
/// -----
/// Calls ``arcweight::multitape::join_with_provenance``. Provenance arc indices refer to
/// the arcs of ``a`` and ``b`` in their :meth:`MultiTapeFst.to_arrays` order.
#[pyfunction]
pub fn join(
    py: Python<'_>,
    a: &PyMultiTapeFst,
    tape_a: usize,
    b: &PyMultiTapeFst,
    tape_b: usize,
) -> PyResult<(PyMultiTapeFst, PyProvenanceArrays)> {
    let r: PyResult<(MultiMachine, arcweight::algorithms::compose::Provenance)> = py.detach(
        || pair!(a, b, "join", x, y => multitape::join_with_provenance(x, tape_a, y, tape_b)),
    );
    let (machine, prov) = r?;
    let offsets = |m: &MultiMachine| -> Vec<i64> {
        with_tagged!(m, MultiMachine, f => {
            let mut o = vec![0i64];
            for q in 0..f.num_states() as u32 {
                o.push(o.last().copied().unwrap_or(0) + f.arcs(q).len() as i64);
            }
            o
        })
    };
    let (oa, ob) = (offsets(&a.machine), offsets(&b.machine));
    let arrays = prov.to_arrays(&[&oa, &ob]).map_err(to_py_err)?;
    let mut symbols: Vec<Option<Py<PySymbolTable>>> = a
        .symbols
        .iter()
        .map(|t| t.as_ref().map(|t| t.clone_ref(py)))
        .collect();
    symbols.extend(
        b.symbols
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != tape_b)
            .map(|(_, t)| t.as_ref().map(|t| t.clone_ref(py))),
    );
    let tapes = with_tagged!(&machine, MultiMachine, f => f.num_tapes());
    symbols.resize_with(tapes, || None);
    Ok((
        PyMultiTapeFst { machine, symbols },
        PyProvenanceArrays::from_core_pub(py, arrays)?,
    ))
}

/// Returns the auto-intersection of tapes ``tape_a`` and ``tape_b``: the tuples whose two
/// tapes carry equal strings, with tape ``tape_b`` removed.
///
/// Auto-intersection is not rational in general (Kempe, Champarnaud and Eisner 2004);
/// this form is exact when the delay between the two tapes on every reachable path is at
/// most ``max_delay``, and refuses the machine otherwise.
///
/// Raises
/// ------
/// InvalidMachineError
///     If a tape is out of range, the tapes are equal, or a reachable delay exceeds
///     ``max_delay``.
#[pyfunction]
pub fn auto_intersect(
    py: Python<'_>,
    m: &PyMultiTapeFst,
    tape_a: usize,
    tape_b: usize,
    max_delay: usize,
) -> PyResult<PyMultiTapeFst> {
    let inner = &m.machine;
    let out = py
        .detach(|| -> Result<MultiMachine> { Ok(convert_tagged!(inner, MultiMachine, MultiMachine, f => multitape::auto_intersect(f, tape_a, tape_b, max_delay)?)) })
        .map_err(to_py_err)?;
    let symbols = m
        .symbols
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != tape_b)
        .map(|(_, t)| t.as_ref().map(|t| t.clone_ref(py)))
        .collect();
    Ok(PyMultiTapeFst {
        machine: out,
        symbols,
    })
}

/// Joins two multi-tape machines on several tape pairs, within a delay bound (see
/// :func:`auto_intersect` for why a bound is needed).
///
/// Parameters
/// ----------
/// a, b : MultiTapeFst
/// pairs : sequence of (int, int)
///     ``(tape of a, tape of b)`` pairs to identify.
/// max_delay : int
#[pyfunction]
pub fn join_on(
    py: Python<'_>,
    a: &PyMultiTapeFst,
    b: &PyMultiTapeFst,
    pairs: Vec<(usize, usize)>,
    max_delay: usize,
) -> PyResult<PyMultiTapeFst> {
    let r: PyResult<(MultiMachine, ())> =
        py.detach(|| pair!(a, b, "join_on", x, y => multitape::join_on(x, y, &pairs, max_delay).map(|m| (m, ()))));
    let (machine, ()) = r?;
    let tapes = with_tagged!(&machine, MultiMachine, f => f.num_tapes());
    Ok(PyMultiTapeFst {
        machine,
        symbols: (0..tapes).map(|_| None).collect(),
    })
}
