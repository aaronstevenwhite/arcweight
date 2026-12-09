//! Encoding of arc labels and weights into single labels, and decoding back.

use arcweight::algorithms::EncodeTable;
use arcweight::prelude::*;
use pyo3::prelude::*;

use crate::errors::{SemiringError, to_py_err};
use crate::fst::PyFst;
use crate::machine::Machine;
use crate::tagged_enum;
use crate::weights::PyWeight;

/// KW-18: `ProbabilityWeight` implements neither `Hash` nor `Eq`, which the library's
/// encoding table requires.
fn no_probability() -> PyErr {
    SemiringError::new_err(
        "encode is not defined for the probability semiring: the library's ProbabilityWeight \
         is not hashable (KW-18)",
    )
}

tagged_enum!(
    /// An `EncodeTable` over one of the selectable semirings.
    TableValue,
    EncodeTable
);

/// The table of an :func:`encode` call: a bijection between ``(ilabel, olabel, weight)``
/// triples and labels. Label 0 decodes to epsilon with weight one.
#[pyclass(module = "arcweight", name = "EncodeTable")]
#[derive(Debug)]
pub struct PyEncodeTable {
    inner: TableValue,
    /// The encoded machine's tables, restored by :func:`decode` (OpenFst's rule).
    symbols: (
        Option<Py<crate::symbols::PySymbolTable>>,
        Option<Py<crate::symbols::PySymbolTable>>,
    ),
}

fn encode_one<W: PyWeight + std::hash::Hash + Eq>(
    t: &mut EncodeTable<W>,
    ilabel: u32,
    olabel: u32,
    weight: &Bound<'_, PyAny>,
) -> PyResult<u32> {
    Ok(t.encode(ilabel, olabel, W::from_py(weight)?))
}

fn decode_one<'py, W: PyWeight + std::hash::Hash + Eq>(
    py: Python<'py>,
    t: &EncodeTable<W>,
    label: u32,
) -> PyResult<Option<(u32, u32, Bound<'py, PyAny>)>> {
    match t.decode(label) {
        Some((i, o, w)) => Ok(Some((i, o, w.to_py(py)?))),
        None => Ok(None),
    }
}

#[pymethods]
impl PyEncodeTable {
    /// The semiring of the encoded weights, as its name.
    #[getter]
    fn semiring(&self) -> &'static str {
        self.inner.kind().name()
    }

    /// Returns the label of a triple, adding it to the table if it is new.
    fn encode(&mut self, ilabel: u32, olabel: u32, weight: &Bound<'_, PyAny>) -> PyResult<u32> {
        use TableValue as T;
        match &mut self.inner {
            T::Tropical(t) => encode_one(t, ilabel, olabel, weight),
            T::Log(t) => encode_one(t, ilabel, olabel, weight),
            T::Real(t) => encode_one(t, ilabel, olabel, weight),
            T::Boolean(t) => encode_one(t, ilabel, olabel, weight),
            T::Integer(t) => encode_one(t, ilabel, olabel, weight),
            T::Min(t) => encode_one(t, ilabel, olabel, weight),
            T::Max(t) => encode_one(t, ilabel, olabel, weight),
            T::Probability(_) => Err(no_probability()),
        }
    }

    /// Returns the ``(ilabel, olabel, weight)`` triple of a label, or ``None``.
    fn decode<'py>(
        &self,
        py: Python<'py>,
        label: u32,
    ) -> PyResult<Option<(u32, u32, Bound<'py, PyAny>)>> {
        use TableValue as T;
        match &self.inner {
            T::Tropical(t) => decode_one(py, t, label),
            T::Log(t) => decode_one(py, t, label),
            T::Real(t) => decode_one(py, t, label),
            T::Boolean(t) => decode_one(py, t, label),
            T::Integer(t) => decode_one(py, t, label),
            T::Min(t) => decode_one(py, t, label),
            T::Max(t) => decode_one(py, t, label),
            T::Probability(_) => Err(no_probability()),
        }
    }

    /// The number of triples in the table.
    fn size(&self) -> usize {
        use TableValue as T;
        match &self.inner {
            T::Tropical(t) => t.size(),
            T::Log(t) => t.size(),
            T::Real(t) => t.size(),
            T::Boolean(t) => t.size(),
            T::Integer(t) => t.size(),
            T::Min(t) => t.size(),
            T::Max(t) => t.size(),
            // never constructed: `encode` refuses probability machines
            T::Probability(_) => 0,
        }
    }

    fn __len__(&self) -> usize {
        self.size()
    }

    fn __repr__(&self) -> String {
        format!(
            "EncodeTable(semiring={:?}, size={})",
            self.semiring(),
            self.size()
        )
    }
}

/// Encodes every arc's ``(ilabel, olabel, weight)`` as one label.
///
/// The result is a tropical acceptor whose arc labels are the codes and whose arc weights
/// are one; final weights are encoded the same way. Encoding turns a weighted transducer
/// into an unweighted acceptor for algorithms that need one (for example minimization of a
/// transducer as an automaton).
///
/// Calls ``arcweight::algorithms::encode``.
///
/// Returns
/// -------
/// tuple of (Fst, EncodeTable)
///
/// Examples
/// --------
/// >>> from arcweight import Fst, decode, encode
/// >>> fst = Fst("log")
/// >>> s, t = fst.add_states(2)
/// >>> fst.start = s
/// >>> fst.add_arc(s, 1, 2, 0.5, t)
/// >>> fst.set_final(t)
/// >>> coded, table = encode(fst)
/// >>> table.decode(coded.arcs(0)[0].ilabel)
/// (1, 2, 0.5)
/// >>> decode(coded, table) == fst
/// True
#[pyfunction]
pub fn encode(py: Python<'_>, fst: &PyFst) -> PyResult<(PyFst, PyEncodeTable)> {
    use Machine as M;
    let m = &fst.machine;
    let r = py.detach(
        || -> Result<Option<(VectorFst<TropicalWeight>, TableValue)>> {
            Ok(Some(match m {
                M::Tropical(f) => {
                    let (e, t) = arcweight::algorithms::encode(f)?;
                    (e, TableValue::Tropical(t))
                }
                M::Log(f) => {
                    let (e, t) = arcweight::algorithms::encode(f)?;
                    (e, TableValue::Log(t))
                }
                M::Real(f) => {
                    let (e, t) = arcweight::algorithms::encode(f)?;
                    (e, TableValue::Real(t))
                }
                M::Boolean(f) => {
                    let (e, t) = arcweight::algorithms::encode(f)?;
                    (e, TableValue::Boolean(t))
                }
                M::Integer(f) => {
                    let (e, t) = arcweight::algorithms::encode(f)?;
                    (e, TableValue::Integer(t))
                }
                M::Min(f) => {
                    let (e, t) = arcweight::algorithms::encode(f)?;
                    (e, TableValue::Min(t))
                }
                M::Max(f) => {
                    let (e, t) = arcweight::algorithms::encode(f)?;
                    (e, TableValue::Max(t))
                }
                M::Probability(_) => return Ok(None),
            }))
        },
    );
    let (encoded, table) = r.map_err(to_py_err)?.ok_or_else(no_probability)?;
    Ok((
        PyFst::wrap(Machine::Tropical(encoded), None, None),
        PyEncodeTable {
            inner: table,
            symbols: (
                fst.input_symbols.as_ref().map(|t| t.clone_ref(py)),
                fst.output_symbols.as_ref().map(|t| t.clone_ref(py)),
            ),
        },
    ))
}

/// Decodes a machine produced by :func:`encode` with its table.
///
/// Calls ``arcweight::algorithms::decode``. The result has the table's semiring and the
/// symbol tables of the machine that was encoded (kept by the table), or those of ``fst``
/// where the table kept none.
///
/// Raises
/// ------
/// SemiringError
///     If ``fst`` is not tropical (encoded machines are).
#[pyfunction]
pub fn decode(py: Python<'_>, fst: &PyFst, table: &PyEncodeTable) -> PyResult<PyFst> {
    let Machine::Tropical(f) = &fst.machine else {
        return Err(SemiringError::new_err(
            "decode expects the tropical machine returned by encode",
        ));
    };
    let t = &table.inner;
    let machine = py
        .detach(|| -> Result<Machine> {
            Ok(match t {
                TableValue::Tropical(t) => Machine::Tropical(arcweight::algorithms::decode(f, t)?),
                TableValue::Log(t) => Machine::Log(arcweight::algorithms::decode(f, t)?),
                TableValue::Probability(_) => unreachable!("encode refuses probability machines"),
                TableValue::Real(t) => Machine::Real(arcweight::algorithms::decode(f, t)?),
                TableValue::Boolean(t) => Machine::Boolean(arcweight::algorithms::decode(f, t)?),
                TableValue::Integer(t) => Machine::Integer(arcweight::algorithms::decode(f, t)?),
                TableValue::Min(t) => Machine::Min(arcweight::algorithms::decode(f, t)?),
                TableValue::Max(t) => Machine::Max(arcweight::algorithms::decode(f, t)?),
            })
        })
        .map_err(to_py_err)?;
    // the tables the encoded machine had, kept by the table (OpenFst's rule); the encoded
    // machine's own tables where the table kept none
    let pick = |kept: &Option<Py<crate::symbols::PySymbolTable>>,
                own: &Option<Py<crate::symbols::PySymbolTable>>| {
        kept.as_ref().or(own.as_ref()).map(|t| t.clone_ref(py))
    };
    Ok(PyFst::wrap(
        machine,
        pick(&table.symbols.0, &fst.input_symbols),
        pick(&table.symbols.1, &fst.output_symbols),
    ))
}
