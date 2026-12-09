//! File readers and writers of the Python module.
//!
//! Every format the library reads and writes is exposed. The GIL is released while a file
//! is read or written. A format that is only defined for some semirings refuses the others
//! with `SemiringError`.
//!
//! | format | Python functions | semirings |
//! |---|---|---|
//! | AT&T/OpenFst text | `read_text`, `write_text` | read: tropical, probability, real, boolean, integer; write: all |
//! | OpenFst binary (`vector`, `tropical` arcs) | `read_openfst`, `write_openfst` | tropical |
//! | ArcWeight binary (serde) | `read_binary`, `write_binary` | all |
//! | rkyv archive | `read_rkyv`, `write_rkyv` | tropical, log |
//! | FAR archive | `read_far`, `write_far` | tropical |

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::PathBuf;

use arcweight::io as aio;
use arcweight::prelude::*;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::{SemiringError, to_py_err};
use crate::fst::{PyFst, expect_kind};
use crate::machine::Machine;
use crate::symbols::PySymbolTable;
use crate::weights::{SemiringKind, semiring_arg};
use crate::with_machine;

fn kind_or_tropical(semiring: Option<&Bound<'_, PyAny>>) -> PyResult<SemiringKind> {
    semiring.map_or(Ok(SemiringKind::Tropical), semiring_arg)
}

fn unsupported(op: &str, kind: SemiringKind) -> PyErr {
    SemiringError::new_err(format!(
        "{op} does not support the {} semiring",
        kind.name()
    ))
}

fn io_err(e: std::io::Error) -> PyErr {
    PyErr::from(e)
}

/// Reads a machine in the AT&T text format.
///
/// Each line is ``src dst ilabel olabel [weight]`` for an arc or ``state [weight]`` for a
/// final state; the first arc's source is the start state. With symbol tables, labels
/// are symbols and are mapped through the tables.
///
/// Parameters
/// ----------
/// path : str or os.PathLike
/// semiring : Semiring or str, default "tropical"
/// input_symbols, output_symbols : SymbolTable, optional
///     Tables for symbolic labels; attached to the result.
///
/// Raises
/// ------
/// SemiringError
///     For log, min and max: the library has no text parser for their weights (KW-8).
/// FormatError
///     If a line cannot be parsed.
/// OSError
///     If the file cannot be read.
#[pyfunction]
#[pyo3(signature = (path, semiring = None, *, input_symbols = None, output_symbols = None))]
pub fn read_text(
    py: Python<'_>,
    path: PathBuf,
    semiring: Option<&Bound<'_, PyAny>>,
    input_symbols: Option<Py<PySymbolTable>>,
    output_symbols: Option<Py<PySymbolTable>>,
) -> PyResult<PyFst> {
    let kind = kind_or_tropical(semiring)?;
    let isyms = input_symbols
        .as_ref()
        .map(|t| t.try_borrow(py).map(|b| b.inner.clone()))
        .transpose()?;
    let osyms = output_symbols
        .as_ref()
        .map(|t| t.try_borrow(py).map(|b| b.inner.clone()))
        .transpose()?;
    let machine = py.detach(|| -> PyResult<Machine> {
        let mut r = BufReader::new(File::open(&path).map_err(io_err)?);
        let (i, o) = (isyms.as_ref(), osyms.as_ref());
        Ok(match kind {
            SemiringKind::Tropical => {
                Machine::Tropical(aio::read_text(&mut r, i, o).map_err(to_py_err)?)
            }
            SemiringKind::Probability => {
                Machine::Probability(aio::read_text(&mut r, i, o).map_err(to_py_err)?)
            }
            SemiringKind::Real => Machine::Real(aio::read_text(&mut r, i, o).map_err(to_py_err)?),
            SemiringKind::Boolean => {
                Machine::Boolean(aio::read_text(&mut r, i, o).map_err(to_py_err)?)
            }
            SemiringKind::Integer => {
                Machine::Integer(aio::read_text(&mut r, i, o).map_err(to_py_err)?)
            }
            other => return Err(unsupported("read_text", other)),
        })
    })?;
    Ok(PyFst::wrap(machine, input_symbols, output_symbols))
}

/// Writes a machine in the AT&T text format, using the machine's symbol tables for labels
/// when they are set.
///
/// Raises
/// ------
/// OSError
///     If the file cannot be written.
#[pyfunction]
pub fn write_text(py: Python<'_>, fst: &PyFst, path: PathBuf) -> PyResult<()> {
    let isyms = fst
        .input_symbols
        .as_ref()
        .map(|t| t.try_borrow(py).map(|b| b.inner.clone()))
        .transpose()?;
    let osyms = fst
        .output_symbols
        .as_ref()
        .map(|t| t.try_borrow(py).map(|b| b.inner.clone()))
        .transpose()?;
    let machine = &fst.machine;
    py.detach(|| -> PyResult<()> {
        let mut w = BufWriter::new(File::create(&path).map_err(io_err)?);
        with_machine!(machine, f => aio::write_text(f, &mut w, isyms.as_ref(), osyms.as_ref()))
            .map_err(to_py_err)?;
        w.flush().map_err(io_err)
    })
}

/// Reads an OpenFst binary file (``vector`` or ``const`` machine type) with its symbol
/// tables.
///
/// ``standard`` arcs give a tropical machine, ``log`` and ``log64`` arcs a log machine.
/// Files written with OpenFst's ``--fst_align`` (aligned ``vector`` and ``const``) are read
/// too.
/// The files are OpenFst's own format: files written by OpenFst read here, and files
/// written by :func:`write_openfst` read in OpenFst.
///
/// Raises
/// ------
/// FormatError
///     If the file is not a supported OpenFst binary.
#[pyfunction]
pub fn read_openfst(py: Python<'_>, path: PathBuf) -> PyResult<PyFst> {
    use arcweight::utils::SymbolTable;
    type Read<W> = (VectorFst<W>, Option<SymbolTable>, Option<SymbolTable>);
    let bytes = py.detach(|| std::fs::read(&path).map_err(io_err))?;
    let (machine, isyms, osyms) = py
        .detach(
            || -> arcweight::Result<(Machine, Option<SymbolTable>, Option<SymbolTable>)> {
                match aio::read_openfst_with_symbols::<TropicalWeight, _, _>(&mut &bytes[..]) {
                    Ok((f, i, o)) => Ok((Machine::Tropical(f), i, o)),
                    Err(first) => {
                        let log: arcweight::Result<Read<LogWeight>> =
                            aio::read_openfst_with_symbols(&mut &bytes[..]);
                        match log {
                            Ok((f, i, o)) => Ok((Machine::Log(f), i, o)),
                            Err(_) => Err(first),
                        }
                    }
                }
            },
        )
        .map_err(to_py_err)?;
    let wrap = |t: Option<SymbolTable>| -> PyResult<Option<Py<PySymbolTable>>> {
        t.map(|inner| Py::new(py, PySymbolTable { inner }))
            .transpose()
    };
    Ok(PyFst::wrap(machine, wrap(isyms)?, wrap(osyms)?))
}

/// Writes a tropical (``standard`` arcs) or log (``log64`` arcs) machine, with its symbol
/// tables, as an OpenFst binary file.
///
/// Raises
/// ------
/// SemiringError
///     If the machine is neither tropical nor log.
#[pyfunction]
pub fn write_openfst(py: Python<'_>, fst: &PyFst, path: PathBuf) -> PyResult<()> {
    let isyms = fst
        .input_symbols
        .as_ref()
        .map(|t| t.try_borrow(py).map(|b| b.inner.clone()))
        .transpose()?;
    let osyms = fst
        .output_symbols
        .as_ref()
        .map(|t| t.try_borrow(py).map(|b| b.inner.clone()))
        .transpose()?;
    let machine = &fst.machine;
    if !matches!(machine, Machine::Tropical(_) | Machine::Log(_)) {
        return Err(SemiringError::new_err(format!(
            "write_openfst is not defined for the {} semiring: OpenFst files hold tropical or log arcs",
            machine.kind().name()
        )));
    }
    py.detach(|| -> PyResult<()> {
        let mut w = BufWriter::new(File::create(&path).map_err(io_err)?);
        match machine {
            Machine::Tropical(f) => {
                aio::write_openfst_with_symbols(f, isyms.as_ref(), osyms.as_ref(), &mut w)
            }
            Machine::Log(f) => {
                aio::write_openfst_with_symbols(f, isyms.as_ref(), osyms.as_ref(), &mut w)
            }
            _ => unreachable!("checked above"),
        }
        .map_err(to_py_err)?;
        w.flush().map_err(io_err)
    })
}

/// Reads an OpenFst FAR archive (``sttable`` or ``stlist``, told apart by their magic
/// numbers) into a ``dict`` from key to machine, in archive order (increasing key order for
/// ``sttable``).
///
/// Entries are OpenFst ``vector`` or ``const`` machines, aligned or not (OpenFst's
/// ``--fst_align``); ``standard`` arcs give tropical
/// machines, ``log`` and ``log64`` arcs log machines (one arc type per archive, as OpenFst
/// writes them). Symbol tables stored in the entries are not read. This is OpenFst's
/// container (``farcreate``, pynini's ``Far``); :func:`read_far` reads ArcWeight's own
/// archive layout.
///
/// Raises
/// ------
/// FormatError
///     If the file is not an OpenFst FAR archive, is truncated, holds unsorted
///     ``sttable`` keys, or an entry is not a machine of a supported arc type.
#[pyfunction]
pub fn read_openfst_far<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let bytes = py.detach(|| std::fs::read(&path).map_err(io_err))?;
    let entries = py
        .detach(|| -> arcweight::Result<Vec<(String, Machine)>> {
            match aio::read_openfst_far::<TropicalWeight, VectorFst<_>>(&bytes) {
                Ok(v) => Ok(v
                    .into_iter()
                    .map(|(k, f)| (k, Machine::Tropical(f)))
                    .collect()),
                Err(first) => match aio::read_openfst_far::<LogWeight, VectorFst<_>>(&bytes) {
                    Ok(v) => Ok(v.into_iter().map(|(k, f)| (k, Machine::Log(f))).collect()),
                    Err(_) => Err(first),
                },
            }
        })
        .map_err(to_py_err)?;
    let dict = PyDict::new(py);
    for (key, machine) in entries {
        dict.set_item(key, PyFst::wrap(machine, None, None))?;
    }
    Ok(dict)
}

/// Writes tropical (``standard`` arcs) or log (``log64`` arcs) machines as an OpenFst FAR
/// archive that OpenFst and pynini read.
///
/// Parameters
/// ----------
/// path : str or os.PathLike
/// machines : Mapping[str, Fst]
///     Non-empty keys; all machines tropical or all log. For ``sttable`` the entries are
///     written in increasing key order (the layout requires it); for ``stlist`` in the
///     mapping's order.
/// far_type : {"sttable", "stlist"}, default "sttable"
///     OpenFst's two archive layouts (``sttable`` is OpenFst's default).
///
/// Raises
/// ------
/// SemiringError
///     If a machine is neither tropical nor log, or the machines mix the two.
/// InvalidMachineError
///     If a key is empty.
/// ValueError
///     If ``far_type`` is not ``"sttable"`` or ``"stlist"``.
#[pyfunction]
#[pyo3(signature = (path, machines, *, far_type = "sttable"))]
pub fn write_openfst_far(
    py: Python<'_>,
    path: PathBuf,
    machines: &Bound<'_, PyDict>,
    far_type: &str,
) -> PyResult<()> {
    use arcweight::io::OpenFstFarType;
    let far_type = match far_type {
        "sttable" => OpenFstFarType::STTable,
        "stlist" => OpenFstFarType::STList,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown OpenFst FAR type {other:?} (\"sttable\" or \"stlist\")"
            )));
        }
    };
    let mut entries: Vec<(String, Machine)> = Vec::with_capacity(machines.len());
    for (key, value) in machines.iter() {
        let key: String = key.extract()?;
        let fst = value.cast::<PyFst>()?.try_borrow()?;
        if !matches!(fst.machine, Machine::Tropical(_) | Machine::Log(_)) {
            return Err(SemiringError::new_err(format!(
                "write_openfst_far is not defined for the {} semiring: OpenFst archives hold \
                 tropical or log arcs",
                fst.machine.kind().name()
            )));
        }
        if let Some((_, first)) = entries.first()
            && first.kind() != fst.machine.kind()
        {
            return Err(SemiringError::new_err(format!(
                "write_openfst_far needs machines over one semiring, got {} and {}",
                first.kind().name(),
                fst.machine.kind().name()
            )));
        }
        entries.push((key, fst.machine.clone()));
    }
    if far_type == OpenFstFarType::STTable {
        entries.sort_by(|a, b| a.0.cmp(&b.0));
    }
    py.detach(|| -> PyResult<()> {
        let mut w = BufWriter::new(File::create(&path).map_err(io_err)?);
        macro_rules! write_as {
            ($v:ident) => {{
                let typed: Vec<(&str, &VectorFst<_>)> = entries
                    .iter()
                    .map(|(k, m)| match m {
                        Machine::$v(f) => (k.as_str(), f),
                        _ => unreachable!("checked above"),
                    })
                    .collect();
                aio::write_openfst_far(&typed, far_type, &mut w)
            }};
        }
        match entries.first().map(|(_, m)| m.kind()) {
            Some(SemiringKind::Log) => write_as!(Log),
            _ => write_as!(Tropical),
        }
        .map_err(to_py_err)?;
        w.flush().map_err(io_err)
    })
}

/// Reads a machine in ArcWeight's serde binary format.
///
/// The file does not record the semiring; ``semiring`` must name the one it was written
/// with.
#[pyfunction]
#[pyo3(signature = (path, semiring = None))]
pub fn read_binary(
    py: Python<'_>,
    path: PathBuf,
    semiring: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyFst> {
    let kind = kind_or_tropical(semiring)?;
    let machine = py.detach(|| -> PyResult<Machine> {
        let mut r = BufReader::new(File::open(&path).map_err(io_err)?);
        let m = match kind {
            SemiringKind::Tropical => aio::read_binary(&mut r).map(Machine::Tropical),
            SemiringKind::Log => aio::read_binary(&mut r).map(Machine::Log),
            SemiringKind::Probability => aio::read_binary(&mut r).map(Machine::Probability),
            SemiringKind::Real => aio::read_binary(&mut r).map(Machine::Real),
            SemiringKind::Boolean => aio::read_binary(&mut r).map(Machine::Boolean),
            SemiringKind::Integer => aio::read_binary(&mut r).map(Machine::Integer),
            SemiringKind::Min => aio::read_binary(&mut r).map(Machine::Min),
            SemiringKind::Max => aio::read_binary(&mut r).map(Machine::Max),
        };
        m.map_err(to_py_err)
    })?;
    Ok(PyFst::wrap(machine, None, None))
}

/// Writes a machine in ArcWeight's serde binary format.
#[pyfunction]
pub fn write_binary(py: Python<'_>, fst: &PyFst, path: PathBuf) -> PyResult<()> {
    let machine = &fst.machine;
    py.detach(|| -> PyResult<()> {
        let mut w = BufWriter::new(File::create(&path).map_err(io_err)?);
        with_machine!(machine, f => aio::write_binary(f, &mut w)).map_err(to_py_err)?;
        w.flush().map_err(io_err)
    })
}

/// Reads an rkyv archive written by :func:`write_rkyv`.
///
/// Parameters
/// ----------
/// path : str or os.PathLike
/// semiring : {"tropical", "log"}, default "tropical"
#[pyfunction]
#[pyo3(signature = (path, semiring = None))]
pub fn read_rkyv(
    py: Python<'_>,
    path: PathBuf,
    semiring: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyFst> {
    let kind = kind_or_tropical(semiring)?;
    let machine = py.detach(|| -> PyResult<Machine> {
        match kind {
            SemiringKind::Tropical => {
                aio::rkyv_format::read_tropical_rkyv(&path).map(Machine::Tropical)
            }
            SemiringKind::Log => aio::rkyv_format::read_log_rkyv(&path).map(Machine::Log),
            other => return Err(unsupported("read_rkyv", other)),
        }
        .map_err(to_py_err)
    })?;
    Ok(PyFst::wrap(machine, None, None))
}

/// Writes a tropical or log machine as an rkyv archive.
#[pyfunction]
pub fn write_rkyv(py: Python<'_>, fst: &PyFst, path: PathBuf) -> PyResult<()> {
    let machine = &fst.machine;
    py.detach(|| match machine {
        Machine::Tropical(f) => aio::rkyv_format::write_tropical_rkyv(f, &path).map_err(to_py_err),
        Machine::Log(f) => aio::rkyv_format::write_log_rkyv(f, &path).map_err(to_py_err),
        other => Err(unsupported("write_rkyv", other.kind())),
    })
}

/// Reads every machine of a FAR archive into a ``dict`` from key to tropical machine, with
/// keys in sorted order.
#[pyfunction]
pub fn read_far<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let entries = py.detach(|| -> PyResult<Vec<(String, VectorFst<TropicalWeight>)>> {
        let mut reader = aio::open_far(&path).map_err(to_py_err)?;
        // the library lists keys in hash-map order; sort them so the result is
        // deterministic (OpenFst FAR archives store keys in sorted order)
        let mut keys: Vec<String> = reader.list().into_iter().cloned().collect();
        keys.sort();
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            let fst = reader.read(&key).map_err(to_py_err)?.ok_or_else(|| {
                crate::errors::FormatError::new_err(format!(
                    "FAR entry {key:?} is listed but missing"
                ))
            })?;
            out.push((key, fst));
        }
        Ok(out)
    })?;
    let dict = PyDict::new(py);
    for (key, fst) in entries {
        dict.set_item(key, PyFst::wrap(Machine::Tropical(fst), None, None))?;
    }
    Ok(dict)
}

/// Writes tropical machines to a FAR archive.
///
/// Parameters
/// ----------
/// path : str or os.PathLike
/// machines : Mapping[str, Fst]
///
/// Raises
/// ------
/// SemiringError
///     If a machine is not tropical.
#[pyfunction]
pub fn write_far(py: Python<'_>, path: PathBuf, machines: &Bound<'_, PyDict>) -> PyResult<()> {
    let mut entries = Vec::with_capacity(machines.len());
    for (key, value) in machines.iter() {
        let key: String = key.extract()?;
        let fst = value.cast::<PyFst>()?.try_borrow()?;
        expect_kind(&fst, SemiringKind::Tropical, "write_far")?;
        let Machine::Tropical(f) = &fst.machine else {
            unreachable!()
        };
        entries.push((key, f.clone()));
    }
    py.detach(|| -> PyResult<()> {
        let mut writer = aio::create_far(&path).map_err(to_py_err)?;
        for (key, f) in &entries {
            writer.add(key, f).map_err(to_py_err)?;
        }
        writer.finish().map_err(to_py_err)
    })
}

/// Returns the rkyv archive of a tropical or log machine as ``bytes``.
#[pyfunction]
pub fn serialize_rkyv<'py>(
    py: Python<'py>,
    fst: &PyFst,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let machine = &fst.machine;
    let bytes = py.detach(|| match machine {
        Machine::Tropical(f) => aio::rkyv_format::serialize_tropical_fst(f).map_err(to_py_err),
        Machine::Log(f) => aio::rkyv_format::serialize_log_fst(f).map_err(to_py_err),
        other => Err(unsupported("serialize_rkyv", other.kind())),
    })?;
    Ok(pyo3::types::PyBytes::new(py, &bytes))
}

/// Builds a machine from the rkyv archive ``data`` written by :func:`serialize_rkyv`.
///
/// Parameters
/// ----------
/// data : bytes
/// semiring : {"tropical", "log"}, default "tropical"
#[pyfunction]
#[pyo3(signature = (data, semiring = None))]
pub fn deserialize_rkyv(
    py: Python<'_>,
    data: &[u8],
    semiring: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyFst> {
    let kind = kind_or_tropical(semiring)?;
    let machine = py.detach(|| -> PyResult<Machine> {
        match kind {
            SemiringKind::Tropical => {
                aio::rkyv_format::deserialize_tropical_fst(data).map(Machine::Tropical)
            }
            SemiringKind::Log => aio::rkyv_format::deserialize_log_fst(data).map(Machine::Log),
            other => return Err(unsupported("deserialize_rkyv", other)),
        }
        .map_err(to_py_err)
    })?;
    Ok(PyFst::wrap(machine, None, None))
}

type FileFarReader = aio::FarReader<BufReader<File>>;
type FileFarWriter = aio::FarWriter<BufWriter<File>>;

/// A reader of a FAR archive that reads entries by key on demand (tropical machines).
///
/// Obtained from :func:`open_far`. Use :func:`read_far` to read every entry at once.
#[pyclass(module = "arcweight", name = "FarReader")]
pub struct PyFarReader {
    inner: FileFarReader,
}

impl std::fmt::Debug for PyFarReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FarReader")
    }
}

#[pymethods]
impl PyFarReader {
    /// Returns the keys of the archive in sorted order.
    fn list(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.inner.list().into_iter().cloned().collect();
        keys.sort();
        keys
    }

    /// Reads the machine stored under ``key``, or returns ``None`` if there is none.
    fn read(&mut self, py: Python<'_>, key: &str) -> PyResult<Option<PyFst>> {
        let inner = &mut self.inner;
        let fst = py.detach(|| inner.read(key)).map_err(to_py_err)?;
        Ok(fst.map(|f| PyFst::wrap(Machine::Tropical(f), None, None)))
    }

    fn __len__(&self) -> usize {
        self.inner.list().len()
    }

    fn __repr__(&self) -> String {
        format!("FarReader({} entries)", self.inner.list().len())
    }
}

/// A writer of a FAR archive (tropical machines). Obtained from :func:`create_far`;
/// entries are added with :meth:`add` and the archive is written by :meth:`finish`.
#[pyclass(module = "arcweight", name = "FarWriter")]
pub struct PyFarWriter {
    inner: Option<FileFarWriter>,
}

impl std::fmt::Debug for PyFarWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FarWriter")
    }
}

#[pymethods]
impl PyFarWriter {
    /// Adds a tropical machine under ``key``.
    ///
    /// Raises
    /// ------
    /// SemiringError
    ///     If the machine is not tropical.
    /// ValueError
    ///     If the archive was already finished.
    fn add(&mut self, key: &str, fst: &PyFst) -> PyResult<()> {
        expect_kind(fst, SemiringKind::Tropical, "FarWriter.add")?;
        let Machine::Tropical(f) = &fst.machine else {
            unreachable!()
        };
        let writer = self
            .inner
            .as_mut()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("the archive is finished"))?;
        writer.add(key, f).map_err(to_py_err)
    }

    /// Writes the archive. Further calls to :meth:`add` raise ``ValueError``.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        let writer = self
            .inner
            .take()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("the archive is finished"))?;
        py.detach(|| writer.finish()).map_err(to_py_err)
    }

    fn __repr__(&self) -> String {
        format!("FarWriter(finished={})", self.inner.is_none())
    }
}

/// Opens a FAR archive for reading by key.
#[pyfunction]
pub fn open_far(py: Python<'_>, path: PathBuf) -> PyResult<PyFarReader> {
    let inner = py.detach(|| aio::open_far(&path)).map_err(to_py_err)?;
    Ok(PyFarReader { inner })
}

/// Creates a FAR archive for writing.
#[pyfunction]
pub fn create_far(py: Python<'_>, path: PathBuf) -> PyResult<PyFarWriter> {
    let inner = py.detach(|| aio::create_far(&path)).map_err(to_py_err)?;
    Ok(PyFarWriter { inner: Some(inner) })
}
