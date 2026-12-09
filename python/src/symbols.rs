//! The Python `SymbolTable`: a bijection between labels and strings for one tape.

use arcweight::utils::SymbolTable;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyTypeError};
use pyo3::prelude::*;

/// A bijection between labels (non-negative integers) and symbols (strings) for one
/// tape of a machine.
///
/// Label 0 is epsilon and is always bound to the symbol `"<eps>"`. Labels are assigned
/// densely in insertion order: the n-th distinct symbol added receives label n.
///
/// A table is shared by reference: a machine stores the table object it was given, and
/// algorithms pass the same object to their result. Adding a symbol to a table is visible
/// through every machine that holds it.
///
/// Parameters
/// ----------
/// symbols : iterable of str, optional
///     Symbols to add after epsilon, in order. A repeated symbol keeps its first label.
///
/// Examples
/// --------
/// >>> from arcweight import SymbolTable
/// >>> table = SymbolTable(["a", "b"])
/// >>> table.id("b"), table.symbol(1), len(table)
/// (2, 'a', 3)
#[pyclass(module = "arcweight", name = "SymbolTable")]
#[derive(Clone, Debug)]
pub struct PySymbolTable {
    pub(crate) inner: SymbolTable,
}

impl PySymbolTable {
    /// Returns the symbols in label order.
    pub(crate) fn symbol_list(&self) -> Vec<String> {
        self.inner.symbols().map(str::to_owned).collect()
    }
}

#[pymethods]
impl PySymbolTable {
    #[new]
    #[pyo3(signature = (symbols = None))]
    fn new(symbols: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut inner = SymbolTable::new();
        if let Some(symbols) = symbols {
            if symbols.is_instance_of::<pyo3::types::PyString>() {
                return Err(PyTypeError::new_err(
                    "symbols must be an iterable of str, not a single str",
                ));
            }
            for item in symbols.try_iter()? {
                inner.add_symbol(&item?.extract::<String>()?);
            }
        }
        Ok(PySymbolTable { inner })
    }

    /// Adds a symbol and returns its label.
    ///
    /// Parameters
    /// ----------
    /// symbol : str
    ///     The symbol to add.
    ///
    /// Returns
    /// -------
    /// int
    ///     The new label, or the existing label if the symbol is already present.
    ///
    /// Examples
    /// --------
    /// >>> from arcweight import SymbolTable
    /// >>> table = SymbolTable()
    /// >>> table.add("x"), table.add("x")
    /// (1, 1)
    fn add(&mut self, symbol: &str) -> u32 {
        self.inner.add_symbol(symbol)
    }

    /// Returns the label of a symbol.
    ///
    /// Raises
    /// ------
    /// KeyError
    ///     If the symbol is not in the table.
    fn id(&self, symbol: &str) -> PyResult<u32> {
        self.inner
            .find_id(symbol)
            .ok_or_else(|| PyKeyError::new_err(symbol.to_owned()))
    }

    /// Returns the symbol bound to a label.
    ///
    /// Raises
    /// ------
    /// IndexError
    ///     If no symbol has that label.
    fn symbol(&self, label: u32) -> PyResult<String> {
        self.inner
            .find(label)
            .map(str::to_owned)
            .ok_or_else(|| PyIndexError::new_err(format!("no symbol has label {label}")))
    }

    /// Returns the symbols in label order, epsilon first.
    fn symbols(&self) -> Vec<String> {
        self.symbol_list()
    }

    /// Returns the labels in increasing order, ``list(range(len(self)))``.
    fn keys(&self) -> Vec<u32> {
        self.inner.keys().collect()
    }

    /// Returns whether a label is bound.
    fn has_label(&self, label: u32) -> bool {
        self.inner.contains_key(label)
    }

    /// Removes every symbol except epsilon.
    ///
    /// Machines that hold the table see the change.
    fn clear(&mut self) {
        self.inner = SymbolTable::new();
    }

    /// Returns a new table with the same bindings.
    fn copy(&self) -> Self {
        self.clone()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __contains__(&self, symbol: &str) -> bool {
        self.inner.contains_symbol(symbol)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(match other.cast::<PySymbolTable>() {
            Ok(other) => self.symbol_list() == other.try_borrow()?.symbol_list(),
            Err(_) => false,
        })
    }

    fn __repr__(&self) -> String {
        let shown: Vec<String> = self.symbol_list().into_iter().skip(1).take(8).collect();
        let more = if self.inner.len() > 9 { ", ..." } else { "" };
        format!("SymbolTable({:?}{more})", shown)
    }
}

/// Checks that two tapes about to be identified (for example the output tape of the left
/// operand and the input tape of the right operand of a composition) carry compatible
/// symbol tables: both absent, one absent, or equal bindings.
pub fn check_compatible(
    op: &str,
    a: Option<&Py<PySymbolTable>>,
    b: Option<&Py<PySymbolTable>>,
    py: Python<'_>,
) -> PyResult<()> {
    if let (Some(a), Some(b)) = (a, b)
        && !a.is(b)
        && !arcweight::utils::symbols_compatible(
            Some(&a.try_borrow(py)?.inner),
            Some(&b.try_borrow(py)?.inner),
        )
    {
        return Err(crate::errors::IncompatibleSymbolsError::new_err(format!(
            "{op}: incompatible symbol tables: the tables of the identified tapes differ"
        )));
    }
    Ok(())
}

/// [`check_compatible`] when `check`; composition passes `check_symbols` here (its
/// ``check_symbols=False`` composes machines whose middle tables differ, as
/// ``ComposeOptions::check_symbols`` does in the core crate).
pub fn check_compatible_if(
    check: bool,
    op: &str,
    a: Option<&Py<PySymbolTable>>,
    b: Option<&Py<PySymbolTable>>,
    py: Python<'_>,
) -> PyResult<()> {
    if check {
        check_compatible(op, a, b, py)
    } else {
        Ok(())
    }
}

/// Snapshots of the tables behind `handles`, as `MachineArrays::symbols` holds them. A
/// Python [`PySymbolTable`] is mutable and shared by reference, so the Python handles are
/// the source of truth and these are copies made at the time of the call.
pub fn snapshot(
    py: Python<'_>,
    handles: &[Option<Py<PySymbolTable>>],
) -> PyResult<Vec<Option<SymbolTable>>> {
    handles
        .iter()
        .map(|h| {
            h.as_ref()
                .map(|t| t.try_borrow(py).map(|b| b.inner.clone()))
                .transpose()
        })
        .collect::<Result<_, _>>()
        .map_err(PyErr::from)
}

/// Clears every tape table of a core machine (see `PyFst::wrap`).
pub fn clear_tape_symbols<M: arcweight::utils::TapeSymbols>(machine: &mut M) {
    for tape in 0..machine.num_tapes() {
        // a tape below `num_tapes` is always accepted
        let _ = machine.set_tape_symbols(tape, None);
    }
}
