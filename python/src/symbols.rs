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

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.cast::<PySymbolTable>() {
            Ok(other) => self.symbol_list() == other.borrow().symbol_list(),
            Err(_) => false,
        }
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
    if let (Some(a), Some(b)) = (a, b) {
        if !a.is(b) && a.borrow(py).symbol_list() != b.borrow(py).symbol_list() {
            return Err(crate::errors::SymbolTableError::new_err(format!(
                "{op}: the symbol tables of the identified tapes differ"
            )));
        }
    }
    Ok(())
}

/// The tables behind `handles`, one per tape, as the core crate stores them on a machine
/// (`arcweight::utils::TapeSymbols`) and in its arrays. A Python [`PySymbolTable`] is
/// shared by reference and mutable, so the Python handles stay the API's tables and the
/// source of truth; these are snapshots of them.
pub fn core_tables(
    py: Python<'_>,
    handles: &[Option<Py<PySymbolTable>>],
) -> Vec<Option<std::sync::Arc<SymbolTable>>> {
    handles
        .iter()
        .map(|h| {
            h.as_ref()
                .map(|t| std::sync::Arc::new(t.borrow(py).inner.clone()))
        })
        .collect()
}

/// Snapshots of the tables behind `handles`, as `MachineArrays::symbols` holds them.
pub fn snapshot(py: Python<'_>, handles: &[Option<Py<PySymbolTable>>]) -> Vec<Option<SymbolTable>> {
    handles
        .iter()
        .map(|h| h.as_ref().map(|t| t.borrow(py).inner.clone()))
        .collect()
}

/// Sets every tape table of `machine` from `handles`, so the core crate's functions that
/// read a machine's tables (`interchange::to_arrays_with_symbols`, the OpenFst writer's
/// table-carrying form, `MultiTapeFst::select_tapes`) see the Python tables.
pub fn set_tape_symbols<M: arcweight::utils::TapeSymbols>(
    py: Python<'_>,
    machine: &mut M,
    handles: &[Option<Py<PySymbolTable>>],
) -> PyResult<()> {
    for (tape, table) in core_tables(py, handles).into_iter().enumerate() {
        machine
            .set_tape_symbols(tape, table)
            .map_err(crate::errors::to_py_err)?;
    }
    Ok(())
}
