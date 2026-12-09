//! The Python `SymbolTable`: a bijection between labels and strings for one tape.
//!
//! A Python table holds a snapshot, an `Arc<SymbolTable>`, and changes it copy-on-write
//! (`Arc::make_mut`): attaching a table to a machine stores the snapshot on the core
//! machine (`TapeSymbols`), so a later change to the Python table copies it and leaves the
//! machine's table as it was attached, as OpenFst's `SetInputSymbols` does. The core crate
//! checks and propagates the tables. Python identity is kept by a registry from snapshots
//! to the Python object holding each one: reading a machine's table returns that object
//! while it still holds the snapshot, and a new object holding the snapshot otherwise.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, RwLock};

use arcweight::utils::SymbolTable;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyWeakrefMethods, PyWeakrefReference};

/// A bijection between labels (non-negative integers) and symbols (strings) for one
/// tape of a machine.
///
/// Label 0 is epsilon and is always bound to the symbol `"<eps>"`. Labels are assigned
/// densely in insertion order: the n-th distinct symbol added receives label n.
///
/// A machine keeps the table as it was when attached, as in OpenFst: adding a symbol to a
/// table after attaching it changes the table, not the machine's table; attach it again
/// to give the machine the change. Algorithms pass the machine's tables to their results.
/// Reading a machine's table returns the attached object while that object is unchanged
/// (``fst.input_symbols is table``), and an equal new object once it has changed. The
/// object read back is then the attached table itself: a later change to it shows through
/// that object and not through the machine, whose table a new read returns.
///
/// Parameters
/// ----------
/// symbols : iterable of str, optional
///     Symbols to add after epsilon, in order. A repeated symbol keeps its first label.
///
/// Examples
/// --------
/// >>> from arcweight import Fst, SymbolTable
/// >>> table = SymbolTable(["a", "b"])
/// >>> table.id("b"), table.symbol(1), len(table)
/// (2, 'a', 3)
/// >>> fst = Fst(input_symbols=table)
/// >>> fst.input_symbols is table
/// True
/// >>> table.add("c")
/// 3
/// >>> len(fst.input_symbols), fst.input_symbols is table
/// (3, False)
#[pyclass(module = "arcweight", name = "SymbolTable", frozen, weakref)]
#[derive(Debug)]
pub struct PySymbolTable {
    /// The snapshot this object holds; a change replaces it by a changed copy when a
    /// machine (or anything else) shares it.
    inner: RwLock<Arc<SymbolTable>>,
}

impl PySymbolTable {
    /// Returns an object holding `table`.
    fn holding(table: Arc<SymbolTable>) -> Self {
        PySymbolTable {
            inner: RwLock::new(table),
        }
    }

    /// Returns the snapshot this object holds now.
    pub(crate) fn table(&self) -> Arc<SymbolTable> {
        Arc::clone(&self.inner.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Runs `f` on the table this object holds.
    fn read<R>(&self, f: impl FnOnce(&SymbolTable) -> R) -> R {
        f(&self.inner.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Runs `f` on a table this object holds alone, copying the snapshot first when it is
    /// shared (copy-on-write).
    fn write<R>(&self, f: impl FnOnce(&mut SymbolTable) -> R) -> R {
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        f(Arc::make_mut(&mut guard))
    }

    /// Returns whether this object holds the snapshot `table`.
    fn holds(&self, table: &Arc<SymbolTable>) -> bool {
        Arc::ptr_eq(
            &self.inner.read().unwrap_or_else(PoisonError::into_inner),
            table,
        )
    }

    /// Returns the symbols in label order.
    pub(crate) fn symbol_list(&self) -> Vec<String> {
        self.read(|t| t.symbols().map(str::to_owned).collect())
    }
}

/// The registry: for each snapshot (keyed by its address), a weak reference to the Python
/// object that held it when it was attached or read. An entry is valid only while its
/// object is alive and still holds the snapshot at that address; every lookup checks both,
/// so a stale entry (a changed or collected object, a reused address) is never returned.
struct Registry {
    handles: HashMap<usize, Py<PyWeakrefReference>>,
    /// The size at which the next lookup sweeps stale entries.
    sweep_at: usize,
}

/// The smallest `Registry::sweep_at`.
const MIN_SWEEP: usize = 64;

static REGISTRY: LazyLock<Mutex<Registry>> = LazyLock::new(|| {
    Mutex::new(Registry {
        handles: HashMap::new(),
        sweep_at: MIN_SWEEP,
    })
});

fn key(table: &Arc<SymbolTable>) -> usize {
    Arc::as_ptr(table) as usize
}

impl Registry {
    /// The live object that holds `table`, if the registry knows one.
    fn lookup(&self, py: Python<'_>, table: &Arc<SymbolTable>) -> Option<Py<PySymbolTable>> {
        let object = self.handles.get(&key(table))?.bind(py).upgrade()?;
        let object = object.cast_into::<PySymbolTable>().ok()?;
        object.get().holds(table).then(|| object.unbind())
    }

    /// Records `weak` (a reference to the object holding the snapshot at `at`) and returns
    /// the entries it displaces or sweeps, for the caller to drop after releasing the lock.
    fn insert(
        &mut self,
        py: Python<'_>,
        at: usize,
        weak: Py<PyWeakrefReference>,
    ) -> Vec<Py<PyWeakrefReference>> {
        let mut dropped: Vec<_> = self.handles.insert(at, weak).into_iter().collect();
        if self.handles.len() >= self.sweep_at {
            let stale: Vec<usize> = self
                .handles
                .iter()
                .filter(|(at, weak)| {
                    weak.bind(py)
                        .upgrade()
                        .and_then(|object| object.cast_into::<PySymbolTable>().ok())
                        .is_none_or(|object| key(&object.get().table()) != **at)
                })
                .map(|(at, _)| *at)
                .collect();
            dropped.extend(stale.iter().filter_map(|at| self.handles.remove(at)));
            self.sweep_at = (2 * self.handles.len()).max(MIN_SWEEP);
        }
        dropped
    }
}

fn registry(py: Python<'_>) -> std::sync::MutexGuard<'static, Registry> {
    REGISTRY
        .lock_py_attached(py)
        .unwrap_or_else(PoisonError::into_inner)
}

/// Returns the snapshot `table` holds and records `table` as its holder (the table a
/// machine stores when `table` is attached to it).
pub(crate) fn attach(table: &Bound<'_, PySymbolTable>) -> PyResult<Arc<SymbolTable>> {
    let py = table.py();
    let snapshot = table.get().table();
    let weak = PyWeakrefReference::new(table.as_any())?.unbind();
    let dropped = registry(py).insert(py, key(&snapshot), weak);
    drop(dropped);
    Ok(snapshot)
}

/// [`attach`] for an optional table.
pub(crate) fn attach_opt(
    table: Option<&Bound<'_, PySymbolTable>>,
) -> PyResult<Option<Arc<SymbolTable>>> {
    table.map(attach).transpose()
}

/// Returns the Python object for the snapshot `table`: the object that holds it, or a new
/// object holding it (recorded as its holder) when no live object does.
pub(crate) fn handle(py: Python<'_>, table: &Arc<SymbolTable>) -> PyResult<Py<PySymbolTable>> {
    if let Some(object) = registry(py).lookup(py, table) {
        return Ok(object);
    }
    // the new object and its weak reference are allocated without the lock held: an
    // allocation can run the garbage collector, whose finalizers may read tables
    let object = Bound::new(py, PySymbolTable::holding(Arc::clone(table)))?;
    let weak = PyWeakrefReference::new(object.as_any())?.unbind();
    let (result, dropped) = {
        let mut registry = registry(py);
        // another thread may have recorded a holder meanwhile; its object wins
        match registry.lookup(py, table) {
            Some(existing) => (existing, vec![weak]),
            None => (object.unbind(), registry.insert(py, key(table), weak)),
        }
    };
    drop(dropped);
    Ok(result)
}

/// [`handle`] for an optional snapshot.
pub(crate) fn handle_opt(
    py: Python<'_>,
    table: Option<&Arc<SymbolTable>>,
) -> PyResult<Option<Py<PySymbolTable>>> {
    table.map(|t| handle(py, t)).transpose()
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
        Ok(PySymbolTable::holding(Arc::new(inner)))
    }

    /// Adds a symbol and returns its label.
    ///
    /// A machine the table was attached to keeps the table as attached.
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
    fn add(&self, symbol: &str) -> u32 {
        // an existing symbol changes nothing, so a shared snapshot is not copied for it
        match self.read(|t| t.find_id(symbol)) {
            Some(label) => label,
            None => self.write(|t| t.add_symbol(symbol)),
        }
    }

    /// Returns the label of a symbol.
    ///
    /// Raises
    /// ------
    /// KeyError
    ///     If the symbol is not in the table.
    fn id(&self, symbol: &str) -> PyResult<u32> {
        self.read(|t| t.find_id(symbol))
            .ok_or_else(|| PyKeyError::new_err(symbol.to_owned()))
    }

    /// Returns the symbol bound to a label.
    ///
    /// Raises
    /// ------
    /// IndexError
    ///     If no symbol has that label.
    fn symbol(&self, label: u32) -> PyResult<String> {
        self.read(|t| t.find(label).map(str::to_owned))
            .ok_or_else(|| PyIndexError::new_err(format!("no symbol has label {label}")))
    }

    /// Returns the symbols in label order, epsilon first.
    fn symbols(&self) -> Vec<String> {
        self.symbol_list()
    }

    /// Returns the labels in increasing order, ``list(range(len(self)))``.
    fn keys(&self) -> Vec<u32> {
        self.read(|t| t.keys().collect())
    }

    /// Returns whether a label is bound.
    fn has_label(&self, label: u32) -> bool {
        self.read(|t| t.contains_key(label))
    }

    /// Removes every symbol except epsilon.
    ///
    /// A machine the table was attached to keeps the table as attached.
    fn clear(&self) {
        *self.inner.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(SymbolTable::new());
    }

    /// Returns a new table with the same bindings.
    fn copy(&self) -> Self {
        // a copy of the bindings, not the snapshot: each snapshot has at most one Python
        // holder, which keeps the registry's identities unambiguous
        PySymbolTable::holding(Arc::new(self.read(SymbolTable::clone)))
    }

    fn __len__(&self) -> usize {
        self.read(SymbolTable::len)
    }

    fn __contains__(&self, symbol: &str) -> bool {
        self.read(|t| t.contains_symbol(symbol))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.cast::<PySymbolTable>() {
            Ok(other) => {
                let (a, b) = (self.table(), other.get().table());
                Arc::ptr_eq(&a, &b) || a.symbols().eq(b.symbols())
            }
            Err(_) => false,
        }
    }

    fn __repr__(&self) -> String {
        let (shown, len) = self.read(|t| {
            let shown: Vec<String> = t.symbols().skip(1).take(8).map(str::to_owned).collect();
            (shown, t.len())
        });
        let more = if len > 9 { ", ..." } else { "" };
        format!("SymbolTable({:?}{more})", shown)
    }
}

/// Snapshots of `tables`, owned, as `MachineArrays::symbols` holds them.
pub(crate) fn owned(tables: &[Option<Arc<SymbolTable>>]) -> Vec<Option<SymbolTable>> {
    tables.iter().map(|t| t.as_deref().cloned()).collect()
}
