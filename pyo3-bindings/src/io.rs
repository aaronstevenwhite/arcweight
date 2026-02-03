//! I/O bindings for FST file operations.
//!
//! This module provides Python bindings for reading and writing FSTs in various formats:
//!
//! - **Text format**: Human-readable FST representation
//! - **OpenFST binary format**: Compatible with OpenFST library
//! - **FAR (FST Archive)**: Container for multiple FSTs
//! - **rkyv format**: Zero-copy serialization (requires `zero-copy` feature)
//!
//! # Supported Formats
//!
//! | Format | Read | Write | Description |
//! |--------|------|-------|-------------|
//! | Text | `read_text` | `write_text` | Human-readable, one arc per line |
//! | OpenFST | `read_openfst` | `write_openfst` | Binary format compatible with OpenFST |
//! | FAR | `FarReader` | `FarWriter` | Archive containing multiple named FSTs |
//! | rkyv | `read_rkyv` | `write_rkyv` | Zero-copy binary format (fast) |
//!
//! # Python Usage
//!
//! ```python
//! import arcweight
//!
//! # Text format
//! fst = arcweight.read_text("input.txt")
//! arcweight.write_text(fst, "output.txt")
//!
//! # OpenFST binary format
//! fst = arcweight.read_openfst("model.fst")
//! arcweight.write_openfst(fst, "model.fst")
//!
//! # FAR archives
//! reader = arcweight.open_far("models.far")
//! for name in reader.list():
//!     fst = reader.read(name)
//!
//! writer = arcweight.create_far("output.far")
//! writer.add("model1", fst1)
//! writer.add("model2", fst2)
//! writer.finish()
//! ```
//!
//! # Error Handling
//!
//! All I/O functions raise `RuntimeError` on failure with descriptive messages.
//! Common errors include:
//!
//! - File not found
//! - Permission denied
//! - Invalid file format
//! - Corrupted data

use pyo3::prelude::*;
use arcweight::io::{FarReader, FarWriter, open_far, create_far};
use crate::fst::PyVectorFst;
use crate::error::to_py_err;
use std::path::Path;

/// Registers all I/O types and functions with the Python module.
///
/// # Arguments
///
/// * `m` - The Python module to register with
///
/// # Errors
///
/// Returns a `PyResult` error if registration fails.
pub fn register_io_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFarReader>()?;
    m.add_class::<PyFarWriter>()?;
    m.add_function(wrap_pyfunction!(open_far_py, m)?)?;
    m.add_function(wrap_pyfunction!(create_far_py, m)?)?;
    m.add_function(wrap_pyfunction!(read_text_py, m)?)?;
    m.add_function(wrap_pyfunction!(write_text_py, m)?)?;
    m.add_function(wrap_pyfunction!(read_openfst_py, m)?)?;
    m.add_function(wrap_pyfunction!(write_openfst_py, m)?)?;
    // Zero-copy rkyv serialization (when feature enabled)
    #[cfg(feature = "zero-copy")]
    {
        m.add_function(wrap_pyfunction!(read_rkyv_py, m)?)?;
        m.add_function(wrap_pyfunction!(write_rkyv_py, m)?)?;
        m.add_function(wrap_pyfunction!(serialize_rkyv_py, m)?)?;
        m.add_function(wrap_pyfunction!(deserialize_rkyv_py, m)?)?;
    }
    Ok(())
}

/// Reader for FST Archive (FAR) files.
///
/// FAR files contain multiple named FSTs in a single archive. This class
/// provides read access to the archive contents.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Open a FAR file
/// reader = arcweight.open_far("models.far")
///
/// # List all FST names in the archive
/// names = reader.list()
/// print(f"Archive contains: {names}")
///
/// # Read a specific FST
/// fst = reader.read("language_model")
/// if fst is not None:
///     print(f"Loaded FST with {fst.num_states()} states")
/// ```
///
/// # Note
///
/// The reader maintains a file handle. Create a new reader if you need to
/// re-read FSTs after modifications to the file.
#[pyclass]
pub struct PyFarReader {
    inner: FarReader<std::io::BufReader<std::fs::File>>,
}

#[pymethods]
impl PyFarReader {
    /// Lists all FST names in the archive.
    ///
    /// # Returns
    ///
    /// A list of FST names (strings) in the archive.
    ///
    /// # Python Example
    ///
    /// ```python
    /// reader = arcweight.open_far("models.far")
    /// for name in reader.list():
    ///     print(f"Found: {name}")
    /// ```
    fn list(&self) -> Vec<String> {
        self.inner.list().into_iter().cloned().collect()
    }

    /// Reads an FST from the archive by name.
    ///
    /// # Arguments
    ///
    /// * `name` - The name of the FST to read
    ///
    /// # Returns
    ///
    /// The FST if found, `None` if no FST with that name exists.
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if reading fails (e.g., corrupted data).
    ///
    /// # Python Example
    ///
    /// ```python
    /// reader = arcweight.open_far("models.far")
    /// fst = reader.read("my_model")
    /// if fst is None:
    ///     print("FST not found in archive")
    /// ```
    fn read(&mut self, name: &str) -> PyResult<Option<PyVectorFst>> {
        self.inner.read(name)
            .map(|opt| opt.map(|fst| PyVectorFst { inner: fst }))
            .map_err(to_py_err)
    }

    /// Returns a string representation of the reader.
    fn __repr__(&self) -> String {
        "FarReader".to_string()
    }
}

/// Writer for FST Archive (FAR) files.
///
/// FAR files contain multiple named FSTs in a single archive. This class
/// provides write access to create new archives.
///
/// # Important
///
/// You must call `finish()` after adding all FSTs to properly close the
/// archive. The archive will be incomplete if `finish()` is not called.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Create a new FAR file
/// writer = arcweight.create_far("output.far")
///
/// # Add FSTs to the archive
/// writer.add("model1", fst1)
/// writer.add("model2", fst2)
///
/// # Finalize the archive (required!)
/// writer.finish()
/// ```
///
/// # Note
///
/// After calling `finish()`, the writer cannot be used to add more FSTs.
/// Attempting to do so will raise `RuntimeError`.
#[pyclass]
pub struct PyFarWriter {
    inner: std::sync::RwLock<Option<FarWriter<std::io::BufWriter<std::fs::File>>>>,
}

#[pymethods]
impl PyFarWriter {
    /// Adds an FST to the archive with the given name.
    ///
    /// # Arguments
    ///
    /// * `name` - The name to associate with the FST
    /// * `fst` - The FST to add
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if:
    /// - Writing fails (e.g., disk full)
    /// - `finish()` has already been called
    ///
    /// # Python Example
    ///
    /// ```python
    /// writer = arcweight.create_far("output.far")
    /// writer.add("lexicon", lexicon_fst)
    /// writer.add("grammar", grammar_fst)
    /// writer.finish()
    /// ```
    fn add(&self, name: &str, fst: &PyVectorFst) -> PyResult<()> {
        let mut inner_opt = self.inner.write().unwrap();
        if let Some(ref mut writer) = *inner_opt {
            writer.add(name, &fst.inner)
                .map_err(to_py_err)
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("Writer already finished"))
        }
    }

    /// Finalizes and closes the archive.
    ///
    /// This must be called after adding all FSTs to ensure the archive is
    /// properly written and closed. After calling this method, no more FSTs
    /// can be added.
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if:
    /// - Finalizing fails (e.g., disk full)
    /// - `finish()` has already been called
    ///
    /// # Python Example
    ///
    /// ```python
    /// writer = arcweight.create_far("output.far")
    /// writer.add("model", fst)
    /// writer.finish()  # Required!
    /// ```
    fn finish(&self) -> PyResult<()> {
        let mut inner_opt = self.inner.write().unwrap();
        if let Some(writer) = inner_opt.take() {
            writer.finish().map_err(to_py_err)
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("Writer already finished"))
        }
    }

    /// Returns a string representation of the writer.
    fn __repr__(&self) -> String {
        "FarWriter".to_string()
    }
}

/// Opens a FAR (FST Archive) file for reading.
///
/// # Arguments
///
/// * `path` - Path to the FAR file
///
/// # Returns
///
/// A `FarReader` for accessing FSTs in the archive.
///
/// # Errors
///
/// Returns `RuntimeError` if:
/// - File does not exist
/// - File cannot be opened (permissions)
/// - File is not a valid FAR archive
///
/// # Python Example
///
/// ```python
/// reader = arcweight.open_far("models.far")
/// fst = reader.read("my_model")
/// ```
#[pyfunction]
fn open_far_py(path: &str) -> PyResult<PyFarReader> {
    open_far(Path::new(path))
        .map(|reader| PyFarReader { inner: reader })
        .map_err(to_py_err)
}

/// Creates a new FAR (FST Archive) file for writing.
///
/// # Arguments
///
/// * `path` - Path for the new FAR file
///
/// # Returns
///
/// A `FarWriter` for adding FSTs to the archive.
///
/// # Errors
///
/// Returns `RuntimeError` if:
/// - File cannot be created (permissions, invalid path)
/// - Directory does not exist
///
/// # Python Example
///
/// ```python
/// writer = arcweight.create_far("output.far")
/// writer.add("model", fst)
/// writer.finish()
/// ```
#[pyfunction]
fn create_far_py(path: &str) -> PyResult<PyFarWriter> {
    create_far(Path::new(path))
        .map(|writer| PyFarWriter { inner: std::sync::RwLock::new(Some(writer)) })
        .map_err(to_py_err)
}

/// Reads an FST from text format.
///
/// Text format has one arc per line with tab-separated fields:
/// ```text
/// source_state  dest_state  input_label  output_label  weight
/// ```
///
/// Final states are specified as:
/// ```text
/// state  final_weight
/// ```
///
/// # Arguments
///
/// * `path` - Path to the text file
///
/// # Returns
///
/// The loaded FST.
///
/// # Errors
///
/// Returns `RuntimeError` if:
/// - File does not exist
/// - File has invalid format
/// - Parse error on any line
///
/// # Python Example
///
/// ```python
/// # Load FST from text file
/// fst = arcweight.read_text("model.txt")
///
/// # Example text file format:
/// # 0  1  a  x  0.5
/// # 1  2  b  y  0.3
/// # 2  0.0
/// ```
#[pyfunction]
fn read_text_py(path: &str) -> PyResult<PyVectorFst> {
    use arcweight::io::read_text;
    use arcweight::prelude::*;
    use std::fs::File;
    use std::io::BufReader;

    let file = File::open(path).map_err(|e| to_py_err(arcweight::Error::Io(e)))?;
    let mut reader = BufReader::new(file);
    read_text::<TropicalWeight, VectorFst<TropicalWeight>, _>(&mut reader, None, None)
        .map(|fst| PyVectorFst { inner: fst })
        .map_err(to_py_err)
}

/// Writes an FST to text format.
///
/// See `read_text` for the text format specification.
///
/// # Arguments
///
/// * `fst` - The FST to write
/// * `path` - Path to the output file
///
/// # Errors
///
/// Returns `RuntimeError` if:
/// - File cannot be created (permissions)
/// - Write operation fails
///
/// # Python Example
///
/// ```python
/// arcweight.write_text(fst, "output.txt")
/// ```
#[pyfunction]
fn write_text_py(fst: &PyVectorFst, path: &str) -> PyResult<()> {
    use arcweight::io::write_text;
    use std::fs::File;
    use std::io::BufWriter;

    let file = File::create(path).map_err(|e| to_py_err(arcweight::Error::Io(e)))?;
    let mut writer = BufWriter::new(file);
    write_text(&fst.inner, &mut writer, None, None)
        .map_err(to_py_err)
}

/// Reads an FST from OpenFST binary format.
///
/// This format is compatible with files created by the OpenFST library.
///
/// # Arguments
///
/// * `path` - Path to the OpenFST binary file (typically `.fst` extension)
///
/// # Returns
///
/// The loaded FST.
///
/// # Errors
///
/// Returns `RuntimeError` if:
/// - File does not exist
/// - File is not a valid OpenFST file
/// - Incompatible arc type or semiring
///
/// # Python Example
///
/// ```python
/// # Load FST created by OpenFST
/// fst = arcweight.read_openfst("lexicon.fst")
/// ```
#[pyfunction]
fn read_openfst_py(path: &str) -> PyResult<PyVectorFst> {
    use arcweight::io::read_openfst;
    use arcweight::prelude::*;
    use std::fs::File;

    let mut file = File::open(path).map_err(|e| to_py_err(arcweight::Error::Io(e)))?;
    read_openfst::<VectorFst<TropicalWeight>, _>(&mut file)
        .map(|fst| PyVectorFst { inner: fst })
        .map_err(to_py_err)
}

/// Writes an FST to OpenFST binary format.
///
/// The output file can be read by the OpenFST library.
///
/// # Arguments
///
/// * `fst` - The FST to write
/// * `path` - Path to the output file
///
/// # Errors
///
/// Returns `RuntimeError` if:
/// - File cannot be created (permissions)
/// - Write operation fails
///
/// # Python Example
///
/// ```python
/// arcweight.write_openfst(fst, "output.fst")
/// ```
#[pyfunction]
fn write_openfst_py(fst: &PyVectorFst, path: &str) -> PyResult<()> {
    use arcweight::io::write_openfst;
    use std::fs::File;

    let mut file = File::create(path).map_err(|e| to_py_err(arcweight::Error::Io(e)))?;
    write_openfst(&fst.inner, &mut file)
        .map_err(to_py_err)
}

// Zero-copy rkyv serialization functions

/// Reads an FST from rkyv binary format.
///
/// rkyv is a zero-copy deserialization format that provides very fast loading
/// times, especially for large FSTs.
///
/// Requires the `zero-copy` feature to be enabled.
///
/// # Arguments
///
/// * `path` - Path to the rkyv file
///
/// # Returns
///
/// The loaded FST.
///
/// # Errors
///
/// Returns `RuntimeError` if:
/// - File does not exist
/// - File is not a valid rkyv archive
/// - Data is corrupted
///
/// # Python Example
///
/// ```python
/// # Fast loading of large FSTs
/// fst = arcweight.read_rkyv("large_model.rkyv")
/// ```
#[cfg(feature = "zero-copy")]
#[pyfunction]
fn read_rkyv_py(path: &str) -> PyResult<PyVectorFst> {
    use arcweight::io::rkyv_format::read_tropical_rkyv;
    read_tropical_rkyv(Path::new(path))
        .map(|fst| PyVectorFst { inner: fst })
        .map_err(to_py_err)
}

/// Writes an FST to rkyv binary format.
///
/// rkyv is a zero-copy serialization format that provides very fast loading
/// times when reading.
///
/// Requires the `zero-copy` feature to be enabled.
///
/// # Arguments
///
/// * `fst` - The FST to write
/// * `path` - Path to the output file
///
/// # Errors
///
/// Returns `RuntimeError` if:
/// - File cannot be created (permissions)
/// - Serialization fails
///
/// # Python Example
///
/// ```python
/// # Save for fast loading later
/// arcweight.write_rkyv(fst, "model.rkyv")
/// ```
#[cfg(feature = "zero-copy")]
#[pyfunction]
fn write_rkyv_py(fst: &PyVectorFst, path: &str) -> PyResult<()> {
    use arcweight::io::rkyv_format::write_tropical_rkyv;
    write_tropical_rkyv(&fst.inner, Path::new(path))
        .map_err(to_py_err)
}

/// Serializes an FST to rkyv bytes in memory.
///
/// Useful for transmitting FSTs over networks or storing in databases
/// without going through the filesystem.
///
/// Requires the `zero-copy` feature to be enabled.
///
/// # Arguments
///
/// * `fst` - The FST to serialize
///
/// # Returns
///
/// Serialized bytes as a Python bytes object.
///
/// # Errors
///
/// Returns `RuntimeError` if serialization fails.
///
/// # Python Example
///
/// ```python
/// # Serialize to bytes
/// data = arcweight.serialize_rkyv(fst)
///
/// # Store in database, send over network, etc.
/// db.store("my_model", data)
///
/// # Later: deserialize
/// data = db.load("my_model")
/// fst = arcweight.deserialize_rkyv(data)
/// ```
#[cfg(feature = "zero-copy")]
#[pyfunction]
fn serialize_rkyv_py(fst: &PyVectorFst) -> PyResult<Vec<u8>> {
    use arcweight::io::rkyv_format::serialize_tropical_fst;
    serialize_tropical_fst(&fst.inner)
        .map_err(to_py_err)
}

/// Deserializes an FST from rkyv bytes.
///
/// Reverses the serialization performed by `serialize_rkyv`.
///
/// Requires the `zero-copy` feature to be enabled.
///
/// # Arguments
///
/// * `bytes` - The serialized rkyv data
///
/// # Returns
///
/// The deserialized FST.
///
/// # Errors
///
/// Returns `RuntimeError` if:
/// - Data is not valid rkyv format
/// - Data is corrupted
///
/// # Python Example
///
/// ```python
/// # Deserialize from bytes
/// fst = arcweight.deserialize_rkyv(data)
/// ```
#[cfg(feature = "zero-copy")]
#[pyfunction]
fn deserialize_rkyv_py(bytes: Vec<u8>) -> PyResult<PyVectorFst> {
    use arcweight::io::rkyv_format::deserialize_tropical_fst;
    deserialize_tropical_fst(&bytes)
        .map(|fst| PyVectorFst { inner: fst })
        .map_err(to_py_err)
}
