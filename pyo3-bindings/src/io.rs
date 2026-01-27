//! I/O bindings for FST archives

use pyo3::prelude::*;
use arcweight::io::{FarReader, FarWriter, open_far, create_far};
use crate::fst::PyVectorFst;
use crate::error::to_py_err;
use std::path::Path;

pub fn register_io_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFarReader>()?;
    m.add_class::<PyFarWriter>()?;
    m.add_function(wrap_pyfunction!(open_far_py, m)?)?;
    m.add_function(wrap_pyfunction!(create_far_py, m)?)?;
    m.add_function(wrap_pyfunction!(read_text_py, m)?)?;
    m.add_function(wrap_pyfunction!(write_text_py, m)?)?;
    m.add_function(wrap_pyfunction!(read_openfst_py, m)?)?;
    m.add_function(wrap_pyfunction!(write_openfst_py, m)?)?;
    Ok(())
}

/// Python wrapper for FarReader
#[pyclass]
pub struct PyFarReader {
    inner: FarReader<std::io::BufReader<std::fs::File>>,
}

#[pymethods]
impl PyFarReader {
    fn list(&self) -> Vec<String> {
        self.inner.list().into_iter().cloned().collect()
    }
    
    fn read(&mut self, name: &str) -> PyResult<Option<PyVectorFst>> {
        self.inner.read(name)
            .map(|opt| opt.map(|fst| PyVectorFst { inner: fst }))
            .map_err(to_py_err)
    }
    
    fn __repr__(&self) -> String {
        "FarReader".to_string()
    }
}

/// Python wrapper for FarWriter
#[pyclass]
pub struct PyFarWriter {
    inner: std::sync::RwLock<Option<FarWriter<std::io::BufWriter<std::fs::File>>>>,
}

#[pymethods]
impl PyFarWriter {
    fn add(&self, name: &str, fst: &PyVectorFst) -> PyResult<()> {
        let mut inner_opt = self.inner.write().unwrap();
        if let Some(ref mut writer) = *inner_opt {
            writer.add(name, &fst.inner)
                .map_err(to_py_err)
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("Writer already finished"))
        }
    }
    
    fn finish(&self) -> PyResult<()> {
        let mut inner_opt = self.inner.write().unwrap();
        if let Some(writer) = inner_opt.take() {
            writer.finish().map_err(to_py_err)
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("Writer already finished"))
        }
    }
    
    fn __repr__(&self) -> String {
        "FarWriter".to_string()
    }
}

/// Open a FAR file for reading
#[pyfunction]
fn open_far_py(path: &str) -> PyResult<PyFarReader> {
    open_far(Path::new(path))
        .map(|reader| PyFarReader { inner: reader })
        .map_err(to_py_err)
}

/// Create a FAR file for writing
#[pyfunction]
fn create_far_py(path: &str) -> PyResult<PyFarWriter> {
    create_far(Path::new(path))
        .map(|writer| PyFarWriter { inner: std::sync::RwLock::new(Some(writer)) })
        .map_err(to_py_err)
}

/// Read FST from text format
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

/// Write FST to text format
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

/// Read FST from OpenFST binary format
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

/// Write FST to OpenFST binary format
#[pyfunction]
fn write_openfst_py(fst: &PyVectorFst, path: &str) -> PyResult<()> {
    use arcweight::io::write_openfst;
    use std::fs::File;
    
    let mut file = File::create(path).map_err(|e| to_py_err(arcweight::Error::Io(e)))?;
    write_openfst(&fst.inner, &mut file)
        .map_err(to_py_err)
}
