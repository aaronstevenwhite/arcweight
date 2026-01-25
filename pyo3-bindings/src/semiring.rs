//! Semiring type bindings

use pyo3::prelude::*;
use arcweight::prelude::*;
use arcweight::semiring::{StringWeight, MinWeight, MaxWeight};

pub fn register_semiring_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTropicalWeight>()?;
    m.add_class::<PyBooleanWeight>()?;
    m.add_class::<PyLogWeight>()?;
    m.add_class::<PyProbabilityWeight>()?;
    m.add_class::<PyRealWeight>()?;
    m.add_class::<PyIntegerWeight>()?;
    m.add_class::<PyStringWeight>()?;
    m.add_class::<PyMinWeight>()?;
    m.add_class::<PyMaxWeight>()?;
    Ok(())
}

/// Python wrapper for TropicalWeight
#[pyclass]
pub struct PyTropicalWeight {
    inner: TropicalWeight,
}

#[pymethods]
impl PyTropicalWeight {
    #[new]
    fn new(value: f32) -> Self {
        PyTropicalWeight {
            inner: TropicalWeight::new(value),
        }
    }
    
    #[staticmethod]
    fn infinity() -> Self {
        PyTropicalWeight {
            inner: TropicalWeight::INFINITY,
        }
    }
    
    #[staticmethod]
    fn one() -> Self {
        PyTropicalWeight {
            inner: TropicalWeight::one(),
        }
    }
    
    #[staticmethod]
    fn zero() -> Self {
        PyTropicalWeight {
            inner: TropicalWeight::zero(),
        }
    }
    
    fn value(&self) -> f32 {
        use arcweight::semiring::Semiring;
        *self.inner.value()
    }
    
    fn __repr__(&self) -> String {
        format!("TropicalWeight({})", *self.inner.value())
    }
}

/// Python wrapper for BooleanWeight
#[pyclass]
pub struct PyBooleanWeight {
    inner: BooleanWeight,
}

#[pymethods]
impl PyBooleanWeight {
    #[new]
    fn new(value: bool) -> Self {
        PyBooleanWeight {
            inner: BooleanWeight::new(value),
        }
    }
    
    #[staticmethod]
    fn one() -> Self {
        PyBooleanWeight {
            inner: BooleanWeight::one(),
        }
    }
    
    #[staticmethod]
    fn zero() -> Self {
        PyBooleanWeight {
            inner: BooleanWeight::zero(),
        }
    }
    
    fn value(&self) -> bool {
        *self.inner.value()
    }
    
    fn __repr__(&self) -> String {
        format!("BooleanWeight({})", *self.inner.value())
    }
}

/// Python wrapper for LogWeight
#[pyclass]
pub struct PyLogWeight {
    inner: LogWeight,
}

#[pymethods]
impl PyLogWeight {
    #[new]
    fn new(value: f64) -> Self {
        PyLogWeight {
            inner: LogWeight::new(value),
        }
    }
    
    #[staticmethod]
    fn one() -> Self {
        PyLogWeight {
            inner: LogWeight::one(),
        }
    }
    
    #[staticmethod]
    fn zero() -> Self {
        PyLogWeight {
            inner: LogWeight::zero(),
        }
    }
    
    fn value(&self) -> f64 {
        *self.inner.value()
    }
    
    fn __repr__(&self) -> String {
        format!("LogWeight({})", *self.inner.value())
    }
}

/// Python wrapper for ProbabilityWeight
#[pyclass]
pub struct PyProbabilityWeight {
    inner: ProbabilityWeight,
}

#[pymethods]
impl PyProbabilityWeight {
    #[new]
    fn new(value: f64) -> Self {
        PyProbabilityWeight {
            inner: ProbabilityWeight::new(value),
        }
    }
    
    #[staticmethod]
    fn one() -> Self {
        PyProbabilityWeight {
            inner: ProbabilityWeight::one(),
        }
    }
    
    #[staticmethod]
    fn zero() -> Self {
        PyProbabilityWeight {
            inner: ProbabilityWeight::zero(),
        }
    }
    
    fn value(&self) -> f64 {
        *self.inner.value()
    }
    
    fn __repr__(&self) -> String {
        format!("ProbabilityWeight({})", *self.inner.value())
    }
}

/// Python wrapper for RealWeight
#[pyclass]
pub struct PyRealWeight {
    inner: RealWeight,
}

#[pymethods]
impl PyRealWeight {
    #[new]
    fn new(value: f64) -> Self {
        PyRealWeight {
            inner: RealWeight::new(value),
        }
    }
    
    #[staticmethod]
    fn one() -> Self {
        PyRealWeight {
            inner: RealWeight::one(),
        }
    }
    
    #[staticmethod]
    fn zero() -> Self {
        PyRealWeight {
            inner: RealWeight::zero(),
        }
    }
    
    fn value(&self) -> f64 {
        *self.inner.value()
    }
    
    fn __repr__(&self) -> String {
        format!("RealWeight({})", *self.inner.value())
    }
}

/// Python wrapper for IntegerWeight
#[pyclass]
pub struct PyIntegerWeight {
    inner: IntegerWeight,
}

#[pymethods]
impl PyIntegerWeight {
    #[new]
    fn new(value: i64) -> Self {
        PyIntegerWeight {
            inner: IntegerWeight::new(value),
        }
    }
    
    #[staticmethod]
    fn one() -> Self {
        PyIntegerWeight {
            inner: IntegerWeight::one(),
        }
    }
    
    #[staticmethod]
    fn zero() -> Self {
        PyIntegerWeight {
            inner: IntegerWeight::zero(),
        }
    }
    
    fn value(&self) -> i64 {
        *self.inner.value()
    }
    
    fn __repr__(&self) -> String {
        format!("IntegerWeight({})", *self.inner.value())
    }
}

/// Python wrapper for StringWeight
#[pyclass]
pub struct PyStringWeight {
    inner: StringWeight,
}

#[pymethods]
impl PyStringWeight {
    #[new]
    fn new(value: &str) -> Self {
        PyStringWeight {
            inner: StringWeight::from_string(value),
        }
    }
    
    #[staticmethod]
    fn from_bytes(bytes: Vec<u8>) -> Self {
        PyStringWeight {
            inner: StringWeight::from_bytes(bytes),
        }
    }
    
    #[staticmethod]
    fn empty() -> Self {
        PyStringWeight {
            inner: StringWeight::EMPTY,
        }
    }
    
    #[staticmethod]
    fn one() -> Self {
        PyStringWeight {
            inner: StringWeight::one(),
        }
    }
    
    #[staticmethod]
    fn zero() -> Self {
        PyStringWeight {
            inner: StringWeight::zero(),
        }
    }
    
    fn to_string(&self) -> PyResult<String> {
        self.inner.to_string()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(
                format!("Invalid UTF-8: {}", e)
            ))
    }
    
    fn as_bytes(&self) -> Vec<u8> {
        self.inner.as_bytes().to_vec()
    }
    
    fn __repr__(&self) -> String {
        match self.inner.to_string() {
            Ok(s) => format!("StringWeight(\"{}\")", s),
            Err(_) => format!("StringWeight({:?})", self.inner.as_bytes()),
        }
    }
}

/// Python wrapper for MinWeight
#[pyclass]
pub struct PyMinWeight {
    inner: MinWeight,
}

#[pymethods]
impl PyMinWeight {
    #[new]
    fn new(value: f32) -> Self {
        PyMinWeight {
            inner: MinWeight::new(value),
        }
    }
    
    #[staticmethod]
    fn infinity() -> Self {
        PyMinWeight {
            inner: MinWeight::INFINITY,
        }
    }
    
    #[staticmethod]
    fn neg_infinity() -> Self {
        PyMinWeight {
            inner: MinWeight::NEG_INFINITY,
        }
    }
    
    #[staticmethod]
    fn one() -> Self {
        PyMinWeight {
            inner: MinWeight::one(),
        }
    }
    
    #[staticmethod]
    fn zero() -> Self {
        PyMinWeight {
            inner: MinWeight::zero(),
        }
    }
    
    fn value(&self) -> f32 {
        use arcweight::semiring::Semiring;
        *self.inner.value()
    }
    
    fn __repr__(&self) -> String {
        let val = *self.inner.value();
        if val.is_infinite() {
            if val.is_sign_positive() {
                format!("MinWeight(inf)")
            } else {
                format!("MinWeight(-inf)")
            }
        } else {
            format!("MinWeight({})", val)
        }
    }
}

/// Python wrapper for MaxWeight
#[pyclass]
pub struct PyMaxWeight {
    inner: MaxWeight,
}

#[pymethods]
impl PyMaxWeight {
    #[new]
    fn new(value: f32) -> Self {
        PyMaxWeight {
            inner: MaxWeight::new(value),
        }
    }
    
    #[staticmethod]
    fn infinity() -> Self {
        PyMaxWeight {
            inner: MaxWeight::INFINITY,
        }
    }
    
    #[staticmethod]
    fn neg_infinity() -> Self {
        PyMaxWeight {
            inner: MaxWeight::NEG_INFINITY,
        }
    }
    
    #[staticmethod]
    fn one() -> Self {
        PyMaxWeight {
            inner: MaxWeight::one(),
        }
    }
    
    #[staticmethod]
    fn zero() -> Self {
        PyMaxWeight {
            inner: MaxWeight::zero(),
        }
    }
    
    fn value(&self) -> f32 {
        use arcweight::semiring::Semiring;
        *self.inner.value()
    }
    
    fn __repr__(&self) -> String {
        let val = *self.inner.value();
        if val.is_infinite() {
            if val.is_sign_positive() {
                format!("MaxWeight(inf)")
            } else {
                format!("MaxWeight(-inf)")
            }
        } else {
            format!("MaxWeight({})", val)
        }
    }
}
