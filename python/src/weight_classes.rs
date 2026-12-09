//! Weight value classes: one Python class per semiring, wrapping the Rust weight type.
//!
//! These classes give Python access to the library's semiring operations on single
//! weights (`plus`, `times`, `zero`, `one`). Machines take plain Python scalars as
//! weights; a float weight class converts to `float` (`__float__`), the integer class to
//! `int` (`__index__`), and the boolean class to `bool` (`__bool__`), so an instance can
//! be passed where a scalar weight is expected.

use arcweight::prelude::*;
use arcweight::semiring::StringWeight;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

macro_rules! float_class {
    ($py:ident, $name:literal, $ty:ty, $val:ty, $doc:literal, [$($extra:tt)*]) => {
        #[doc = $doc]
        #[pyclass(module = "arcweight", name = $name, frozen, eq)]
        #[derive(Clone, Debug, PartialEq)]
        pub struct $py {
            inner: $ty,
        }

        #[pymethods]
        impl $py {
            #[new]
            fn new(value: $val) -> PyResult<Self> {
                if (value as f64).is_nan() {
                    return Err(PyValueError::new_err("NaN is not a weight"));
                }
                Ok(Self { inner: <$ty>::new(value) })
            }

            /// Returns the semiring's zero (the identity of ``plus``).
            #[staticmethod]
            fn zero() -> Self {
                Self { inner: <$ty>::zero() }
            }

            /// Returns the semiring's one (the identity of ``times``).
            #[staticmethod]
            fn one() -> Self {
                Self { inner: <$ty>::one() }
            }

            /// The stored value.
            #[getter]
            fn value(&self) -> $val {
                *self.inner.value()
            }

            /// Returns the semiring sum of two weights.
            fn plus(&self, other: &Self) -> Self {
                Self { inner: self.inner.plus(&other.inner) }
            }

            /// Returns the semiring product of two weights.
            fn times(&self, other: &Self) -> Self {
                Self { inner: self.inner.times(&other.inner) }
            }

            fn __float__(&self) -> f64 {
                *self.inner.value() as f64
            }

            fn __repr__(&self) -> String {
                format!("{}({})", $name, self.inner.value())
            }

            $($extra)*
        }
    };
}

float_class!(PyTropicalWeight, "TropicalWeight", TropicalWeight, f32,
"A tropical weight: a ``float32`` cost; plus is min, times is +.\n\nExamples\n--------\n>>> from arcweight import TropicalWeight as T\n>>> T(1.0).plus(T(3.0)).value, T(1.0).times(T(3.0)).value\n(1.0, 4.0)",
[
    /// Returns positive infinity, the semiring's zero.
    #[staticmethod]
    fn infinity() -> Self {
        Self { inner: TropicalWeight::zero() }
    }
]);
float_class!(
    PyLogWeight,
    "LogWeight",
    LogWeight,
    f64,
    "A log weight: a ``float64`` negated logarithm; plus is -log(e^-a + e^-b), times is +.\n\nExamples\n--------\n>>> import math\n>>> from arcweight import LogWeight as L\n>>> round(L(-math.log(0.25)).plus(L(-math.log(0.5))).value, 9) == round(-math.log(0.75), 9)\nTrue",
    []
);
float_class!(
    PyProbabilityWeight,
    "ProbabilityWeight",
    ProbabilityWeight,
    f64,
    "A probability weight: a ``float64``; plus is +, times is *.",
    []
);
float_class!(
    PyRealWeight,
    "RealWeight",
    RealWeight,
    f64,
    "A real weight: a ``float64``; plus is +, times is *.",
    []
);
float_class!(PyMinWeight, "MinWeight", MinWeight, f32,
"A min weight: a ``float32``; plus is min, times is max.",
[
    /// Returns positive infinity.
    #[staticmethod]
    fn infinity() -> Self {
        Self { inner: MinWeight::new(f32::INFINITY) }
    }
    /// Returns negative infinity.
    #[staticmethod]
    fn neg_infinity() -> Self {
        Self { inner: MinWeight::new(f32::NEG_INFINITY) }
    }
]);
float_class!(PyMaxWeight, "MaxWeight", MaxWeight, f32,
"A max weight: a ``float32``; plus is max, times is min.",
[
    /// Returns positive infinity.
    #[staticmethod]
    fn infinity() -> Self {
        Self { inner: MaxWeight::new(f32::INFINITY) }
    }
    /// Returns negative infinity.
    #[staticmethod]
    fn neg_infinity() -> Self {
        Self { inner: MaxWeight::new(f32::NEG_INFINITY) }
    }
]);

/// A Boolean weight; plus is or, times is and.
#[pyclass(module = "arcweight", name = "BooleanWeight", frozen, eq)]
#[derive(Clone, Debug, PartialEq)]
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
    /// Returns ``False``, the semiring's zero.
    #[staticmethod]
    fn zero() -> Self {
        PyBooleanWeight {
            inner: BooleanWeight::zero(),
        }
    }
    /// Returns ``True``, the semiring's one.
    #[staticmethod]
    fn one() -> Self {
        PyBooleanWeight {
            inner: BooleanWeight::one(),
        }
    }
    /// The stored value.
    #[getter]
    fn value(&self) -> bool {
        *self.inner.value()
    }
    /// Returns the semiring sum (or).
    fn plus(&self, other: &Self) -> Self {
        PyBooleanWeight {
            inner: self.inner.plus(&other.inner),
        }
    }
    /// Returns the semiring product (and).
    fn times(&self, other: &Self) -> Self {
        PyBooleanWeight {
            inner: self.inner.times(&other.inner),
        }
    }
    fn __bool__(&self) -> bool {
        *self.inner.value()
    }
    fn __repr__(&self) -> String {
        format!(
            "BooleanWeight({})",
            if *self.inner.value() { "True" } else { "False" }
        )
    }
}

/// An integer weight; plus is +, times is *.
#[pyclass(module = "arcweight", name = "IntegerWeight", frozen, eq)]
#[derive(Clone, Debug, PartialEq)]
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
    /// Returns 0.
    #[staticmethod]
    fn zero() -> Self {
        PyIntegerWeight {
            inner: IntegerWeight::zero(),
        }
    }
    /// Returns 1.
    #[staticmethod]
    fn one() -> Self {
        PyIntegerWeight {
            inner: IntegerWeight::one(),
        }
    }
    /// The stored value.
    #[getter]
    fn value(&self) -> i64 {
        *self.inner.value()
    }
    /// Returns the semiring sum.
    fn plus(&self, other: &Self) -> Self {
        PyIntegerWeight {
            inner: self.inner.plus(&other.inner),
        }
    }
    /// Returns the semiring product.
    fn times(&self, other: &Self) -> Self {
        PyIntegerWeight {
            inner: self.inner.times(&other.inner),
        }
    }
    fn __index__(&self) -> i64 {
        *self.inner.value()
    }
    fn __repr__(&self) -> String {
        format!("IntegerWeight({})", self.inner.value())
    }
}

/// A string weight: a byte string; plus is the longest common prefix, times is
/// concatenation (the Rust ``arcweight::semiring::StringWeight``).
///
/// String weights are not selectable as a machine's semiring; they are used by the
/// library's transducer determinization (Gallic weights).
///
/// Examples
/// --------
/// >>> from arcweight import StringWeight as S
/// >>> S("abc").times(S("de")).to_string()
/// 'abcde'
#[pyclass(module = "arcweight", name = "StringWeight", frozen, eq)]
#[derive(Clone, Debug, PartialEq)]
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
    /// Returns the weight of a byte string.
    #[staticmethod]
    fn from_bytes(bytes: Vec<u8>) -> Self {
        PyStringWeight {
            inner: StringWeight::from_bytes(bytes),
        }
    }
    /// Returns the empty string (the semiring's one).
    #[staticmethod]
    fn empty() -> Self {
        PyStringWeight {
            inner: StringWeight::one(),
        }
    }
    /// Returns the semiring's one (the empty string).
    #[staticmethod]
    fn one() -> Self {
        PyStringWeight {
            inner: StringWeight::one(),
        }
    }
    /// Returns the semiring's zero.
    #[staticmethod]
    fn zero() -> Self {
        PyStringWeight {
            inner: StringWeight::zero(),
        }
    }
    /// Returns the semiring sum.
    fn plus(&self, other: &Self) -> Self {
        PyStringWeight {
            inner: self.inner.plus(&other.inner),
        }
    }
    /// Returns the semiring product (concatenation).
    fn times(&self, other: &Self) -> Self {
        PyStringWeight {
            inner: self.inner.times(&other.inner),
        }
    }
    /// Returns the bytes as a ``str``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the bytes are not UTF-8.
    fn to_string(&self) -> PyResult<String> {
        self.inner
            .to_string()
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
    /// Returns the bytes.
    fn as_bytes(&self) -> Vec<u8> {
        self.inner.as_bytes().to_vec()
    }
    fn __repr__(&self) -> String {
        format!(
            "StringWeight({:?})",
            String::from_utf8_lossy(self.inner.as_bytes())
        )
    }
}
