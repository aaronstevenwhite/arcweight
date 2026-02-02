//! Semiring type bindings for Python.
//!
//! This module provides Python bindings for various semiring weight types used in
//! finite state transducers. A semiring defines how weights are combined along
//! paths (multiplication) and across alternative paths (addition).
//!
//! # Available Semirings
//!
//! | Type | Add (plus) | Multiply (times) | Zero | One | Use Case |
//! |------|-----------|------------------|------|-----|----------|
//! | `TropicalWeight` | min | + | +inf | 0 | Shortest path |
//! | `LogWeight` | log-add | + | +inf | 0 | Probabilities (log space) |
//! | `ProbabilityWeight` | + | * | 0 | 1 | Probabilities |
//! | `BooleanWeight` | or | and | false | true | Reachability |
//! | `RealWeight` | + | * | 0 | 1 | General numeric |
//! | `IntegerWeight` | + | * | 0 | 1 | Counting |
//! | `StringWeight` | lcp | concat | inf | "" | String operations |
//! | `MinWeight` | min | min | +inf | -inf | Minimum selection |
//! | `MaxWeight` | max | max | -inf | +inf | Maximum selection |
//!
//! # Semiring Properties
//!
//! All semirings satisfy:
//! - Associativity: (a + b) + c = a + (b + c), (a * b) * c = a * (b * c)
//! - Identity: a + 0 = a, a * 1 = a
//! - Annihilation: a * 0 = 0
//! - Commutativity of addition: a + b = b + a
//! - Distribution: a * (b + c) = (a * b) + (a * c)
//!
//! # Python Usage
//!
//! ```python
//! import arcweight
//!
//! # TropicalWeight for shortest-path problems
//! w1 = arcweight.TropicalWeight(1.5)
//! w2 = arcweight.TropicalWeight(2.0)
//! print(f"Value: {w1.value()}")  # 1.5
//!
//! # Special values
//! zero = arcweight.TropicalWeight.zero()  # +infinity
//! one = arcweight.TropicalWeight.one()    # 0.0
//!
//! # LogWeight for probabilistic models
//! lw = arcweight.LogWeight(-2.3)  # log probability
//!
//! # BooleanWeight for acceptor FSTs
//! accept = arcweight.BooleanWeight(True)
//! reject = arcweight.BooleanWeight(False)
//! ```
//!
//! # Note on FST Operations
//!
//! Currently, FST types (`VectorFst`, `ConstFst`) use `TropicalWeight` internally.
//! The other weight types are provided for direct manipulation and for use with
//! weight conversion operations.

use pyo3::prelude::*;
use arcweight::prelude::*;
use arcweight::semiring::{StringWeight, MinWeight, MaxWeight};

/// Registers all semiring types with the Python module.
///
/// # Arguments
///
/// * `m` - The Python module to register with
///
/// # Errors
///
/// Returns a `PyResult` error if registration fails.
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

/// Tropical semiring weight for shortest-path computations.
///
/// The tropical semiring uses:
/// - Addition: minimum (selects the best/shortest path)
/// - Multiplication: addition (accumulates path costs)
/// - Zero: positive infinity (worst possible weight)
/// - One: 0.0 (no cost)
///
/// This is the default weight type for FST operations and is ideal for
/// shortest-path problems where lower weights are better.
///
/// # Mathematical Definition
///
/// - plus(a, b) = min(a, b)
/// - times(a, b) = a + b
/// - zero = +infinity
/// - one = 0.0
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Create weights
/// w1 = arcweight.TropicalWeight(1.5)
/// w2 = arcweight.TropicalWeight.one()   # 0.0
/// w3 = arcweight.TropicalWeight.zero()  # +inf
///
/// # Access value
/// print(w1.value())  # 1.5
///
/// # Use in FST construction
/// fst = arcweight.VectorFst()
/// s0 = fst.add_state()
/// s1 = fst.add_state()
/// fst.add_arc(s0, 1, 1, w1.value(), s1)
/// ```
#[pyclass]
pub struct PyTropicalWeight {
    inner: TropicalWeight,
}

#[pymethods]
impl PyTropicalWeight {
    /// Creates a new tropical weight with the given value.
    ///
    /// # Arguments
    ///
    /// * `value` - The weight value (typically non-negative for meaningful semantics)
    ///
    /// # Returns
    ///
    /// A new `TropicalWeight`.
    #[new]
    fn new(value: f32) -> Self {
        PyTropicalWeight {
            inner: TropicalWeight::new(value),
        }
    }

    /// Returns positive infinity (the semiring zero).
    ///
    /// In the tropical semiring, positive infinity represents the "worst"
    /// weight and acts as the additive identity: min(x, +inf) = x.
    ///
    /// # Returns
    ///
    /// A `TropicalWeight` with value positive infinity.
    #[staticmethod]
    fn infinity() -> Self {
        PyTropicalWeight {
            inner: TropicalWeight::INFINITY,
        }
    }

    /// Returns the semiring one (additive identity: 0.0).
    ///
    /// The multiplicative identity represents "no cost" and satisfies:
    /// times(x, one) = x (i.e., x + 0 = x).
    ///
    /// # Returns
    ///
    /// A `TropicalWeight` with value 0.0.
    #[staticmethod]
    fn one() -> Self {
        PyTropicalWeight {
            inner: TropicalWeight::one(),
        }
    }

    /// Returns the semiring zero (additive annihilator: +infinity).
    ///
    /// The additive identity represents "impossible" and satisfies:
    /// plus(x, zero) = x (i.e., min(x, +inf) = x).
    ///
    /// # Returns
    ///
    /// A `TropicalWeight` with value positive infinity.
    #[staticmethod]
    fn zero() -> Self {
        PyTropicalWeight {
            inner: TropicalWeight::zero(),
        }
    }

    /// Returns the weight value.
    ///
    /// # Returns
    ///
    /// The weight as a float.
    fn value(&self) -> f32 {
        use arcweight::semiring::Semiring;
        *self.inner.value()
    }

    /// Returns a string representation of the weight.
    fn __repr__(&self) -> String {
        format!("TropicalWeight({})", *self.inner.value())
    }
}

/// Boolean semiring weight for reachability queries.
///
/// The boolean semiring uses:
/// - Addition: logical OR (any path suffices)
/// - Multiplication: logical AND (all arcs must succeed)
/// - Zero: false (no path)
/// - One: true (empty path exists)
///
/// Useful for acceptor FSTs where you only care about whether a string is
/// accepted, not the weight of the accepting path.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// accept = arcweight.BooleanWeight(True)
/// reject = arcweight.BooleanWeight(False)
///
/// print(accept.value())  # True
/// print(reject.value())  # False
/// ```
#[pyclass]
pub struct PyBooleanWeight {
    inner: BooleanWeight,
}

#[pymethods]
impl PyBooleanWeight {
    /// Creates a new boolean weight.
    ///
    /// # Arguments
    ///
    /// * `value` - `True` for accepting, `False` for rejecting
    #[new]
    fn new(value: bool) -> Self {
        PyBooleanWeight {
            inner: BooleanWeight::new(value),
        }
    }

    /// Returns the semiring one (true).
    #[staticmethod]
    fn one() -> Self {
        PyBooleanWeight {
            inner: BooleanWeight::one(),
        }
    }

    /// Returns the semiring zero (false).
    #[staticmethod]
    fn zero() -> Self {
        PyBooleanWeight {
            inner: BooleanWeight::zero(),
        }
    }

    /// Returns the weight value.
    fn value(&self) -> bool {
        *self.inner.value()
    }

    /// Returns a string representation of the weight.
    fn __repr__(&self) -> String {
        format!("BooleanWeight({})", *self.inner.value())
    }
}

/// Log semiring weight for probabilistic computations.
///
/// The log semiring operates in negative log probability space:
/// - Addition: log(exp(-a) + exp(-b)) (combines probabilities)
/// - Multiplication: a + b (multiplies probabilities)
/// - Zero: positive infinity (probability 0)
/// - One: 0.0 (probability 1)
///
/// This semiring is numerically stable for probabilistic models and avoids
/// underflow issues that occur with raw probabilities.
///
/// # Mathematical Definition
///
/// If weights represent -log(p) for probabilities p:
/// - plus(a, b) = -log(exp(-a) + exp(-b)) = -log(p1 + p2)
/// - times(a, b) = a + b = -log(p1 * p2)
///
/// # Python Example
///
/// ```python
/// import arcweight
/// import math
///
/// # Weight representing probability 0.5
/// w = arcweight.LogWeight(-math.log(0.5))  # ~0.693
///
/// print(w.value())
/// ```
#[pyclass]
pub struct PyLogWeight {
    inner: LogWeight,
}

#[pymethods]
impl PyLogWeight {
    /// Creates a new log weight.
    ///
    /// # Arguments
    ///
    /// * `value` - The weight value (typically -log(probability))
    #[new]
    fn new(value: f64) -> Self {
        PyLogWeight {
            inner: LogWeight::new(value),
        }
    }

    /// Returns the semiring one (0.0, representing probability 1).
    #[staticmethod]
    fn one() -> Self {
        PyLogWeight {
            inner: LogWeight::one(),
        }
    }

    /// Returns the semiring zero (+infinity, representing probability 0).
    #[staticmethod]
    fn zero() -> Self {
        PyLogWeight {
            inner: LogWeight::zero(),
        }
    }

    /// Returns the weight value.
    fn value(&self) -> f64 {
        *self.inner.value()
    }

    /// Returns a string representation of the weight.
    fn __repr__(&self) -> String {
        format!("LogWeight({})", *self.inner.value())
    }
}

/// Probability semiring weight for direct probability operations.
///
/// The probability semiring uses:
/// - Addition: arithmetic addition (sum of probabilities)
/// - Multiplication: arithmetic multiplication (product of probabilities)
/// - Zero: 0.0 (impossible event)
/// - One: 1.0 (certain event)
///
/// Warning: This semiring can suffer from numerical underflow for long paths.
/// Consider using `LogWeight` for better numerical stability.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// p1 = arcweight.ProbabilityWeight(0.7)
/// p2 = arcweight.ProbabilityWeight(0.3)
///
/// print(p1.value())  # 0.7
/// ```
#[pyclass]
pub struct PyProbabilityWeight {
    inner: ProbabilityWeight,
}

#[pymethods]
impl PyProbabilityWeight {
    /// Creates a new probability weight.
    ///
    /// # Arguments
    ///
    /// * `value` - The probability (typically in [0, 1])
    #[new]
    fn new(value: f64) -> Self {
        PyProbabilityWeight {
            inner: ProbabilityWeight::new(value),
        }
    }

    /// Returns the semiring one (1.0).
    #[staticmethod]
    fn one() -> Self {
        PyProbabilityWeight {
            inner: ProbabilityWeight::one(),
        }
    }

    /// Returns the semiring zero (0.0).
    #[staticmethod]
    fn zero() -> Self {
        PyProbabilityWeight {
            inner: ProbabilityWeight::zero(),
        }
    }

    /// Returns the weight value.
    fn value(&self) -> f64 {
        *self.inner.value()
    }

    /// Returns a string representation of the weight.
    fn __repr__(&self) -> String {
        format!("ProbabilityWeight({})", *self.inner.value())
    }
}

/// Real semiring weight for general numeric computations.
///
/// The real semiring uses standard arithmetic:
/// - Addition: arithmetic addition
/// - Multiplication: arithmetic multiplication
/// - Zero: 0.0
/// - One: 1.0
///
/// This is a general-purpose semiring for numeric computations.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// w = arcweight.RealWeight(3.14)
/// print(w.value())  # 3.14
/// ```
#[pyclass]
pub struct PyRealWeight {
    inner: RealWeight,
}

#[pymethods]
impl PyRealWeight {
    /// Creates a new real weight.
    ///
    /// # Arguments
    ///
    /// * `value` - Any real number
    #[new]
    fn new(value: f64) -> Self {
        PyRealWeight {
            inner: RealWeight::new(value),
        }
    }

    /// Returns the semiring one (1.0).
    #[staticmethod]
    fn one() -> Self {
        PyRealWeight {
            inner: RealWeight::one(),
        }
    }

    /// Returns the semiring zero (0.0).
    #[staticmethod]
    fn zero() -> Self {
        PyRealWeight {
            inner: RealWeight::zero(),
        }
    }

    /// Returns the weight value.
    fn value(&self) -> f64 {
        *self.inner.value()
    }

    /// Returns a string representation of the weight.
    fn __repr__(&self) -> String {
        format!("RealWeight({})", *self.inner.value())
    }
}

/// Integer semiring weight for counting operations.
///
/// The integer semiring uses:
/// - Addition: integer addition
/// - Multiplication: integer multiplication
/// - Zero: 0
/// - One: 1
///
/// Useful for counting paths or other discrete quantities.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// count = arcweight.IntegerWeight(42)
/// print(count.value())  # 42
/// ```
#[pyclass]
pub struct PyIntegerWeight {
    inner: IntegerWeight,
}

#[pymethods]
impl PyIntegerWeight {
    /// Creates a new integer weight.
    ///
    /// # Arguments
    ///
    /// * `value` - Any 64-bit signed integer
    #[new]
    fn new(value: i64) -> Self {
        PyIntegerWeight {
            inner: IntegerWeight::new(value),
        }
    }

    /// Returns the semiring one (1).
    #[staticmethod]
    fn one() -> Self {
        PyIntegerWeight {
            inner: IntegerWeight::one(),
        }
    }

    /// Returns the semiring zero (0).
    #[staticmethod]
    fn zero() -> Self {
        PyIntegerWeight {
            inner: IntegerWeight::zero(),
        }
    }

    /// Returns the weight value.
    fn value(&self) -> i64 {
        *self.inner.value()
    }

    /// Returns a string representation of the weight.
    fn __repr__(&self) -> String {
        format!("IntegerWeight({})", *self.inner.value())
    }
}

/// String semiring weight for string operations.
///
/// The string semiring uses:
/// - Addition: longest common prefix (for merging alternatives)
/// - Multiplication: string concatenation
/// - Zero: infinite string (no common prefix)
/// - One: empty string
///
/// Useful for transducers that accumulate output strings.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// s1 = arcweight.StringWeight("hello")
/// s2 = arcweight.StringWeight.empty()  # empty string
///
/// print(s1.to_string())  # "hello"
/// print(s1.as_bytes())   # [104, 101, 108, 108, 111]
/// ```
#[pyclass]
pub struct PyStringWeight {
    inner: StringWeight,
}

#[pymethods]
impl PyStringWeight {
    /// Creates a new string weight from a string.
    ///
    /// # Arguments
    ///
    /// * `value` - A UTF-8 string
    #[new]
    fn new(value: &str) -> Self {
        PyStringWeight {
            inner: StringWeight::from_string(value),
        }
    }

    /// Creates a string weight from raw bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - A sequence of bytes
    #[staticmethod]
    fn from_bytes(bytes: Vec<u8>) -> Self {
        PyStringWeight {
            inner: StringWeight::from_bytes(bytes),
        }
    }

    /// Returns the empty string weight.
    #[staticmethod]
    fn empty() -> Self {
        PyStringWeight {
            inner: StringWeight::EMPTY,
        }
    }

    /// Returns the semiring one (empty string).
    #[staticmethod]
    fn one() -> Self {
        PyStringWeight {
            inner: StringWeight::one(),
        }
    }

    /// Returns the semiring zero (infinite/undefined string).
    #[staticmethod]
    fn zero() -> Self {
        PyStringWeight {
            inner: StringWeight::zero(),
        }
    }

    /// Converts the weight to a UTF-8 string.
    ///
    /// # Returns
    ///
    /// The string value.
    ///
    /// # Errors
    ///
    /// Returns `ValueError` if the bytes are not valid UTF-8.
    fn to_string(&self) -> PyResult<String> {
        self.inner.to_string()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(
                format!("Invalid UTF-8: {}", e)
            ))
    }

    /// Returns the raw bytes of the string weight.
    ///
    /// # Returns
    ///
    /// A list of bytes.
    fn as_bytes(&self) -> Vec<u8> {
        self.inner.as_bytes().to_vec()
    }

    /// Returns a string representation of the weight.
    fn __repr__(&self) -> String {
        match self.inner.to_string() {
            Ok(s) => format!("StringWeight(\"{}\")", s),
            Err(_) => format!("StringWeight({:?})", self.inner.as_bytes()),
        }
    }
}

/// Min semiring weight for minimum selection.
///
/// The min semiring uses:
/// - Addition: minimum
/// - Multiplication: minimum (idempotent)
/// - Zero: positive infinity
/// - One: negative infinity
///
/// Both operations select the minimum, making this semiring idempotent.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// w = arcweight.MinWeight(5.0)
/// inf = arcweight.MinWeight.infinity()     # +inf
/// neg_inf = arcweight.MinWeight.neg_infinity()  # -inf
///
/// print(w.value())  # 5.0
/// ```
#[pyclass]
pub struct PyMinWeight {
    inner: MinWeight,
}

#[pymethods]
impl PyMinWeight {
    /// Creates a new min weight.
    ///
    /// # Arguments
    ///
    /// * `value` - Any real number
    #[new]
    fn new(value: f32) -> Self {
        PyMinWeight {
            inner: MinWeight::new(value),
        }
    }

    /// Returns positive infinity.
    #[staticmethod]
    fn infinity() -> Self {
        PyMinWeight {
            inner: MinWeight::INFINITY,
        }
    }

    /// Returns negative infinity.
    #[staticmethod]
    fn neg_infinity() -> Self {
        PyMinWeight {
            inner: MinWeight::NEG_INFINITY,
        }
    }

    /// Returns the semiring one (negative infinity).
    #[staticmethod]
    fn one() -> Self {
        PyMinWeight {
            inner: MinWeight::one(),
        }
    }

    /// Returns the semiring zero (positive infinity).
    #[staticmethod]
    fn zero() -> Self {
        PyMinWeight {
            inner: MinWeight::zero(),
        }
    }

    /// Returns the weight value.
    fn value(&self) -> f32 {
        use arcweight::semiring::Semiring;
        *self.inner.value()
    }

    /// Returns a string representation of the weight.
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

/// Max semiring weight for maximum selection.
///
/// The max semiring uses:
/// - Addition: maximum
/// - Multiplication: maximum (idempotent)
/// - Zero: negative infinity
/// - One: positive infinity
///
/// Both operations select the maximum, making this semiring idempotent.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// w = arcweight.MaxWeight(5.0)
/// inf = arcweight.MaxWeight.infinity()     # +inf
/// neg_inf = arcweight.MaxWeight.neg_infinity()  # -inf
///
/// print(w.value())  # 5.0
/// ```
#[pyclass]
pub struct PyMaxWeight {
    inner: MaxWeight,
}

#[pymethods]
impl PyMaxWeight {
    /// Creates a new max weight.
    ///
    /// # Arguments
    ///
    /// * `value` - Any real number
    #[new]
    fn new(value: f32) -> Self {
        PyMaxWeight {
            inner: MaxWeight::new(value),
        }
    }

    /// Returns positive infinity.
    #[staticmethod]
    fn infinity() -> Self {
        PyMaxWeight {
            inner: MaxWeight::INFINITY,
        }
    }

    /// Returns negative infinity.
    #[staticmethod]
    fn neg_infinity() -> Self {
        PyMaxWeight {
            inner: MaxWeight::NEG_INFINITY,
        }
    }

    /// Returns the semiring one (positive infinity).
    #[staticmethod]
    fn one() -> Self {
        PyMaxWeight {
            inner: MaxWeight::one(),
        }
    }

    /// Returns the semiring zero (negative infinity).
    #[staticmethod]
    fn zero() -> Self {
        PyMaxWeight {
            inner: MaxWeight::zero(),
        }
    }

    /// Returns the weight value.
    fn value(&self) -> f32 {
        use arcweight::semiring::Semiring;
        *self.inner.value()
    }

    /// Returns a string representation of the weight.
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
