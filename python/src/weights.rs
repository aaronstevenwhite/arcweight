//! Semirings selectable from Python and the conversion of their weights.
//!
//! Each semiring is named by a lower-case string (`"tropical"`, `"log"`, ...). A weight
//! crosses the boundary as a Python scalar (`float`, `bool` or `int`) and as one element of
//! a NumPy array whose dtype is fixed per semiring ([`PyWeight::Elem`]). The value
//! conventions (what number a weight stores) are those of the Rust types and are listed on
//! the variants of [`SemiringKind`] (for Python, on `arcweight.Semiring`).

use arcweight::semiring::{
    BooleanWeight, IntegerWeight, LogWeight, MaxWeight, MinWeight, ProbabilityWeight, RealWeight,
    Semiring, TropicalWeight,
};
use numpy::Element;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::SemiringError;

/// The semirings the Python API can select.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SemiringKind {
    /// [`TropicalWeight`]: `float32` costs, plus is min, times is +.
    Tropical,
    /// [`LogWeight`]: `float64` negated log values, plus is -log(e^-a + e^-b), times is +.
    Log,
    /// [`ProbabilityWeight`]: `float64` probabilities, plus is +, times is *.
    Probability,
    /// [`RealWeight`]: `float64` reals, plus is +, times is *.
    Real,
    /// [`BooleanWeight`]: `bool`, plus is or, times is and.
    Boolean,
    /// [`IntegerWeight`]: `int64`, plus is +, times is *.
    Integer,
    /// [`MinWeight`]: `float32`, plus is min, times is max.
    Min,
    /// [`MaxWeight`]: `float32`, plus is max, times is min.
    Max,
}

impl SemiringKind {
    /// Every kind, in the order the Python `Semiring` enumeration lists them.
    pub const ALL: [SemiringKind; 8] = [
        SemiringKind::Tropical,
        SemiringKind::Log,
        SemiringKind::Probability,
        SemiringKind::Real,
        SemiringKind::Boolean,
        SemiringKind::Integer,
        SemiringKind::Min,
        SemiringKind::Max,
    ];

    /// Returns the Python name of the semiring.
    pub fn name(self) -> &'static str {
        match self {
            SemiringKind::Tropical => "tropical",
            SemiringKind::Log => "log",
            SemiringKind::Probability => "probability",
            SemiringKind::Real => "real",
            SemiringKind::Boolean => "boolean",
            SemiringKind::Integer => "integer",
            SemiringKind::Min => "min",
            SemiringKind::Max => "max",
        }
    }

    /// Returns the NumPy dtype name of the semiring's weights.
    pub fn dtype(self) -> &'static str {
        match self {
            SemiringKind::Tropical | SemiringKind::Min | SemiringKind::Max => "float32",
            SemiringKind::Log | SemiringKind::Probability | SemiringKind::Real => "float64",
            SemiringKind::Boolean => "bool",
            SemiringKind::Integer => "int64",
        }
    }

    /// Parses a Python semiring name; refuses unknown names with `ValueError`.
    pub fn parse(name: &str) -> PyResult<Self> {
        // `UnitWeight`, the structure-only weight of the core crate, is `BooleanWeight`
        if name == "unit" {
            return Ok(SemiringKind::Boolean);
        }
        SemiringKind::ALL
            .into_iter()
            .find(|k| k.name() == name)
            .ok_or_else(|| {
                let names: Vec<_> = SemiringKind::ALL.iter().map(|k| k.name()).collect();
                PyValueError::new_err(format!(
                    "unknown semiring {name:?}; expected one of {}",
                    names.join(", ")
                ))
            })
    }
}

/// Extracts a semiring from a Python argument: a `str` or an `arcweight.Semiring` member
/// (a `str` enumeration, so both arrive as strings).
pub fn semiring_arg(value: &Bound<'_, PyAny>) -> PyResult<SemiringKind> {
    let name: String = value.extract().map_err(|_| {
        SemiringError::new_err("semiring must be an arcweight.Semiring or its name as a str")
    })?;
    SemiringKind::parse(&name)
}

/// A weight type exposed to Python.
pub trait PyWeight: Semiring + Send + Sync + Clone + 'static {
    /// The semiring this weight type belongs to.
    const KIND: SemiringKind;
    /// The NumPy element type of an array of these weights.
    type Elem: Element + Copy + Send + Sync;

    /// Converts a Python scalar into a weight, refusing values outside the semiring's set.
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self>;
    /// Converts a weight into a Python scalar.
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>;
    /// Converts a weight into its array element.
    fn to_elem(&self) -> Self::Elem;
    /// Converts an array element into a weight, refusing values outside the semiring's set.
    fn from_elem(elem: Self::Elem) -> Result<Self, String>;
}

fn check_not_nan(kind: SemiringKind, value: f64) -> Result<(), String> {
    if value.is_nan() {
        Err(format!("NaN is not a {} weight", kind.name()))
    } else {
        Ok(())
    }
}

macro_rules! float_weight {
    ($ty:ty, $kind:expr, $elem:ty, $check:expr) => {
        impl PyWeight for $ty {
            const KIND: SemiringKind = $kind;
            type Elem = $elem;

            fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
                let v: f64 = value.extract()?;
                Self::from_elem(v as $elem).map_err(PyValueError::new_err)
            }

            fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                Ok((*self.value() as f64).into_pyobject(py)?.into_any())
            }

            fn to_elem(&self) -> $elem {
                *self.value()
            }

            fn from_elem(elem: $elem) -> Result<Self, String> {
                let check: fn(f64) -> Result<(), String> = $check;
                check_not_nan($kind, elem as f64)?;
                check(elem as f64)?;
                Ok(<$ty>::new(elem))
            }
        }
    };
}

fn any_value(_: f64) -> Result<(), String> {
    Ok(())
}

fn non_negative(v: f64) -> Result<(), String> {
    if v < 0.0 {
        Err(format!("{v} is not a probability weight (must be >= 0)"))
    } else {
        Ok(())
    }
}

float_weight!(TropicalWeight, SemiringKind::Tropical, f32, any_value);
float_weight!(LogWeight, SemiringKind::Log, f64, any_value);
float_weight!(
    ProbabilityWeight,
    SemiringKind::Probability,
    f64,
    non_negative
);
float_weight!(RealWeight, SemiringKind::Real, f64, any_value);
float_weight!(MinWeight, SemiringKind::Min, f32, any_value);
float_weight!(MaxWeight, SemiringKind::Max, f32, any_value);

impl PyWeight for BooleanWeight {
    const KIND: SemiringKind = SemiringKind::Boolean;
    type Elem = bool;

    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(BooleanWeight::new(value.extract::<bool>()?))
    }

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(pyo3::types::PyBool::new(py, *self.value())
            .to_owned()
            .into_any())
    }

    fn to_elem(&self) -> bool {
        *self.value()
    }

    fn from_elem(elem: bool) -> Result<Self, String> {
        Ok(BooleanWeight::new(elem))
    }
}

impl PyWeight for IntegerWeight {
    const KIND: SemiringKind = SemiringKind::Integer;
    type Elem = i64;

    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(IntegerWeight::new(value.extract::<i64>()?))
    }

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok((*self.value()).into_pyobject(py)?.into_any())
    }

    fn to_elem(&self) -> i64 {
        *self.value()
    }

    fn from_elem(elem: i64) -> Result<Self, String> {
        Ok(IntegerWeight::new(elem))
    }
}
