//! Arc type bindings for Python.
//!
//! This module provides Python bindings for FST arcs. An arc represents a
//! labeled, weighted transition between states in a finite state transducer.
//!
//! # Arc Components
//!
//! Each arc has four components:
//!
//! - **Input label** (`ilabel`): The symbol consumed on this transition
//! - **Output label** (`olabel`): The symbol produced on this transition
//! - **Weight**: The cost/probability of taking this transition
//! - **Next state** (`nextstate`): The destination state
//!
//! # Epsilon Transitions
//!
//! Label 0 is reserved for epsilon (empty) transitions:
//! - Epsilon input: consumes no input symbol
//! - Epsilon output: produces no output symbol
//!
//! # Python Usage
//!
//! ```python
//! import arcweight
//!
//! # Create an arc: input=1, output=2, weight=0.5, nextstate=3
//! arc = arcweight.Arc(1, 2, 0.5, 3)
//!
//! # Access components
//! print(f"Input label: {arc.ilabel()}")
//! print(f"Output label: {arc.olabel()}")
//! print(f"Weight: {arc.weight()}")
//! print(f"Next state: {arc.nextstate()}")
//!
//! # Check for epsilon transitions
//! if arc.is_epsilon():
//!     print("This is an epsilon arc (both labels are 0)")
//!
//! # Create an epsilon arc
//! eps_arc = arcweight.Arc.epsilon(0.0, 5)
//! ```

use pyo3::prelude::*;
use arcweight::prelude::*;

/// Registers arc types with the Python module.
///
/// # Arguments
///
/// * `m` - The Python module to register with
///
/// # Errors
///
/// Returns a `PyResult` error if registration fails.
pub fn register_arc_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyArc>()?;
    Ok(())
}

/// A weighted, labeled transition in a finite state transducer.
///
/// Arcs connect states in an FST and carry:
/// - Input label: symbol consumed (0 = epsilon)
/// - Output label: symbol produced (0 = epsilon)
/// - Weight: tropical semiring weight (lower is better)
/// - Next state: destination state ID
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Create an arc
/// arc = arcweight.Arc(
///     ilabel=1,      # input symbol
///     olabel=2,      # output symbol
///     weight=0.5,    # tropical weight
///     nextstate=3    # destination state
/// )
///
/// # Query properties
/// print(f"Arc: {arc.ilabel()}:{arc.olabel()} / {arc.weight()} -> {arc.nextstate()}")
///
/// # Check epsilon status
/// print(f"Is epsilon: {arc.is_epsilon()}")
/// print(f"Has epsilon input: {arc.is_epsilon_input()}")
/// print(f"Has epsilon output: {arc.is_epsilon_output()}")
/// ```
///
/// # Notation
///
/// Arcs are commonly written as `ilabel:olabel/weight -> nextstate`.
/// For example, `1:2/0.5 -> 3` means an arc with input label 1, output
/// label 2, weight 0.5, going to state 3.
#[pyclass]
pub struct PyArc {
    pub(crate) inner: Arc<TropicalWeight>,
}

#[pymethods]
impl PyArc {
    /// Creates a new arc with the given components.
    ///
    /// # Arguments
    ///
    /// * `ilabel` - Input label (0 = epsilon, meaning no input consumed)
    /// * `olabel` - Output label (0 = epsilon, meaning no output produced)
    /// * `weight` - Arc weight in the tropical semiring
    /// * `nextstate` - Destination state ID
    ///
    /// # Returns
    ///
    /// A new `Arc` object.
    ///
    /// # Python Example
    ///
    /// ```python
    /// # Arc that reads 'a' (label 1), writes 'x' (label 3), weight 0.5, to state 2
    /// arc = arcweight.Arc(1, 3, 0.5, 2)
    ///
    /// # Epsilon-input arc (consumes nothing, outputs label 5)
    /// eps_in = arcweight.Arc(0, 5, 0.0, 1)
    ///
    /// # Epsilon-output arc (consumes label 2, outputs nothing)
    /// eps_out = arcweight.Arc(2, 0, 0.0, 1)
    /// ```
    #[new]
    fn new(ilabel: u32, olabel: u32, weight: f32, nextstate: u32) -> Self {
        PyArc {
            inner: Arc::new(ilabel, olabel, TropicalWeight::new(weight), nextstate),
        }
    }

    /// Creates an epsilon arc (both input and output labels are 0).
    ///
    /// Epsilon arcs allow transitions without consuming input or producing
    /// output. They are useful for optional elements, concatenation, and
    /// many FST constructions.
    ///
    /// # Arguments
    ///
    /// * `weight` - Arc weight in the tropical semiring
    /// * `nextstate` - Destination state ID
    ///
    /// # Returns
    ///
    /// A new epsilon `Arc` (ilabel=0, olabel=0).
    ///
    /// # Python Example
    ///
    /// ```python
    /// # Epsilon arc with weight 0.0 to state 5
    /// eps = arcweight.Arc.epsilon(0.0, 5)
    ///
    /// assert eps.ilabel() == 0
    /// assert eps.olabel() == 0
    /// assert eps.is_epsilon()
    /// ```
    #[staticmethod]
    fn epsilon(weight: f32, nextstate: u32) -> Self {
        PyArc {
            inner: Arc::epsilon(TropicalWeight::new(weight), nextstate),
        }
    }

    /// Returns the input label of the arc.
    ///
    /// # Returns
    ///
    /// The input label ID. A value of 0 indicates an epsilon (empty) input.
    ///
    /// # Python Example
    ///
    /// ```python
    /// arc = arcweight.Arc(1, 2, 0.5, 3)
    /// print(f"Input label: {arc.ilabel()}")  # Output: Input label: 1
    /// ```
    fn ilabel(&self) -> u32 {
        self.inner.ilabel
    }

    /// Returns the output label of the arc.
    ///
    /// # Returns
    ///
    /// The output label ID. A value of 0 indicates an epsilon (empty) output.
    ///
    /// # Python Example
    ///
    /// ```python
    /// arc = arcweight.Arc(1, 2, 0.5, 3)
    /// print(f"Output label: {arc.olabel()}")  # Output: Output label: 2
    /// ```
    fn olabel(&self) -> u32 {
        self.inner.olabel
    }

    /// Returns the weight of the arc.
    ///
    /// In the tropical semiring, lower weights represent better/more likely
    /// paths. A weight of 0.0 is the best possible (semiring one), and
    /// positive infinity is the worst (semiring zero).
    ///
    /// # Returns
    ///
    /// The arc weight as a float.
    ///
    /// # Python Example
    ///
    /// ```python
    /// arc = arcweight.Arc(1, 2, 0.5, 3)
    /// print(f"Weight: {arc.weight()}")  # Output: Weight: 0.5
    /// ```
    fn weight(&self) -> f32 {
        use arcweight::semiring::Semiring;
        *self.inner.weight.value()
    }

    /// Returns the destination state of the arc.
    ///
    /// # Returns
    ///
    /// The state ID of the arc's destination.
    ///
    /// # Python Example
    ///
    /// ```python
    /// arc = arcweight.Arc(1, 2, 0.5, 3)
    /// print(f"Next state: {arc.nextstate()}")  # Output: Next state: 3
    /// ```
    fn nextstate(&self) -> u32 {
        self.inner.nextstate
    }

    /// Checks if this is a full epsilon arc (both labels are 0).
    ///
    /// Full epsilon arcs transition between states without consuming any
    /// input or producing any output.
    ///
    /// # Returns
    ///
    /// `True` if both `ilabel` and `olabel` are 0.
    ///
    /// # Python Example
    ///
    /// ```python
    /// eps = arcweight.Arc.epsilon(0.0, 1)
    /// assert eps.is_epsilon()  # True
    ///
    /// normal = arcweight.Arc(1, 2, 0.0, 1)
    /// assert not normal.is_epsilon()  # False
    /// ```
    fn is_epsilon(&self) -> bool {
        self.inner.is_epsilon()
    }

    /// Checks if this arc has an epsilon input label.
    ///
    /// Epsilon-input arcs do not consume any input symbol when traversed.
    ///
    /// # Returns
    ///
    /// `True` if `ilabel` is 0.
    ///
    /// # Python Example
    ///
    /// ```python
    /// # Epsilon input, non-epsilon output
    /// arc = arcweight.Arc(0, 5, 0.0, 1)
    /// assert arc.is_epsilon_input()  # True
    /// assert not arc.is_epsilon_output()  # False
    /// ```
    fn is_epsilon_input(&self) -> bool {
        self.inner.is_epsilon_input()
    }

    /// Checks if this arc has an epsilon output label.
    ///
    /// Epsilon-output arcs do not produce any output symbol when traversed.
    ///
    /// # Returns
    ///
    /// `True` if `olabel` is 0.
    ///
    /// # Python Example
    ///
    /// ```python
    /// # Non-epsilon input, epsilon output
    /// arc = arcweight.Arc(5, 0, 0.0, 1)
    /// assert not arc.is_epsilon_input()  # False
    /// assert arc.is_epsilon_output()  # True
    /// ```
    fn is_epsilon_output(&self) -> bool {
        self.inner.is_epsilon_output()
    }

    /// Returns a string representation of the arc.
    ///
    /// Format: `Arc(ilabel:olabel / weight -> nextstate)`
    fn __repr__(&self) -> String {
        format!("Arc({}:{} / {} -> {})",
                self.inner.ilabel,
                self.inner.olabel,
                *self.inner.weight.value(),
                self.inner.nextstate)
    }
}
