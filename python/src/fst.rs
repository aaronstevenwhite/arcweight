//! FST type bindings for Python.
//!
//! This module provides Python wrappers for the core FST data structures:
//!
//! - [`PyVectorFst`]: A mutable FST implementation backed by vectors
//! - [`PyConstFst`]: An immutable, memory-efficient FST implementation
//! - [`PyFailureFst`]: An FST with failure transitions for pattern matching
//! - [`PyFstProperties`]: Computed properties of an FST
//!
//! # Python Usage
//!
//! ```python
//! import arcweight
//!
//! # Create a VectorFst
//! fst = arcweight.VectorFst()
//! s0 = fst.add_state()
//! s1 = fst.add_state()
//! fst.set_start(s0)
//! fst.set_final(s1, 0.0)
//! fst.add_arc(s0, 1, 2, 0.5, s1)
//!
//! # Convert to ConstFst for efficient storage
//! const_fst = fst.to_const()
//!
//! # Check properties
//! props = fst.properties()
//! if props.has_property("acyclic"):
//!     print("FST is acyclic")
//! ```
//!
//! # FST Types Comparison
//!
//! | Feature | VectorFst | ConstFst | FailureFst |
//! |---------|-----------|----------|------------|
//! | Mutable | Yes | No | Partially |
//! | Memory efficient | No | Yes | No |
//! | Failure transitions | No | No | Yes |

use pyo3::prelude::*;
use arcweight::prelude::*;
use arcweight::fst::FailureFst;

/// Registers all FST types with the Python module.
///
/// # Arguments
///
/// * `m` - The Python module to register types with
///
/// # Errors
///
/// Returns a `PyResult` error if registration fails.
pub fn register_fst_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVectorFst>()?;
    m.add_class::<PyConstFst>()?;
    m.add_class::<PyFailureFst>()?;
    m.add_class::<PyFstProperties>()?;
    Ok(())
}

/// A mutable Finite State Transducer backed by vectors.
///
/// `VectorFst` is the primary FST type for building and manipulating transducers.
/// It provides O(1) state addition and efficient arc iteration, making it suitable
/// for constructing FSTs incrementally.
///
/// All weights use the tropical semiring (min, +) where:
/// - Addition selects the minimum weight
/// - Multiplication adds weights
/// - Zero is positive infinity
/// - One is 0.0
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Create an FST that accepts "ab" and outputs "xy"
/// fst = arcweight.VectorFst()
/// s0 = fst.add_state()
/// s1 = fst.add_state()
/// s2 = fst.add_state()
///
/// fst.set_start(s0)
/// fst.set_final(s2, 0.0)  # Final weight of 0.0
///
/// # Add arcs: (ilabel, olabel, weight, nextstate)
/// fst.add_arc(s0, 1, 3, 0.5, s1)  # a:x / 0.5
/// fst.add_arc(s1, 2, 4, 0.3, s2)  # b:y / 0.3
///
/// print(f"States: {fst.num_states()}")  # States: 3
/// print(f"Arcs: {fst.num_arcs_total()}")  # Arcs: 2
/// ```
#[pyclass]
pub struct PyVectorFst {
    pub(crate) inner: VectorFst<TropicalWeight>,
}

#[pymethods]
impl PyVectorFst {
    /// Creates a new empty VectorFst.
    ///
    /// The FST has no states, no start state, and no arcs.
    ///
    /// # Returns
    ///
    /// A new empty `VectorFst`.
    ///
    /// # Python Example
    ///
    /// ```python
    /// fst = arcweight.VectorFst()
    /// assert fst.num_states() == 0
    /// assert fst.is_empty()
    /// ```
    #[new]
    fn new() -> Self {
        PyVectorFst {
            inner: VectorFst::new(),
        }
    }

    /// Adds a new state to the FST.
    ///
    /// # Returns
    ///
    /// The state ID of the newly added state (0-indexed).
    ///
    /// # Python Example
    ///
    /// ```python
    /// fst = arcweight.VectorFst()
    /// s0 = fst.add_state()  # Returns 0
    /// s1 = fst.add_state()  # Returns 1
    /// ```
    fn add_state(&mut self) -> u32 {
        self.inner.add_state()
    }

    /// Returns the number of states in the FST.
    ///
    /// # Returns
    ///
    /// The total number of states.
    fn num_states(&self) -> usize {
        self.inner.num_states()
    }

    /// Sets the start state of the FST.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID to set as the start state
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if the state does not exist.
    ///
    /// # Python Example
    ///
    /// ```python
    /// fst = arcweight.VectorFst()
    /// s0 = fst.add_state()
    /// fst.set_start(s0)
    /// assert fst.start() == 0
    /// ```
    fn set_start(&mut self, state: u32) -> PyResult<()> {
        self.inner.set_start(state);
        Ok(())
    }

    /// Returns the start state of the FST.
    ///
    /// # Returns
    ///
    /// The start state ID, or `None` if no start state is set.
    fn start(&self) -> Option<u32> {
        self.inner.start()
    }

    /// Sets a state as final with the given weight.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID to make final
    /// * `weight` - The final weight (tropical semiring)
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if the state does not exist.
    ///
    /// # Python Example
    ///
    /// ```python
    /// fst = arcweight.VectorFst()
    /// s0 = fst.add_state()
    /// fst.set_final(s0, 1.5)  # Final weight of 1.5
    /// assert fst.is_final(s0)
    /// assert fst.final_weight(s0) == 1.5
    /// ```
    fn set_final(&mut self, state: u32, weight: f32) -> PyResult<()> {
        self.inner.set_final(state, TropicalWeight::new(weight));
        Ok(())
    }

    /// Checks if a state is a final state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID to check
    ///
    /// # Returns
    ///
    /// `True` if the state is final, `False` otherwise.
    fn is_final(&self, state: u32) -> bool {
        self.inner.is_final(state)
    }

    /// Adds an arc from a state.
    ///
    /// # Arguments
    ///
    /// * `from_state` - The source state ID
    /// * `ilabel` - The input label (0 = epsilon)
    /// * `olabel` - The output label (0 = epsilon)
    /// * `weight` - The arc weight (tropical semiring)
    /// * `to_state` - The destination state ID
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if the source state does not exist.
    ///
    /// # Python Example
    ///
    /// ```python
    /// fst = arcweight.VectorFst()
    /// s0 = fst.add_state()
    /// s1 = fst.add_state()
    /// # Add arc: input=1, output=2, weight=0.5, nextstate=1
    /// fst.add_arc(s0, 1, 2, 0.5, s1)
    /// ```
    fn add_arc(&mut self, from_state: u32, ilabel: u32, olabel: u32, weight: f32, to_state: u32) -> PyResult<()> {
        let arc = Arc::new(ilabel, olabel, TropicalWeight::new(weight), to_state);
        self.inner.add_arc(from_state, arc);
        Ok(())
    }

    /// Returns the number of arcs leaving a state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID
    ///
    /// # Returns
    ///
    /// The number of outgoing arcs from the state.
    fn num_arcs(&self, state: u32) -> usize {
        self.inner.num_arcs(state)
    }

    /// Composes this FST with another FST.
    ///
    /// Composition matches the output labels of the first FST with the input
    /// labels of the second FST. This is equivalent to function composition
    /// for the relations represented by the FSTs.
    ///
    /// # Arguments
    ///
    /// * `other` - The FST to compose with
    ///
    /// # Returns
    ///
    /// A new FST representing the composition.
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if composition fails (e.g., incompatible FSTs).
    ///
    /// # Python Example
    ///
    /// ```python
    /// # Compose two FSTs
    /// result = fst1.compose(fst2)
    /// # Or use the function form
    /// result = arcweight.compose(fst1, fst2)
    /// ```
    fn compose(&self, other: &PyVectorFst) -> PyResult<PyVectorFst> {
        use arcweight::prelude::compose_default;
        use crate::error::to_py_err;
        compose_default(&self.inner, &other.inner)
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
    }

    /// Minimizes the FST.
    ///
    /// Produces an equivalent FST with the minimum number of states.
    /// The input FST must be deterministic.
    ///
    /// # Returns
    ///
    /// A new minimized FST.
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if minimization fails.
    fn minimize(&self) -> PyResult<PyVectorFst> {
        use arcweight::prelude::minimize as minimize_fst;
        use crate::error::to_py_err;
        minimize_fst(&self.inner)
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
    }

    /// Determinizes the FST.
    ///
    /// Produces an equivalent deterministic FST where each state has at most
    /// one outgoing arc for each input label.
    ///
    /// # Returns
    ///
    /// A new deterministic FST.
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if determinization fails (e.g., non-functional FST).
    fn determinize(&self) -> PyResult<PyVectorFst> {
        use arcweight::prelude::determinize as determinize_fst;
        use crate::error::to_py_err;
        determinize_fst(&self.inner)
            .map(|result| PyVectorFst { inner: result })
            .map_err(to_py_err)
    }

    /// Iterates over all paths in the FST.
    ///
    /// Returns all accepting paths from the start state to final states.
    /// For large or cyclic FSTs, this may return many paths or not terminate.
    ///
    /// # Returns
    ///
    /// A list of `FstPath` objects representing all paths.
    ///
    /// # Python Example
    ///
    /// ```python
    /// for path in fst.paths_iter():
    ///     print(f"Input: {path.input_labels()}")
    ///     print(f"Output: {path.output_labels()}")
    ///     print(f"Weight: {path.weight()}")
    /// ```
    fn paths_iter(&self) -> PyResult<Vec<crate::utils::PyFstPath>> {
        use crate::utils::PyFstPath;
        use arcweight::utils::PathIterExt;

        let paths: Vec<_> = self.inner.paths_iter()
            .map(|path| PyFstPath {
                inner: path,
            })
            .collect();
        Ok(paths)
    }

    /// Returns all arcs leaving a state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID
    ///
    /// # Returns
    ///
    /// A list of `Arc` objects.
    ///
    /// # Python Example
    ///
    /// ```python
    /// for arc in fst.arcs(0):
    ///     print(f"{arc.ilabel()}:{arc.olabel()} / {arc.weight()}")
    /// ```
    fn arcs(&self, state: u32) -> PyResult<Vec<crate::arc::PyArc>> {
        use crate::arc::PyArc;
        let arcs: Vec<_> = self.inner.arcs(state)
            .map(|arc| PyArc {
                inner: arc,
            })
            .collect();
        Ok(arcs)
    }

    /// Returns the final weight of a state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID
    ///
    /// # Returns
    ///
    /// The final weight if the state is final, `None` otherwise.
    fn final_weight(&self, state: u32) -> Option<f32> {
        use arcweight::semiring::Semiring;
        self.inner.final_weight(state)
            .map(|w| *w.value())
    }

    /// Returns the total number of arcs in the FST.
    ///
    /// # Returns
    ///
    /// The sum of arcs across all states.
    fn num_arcs_total(&self) -> usize {
        self.inner.num_arcs_total()
    }

    /// Checks if the FST is empty (has no states).
    ///
    /// # Returns
    ///
    /// `True` if the FST has no states.
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Computes and returns the properties of this FST.
    ///
    /// Properties include: acceptor, no_epsilons, input_deterministic,
    /// acyclic, connected, and more.
    ///
    /// # Returns
    ///
    /// An `FstProperties` object for querying FST properties.
    ///
    /// # Python Example
    ///
    /// ```python
    /// props = fst.properties()
    /// if props.has_property("acyclic"):
    ///     distances = arcweight.shortest_distance_acyclic(fst)
    /// ```
    fn properties(&self) -> PyResult<PyFstProperties> {
        use arcweight::prelude::compute_properties;
        let props = compute_properties(&self.inner);
        Ok(PyFstProperties { inner: props })
    }

    /// Converts this VectorFst to a ConstFst.
    ///
    /// ConstFst is immutable but more memory-efficient for storage and
    /// certain read-only operations.
    ///
    /// # Returns
    ///
    /// A new `ConstFst` with the same structure.
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if conversion fails.
    fn to_const(&self) -> PyResult<PyConstFst> {
        use crate::error::to_py_err;
        ConstFst::from_fst(&self.inner)
            .map(|const_fst| PyConstFst { inner: const_fst })
            .map_err(to_py_err)
    }

    /// Creates a deep copy of this FST.
    ///
    /// # Returns
    ///
    /// A new `VectorFst` with the same states and arcs.
    fn copy(&self) -> PyVectorFst {
        PyVectorFst { inner: self.inner.clone() }
    }

    /// Returns an iterator over all state IDs.
    ///
    /// # Returns
    ///
    /// A list of state IDs.
    fn states(&self) -> Vec<u32> {
        self.inner.states().collect()
    }

    /// Deletes all arcs from a state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID
    fn delete_arcs(&mut self, state: u32) {
        self.inner.delete_arcs(state);
    }

    /// Deletes a specific arc from a state by index.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID
    /// * `arc_idx` - The index of the arc to delete
    fn delete_arc(&mut self, state: u32, arc_idx: usize) {
        self.inner.delete_arc(state, arc_idx);
    }

    /// Pre-allocates memory for the given number of states.
    ///
    /// # Arguments
    ///
    /// * `n` - The number of states to reserve space for
    fn reserve_states(&mut self, n: usize) {
        self.inner.reserve_states(n);
    }

    /// Pre-allocates memory for arcs in a specific state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID
    /// * `n` - The number of arcs to reserve space for
    fn reserve_arcs(&mut self, state: u32, n: usize) {
        self.inner.reserve_arcs(state, n);
    }

    /// Returns a string representation of the FST.
    fn __repr__(&self) -> String {
        format!("VectorFst(states={}, arcs={})",
                self.inner.num_states(),
                self.inner.num_arcs_total())
    }
}


/// An immutable, memory-efficient Finite State Transducer.
///
/// `ConstFst` stores the FST in a compact, contiguous memory layout optimized
/// for read-only access. It is created from a `VectorFst` and cannot be modified.
///
/// Use `ConstFst` when:
/// - The FST structure will not change after construction
/// - Memory efficiency is important
/// - Fast iteration over arcs is required
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Create from VectorFst
/// vfst = arcweight.VectorFst()
/// # ... build the FST ...
/// const_fst = arcweight.ConstFst(vfst)
///
/// # Or use the conversion method
/// const_fst = vfst.to_const()
///
/// # Convert back if needed
/// mutable_fst = const_fst.to_vector()
/// ```
#[pyclass]
pub struct PyConstFst {
    inner: ConstFst<TropicalWeight>,
}

#[pymethods]
impl PyConstFst {
    /// Creates a ConstFst from a VectorFst.
    ///
    /// # Arguments
    ///
    /// * `fst` - The VectorFst to convert
    ///
    /// # Returns
    ///
    /// A new immutable `ConstFst`.
    ///
    /// # Errors
    ///
    /// Returns `RuntimeError` if conversion fails.
    #[new]
    fn new(fst: &PyVectorFst) -> PyResult<Self> {
        use crate::error::to_py_err;
        ConstFst::from_fst(&fst.inner)
            .map(|const_fst| PyConstFst { inner: const_fst })
            .map_err(to_py_err)
    }

    /// Returns the number of states in the FST.
    fn num_states(&self) -> usize {
        self.inner.num_states()
    }

    /// Returns the start state of the FST.
    ///
    /// # Returns
    ///
    /// The start state ID, or `None` if no start state is set.
    fn start(&self) -> Option<u32> {
        self.inner.start()
    }

    /// Checks if a state is a final state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID to check
    ///
    /// # Returns
    ///
    /// `True` if the state is final, `False` otherwise.
    fn is_final(&self, state: u32) -> bool {
        self.inner.is_final(state)
    }

    /// Returns the final weight of a state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID
    ///
    /// # Returns
    ///
    /// The final weight if the state is final, `None` otherwise.
    fn final_weight(&self, state: u32) -> Option<f32> {
        use arcweight::semiring::Semiring;
        self.inner.final_weight(state)
            .map(|w| *w.value())
    }

    /// Returns the number of arcs leaving a state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID
    fn num_arcs(&self, state: u32) -> usize {
        self.inner.num_arcs(state)
    }

    /// Returns all arcs leaving a state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state ID
    ///
    /// # Returns
    ///
    /// A list of `Arc` objects.
    fn arcs(&self, state: u32) -> PyResult<Vec<crate::arc::PyArc>> {
        use crate::arc::PyArc;
        let arcs: Vec<_> = self.inner.arcs(state)
            .map(|arc| PyArc {
                inner: arc,
            })
            .collect();
        Ok(arcs)
    }

    /// Returns the total number of arcs in the FST.
    fn num_arcs_total(&self) -> usize {
        self.inner.num_arcs_total()
    }

    /// Checks if the FST is empty (has no states).
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Computes and returns the properties of this FST.
    ///
    /// # Returns
    ///
    /// An `FstProperties` object for querying FST properties.
    fn properties(&self) -> PyResult<PyFstProperties> {
        use arcweight::prelude::compute_properties;
        let props = compute_properties(&self.inner);
        Ok(PyFstProperties { inner: props })
    }

    /// Converts this ConstFst back to a mutable VectorFst.
    ///
    /// # Returns
    ///
    /// A new `VectorFst` with the same structure.
    fn to_vector(&self) -> PyVectorFst {
        // Build VectorFst from ConstFst by copying all states and arcs
        let mut result = VectorFst::<TropicalWeight>::new();

        // Add all states
        for _ in 0..self.inner.num_states() {
            result.add_state();
        }

        // Set start state
        if let Some(start) = self.inner.start() {
            result.set_start(start);
        }

        // Copy arcs and final weights
        for state in self.inner.states() {
            if let Some(weight) = self.inner.final_weight(state) {
                result.set_final(state, weight.clone());
            }
            for arc in self.inner.arcs(state) {
                result.add_arc(state, arc.clone());
            }
        }

        PyVectorFst { inner: result }
    }

    /// Returns an iterator over all state IDs.
    ///
    /// # Returns
    ///
    /// A list of state IDs.
    fn states(&self) -> Vec<u32> {
        self.inner.states().collect()
    }

    /// Returns a string representation of the FST.
    fn __repr__(&self) -> String {
        format!("ConstFst(states={})", self.inner.num_states())
    }
}

/// Computed properties of a Finite State Transducer.
///
/// `FstProperties` provides information about structural properties of an FST,
/// such as whether it is deterministic, acyclic, connected, etc. These properties
/// are computed lazily and can be used to select appropriate algorithms.
///
/// # Available Properties
///
/// - `acceptor`: FST is an acceptor (input labels equal output labels)
/// - `no_epsilons`: FST has no epsilon transitions
/// - `epsilons`: FST has epsilon transitions
/// - `input_deterministic`: Each state has at most one arc per input label
/// - `output_deterministic`: Each state has at most one arc per output label
/// - `functional`: FST defines a function (single output per input)
/// - `accessible`: All states are reachable from the start state
/// - `coaccessible`: All states can reach a final state
/// - `connected`: FST is both accessible and coaccessible
/// - `acyclic`: FST contains no cycles
/// - `cyclic`: FST contains at least one cycle
/// - `top_sorted`: States are in topological order
/// - `input_sorted`: Arcs are sorted by input label
/// - `output_sorted`: Arcs are sorted by output label
/// - `weighted`: FST has non-trivial weights
/// - `unweighted`: All weights are the semiring one
/// - `string`: FST encodes exactly one string
///
/// # Python Example
///
/// ```python
/// props = fst.properties()
///
/// if props.has_property("acyclic"):
///     # Use more efficient acyclic algorithm
///     dist = arcweight.shortest_distance_acyclic(fst)
/// else:
///     dist = arcweight.shortest_distance(fst)
///
/// # Check if property value is known
/// if props.is_known("input_deterministic"):
///     if props.has_property("input_deterministic"):
///         print("FST is deterministic")
/// ```
#[pyclass]
pub struct PyFstProperties {
    pub(crate) inner: arcweight::properties::FstProperties,
}

#[pymethods]
impl PyFstProperties {
    /// Checks if the FST has a specific property.
    ///
    /// # Arguments
    ///
    /// * `property_name` - The name of the property to check
    ///
    /// # Returns
    ///
    /// `True` if the FST has the property, `False` if it does not have the
    /// property or if the property is unknown.
    ///
    /// # Valid Property Names
    ///
    /// `acceptor`, `no_epsilons`, `epsilons`, `input_deterministic`,
    /// `output_deterministic`, `functional`, `accessible`, `coaccessible`,
    /// `connected`, `acyclic`, `cyclic`, `top_sorted`, `input_sorted`,
    /// `output_sorted`, `weighted`, `unweighted`, `string`
    fn has_property(&self, property_name: &str) -> bool {
        use arcweight::properties::PropertyFlags;
        let flag = match property_name {
            "acceptor" => PropertyFlags::ACCEPTOR,
            "no_epsilons" => PropertyFlags::NO_EPSILONS,
            "epsilons" => PropertyFlags::EPSILONS,
            "input_deterministic" => PropertyFlags::INPUT_DETERMINISTIC,
            "output_deterministic" => PropertyFlags::OUTPUT_DETERMINISTIC,
            "functional" => PropertyFlags::FUNCTIONAL,
            "accessible" => PropertyFlags::ACCESSIBLE,
            "coaccessible" => PropertyFlags::COACCESSIBLE,
            "connected" => PropertyFlags::CONNECTED,
            "acyclic" => PropertyFlags::ACYCLIC,
            "cyclic" => PropertyFlags::CYCLIC,
            "top_sorted" => PropertyFlags::TOP_SORTED,
            "input_sorted" => PropertyFlags::INPUT_SORTED,
            "output_sorted" => PropertyFlags::OUTPUT_SORTED,
            "weighted" => PropertyFlags::WEIGHTED,
            "unweighted" => PropertyFlags::UNWEIGHTED,
            "string" => PropertyFlags::STRING,
            _ => return false,
        };
        self.inner.has_property(flag)
    }

    /// Checks if a property value is known (has been computed).
    ///
    /// # Arguments
    ///
    /// * `property_name` - The name of the property to check
    ///
    /// # Returns
    ///
    /// `True` if the property has been computed, `False` otherwise.
    fn is_known(&self, property_name: &str) -> bool {
        use arcweight::properties::PropertyFlags;
        let flag = match property_name {
            "acceptor" => PropertyFlags::ACCEPTOR,
            "no_epsilons" => PropertyFlags::NO_EPSILONS,
            "epsilons" => PropertyFlags::EPSILONS,
            "input_deterministic" => PropertyFlags::INPUT_DETERMINISTIC,
            "output_deterministic" => PropertyFlags::OUTPUT_DETERMINISTIC,
            "functional" => PropertyFlags::FUNCTIONAL,
            "accessible" => PropertyFlags::ACCESSIBLE,
            "coaccessible" => PropertyFlags::COACCESSIBLE,
            "connected" => PropertyFlags::CONNECTED,
            "acyclic" => PropertyFlags::ACYCLIC,
            "cyclic" => PropertyFlags::CYCLIC,
            "top_sorted" => PropertyFlags::TOP_SORTED,
            "input_sorted" => PropertyFlags::INPUT_SORTED,
            "output_sorted" => PropertyFlags::OUTPUT_SORTED,
            "weighted" => PropertyFlags::WEIGHTED,
            "unweighted" => PropertyFlags::UNWEIGHTED,
            "string" => PropertyFlags::STRING,
            _ => return false,
        };
        self.inner.is_known(flag)
    }

    /// Returns a string representation of the properties.
    fn __repr__(&self) -> String {
        let mut props = Vec::new();
        if self.has_property("acceptor") { props.push("acceptor"); }
        if self.has_property("no_epsilons") { props.push("no_epsilons"); }
        if self.has_property("input_deterministic") { props.push("input_deterministic"); }
        if self.has_property("acyclic") { props.push("acyclic"); }
        if self.has_property("connected") { props.push("connected"); }
        format!("FstProperties({})", props.join(", "))
    }
}

/// An FST with failure transitions for efficient pattern matching.
///
/// `FailureFst` extends a regular FST with failure transitions that are followed
/// when no matching arc is found. This is useful for implementing Aho-Corasick
/// style pattern matching and other algorithms that require backtracking.
///
/// When traversing the FST, if no arc matches the current input label, the
/// failure transition is followed to find an alternative state to continue from.
///
/// # Python Example
///
/// ```python
/// import arcweight
///
/// # Create base FST
/// base_fst = arcweight.VectorFst()
/// s0 = base_fst.add_state()
/// s1 = base_fst.add_state()
/// s2 = base_fst.add_state()
/// base_fst.set_start(s0)
/// base_fst.set_final(s2, 0.0)
///
/// # Wrap in FailureFst
/// fail_fst = arcweight.FailureFst(base_fst)
///
/// # Set failure transition from s1 to s0
/// fail_fst.set_failure(s1, s0)
///
/// # Query failure state
/// assert fail_fst.failure_state(s1) == 0
/// assert fail_fst.failure_state(s0) is None
/// ```
#[pyclass]
pub struct PyFailureFst {
    inner: FailureFst<VectorFst<TropicalWeight>, TropicalWeight>,
}

#[pymethods]
impl PyFailureFst {
    /// Creates a FailureFst wrapping a VectorFst.
    ///
    /// The underlying FST is cloned, so modifications to the original
    /// VectorFst will not affect this FailureFst.
    ///
    /// # Arguments
    ///
    /// * `fst` - The base VectorFst to wrap
    ///
    /// # Returns
    ///
    /// A new `FailureFst` with no failure transitions set.
    #[new]
    fn new(fst: &PyVectorFst) -> Self {
        PyFailureFst {
            inner: FailureFst::new(fst.inner.clone()),
        }
    }

    /// Sets a failure transition from one state to another.
    ///
    /// When traversing the FST from `state` and no arc matches the current
    /// input, the traversal continues from `failure_state`.
    ///
    /// # Arguments
    ///
    /// * `state` - The source state
    /// * `failure_state` - The state to transition to on failure
    fn set_failure(&mut self, state: u32, failure_state: u32) {
        self.inner.set_failure(state, failure_state);
    }

    /// Returns the failure state for a given state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state to query
    ///
    /// # Returns
    ///
    /// The failure state ID, or `None` if no failure transition is set.
    fn failure_state(&self, state: u32) -> Option<u32> {
        self.inner.failure_state(state)
    }

    /// Returns the number of states in the FST.
    fn num_states(&self) -> usize {
        self.inner.num_states()
    }

    /// Returns the start state of the FST.
    fn start(&self) -> Option<u32> {
        self.inner.start()
    }

    /// Checks if a state is a final state.
    fn is_final(&self, state: u32) -> bool {
        self.inner.is_final(state)
    }

    /// Returns the number of arcs leaving a state.
    fn num_arcs(&self, state: u32) -> usize {
        self.inner.num_arcs(state)
    }

    /// Returns all arcs leaving a state.
    ///
    /// This returns only regular arcs, not failure transitions.
    fn arcs(&self, state: u32) -> PyResult<Vec<crate::arc::PyArc>> {
        use crate::arc::PyArc;
        let arcs: Vec<_> = self.inner.arcs(state)
            .map(|arc| {
                // Clone the arc to create PyArc
                PyArc {
                    inner: arc.clone(),
                }
            })
            .collect();
        Ok(arcs)
    }

    /// Returns the final weight of a state.
    fn final_weight(&self, state: u32) -> Option<f32> {
        use arcweight::semiring::Semiring;
        self.inner.final_weight(state)
            .map(|w| *w.value())
    }

    /// Returns the total number of arcs in the FST.
    fn num_arcs_total(&self) -> usize {
        self.inner.num_arcs_total()
    }

    /// Checks if the FST is empty (has no states).
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Computes and returns the properties of this FST.
    fn properties(&self) -> PyResult<PyFstProperties> {
        use arcweight::prelude::compute_properties;
        let props = compute_properties(&self.inner);
        Ok(PyFstProperties { inner: props })
    }

    /// Returns a string representation of the FST.
    fn __repr__(&self) -> String {
        format!("FailureFst(states={})", self.inner.num_states())
    }
}
