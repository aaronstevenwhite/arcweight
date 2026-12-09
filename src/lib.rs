//! # ArcWeight
//!
//! Weighted finite-state machines over semirings: construction, rational
//! operations, exact composition with provenance, optimization, search,
//! sampling, and file and array interchange.
//!
//! ## The model
//!
//! A *machine* has a finite set of *states* numbered from 0, at most one
//! *start state*, and a *final weight* for each final state. An *arc* goes
//! from one state to another and carries a *label* on each *tape* and a
//! *weight*. A two-tape machine is a *transducer* (input and output tapes);
//! an *acceptor* has equal labels on both tapes; a
//! [*multi-tape machine*](multitape::MultiTapeFst) has any number of tapes.
//! Label 0 is *epsilon*, the empty string. Weights come from a
//! [*semiring*](semiring::Semiring) `(K, ⊕, ⊗, 0, 1)`. A *path* is a
//! sequence of arcs; its *path weight* is the product of its arc weights,
//! and an *accepting path* runs from the start state to a final state, its
//! weight multiplied by that state's final weight. The weighted relation of
//! a machine maps each tuple of label strings to the *path sum*, the sum of
//! the weights of the accepting paths that read it; the path sum to each
//! state is its *shortest distance*. *Provenance* records which input arcs
//! and final weights a derived machine's weights are products of. A
//! *symbol table* names the labels of a tape.
//!
//! OpenFst calls arcs *transitions* in places and uses *FST* for any
//! machine; this crate uses the terms above.
//!
//! ## Modules
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`mod@fst`] | the [`Fst`] traits and machine types: [`fst::VectorFst`], [`fst::ConstFst`], [`fst::CompactFst`], [`fst::CsrFst`], cached and lazy machines, [`fst::ConcurrentFst`] |
//! | [`semiring`] | tropical, log, probability, real, Boolean, integer, min, max, string, product, Gallic, and expectation semirings |
//! | [`algorithms`] | composition and its filters, rational operations, structure passes, shortest distance and path, determinization, minimization, pushing, epsilon removal, sampling, and the rest |
//! | [`multitape`] | multi-tape machines, join, auto-intersection |
//! | [`plan`] | compiling a recipe of operations into one trimmed machine with provenance |
//! | [`interchange`] | flat arrays of machines and provenance, versioned ([`interchange::SCHEMA_VERSION`]) |
//! | [`io`] | text, native binary, OpenFst binary, FST archive, and zero-copy (`rkyv`) formats |
//! | [`properties`] | machine properties (determinism, cycles, sorting, epsilons) |
//! | [`optimization`] | SIMD weight operations and cache-friendly layouts |
//! | [`utils`] | symbol tables, path iteration, encoding |
//! | [`prelude`] | the common items in one import |
//!
//! ## Feature flags
//!
//! | Flag | Default | Enables |
//! | --- | --- | --- |
//! | `parallel` | yes | rayon-based parallel algorithms in [`algorithms::parallel`] |
//! | `serde` | yes | serde for weights and the native binary format |
//! | `fast-alloc` | no | the mimalloc global allocator |
//! | `zero-copy` | no | the `rkyv` format and memory-mapped loading |
#![cfg_attr(
    feature = "gpu",
    doc = " | `gpu` | no | wgpu compute kernels in [`gpu`] |"
)]
#![cfg_attr(
    not(feature = "gpu"),
    doc = " | `gpu` | no | wgpu compute kernels in the `gpu` module |"
)]
//!
//! ## Example
//!
//! The acceptor of `a b+` with costs, its best path, and its minimal form.
//!
//! ```rust
//! use arcweight::prelude::*;
//!
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let s0 = fst.add_state();
//! let s1 = fst.add_state();
//! let s2 = fst.add_state();
//! fst.set_start(s0);
//! fst.set_final(s2, TropicalWeight::one());
//! fst.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::new(1.0), s1));
//! fst.add_arc(s1, Arc::new('b' as u32, 'b' as u32, TropicalWeight::new(0.5), s2));
//! fst.add_arc(s2, Arc::new('b' as u32, 'b' as u32, TropicalWeight::new(0.5), s2));
//!
//! // the best accepting path reads "ab" with cost 1.5
//! let best: VectorFst<TropicalWeight> = shortest_path(&fst, ShortestPathConfig::default())?;
//! assert_eq!(best.num_arcs_total(), 2);
//! // the path sum from the start state is the same cost
//! let d = arcweight::algorithms::distance::shortest_distance_with(
//!     &fst,
//!     &arcweight::algorithms::distance::ShortestDistanceOptions {
//!         direction: arcweight::algorithms::distance::Direction::Reverse,
//!         ..Default::default()
//!     },
//! )?;
//! assert_eq!(d[0], TropicalWeight::new(1.5));
//!
//! let minimal: VectorFst<TropicalWeight> = minimize(&fst)?;
//! assert_eq!(minimal.num_states(), 3);
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! Composition of two transducers is [`algorithms::compose`](fn@algorithms::compose);
//! it is exact in every commutative semiring, epsilons included.
//!
//! ## Properties and algorithm choice
//!
//! [`properties`] computes structural properties in $`O(V + E)`$. Some
//! algorithms choose their method from the machine: shortest distance closes
//! small cyclic components exactly and larger ones iteratively, and acyclic
//! machines take one pass in topological order.
//!
//! ## References
//!
//! - Mehryar Mohri. 1997. Finite-state transducers in language and speech
//!   processing. *Computational Linguistics* 23, 2 (June 1997), 269–311.
//! - Mehryar Mohri, Fernando Pereira, and Michael Riley. 2002. Weighted
//!   finite-state transducers in speech recognition. *Computer Speech &
//!   Language* 16, 1 (2002), 69–88. <https://doi.org/10.1006/csla.2001.0184>
//! - Cyril Allauzen, Michael Riley, Johan Schalkwyk, Wojciech Skut, and
//!   Mehryar Mohri. 2007. OpenFst: A general and efficient weighted
//!   finite-state transducer library. In *Implementation and Application of
//!   Automata (CIAA 2007)*, LNCS 4783. Springer, 11–23.
//!   <https://doi.org/10.1007/978-3-540-76336-9_3>

#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]
#![warn(missing_debug_implementations)]

/// The mimalloc allocator, for binaries that want it as their global allocator.
///
/// Available with the `fast-alloc` feature. The library does not install it; a binary
/// does, with `#[global_allocator] static A: arcweight::FastAlloc = arcweight::FastAlloc;`.
#[cfg(feature = "fast-alloc")]
pub use mimalloc::MiMalloc as FastAlloc;

pub mod algorithms;
pub mod arc;
pub mod fst;
#[cfg(feature = "gpu")]
#[cfg_attr(docsrs, doc(cfg(feature = "gpu")))]
pub mod gpu;
pub mod interchange;
pub mod io;
#[macro_use]
pub mod macros;
pub mod multitape;
pub mod optimization;
pub mod plan;
pub mod properties;
pub mod semiring;
pub mod utils;

pub mod prelude;

// Re-export key items at crate root
pub use arc::{Arc, ArcIterator};
pub use fst::{ExpandedFst, Fst, MutableFst, VectorFst};
pub use semiring::{BooleanWeight, ProbabilityWeight, Semiring, TropicalWeight};

/// Library-wide error type for FST operations.
///
/// This enum represents all possible errors that can occur during FST
/// construction, manipulation, and I/O operations. It implements the
/// standard [`std::error::Error`] trait for seamless integration with
/// Rust's error handling ecosystem.
///
/// # Variants
///
/// - [`Error::InvalidOperation`] - FST structural or semantic violations
/// - [`Error::Io`] - File system and I/O failures
/// - [`Error::Serialization`] - Format conversion errors
/// - [`Error::Algorithm`] - Algorithm precondition violations
///
/// # Examples
///
/// Handling errors with pattern matching:
///
/// ```
/// use arcweight::{Error, Result};
///
/// fn process_fst() -> Result<()> {
///     // ... FST operations ...
///     # Ok(())
/// }
///
/// match process_fst() {
///     Ok(()) => println!("Success"),
///     Err(Error::InvalidOperation(msg)) => eprintln!("Invalid operation: {}", msg),
///     Err(Error::Algorithm(msg)) => eprintln!("Algorithm error: {}", msg),
///     Err(e) => eprintln!("Other error: {}", e),
/// }
/// ```
///
/// Using the `?` operator for error propagation:
///
/// ```
/// use arcweight::prelude::*;
///
/// fn pipeline() -> Result<VectorFst<TropicalWeight>> {
///     let fst = VectorFst::<TropicalWeight>::new();
///     let minimized = minimize(&fst)?;
///     Ok(minimized)
/// }
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Invalid FST operation.
    ///
    /// Returned when an operation violates FST structural constraints,
    /// such as adding an arc to a non-existent state or setting multiple
    /// start states.
    #[error("Invalid FST operation: {0}")]
    InvalidOperation(String),

    /// I/O error.
    ///
    /// Wraps standard I/O errors that occur during file operations,
    /// such as reading or writing FST files.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Serialization error.
    ///
    /// Returned when FST serialization or deserialization fails,
    /// including format parsing errors and version mismatches.
    #[error("Serialization error: {0}")]
    Serialization(String),

    /// Algorithm-specific error.
    ///
    /// Returned when an algorithm's preconditions are not met,
    /// such as attempting determinization on a non-functional transducer
    /// or minimization on a non-deterministic FST.
    #[error("Algorithm error: {0}")]
    Algorithm(String),

    /// The semiring lacks a property the algorithm needs.
    ///
    /// For example, composition needs a commutative semiring. The semiring's
    /// properties come from [`Semiring::properties`].
    #[error("{algorithm} requires a {requirement} semiring")]
    SemiringRequirement {
        /// The algorithm that refused.
        algorithm: &'static str,
        /// The missing property, for example "commutative".
        requirement: &'static str,
    },

    /// An input machine violates a precondition of the algorithm.
    ///
    /// The message names the state or arc that violates it.
    #[error("{algorithm}: precondition violated: {message}")]
    Precondition {
        /// The algorithm that refused.
        algorithm: &'static str,
        /// What is violated and where.
        message: String,
    },

    /// An on-demand expansion exceeded its state budget.
    #[error("{algorithm} exceeded its budget of {limit} states")]
    BudgetExceeded {
        /// The algorithm that stopped.
        algorithm: &'static str,
        /// The budget that was exceeded.
        limit: usize,
    },

    /// An expansion exceeded its work budget: the number of moves (operand
    /// arc matches) it may examine.
    #[error("{algorithm} exceeded its work budget of {limit} examined moves")]
    WorkBudgetExceeded {
        /// The algorithm that stopped.
        algorithm: &'static str,
        /// The budget that was exceeded.
        limit: usize,
    },

    /// Two symbol tables that an operation identifies are incompatible: both
    /// are present and they map some key to different symbols (see
    /// [`utils::symbols_compatible`]).
    #[error("{algorithm}: incompatible symbol tables: {detail}")]
    IncompatibleSymbols {
        /// The algorithm that refused.
        algorithm: &'static str,
        /// Which tables differ.
        detail: String,
    },

    /// The GPU cannot run a request: no adapter, a device limit, a weight
    /// encoding or method the kernels do not provide, or values past their
    /// `f32` margin. The CPU path computes the same result;
    /// [`Backend::GpuOrCpu`](algorithms::distance::Backend) falls back to it
    /// on this error and on no other.
    #[error("{algorithm}: the GPU cannot run this request: {reason}")]
    GpuUnsupported {
        /// The operation that refused.
        algorithm: &'static str,
        /// Why, naming the limit, encoding or method.
        reason: String,
    },
}

/// Library-wide result type for fallible FST operations.
///
/// This is a type alias for `std::result::Result<T, Error>`, providing
/// a convenient shorthand for functions that may fail with an [`Error`].
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
///
/// fn create_acceptor() -> Result<VectorFst<TropicalWeight>> {
///     let mut fst = VectorFst::<TropicalWeight>::new();
///     let s0 = fst.add_state();
///     fst.set_start(s0);
///     fst.set_final(s0, TropicalWeight::one());
///     Ok(fst)
/// }
/// ```
pub type Result<T> = std::result::Result<T, Error>;
