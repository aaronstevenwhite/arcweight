//! # ArcWeight - Weighted Finite State Transducers for Rust
//!
//! A high-performance, type-safe library for constructing, combining, optimizing,
//! and searching weighted finite state transducers (WFSTs) and automata.
//!
//! ## Overview
//!
//! ArcWeight provides a toolkit for working with finite state machines,
//! from simple acceptors to complex weighted transducers. Built with performance and
//! correctness in mind, it leverages Rust's type system to ensure compile-time safety
//! while maintaining the flexibility needed for FST operations.
//!
//! The library implements the theoretical framework of weighted finite-state transducers
//! as formalized by Mohri, providing efficient algorithms for composition, determinization,
//! minimization, and shortest-path computation over arbitrary semirings.
//!
//! ## Key Features
//!
//! ### FST Support
//! - **Multiple implementations:** [`fst::VectorFst`] for construction, [`fst::ConstFst`] for deployment
//! - **Lazy evaluation:** On-demand computation with [`fst::LazyFstImpl`]
//! - **Memory efficiency:** Compact representations and caching strategies
//!
//! ### Extensible Semiring Library
//! - **Wide variety of semirings**, including:
//!   - [`semiring::TropicalWeight`]
//!   - [`semiring::ProbabilityWeight`]
//!   - [`semiring::BooleanWeight`]
//!   - [`semiring::LogWeight`]
//!   - [`semiring::ProductWeight`]
//!   - [`semiring::StringWeight`]
//! - **Extensible framework:** Implement custom semirings via traits
//!
//! ### Extensive Algorithm Library
//! - **Core operations:** [`algorithms::compose`](fn@algorithms::compose), [`algorithms::concat`], [`algorithms::union`], [`algorithms::closure`]
//! - **Optimizations:** [`algorithms::minimize`], [`algorithms::determinize`], [`algorithms::remove_epsilons`]
//! - **Path algorithms:** [`algorithms::shortest_path`], [`algorithms::randgen`]
//! - **Additional transforms:** [`algorithms::synchronize`], [`algorithms::push_weights`]
//!
//! ### Property Analysis
//! - **Automatic property tracking:** Detect determinism, cyclicity, connectivity
//! - **Optimization guidance:** Algorithm selection based on FST properties
//! - **Efficient computation:** $`O(|V| + |E|)`$ property analysis
//!
//! ## Quick Start
//!
//! ```rust
//! use arcweight::prelude::*;
//!
//! // Build a simple acceptor for the pattern "ab+"
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let s0 = fst.add_state();
//! let s1 = fst.add_state();
//! let s2 = fst.add_state();
//!
//! fst.set_start(s0);
//! fst.set_final(s2, TropicalWeight::one());
//!
//! // Add transitions: 'a' -> 'b' -> 'b'*
//! fst.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::new(1.0), s1));
//! fst.add_arc(s1, Arc::new('b' as u32, 'b' as u32, TropicalWeight::new(0.5), s2));
//! fst.add_arc(s2, Arc::new('b' as u32, 'b' as u32, TropicalWeight::new(0.5), s2));
//!
//! // Find shortest accepting path
//! let shortest: VectorFst<TropicalWeight> = shortest_path(&fst, ShortestPathConfig::default())?;
//!
//! // Minimize the FST
//! let minimal: VectorFst<TropicalWeight> = minimize(&fst)?;
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! ## Common Use Cases
//!
//! ### Building a Transducer
//!
//! ```
//! use arcweight::prelude::*;
//!
//! // Create a transducer that uppercases ASCII letters
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let state = fst.add_state();
//! fst.set_start(state);
//! fst.set_final(state, TropicalWeight::one());
//!
//! // Add lowercase->uppercase mappings
//! for c in b'a'..=b'z' {
//!     let lower = c as u32;
//!     let upper = (c - 32) as u32;  // ASCII uppercase
//!     fst.add_arc(state, Arc::new(lower, upper, TropicalWeight::one(), state));
//! }
//! ```
//!
//! ### Composing FSTs
//!
//! ```
//! use arcweight::prelude::*;
//!
//! // Compose two transducers to create a pipeline
//! fn create_pipeline() -> Result<VectorFst<TropicalWeight>> {
//!     let fst1 = VectorFst::<TropicalWeight>::new();  // First transducer
//!     let fst2 = VectorFst::<TropicalWeight>::new();  // Second transducer
//!
//!     // Compose: output of fst1 feeds into input of fst2
//!     compose(&fst1, &fst2)
//! }
//! ```
//!
//! ## Module Organization
//!
//! The library is organized into focused modules, each handling a specific aspect
//! of FST functionality:
//!
//! ### Core Modules
//!
//! - [`arc`] - Arc types representing FST transitions
//! - [`mod@fst`] - FST implementations and traits
//! - [`semiring`] - Weight types and algebraic operations
//!
//! ### Algorithm Modules
//!
//! - [`algorithms`] - FST algorithms and transformations
//! - [`properties`] - Property computation and analysis
//!
//! ### Support Modules
//!
//! - [`io`] - Serialization and file format support
//! - [`utils`] - Symbol tables and utility types
//! - [`prelude`] - Convenient re-exports of common types
//!
//! ## Performance Guidelines
//!
//! 1. **Choose the right FST type:** Use [`fst::VectorFst`] for construction, [`fst::ConstFst`] for deployment
//! 2. **Leverage properties:** Let the library detect and optimize based on FST properties
//! 3. **Batch operations:** Combine multiple operations when possible
//! 4. **Use lazy evaluation:** For large FSTs, consider lazy implementations
//!
//! ## Additional Topics
//!
//! - **Custom Semirings:** Implement the [`Semiring`] trait for domain-specific weights
//! - **Lazy Computation:** Use [`fst::LazyFstImpl`] for on-demand arc generation
//! - **Memory Optimization:** Employ [`fst::CompactFst`] for memory-constrained environments
//! - **Parallel Algorithms:** Some algorithms support parallel execution (feature-gated)
//!
//! ## References
//!
//! The algorithms and data structures in this library are based on foundational
//! work in weighted finite-state transducer theory:
//!
//! - Mehryar Mohri. 1997. Finite-state transducers in language and speech processing.
//!   *Computational Linguistics* 23, 2 (June 1997), 269-311.
//!
//! - Mehryar Mohri, Fernando Pereira, and Michael Riley. 2002. Weighted finite-state
//!   transducers in speech recognition. *Computer Speech & Language* 16, 1 (2002), 69-88.
//!
//! - Cyril Allauzen, Michael Riley, Johan Schalkwyk, Wojciech Skut, and Mehryar Mohri.
//!   2007. OpenFst: A general and efficient weighted finite-state transducer library.
//!   In *Proceedings of the 12th International Conference on Implementation and
//!   Application of Automata (CIAA'07)*. Springer-Verlag, Berlin, Heidelberg, 11-23.

#![warn(missing_docs)]
#![warn(missing_debug_implementations)]

// Global allocator for fast-alloc feature
#[cfg(feature = "fast-alloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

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
