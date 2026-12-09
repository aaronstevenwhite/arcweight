//! Gallic semiring: combining labels with weights for advanced FST composition.
//!
//! The Gallic semiring provides a sophisticated algebraic structure that pairs
//! label sequences with semiring weights. This enables advanced finite-state
//! transducer algorithms, particularly composition operations that need to track
//! output labels as part of the weight structure.
//!
//! # Mathematical Definition
//!
//! A Gallic weight $`(s, w)`$ combines:
//! - $`s \in \Sigma^*`$: A sequence of labels (output string)
//! - $`w \in K`$: A weight from an underlying semiring $`K`$
//!
//! | Operation | Definition |
//! |-----------|------------|
//! | $`(s_1, w_1) \oplus (s_2, w_2)`$ | Variant-dependent (see below) |
//! | $`(s_1, w_1) \otimes (s_2, w_2)`$ | $`(s_1 \cdot s_2, w_1 \otimes w_2)`$ |
//! | $`\bar{0}`$ | $`(\varepsilon, \bar{0}_K)`$ with zero weight |
//! | $`\bar{1}`$ | $`(\varepsilon, \bar{1}_K)`$ (empty string, one weight) |
//!
//! # Overview
//!
//! A Gallic weight $`(s, w)`$ combines:
//! - **s**: A sequence of labels (`Vec<Label>`)
//! - **w**: A weight from an arbitrary semiring W
//!
//! The Gallic semiring is parameterized by a **variant** that determines how
//! two weights are combined during addition ($`\oplus`$). Multiplication ($`\otimes`$) always
//! concatenates label sequences and multiplies weights.
//!
//! # Architecture
//!
//! This implementation leverages Rust's type system for beautiful, modular design:
//!
//! ```text
//! ┌─────────────────────────────────────────┐
//! │       GallicVariant Trait               │
//! │  (Defines combination behavior)         │
//! └─────────────────────────────────────────┘
//!              ▲
//!              │ implements
//!      ┌───────┼───────┐
//!      │       │       │
//! ┌────────┐ ┌────────┐ ┌────────┐
//! │ Left   │ │ Right  │ │  Min   │ ...
//! │ Gallic │ │ Gallic │ │ Gallic │
//! └────────┘ └────────┘ └────────┘
//!      │       │       │
//!      └───────┼───────┘
//!              ▼
//!   ┌────────────────────────┐
//!   │  GallicWeight<W, V>    │
//!   │  - labels: Vec<Label>  │
//!   │  - weight: W           │
//!   │  - variant: PhantomData<V> │
//!   └────────────────────────┘
//! ```
//!
//! # Variants
//!
//! ## [`LeftGallic`]
//! Uses longest common prefix (LCP) for addition:
//! ```text
//! (s₁, w₁) ⊕ (s₂, w₂) = (lcp(s₁, s₂), w₁ ⊕ w₂)
//! ```
//! Mathematically: $`(s_1, w_1) \oplus (s_2, w_2) = (\mathrm{lcp}(s_1, s_2), w_1 \oplus w_2)`$
//!
//! ## [`RightGallic`]
//! Uses longest common suffix (LCS) for addition:
//! ```text
//! (s₁, w₁) ⊕ (s₂, w₂) = (lcs(s₁, s₂), w₁ ⊕ w₂)
//! ```
//! Mathematically: $`(s_1, w_1) \oplus (s_2, w_2) = (\mathrm{lcs}(s_1, s_2), w_1 \oplus w_2)`$
//!
//! ## [`RestrictGallic`]
//! Enforces functional transducer property (labels must match):
//! ```text
//! (s₁, w₁) ⊕ (s₂, w₂) = if s₁ == s₂ { (s₁, w₁ ⊕ w₂) } else { zero }
//! ```
//! Mathematically: $`(s_1, w_1) \oplus (s_2, w_2) = \begin{cases} (s_1, w_1 \oplus w_2) & \text{if } s_1 = s_2 \\ \bar{0} & \text{otherwise} \end{cases}`$
//!
//! ## [`MinGallic`]
//! Selects label sequence with minimum weight:
//! ```text
//! (s₁, w₁) ⊕ (s₂, w₂) = if w₁ ≤ w₂ { (s₁, w₁) } else { (s₂, w₂) }
//! ```
//! Mathematically: $`(s_1, w_1) \oplus (s_2, w_2) = \begin{cases} (s_1, w_1) & \text{if } w_1 \leq w_2 \\ (s_2, w_2) & \text{otherwise} \end{cases}`$
//!
//! ## [`UnionGallic`]
//! The default variant of [`GallicWeight`], a single pair combined by longest
//! common prefix (the same sum as [`LeftGallic`]):
//! ```text
//! (s₁, w₁) ⊕ (s₂, w₂) = (lcp(s₁, s₂), w₁ ⊕ w₂)
//! ```
//! Mathematically: $`(s_1, w_1) \oplus (s_2, w_2) = (\mathrm{lcp}(s_1, s_2), w_1 \oplus w_2)`$
//!
//! A single pair cannot hold two different strings, so OpenFst's union Gallic
//! weight (`GALLIC`, a set of string-weight pairs) is its own type,
//! [`UnionGallicWeight`], whose sum keeps every string with its own weight.
//!
//! # Examples
//!
//! ## Basic Usage with LeftGallic
//!
//! ```rust
//! use arcweight::prelude::*;
//! use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
//!
//! // Create Gallic weights with label sequences
//! let path1 = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(
//!     &[1, 2, 3],
//!     TropicalWeight::new(1.0)
//! );
//! let path2 = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(
//!     &[1, 2, 4],
//!     TropicalWeight::new(2.0)
//! );
//!
//! // Addition uses LCP
//! let combined = path1 + path2;
//! assert_eq!(combined.labels(), &[1, 2]); // Common prefix
//! assert_eq!(*combined.weight().value(), 1.0); // min(1.0, 2.0)
//! ```
//!
//! ## Path Selection with MinGallic
//!
//! ```rust
//! use arcweight::semiring::gallic::{GallicWeight, MinGallic};
//! use arcweight::semiring::{Semiring, TropicalWeight};
//!
//! type PathWeight = GallicWeight<TropicalWeight, MinGallic>;
//!
//! let path1 = PathWeight::from_labels(&[1, 2], TropicalWeight::new(5.0));
//! let path2 = PathWeight::from_labels(&[3, 4], TropicalWeight::new(3.0));
//!
//! // MinGallic selects minimum weight path
//! let shortest = path1 + path2;
//! assert_eq!(shortest.labels(), &[3, 4]); // Path with cost 3.0
//! assert_eq!(*shortest.weight().value(), 3.0);
//! ```
//!
//! ## Label Concatenation
//!
//! ```rust
//! use arcweight::semiring::gallic::{GallicWeight, UnionGallic};
//! use arcweight::semiring::{Semiring, TropicalWeight};
//!
//! let seg1 = GallicWeight::<TropicalWeight, UnionGallic>::from_labels(
//!     &[1, 2],
//!     TropicalWeight::new(1.0)
//! );
//! let seg2 = GallicWeight::<TropicalWeight, UnionGallic>::from_labels(
//!     &[3, 4],
//!     TropicalWeight::new(2.0)
//! );
//!
//! // Multiplication concatenates labels
//! let full_path = seg1 * seg2;
//! assert_eq!(full_path.labels(), &[1, 2, 3, 4]);
//! assert_eq!(*full_path.weight().value(), 3.0);
//! ```
//!
//! ## Functional Transducer Enforcement
//!
//! ```rust
//! use arcweight::semiring::gallic::{GallicWeight, RestrictGallic};
//! use arcweight::semiring::TropicalWeight;
//! use arcweight::semiring::Semiring;
//!
//! type FunctionalWeight = GallicWeight<TropicalWeight, RestrictGallic>;
//!
//! let w1 = FunctionalWeight::from_labels(&[1, 2], TropicalWeight::new(1.0));
//! let w2 = FunctionalWeight::from_labels(&[1, 2], TropicalWeight::new(2.0));
//! let w3 = FunctionalWeight::from_labels(&[3, 4], TropicalWeight::new(1.0));
//!
//! // Valid: identical labels
//! let valid = w1.clone() + w2;
//! assert!(!valid.weight().is_zero());
//!
//! // Invalid: different labels → zero weight
//! let invalid = w1 + w3;
//! assert!(invalid.weight().is_zero()); // Signals violation
//! ```
//!
//! ## Converting Between Variants
//!
//! ```rust
//! use arcweight::semiring::gallic::{GallicWeight, LeftGallic, MinGallic};
//! use arcweight::semiring::TropicalWeight;
//!
//! let left_weight = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(
//!     &[1, 2, 3],
//!     TropicalWeight::new(5.0)
//! );
//!
//! // Convert to MinGallic variant
//! let min_weight: GallicWeight<TropicalWeight, MinGallic> =
//!     left_weight.into_variant();
//! ```
//!
//! # Type Aliases
//!
//! Common variant combinations for convenience:
//!
//! ```rust
//! use arcweight::semiring::gallic::{GallicWeight, LeftGallic, MinGallic};
//! use arcweight::semiring::TropicalWeight;
//!
//! // Explicit type aliases
//! type LeftGallicWeight<W> = GallicWeight<W, LeftGallic>;
//! type MinGallicWeight<W> = GallicWeight<W, MinGallic>;
//!
//! // UnionGallic is the default
//! type DefaultGallic<W> = GallicWeight<W>; // UnionGallic implicit
//! ```
//!
//! # Use Cases
//!
//! ## FST Composition with Output Tracking
//! Track output labels as weights during composition operations
//!
//! ## Shortest Path with Label Sequences
//! Find optimal paths while preserving the label sequences
//!
//! ## Viterbi Decoding
//! Track state sequences alongside probabilities
//!
//! ## Machine Translation
//! Track word alignments with translation scores
//!
//! ## Speech Recognition
//! Maintain phone sequences with acoustic scores
//!
//! # Performance
//!
//! - **Plus**: Variant-dependent (O(1) for MinGallic, O(n) for LeftGallic)
//! - **Times**: O(|s₁| + |s₂|) for label concatenation
//! - **Memory**: Linear in total label count
//! - **Zero-cost variant selection**: Compile-time dispatch via PhantomData
//!
//! # Design Principles
//!
//! This implementation demonstrates:
//! 1. **Type-level programming**: Variants as zero-sized types
//! 2. **Trait-based modularity**: `GallicVariant` trait for extensibility
//! 3. **Zero-cost abstractions**: No runtime overhead for variant selection
//! 4. **Compile-time safety**: Type system prevents variant mixing
//! 5. **Idiomatic Rust**: Leverages generics, traits, and PhantomData
//!
//! # See Also
//!
//! - [`GallicVariant`] - Trait for implementing custom variants
//! - [`GallicWeight`] - Main weight type
//! - Individual variant types: [`LeftGallic`], [`MinGallic`], etc.
//!
//! # References
//!
//! - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
//!   *Journal of Automata, Languages and Combinatorics*, 7(3), 321-350.
//!
//! - Allauzen, C., & Mohri, M. (2009). Linear-space computation of the edit-distance between
//!   a string and a finite automaton. In *Computing and Combinatorics* (pp. 103-114). Springer.
//!
//! - Mohri, M., Pereira, F., & Riley, M. (2002). Weighted finite-state transducers in
//!   speech recognition. *Computer Speech & Language*, 16(1), 69-88.

mod union;
pub mod variant;
pub mod variants;
mod weight;
mod weight_semiring;

pub use union::UnionGallicWeight;
pub use variant::{GallicVariant, longest_common_prefix, longest_common_suffix};
pub use variants::{LeftGallic, MinGallic, RestrictGallic, RightGallic, UnionGallic};
pub use weight::GallicWeight;

// Type aliases for common combinations
/// Left Gallic weight with specified base semiring
pub type LeftGallicWeight<W> = GallicWeight<W, LeftGallic>;

/// Right Gallic weight with specified base semiring
pub type RightGallicWeight<W> = GallicWeight<W, RightGallic>;

/// Restricted Gallic weight with specified base semiring
pub type RestrictGallicWeight<W> = GallicWeight<W, RestrictGallic>;

/// Min Gallic weight with specified base semiring
pub type MinGallicWeight<W> = GallicWeight<W, MinGallic>;

/// Standard Gallic weight (UnionGallic variant)
pub type StandardGallicWeight<W> = GallicWeight<W, UnionGallic>;
