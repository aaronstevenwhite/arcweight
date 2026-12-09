//! Gallic semiring variant implementations.
//!
//! This module provides different variant types for the Gallic semiring, each
//! implementing different semantics for the addition ($`\oplus`$) operation:
//!
//! - [`LeftGallic`]: Longest common prefix (LCP)
//! - [`RightGallic`]: Longest common suffix (LCS)
//! - [`MinGallic`]: Minimum weight selection
//! - [`RestrictGallic`]: Functional transducer enforcement
//!
//! [`LeftGallic`] is the default variant of
//! [`GallicWeight`](super::GallicWeight). The set variant,
//! [`SetGallic`](super::SetGallic), whose values are sets of pairs, is
//! defined with the weight. [`UnionGallic`] is the deprecated 0.3.0 name of
//! [`LeftGallic`].
//!
//! # References
//!
//! - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
//!   *Journal of Automata, Languages and Combinatorics*, 7(3), 321-350.

mod left;
mod min;
mod restrict;
mod right;
mod union;

pub use left::LeftGallic;
pub use min::MinGallic;
pub use restrict::RestrictGallic;
pub use right::RightGallic;
#[allow(deprecated)]
pub use union::UnionGallic;
