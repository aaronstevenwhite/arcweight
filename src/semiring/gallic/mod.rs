//! Gallic weights: label strings paired with weights of a semiring.
//!
//! A Gallic weight pairs a string of labels with a weight of a semiring
//! $`K`$; products concatenate the strings and multiply the weights. Folding
//! the output tape of a transducer into Gallic weights turns it into an
//! acceptor over input labels whose weights carry the output strings, which
//! is how weighted determinization, minimization and factoring treat
//! transducers (Mohri 2002; OpenFst's `GallicArc`).
//!
//! [`GallicWeight<W, V>`] is the one type; the variant `V` fixes the sum:
//!
//! | Variant | Value | $`\oplus`$ | OpenFst |
//! | --- | --- | --- | --- |
//! | [`SetGallic`] (default) | a set of pairs, one per string | union; weights of one string added | `GALLIC` |
//! | [`LeftGallic`] | one pair | longest common prefix, weights added | `GALLIC_LEFT` |
//! | [`RightGallic`] | one pair | longest common suffix, weights added | `GALLIC_RIGHT` |
//! | [`RestrictGallic`] | one pair | weights added; defined for equal strings | `GALLIC_RESTRICT` |
//! | [`MinGallic`] | one pair | the pair with the better weight | `GALLIC_MIN` |
//!
//! The one-pair variants implement [`GallicVariant`], which is also the
//! extension point for a user-defined sum. [`UnionGallicWeight`] names the
//! default form. The deprecated [`UnionGallic`] and [`StandardGallicWeight`]
//! are the 0.3.0 names of [`LeftGallic`] and [`LeftGallicWeight`]: 0.3.0's
//! default summed by longest common prefix.
//!
//! The laws each variant satisfies are stated on the variant and checked
//! by property tests in `tests/kernel/semiring_laws.rs`. OpenFst's Python
//! wrapper registers no Gallic arc type, so the comparison with OpenFst is
//! with its definitions (sum per string, the military order of pairs, the
//! distributive laws of each variant).
//!
//! # Examples
//!
//! ```
//! use arcweight::prelude::*;
//! use arcweight::semiring::gallic::{GallicWeight, LeftGallic, MinGallic};
//!
//! // the default: both strings are kept
//! let a = GallicWeight::<TropicalWeight>::singleton(vec![1, 2], TropicalWeight::new(1.0));
//! let b = GallicWeight::<TropicalWeight>::singleton(vec![1, 3], TropicalWeight::new(2.0));
//! assert_eq!(
//!     a.plus(&b).pairs(),
//!     &[(vec![1, 2], TropicalWeight::new(1.0)), (vec![1, 3], TropicalWeight::new(2.0))]
//! );
//!
//! // left: the longest common prefix
//! type Left = GallicWeight<TropicalWeight, LeftGallic>;
//! let s = Left::from_labels(&[1, 2], TropicalWeight::new(1.0))
//!     .plus(&Left::from_labels(&[1, 3], TropicalWeight::new(2.0)));
//! assert_eq!(s.labels(), &[1]);
//!
//! // min: the better pair
//! type Best = GallicWeight<TropicalWeight, MinGallic>;
//! let s = Best::from_labels(&[1, 2], TropicalWeight::new(1.0))
//!     .plus(&Best::from_labels(&[1, 3], TropicalWeight::new(2.0)));
//! assert_eq!(s.labels(), &[1, 2]);
//!
//! // every variant: the product concatenates and multiplies
//! let p = Left::from_labels(&[1], TropicalWeight::new(1.0))
//!     .times(&Left::from_labels(&[2], TropicalWeight::new(2.0)));
//! assert_eq!(p.labels(), &[1, 2]);
//! assert_eq!(p.weight(), &TropicalWeight::new(3.0));
//! ```
//!
//! # References
//!
//! \[1\] Mohri, M. 2002. Semiring frameworks and algorithms for
//!     shortest-distance problems. *Journal of Automata, Languages and
//!     Combinatorics* 7, 3, 321–350. <https://doi.org/10.25596/jalc-2002-321>

mod union;
pub mod variant;
pub mod variants;
mod weight;
mod weight_semiring;

pub use union::{SetGallic, UnionGallicWeight};
pub use variant::{GallicVariant, longest_common_prefix, longest_common_suffix};
#[allow(deprecated)]
pub use variants::UnionGallic;
pub use variants::{LeftGallic, MinGallic, RestrictGallic, RightGallic};
pub use weight::GallicWeight;

/// [`GallicWeight`] with [`LeftGallic`]: sum by longest common prefix.
pub type LeftGallicWeight<W> = GallicWeight<W, LeftGallic>;

/// [`GallicWeight`] with [`RightGallic`]: sum by longest common suffix.
pub type RightGallicWeight<W> = GallicWeight<W, RightGallic>;

/// [`GallicWeight`] with [`RestrictGallic`]: sum of equal strings.
pub type RestrictGallicWeight<W> = GallicWeight<W, RestrictGallic>;

/// [`GallicWeight`] with [`MinGallic`]: sum keeps the better pair.
pub type MinGallicWeight<W> = GallicWeight<W, MinGallic>;

/// The 0.3.0 name of [`LeftGallicWeight`] (0.3.0's default variant).
#[deprecated(
    since = "0.4.0",
    note = "0.3.0's default Gallic weight summed by longest common prefix: use \
            LeftGallicWeight<W>. The default GallicWeight<W> is now the union."
)]
pub type StandardGallicWeight<W> = GallicWeight<W, LeftGallic>;
