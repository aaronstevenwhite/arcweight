//! The Gallic weight type: label strings paired with weights of a semiring.
//!
//! [`GallicWeight<W, V>`] has two forms, chosen by its variant `V`:
//!
//! - with a [`GallicVariant`] ([`LeftGallic`], the default,
//!   [`RightGallic`](super::RightGallic),
//!   [`RestrictGallic`](super::RestrictGallic),
//!   [`MinGallic`](super::MinGallic), or a user variant), exactly one pair,
//!   whose sum the variant defines;
//! - with [`SetGallic`], a finite set of (string, weight) pairs whose sum is
//!   the union of the sets (OpenFst's `GALLIC`); its methods are in
//!   [`super::union`].

use super::union::SetGallic;
use super::variant::GallicVariant;
use super::variants::LeftGallic;
use crate::fst::Label;
use crate::semiring::Semiring;
use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, Mul};
use num_traits::{One, Zero};

/// A weight that pairs label strings with weights of a semiring `W`.
///
/// A Gallic weight is an element of a semiring built from the string
/// semiring over labels and `W` (Mohri 2002). The product of two pairs
/// concatenates their strings and multiplies their weights:
/// $`(s_1, w_1) \otimes (s_2, w_2) = (s_1 s_2, w_1 \otimes w_2)`$. The sum
/// depends on the variant `V`:
///
/// | `V` | value | $`\oplus`$ | OpenFst |
/// | --- | --- | --- | --- |
/// | [`LeftGallic`] (default) | one pair | longest common prefix, weights added | `GALLIC_LEFT` (default) |
/// | [`RightGallic`](super::RightGallic) | one pair | longest common suffix, weights added | `GALLIC_RIGHT` |
/// | [`RestrictGallic`](super::RestrictGallic) | one pair | weights added when the strings are equal | `GALLIC_RESTRICT` |
/// | [`MinGallic`](super::MinGallic) | one pair | the pair with the better weight | `GALLIC_MIN` |
/// | [`SetGallic`] | a finite set of pairs, one per string | union; weights of equal strings added | `GALLIC` |
///
/// The default variant is [`LeftGallic`], as OpenFst's `GallicWeight`
/// template defaults to `GALLIC_LEFT`. Zero is the pair $`(\varepsilon,
/// \bar 0)`$ for the one-pair variants and the empty set for [`SetGallic`];
/// one is $`(\varepsilon, \bar 1)`$ and $`\{(\varepsilon, \bar 1)\}`$. A pair whose weight is zero is zero: every
/// constructor and operation returns the canonical zero for it, so equal
/// semiring elements compare equal.
///
/// One-pair weights have the constructors and accessors of a single pair
/// ([`from_labels`](Self::from_labels), [`labels`](Self::labels),
/// [`weight`](Self::weight), ...); set weights are built by
/// [`singleton`](GallicWeight::singleton) and
/// [`from_pairs`](GallicWeight::from_pairs) and read by
/// [`pairs`](GallicWeight::pairs). [`into_union`](Self::into_union) lifts a
/// pair into the set holding it.
///
/// # Laws
///
/// The laws each variant satisfies, and the domain where it satisfies them,
/// are stated on the variant; `tests/kernel/semiring_laws.rs` checks them by
/// property tests over the counting and tropical semirings.
///
/// # Serialization
///
/// With the `serde` feature, a one-pair weight is the struct
/// `GallicWeight { labels, weight }`, the layout 0.3.0 wrote for every
/// variant, so a 0.3.0 value of the default reads back as the default. A set weight is the struct `GallicWeight { set_tag, pairs }` with
/// `set_tag` equal to [`u64::MAX`], a value no label count can take, so a
/// one-pair value is never read as a set or a set as a one pair: reading
/// either as the other is an error.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::semiring::gallic::{GallicWeight, SetGallic};
///
/// // the default variant, left, keeps the longest common prefix and adds
/// // the weights
/// let a = GallicWeight::<TropicalWeight>::from_labels(&[1, 2], TropicalWeight::new(1.0));
/// let b = GallicWeight::<TropicalWeight>::from_labels(&[1, 3], TropicalWeight::new(2.0));
/// let s = a.plus(&b);
/// assert_eq!(s.labels(), &[1]);
/// assert_eq!(s.weight(), &TropicalWeight::new(1.0));
///
/// // the set variant keeps every string with its own weight
/// let a = GallicWeight::<TropicalWeight, SetGallic>::singleton(vec![1, 2], TropicalWeight::new(1.0));
/// let b = GallicWeight::<TropicalWeight, SetGallic>::singleton(vec![1, 3], TropicalWeight::new(2.0));
/// let s = a.plus(&b);
/// assert_eq!(s.pairs().len(), 2);
/// ```
///
/// # References
///
/// \[1\] Mohri, M. 2002. Semiring frameworks and algorithms for
///     shortest-distance problems. *Journal of Automata, Languages and
///     Combinatorics* 7, 3, 321–350. <https://doi.org/10.25596/jalc-2002-321>
#[derive(Clone, Debug)]
pub struct GallicWeight<W: Semiring, V = LeftGallic> {
    /// The pairs: exactly one for a [`GallicVariant`], the canonical set for
    /// [`SetGallic`].
    pub(crate) pairs: Vec<(Vec<Label>, W)>,

    /// Selects the variant; zero-sized.
    _variant: PhantomData<V>,

    /// The `(labels, weight value)` pair that [`Semiring::value`] returns for
    /// a one-pair weight, built on first use.
    pub(crate) cached_value: std::sync::OnceLock<(Vec<Label>, W::Value)>,
}

impl<W: Semiring, V> GallicWeight<W, V> {
    /// Builds a weight from pairs that are already in the form `V` requires.
    pub(crate) fn from_raw(pairs: Vec<(Vec<Label>, W)>) -> Self {
        Self {
            pairs,
            _variant: PhantomData,
            cached_value: std::sync::OnceLock::new(),
        }
    }
}

// === one-pair weights ===

impl<W: Semiring, V: GallicVariant> GallicWeight<W, V> {
    /// Returns the pair of `labels` and `weight` (the canonical zero when
    /// `weight` is zero).
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    ///
    /// let w = GallicWeight::<TropicalWeight, LeftGallic>::new(vec![1, 2, 3], TropicalWeight::new(5.0));
    /// assert_eq!(w.labels(), &[1, 2, 3]);
    /// // a zero weight makes the pair zero, whatever its string
    /// let z = GallicWeight::<TropicalWeight, LeftGallic>::new(vec![4], TropicalWeight::zero());
    /// assert!(z.labels().is_empty() && Semiring::is_zero(&z));
    /// ```
    pub fn new(labels: Vec<Label>, weight: W) -> Self {
        if Semiring::is_zero(&weight) {
            Self::from_raw(vec![(Vec::new(), weight)])
        } else {
            Self::from_raw(vec![(labels, weight)])
        }
    }

    /// Returns the pair of a copy of `labels` and `weight`.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, RightGallic};
    /// use arcweight::semiring::TropicalWeight;
    ///
    /// let w = GallicWeight::<TropicalWeight, RightGallic>::from_labels(&[1, 2, 3], TropicalWeight::new(2.0));
    /// assert_eq!(w.labels(), &[1, 2, 3]);
    /// ```
    pub fn from_labels(labels: &[Label], weight: W) -> Self {
        Self::new(labels.to_vec(), weight)
    }

    /// Returns the pair of the one-label string `[label]` and `weight`.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, MinGallic};
    /// use arcweight::semiring::TropicalWeight;
    ///
    /// let w = GallicWeight::<TropicalWeight, MinGallic>::from_label(42, TropicalWeight::new(1.5));
    /// assert_eq!(w.labels(), &[42]);
    /// ```
    pub fn from_label(label: Label, weight: W) -> Self {
        Self::new(vec![label], weight)
    }

    /// Returns the pair of the empty string and `weight`.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    /// use arcweight::semiring::TropicalWeight;
    ///
    /// let w = GallicWeight::<TropicalWeight, LeftGallic>::empty(TropicalWeight::new(3.0));
    /// assert!(w.labels().is_empty());
    /// ```
    pub fn empty(weight: W) -> Self {
        Self::new(Vec::new(), weight)
    }

    /// Returns the string of the pair.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    /// use arcweight::semiring::TropicalWeight;
    ///
    /// let w = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(&[10, 20], TropicalWeight::new(1.0));
    /// assert_eq!(w.labels(), &[10, 20]);
    /// ```
    pub fn labels(&self) -> &[Label] {
        &self.pairs[0].0
    }

    /// Returns the weight of the pair.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    /// use arcweight::semiring::{Semiring, TropicalWeight};
    ///
    /// let w = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(&[1, 2], TropicalWeight::new(5.5));
    /// assert_eq!(*w.weight().value(), 5.5);
    /// ```
    pub fn weight(&self) -> &W {
        &self.pairs[0].1
    }

    /// Returns the string and the weight of the pair.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, MinGallic};
    /// use arcweight::semiring::{Semiring, TropicalWeight};
    ///
    /// let w = GallicWeight::<TropicalWeight, MinGallic>::from_labels(&[1, 2, 3], TropicalWeight::new(2.0));
    /// let (labels, weight) = w.into_parts();
    /// assert_eq!(labels, vec![1, 2, 3]);
    /// assert_eq!(*weight.value(), 2.0);
    /// ```
    pub fn into_parts(mut self) -> (Vec<Label>, W) {
        self.pairs.swap_remove(0)
    }

    /// Returns a copy of the string of the pair.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    /// use arcweight::semiring::TropicalWeight;
    ///
    /// let w = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(&[5, 6], TropicalWeight::new(1.0));
    /// assert_eq!(w.clone_labels(), vec![5, 6]);
    /// ```
    pub fn clone_labels(&self) -> Vec<Label> {
        self.labels().to_vec()
    }

    /// Returns a copy of the weight of the pair.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    /// use arcweight::semiring::{Semiring, TropicalWeight};
    ///
    /// let w = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(&[1], TropicalWeight::new(3.0));
    /// assert_eq!(*w.clone_weight().value(), 3.0);
    /// ```
    pub fn clone_weight(&self) -> W {
        self.weight().clone()
    }

    /// Returns the same pair under another one-pair variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, LeftGallic, MinGallic};
    /// use arcweight::semiring::TropicalWeight;
    ///
    /// let left = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(&[1, 2, 3], TropicalWeight::new(2.0));
    /// let min: GallicWeight<TropicalWeight, MinGallic> = left.into_variant();
    /// assert_eq!(min.labels(), &[1, 2, 3]);
    /// ```
    pub fn into_variant<V2: GallicVariant>(self) -> GallicWeight<W, V2> {
        GallicWeight::from_raw(self.pairs)
    }

    /// Returns the set weight holding this pair (the empty set when the pair
    /// is zero).
    ///
    /// This is how a value of a one-pair variant, for example a value read
    /// from a file of the default variant, becomes a value of the
    /// [`SetGallic`] variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, LeftGallic, SetGallic};
    /// use arcweight::semiring::TropicalWeight;
    ///
    /// let p = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(&[1, 2], TropicalWeight::new(2.0));
    /// let s: GallicWeight<TropicalWeight, SetGallic> = p.into_union();
    /// assert_eq!(s.pairs(), &[(vec![1, 2], TropicalWeight::new(2.0))]);
    /// ```
    pub fn into_union(self) -> GallicWeight<W, SetGallic> {
        let (labels, weight) = self.into_parts();
        GallicWeight::<W, SetGallic>::singleton(labels, weight)
    }

    /// Returns the pair with `f` applied to its string.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    /// use arcweight::semiring::TropicalWeight;
    ///
    /// let w = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(&[1, 2, 3], TropicalWeight::new(1.0));
    /// let doubled = w.map_labels(|labels| labels.iter().map(|&l| l * 2).collect());
    /// assert_eq!(doubled.labels(), &[2, 4, 6]);
    /// ```
    pub fn map_labels<F>(self, f: F) -> Self
    where
        F: FnOnce(Vec<Label>) -> Vec<Label>,
    {
        let (labels, weight) = self.into_parts();
        Self::new(f(labels), weight)
    }

    /// Returns the pair with `f` applied to its weight.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    /// use arcweight::semiring::{Semiring, TropicalWeight};
    ///
    /// let w = GallicWeight::<TropicalWeight, LeftGallic>::from_labels(&[1, 2], TropicalWeight::new(2.0));
    /// let w = w.map_weight(|x| x.times(&TropicalWeight::new(2.0)));
    /// assert_eq!(*w.weight().value(), 4.0);
    /// ```
    pub fn map_weight<F>(self, f: F) -> Self
    where
        F: FnOnce(W) -> W,
    {
        let (labels, weight) = self.into_parts();
        Self::new(labels, f(weight))
    }

    /// Returns the pair with `f_labels` applied to its string and `f_weight`
    /// to its weight.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::semiring::gallic::{GallicWeight, MinGallic};
    /// use arcweight::semiring::{Semiring, TropicalWeight};
    ///
    /// let w = GallicWeight::<TropicalWeight, MinGallic>::from_labels(&[1, 2], TropicalWeight::new(3.0));
    /// let w = w.map_both(|l| l.into_iter().rev().collect(), |x| x.times(&TropicalWeight::new(2.0)));
    /// assert_eq!(w.labels(), &[2, 1]);
    /// assert_eq!(*w.weight().value(), 5.0);
    /// ```
    pub fn map_both<F1, F2>(self, f_labels: F1, f_weight: F2) -> Self
    where
        F1: FnOnce(Vec<Label>) -> Vec<Label>,
        F2: FnOnce(W) -> W,
    {
        let (labels, weight) = self.into_parts();
        Self::new(f_labels(labels), f_weight(weight))
    }
}

impl<W: Semiring, V: GallicVariant> fmt::Display for GallicWeight<W, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({:?}, {})", self.labels(), self.weight())
    }
}

impl<W: Semiring, V: GallicVariant> Zero for GallicWeight<W, V>
where
    W::Value: Send + Sync,
{
    fn zero() -> Self {
        Self::from_raw(vec![(Vec::new(), W::zero())])
    }

    fn is_zero(&self) -> bool {
        Semiring::is_zero(self.weight())
    }
}

impl<W: Semiring, V: GallicVariant> One for GallicWeight<W, V>
where
    W::Value: Send + Sync,
{
    fn one() -> Self {
        Self::new(Vec::new(), W::one())
    }
}

impl<W, V> Add for GallicWeight<W, V>
where
    W: Semiring,
    V: GallicVariant,
    W::Value: Clone + Send + Sync,
{
    type Output = Self;

    /// Returns the sum ([`Semiring::plus`]).
    fn add(self, rhs: Self) -> Self {
        Semiring::plus(&self, &rhs)
    }
}

impl<W, V> Mul for GallicWeight<W, V>
where
    W: Semiring,
    V: GallicVariant,
    W::Value: Clone + Send + Sync,
{
    type Output = Self;

    /// Returns the product ([`Semiring::times`]).
    fn mul(self, rhs: Self) -> Self {
        Semiring::times(&self, &rhs)
    }
}

// === equality, order, hashing: on the pairs, for both forms ===

impl<W: Semiring, V> PartialEq for GallicWeight<W, V> {
    fn eq(&self, other: &Self) -> bool {
        self.pairs == other.pairs
    }
}

impl<W: Semiring, V> Eq for GallicWeight<W, V> {}

impl<W: Semiring, V> PartialOrd for GallicWeight<W, V> {
    /// Orders by the pairs lexicographically (for one pair: string first,
    /// then weight).
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.pairs.partial_cmp(&other.pairs)
    }
}

impl<W, V> Ord for GallicWeight<W, V>
where
    W: Semiring + Ord,
{
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.pairs.cmp(&other.pairs)
    }
}

impl<W, V> std::hash::Hash for GallicWeight<W, V>
where
    W: Semiring + std::hash::Hash,
{
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.pairs.hash(state);
    }
}

// === serialization ===

#[cfg(feature = "serde")]
mod serde_impls {
    use super::{GallicVariant, GallicWeight, Label, Semiring, SetGallic};
    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// The value `set_tag` holds in a serialized set weight.
    const SET_TAG: u64 = u64::MAX;

    // the layout 0.3.0 derived for `GallicWeight` (variant and cache skipped)
    #[derive(Serialize)]
    #[serde(rename = "GallicWeight")]
    struct PairRef<'a, W> {
        labels: &'a [Label],
        weight: &'a W,
    }

    #[derive(Deserialize)]
    #[serde(rename = "GallicWeight")]
    struct PairOwned<W> {
        labels: Vec<Label>,
        weight: W,
    }

    #[derive(Serialize)]
    #[serde(rename = "GallicWeight")]
    struct SetRef<'a, W> {
        set_tag: u64,
        pairs: &'a [(Vec<Label>, W)],
    }

    #[derive(Deserialize)]
    #[serde(rename = "GallicWeight")]
    struct SetOwned<W> {
        set_tag: u64,
        pairs: Vec<(Vec<Label>, W)>,
    }

    impl<W, V> Serialize for GallicWeight<W, V>
    where
        W: Semiring + Serialize,
        V: GallicVariant,
    {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            PairRef {
                labels: self.labels(),
                weight: self.weight(),
            }
            .serialize(s)
        }
    }

    impl<'de, W, V> Deserialize<'de> for GallicWeight<W, V>
    where
        W: Semiring + Deserialize<'de>,
        V: GallicVariant,
    {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let p = PairOwned::<W>::deserialize(d)?;
            Ok(Self::new(p.labels, p.weight))
        }
    }

    impl<W> Serialize for GallicWeight<W, SetGallic>
    where
        W: Semiring + Serialize,
    {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            SetRef {
                set_tag: SET_TAG,
                pairs: &self.pairs,
            }
            .serialize(s)
        }
    }

    impl<'de, W> Deserialize<'de> for GallicWeight<W, SetGallic>
    where
        W: Semiring + Deserialize<'de>,
    {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let p = SetOwned::<W>::deserialize(d)?;
            if p.set_tag != SET_TAG {
                return Err(D::Error::custom(
                    "not a set Gallic weight: a one-pair value (the layout of every \
                     one-pair variant, and of every 0.3.0 Gallic weight) reads as \
                     GallicWeight<W>, the left variant, and into_union lifts it into a set",
                ));
            }
            Ok(Self::from_pairs(p.pairs))
        }
    }
}
