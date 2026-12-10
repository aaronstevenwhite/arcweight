//! Bulk interchange of machines, provenance, and index maps as flat arrays.
//!
//! This module defines the array schema through which machines leave and
//! enter the library without a call per arc: [`MachineArrays`] for
//! machines, [`ProvenanceArrays`](crate::algorithms::compose::ProvenanceArrays)
//! for provenance, and plain `Vec<i64>` index maps returned by the
//! structure passes. The schema is versioned by [`SCHEMA_VERSION`]; a
//! change to any field's name, type, length, or meaning increments it.
//!
//! # Conventions
//!
//! - **Integers** are `i64`, including state ids, arc indices, offsets, and
//!   labels, so that the arrays can index tensors without conversion.
//! - **Absent** states and arcs are `-1`.
//! - **Epsilon** is label `0` on every tape.
//! - **Tapes** are ordered: tape 0 is the input tape and tape 1 the output
//!   tape of a transducer; a multi-tape machine numbers its tapes from 0.
//! - **Arcs** are in state-major order: the arcs of state 0 in order, then
//!   those of state 1, and so on. The *global index* of the arc at position
//!   `p` of state `s` is `arc_offsets[s] + p`. Provenance refers to leaf
//!   arcs by global index.
//! - **Weights** are `f64` in the semiring's stored-value convention, named
//!   by [`WeightEncoding`] and recorded in the arrays; import refuses arrays
//!   whose encoding differs from the target semiring's, so a value is never
//!   reinterpreted under another convention.
//!
//! | Semiring | [`WeightEncoding`] | Value `v` represents | Zero | One |
//! | --- | --- | --- | --- | --- |
//! | [`TropicalWeight`], [`Tropical64Weight`] | [`Tropical`](WeightEncoding::Tropical) | cost `v`, combined by `min` and `+` | `+inf` | `0` |
//! | [`LogWeight`] | [`NegativeLog`](WeightEncoding::NegativeLog) | probability `exp(-v)` | `+inf` | `0` |
//! | [`ProbabilityWeight`] | [`Probability`](WeightEncoding::Probability) | probability `v >= 0` | `0` | `1` |
//! | [`RealWeight`] | [`Real`](WeightEncoding::Real) | real number `v` | `0` | `1` |
//! | [`BooleanWeight`] | [`Boolean`](WeightEncoding::Boolean) | `v` is `0` or `1` | `0` | `1` |
//! | [`IntegerWeight`] | [`Integer`](WeightEncoding::Integer) | integer `v`, exactly representable in `f64` | `0` | `1` |
//! | [`MinWeight`], [`Min64Weight`] | [`Min`](WeightEncoding::Min) | `v`, combined by `min` and `max` | `+inf` | `-inf` |
//! | [`MaxWeight`], [`Max64Weight`] | [`Max`](WeightEncoding::Max) | `v`, combined by `max` and `min` | `-inf` | `+inf` |
//!
//! The 32-bit types refuse a value `f32` cannot hold exactly; the 64-bit
//! types of the same semiring take every value of the encoding unchanged.
//!
//! The tropical and log semirings store negated logarithms in the OpenFst
//! tradition: a probability `p` is the value `-ln p`.
//!
//! # Examples
//!
//! ```
//! use arcweight::prelude::*;
//! use arcweight::interchange::{from_arrays, to_arrays};
//!
//! # fn main() -> arcweight::Result<()> {
//! let mut t = VectorFst::<LogWeight>::new();
//! let s0 = t.add_state();
//! let s1 = t.add_state();
//! t.set_start(s0);
//! t.set_final(s1, LogWeight::one());
//! t.add_arc(s0, Arc::new(3, 4, LogWeight::new(0.5), s1));
//!
//! let arrays = to_arrays(&t);
//! assert_eq!(arrays.arc_offsets, vec![0, 1, 1]);
//! assert_eq!(arrays.tape_labels(0), &[3]);
//! assert_eq!(arrays.tape_labels(1), &[4]);
//! assert_eq!(arrays.arc_weights, vec![0.5]);
//! assert_eq!(arrays.final_weights, vec![f64::INFINITY, 0.0]);
//!
//! let back: VectorFst<LogWeight> = from_arrays(&arrays)?;
//! assert_eq!(back.num_arcs_total(), 1);
//! # Ok(())
//! # }
//! ```

use crate::arc::Arc;
use crate::fst::{ExpandedFst, MutableFst, StateId};
use crate::semiring::{
    BooleanWeight, IntegerWeight, LogWeight, Max64Weight, MaxWeight, Min64Weight, MinWeight,
    ProbabilityWeight, RealWeight, Semiring, Tropical64Weight, TropicalWeight,
};
use crate::utils::SymbolTable;
use crate::{Error, Result};

/// The version of the array schema this library reads and writes.
pub const SCHEMA_VERSION: u32 = 2;

/// The convention by which an `f64` value represents a weight.
///
/// See the [module documentation](self) for the table of conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum WeightEncoding {
    /// Costs in the min-plus semiring.
    Tropical,
    /// Negated natural logarithms of probabilities, summed by log-sum-exp.
    NegativeLog,
    /// Non-negative reals.
    Probability,
    /// Reals.
    Real,
    /// `0` and `1`.
    Boolean,
    /// Integers exactly representable in `f64`.
    Integer,
    /// Values in the min-max semiring.
    Min,
    /// Values in the max-min semiring.
    Max,
}

/// A semiring whose weights convert to and from `f64` without loss.
///
/// # Laws
///
/// - `W::from_f64(w.to_f64()) == Ok(w)` for every weight `w`.
/// - `from_f64` refuses (never rounds or clamps) a value outside the
///   semiring's domain or not exactly representable in its storage type.
pub trait ArrayWeight: Semiring {
    /// The convention of the values.
    const ENCODING: WeightEncoding;

    /// Returns the weight's value in the convention of [`Self::ENCODING`].
    fn to_f64(&self) -> f64;

    /// Returns the weight a value represents.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] for NaN, a value outside the
    /// semiring's domain, or a value its storage type cannot hold exactly.
    fn from_f64(value: f64) -> Result<Self>;
}

fn refuse<T>(what: &str, value: f64) -> Result<T> {
    Err(Error::InvalidOperation(format!(
        "{value} is not a {what} weight value"
    )))
}

/// Converts to `f32` only when no precision is lost.
fn exact_f32(what: &str, value: f64) -> Result<f32> {
    let v = value as f32;
    if value.is_nan() || (v as f64) != value {
        return refuse(what, value);
    }
    Ok(v)
}

impl ArrayWeight for TropicalWeight {
    const ENCODING: WeightEncoding = WeightEncoding::Tropical;
    fn to_f64(&self) -> f64 {
        *self.value() as f64
    }
    fn from_f64(value: f64) -> Result<Self> {
        if value == f64::NEG_INFINITY {
            return refuse("tropical", value);
        }
        Ok(TropicalWeight::new(exact_f32("tropical", value)?))
    }
}

impl ArrayWeight for Tropical64Weight {
    const ENCODING: WeightEncoding = WeightEncoding::Tropical;
    fn to_f64(&self) -> f64 {
        *self.value()
    }
    fn from_f64(value: f64) -> Result<Self> {
        if value.is_nan() || value == f64::NEG_INFINITY {
            return refuse("tropical", value);
        }
        Ok(Tropical64Weight::new(value))
    }
}

impl ArrayWeight for LogWeight {
    const ENCODING: WeightEncoding = WeightEncoding::NegativeLog;
    fn to_f64(&self) -> f64 {
        *self.value()
    }
    fn from_f64(value: f64) -> Result<Self> {
        if value.is_nan() || value == f64::NEG_INFINITY {
            return refuse("log", value);
        }
        Ok(LogWeight::new(value))
    }
}

impl ArrayWeight for ProbabilityWeight {
    const ENCODING: WeightEncoding = WeightEncoding::Probability;
    fn to_f64(&self) -> f64 {
        *self.value()
    }
    fn from_f64(value: f64) -> Result<Self> {
        if value.is_nan() || value < 0.0 || value.is_infinite() {
            return refuse("probability", value);
        }
        Ok(ProbabilityWeight::new(value))
    }
}

impl ArrayWeight for RealWeight {
    const ENCODING: WeightEncoding = WeightEncoding::Real;
    fn to_f64(&self) -> f64 {
        *self.value()
    }
    fn from_f64(value: f64) -> Result<Self> {
        if !value.is_finite() {
            return refuse("real", value);
        }
        Ok(RealWeight::new(value))
    }
}

impl ArrayWeight for BooleanWeight {
    const ENCODING: WeightEncoding = WeightEncoding::Boolean;
    fn to_f64(&self) -> f64 {
        if *self.value() { 1.0 } else { 0.0 }
    }
    fn from_f64(value: f64) -> Result<Self> {
        match value {
            0.0 => Ok(BooleanWeight::new(false)),
            1.0 => Ok(BooleanWeight::new(true)),
            _ => refuse("Boolean", value),
        }
    }
}

impl ArrayWeight for IntegerWeight {
    const ENCODING: WeightEncoding = WeightEncoding::Integer;
    fn to_f64(&self) -> f64 {
        *self.value() as f64
    }
    fn from_f64(value: f64) -> Result<Self> {
        const LIMIT: f64 = 9_007_199_254_740_992.0; // 2^53
        if !value.is_finite() || value.fract() != 0.0 || value.abs() > LIMIT {
            return refuse("integer", value);
        }
        Ok(IntegerWeight::new(value as i64))
    }
}

impl ArrayWeight for MinWeight {
    const ENCODING: WeightEncoding = WeightEncoding::Min;
    fn to_f64(&self) -> f64 {
        *self.value() as f64
    }
    fn from_f64(value: f64) -> Result<Self> {
        Ok(MinWeight::new(exact_f32("min", value)?))
    }
}

impl ArrayWeight for MaxWeight {
    const ENCODING: WeightEncoding = WeightEncoding::Max;
    fn to_f64(&self) -> f64 {
        *self.value() as f64
    }
    fn from_f64(value: f64) -> Result<Self> {
        Ok(MaxWeight::new(exact_f32("max", value)?))
    }
}

impl ArrayWeight for Min64Weight {
    const ENCODING: WeightEncoding = WeightEncoding::Min;
    fn to_f64(&self) -> f64 {
        *self.value()
    }
    fn from_f64(value: f64) -> Result<Self> {
        if value.is_nan() {
            return refuse("min", value);
        }
        Ok(Min64Weight::new(value))
    }
}

impl ArrayWeight for Max64Weight {
    const ENCODING: WeightEncoding = WeightEncoding::Max;
    fn to_f64(&self) -> f64 {
        *self.value()
    }
    fn from_f64(value: f64) -> Result<Self> {
        if value.is_nan() {
            return refuse("max", value);
        }
        Ok(Max64Weight::new(value))
    }
}

/// A machine as flat arrays, in the interchange schema.
///
/// With `S` states, `A` arcs, and `T` tapes:
///
/// | Field | Type | Length | Content |
/// | --- | --- | --- | --- |
/// | `schema_version` | `u32` | | [`SCHEMA_VERSION`] |
/// | `encoding` | [`WeightEncoding`] | | convention of every weight value |
/// | `num_tapes` | `usize` | | `T` (2 for a transducer) |
/// | `start` | `i64` | | start state, or `-1` for none |
/// | `final_weights` | `f64` | `S` | final weight; the semiring's zero for a non-final state |
/// | `arc_offsets` | `i64` | `S + 1` | arcs of state `s` are `arc_offsets[s]..arc_offsets[s + 1]` |
/// | `arc_targets` | `i64` | `A` | target state of each arc |
/// | `arc_labels` | `i64` | `T * A` | tape-major: the label of arc `a` on tape `t` is `arc_labels[t * A + a]` |
/// | `arc_weights` | `f64` | `A` | weight of each arc |
/// | `symbols` | [`SymbolTable`] | `T` | optional symbol table per tape |
///
/// The source state of every arc is implied by `arc_offsets`; it is
/// `s` for the arcs `arc_offsets[s]..arc_offsets[s + 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MachineArrays {
    /// The schema version, [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// The convention of every weight value.
    pub encoding: WeightEncoding,
    /// The number of tapes `T`.
    pub num_tapes: usize,
    /// The start state, or `-1` for a machine without one.
    pub start: i64,
    /// Final weight of every state; the semiring's zero for a non-final state.
    pub final_weights: Vec<f64>,
    /// CSR offsets of the arcs, `S + 1` entries.
    pub arc_offsets: Vec<i64>,
    /// Target state of every arc.
    pub arc_targets: Vec<i64>,
    /// Labels, tape-major, `T * A` entries.
    pub arc_labels: Vec<i64>,
    /// Weight of every arc.
    pub arc_weights: Vec<f64>,
    /// An optional symbol table per tape, `T` entries.
    pub symbols: Vec<Option<SymbolTable>>,
}

/// A borrowed view of [`MachineArrays`]: the same fields as slices, so a
/// caller that holds the arrays elsewhere (for example NumPy buffers in the
/// Python bindings) can validate them and build a machine with one copy, into
/// the machine itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MachineArraysRef<'a> {
    /// The schema version, [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// The convention of every weight value.
    pub encoding: WeightEncoding,
    /// The number of tapes `T`.
    pub num_tapes: usize,
    /// The start state, or `-1` for a machine without one.
    pub start: i64,
    /// Final weight of every state; the semiring's zero for a non-final state.
    pub final_weights: &'a [f64],
    /// CSR offsets of the arcs, `S + 1` entries.
    pub arc_offsets: &'a [i64],
    /// Target state of every arc.
    pub arc_targets: &'a [i64],
    /// Labels, tape-major, `T * A` entries.
    pub arc_labels: &'a [i64],
    /// Weight of every arc.
    pub arc_weights: &'a [f64],
    /// An optional symbol table per tape, `T` entries.
    pub symbols: &'a [Option<SymbolTable>],
}

impl MachineArrays {
    /// Returns a borrowed view of the arrays.
    pub fn as_view(&self) -> MachineArraysRef<'_> {
        MachineArraysRef {
            schema_version: self.schema_version,
            encoding: self.encoding,
            num_tapes: self.num_tapes,
            start: self.start,
            final_weights: &self.final_weights,
            arc_offsets: &self.arc_offsets,
            arc_targets: &self.arc_targets,
            arc_labels: &self.arc_labels,
            arc_weights: &self.arc_weights,
            symbols: &self.symbols,
        }
    }

    /// Returns the number of states.
    pub fn num_states(&self) -> usize {
        self.final_weights.len()
    }

    /// Returns the number of arcs.
    pub fn num_arcs(&self) -> usize {
        self.arc_targets.len()
    }

    /// Returns the labels of every arc on tape `tape`.
    ///
    /// # Panics
    ///
    /// Panics when `tape >= num_tapes` or the arrays are inconsistent (see
    /// [`Self::validate`]).
    pub fn tape_labels(&self, tape: usize) -> &[i64] {
        self.as_view().tape_labels(tape)
    }

    /// Returns the source state of every arc, derived from `arc_offsets`.
    pub fn arc_sources(&self) -> Vec<i64> {
        self.as_view().arc_sources()
    }

    /// Checks every structural invariant of the schema; see
    /// [`MachineArraysRef::validate`].
    ///
    /// # Errors
    ///
    /// As for [`MachineArraysRef::validate`].
    pub fn validate(&self) -> Result<()> {
        self.as_view().validate()
    }
}

impl<'a> MachineArraysRef<'a> {
    /// Returns the number of states.
    pub fn num_states(&self) -> usize {
        self.final_weights.len()
    }

    /// Returns the number of arcs.
    pub fn num_arcs(&self) -> usize {
        self.arc_targets.len()
    }

    /// Returns the labels of every arc on tape `tape`.
    ///
    /// # Panics
    ///
    /// Panics when `tape >= num_tapes` or the arrays are inconsistent (see
    /// [`Self::validate`]).
    pub fn tape_labels(&self, tape: usize) -> &'a [i64] {
        assert!(tape < self.num_tapes, "tape {tape} out of range");
        let a = self.num_arcs();
        &self.arc_labels[tape * a..(tape + 1) * a]
    }

    /// Returns the source state of every arc, derived from `arc_offsets`.
    pub fn arc_sources(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(self.num_arcs());
        for s in 0..self.num_states() {
            let n = (self.arc_offsets[s + 1] - self.arc_offsets[s]).max(0) as usize;
            out.extend(std::iter::repeat_n(s as i64, n));
        }
        out
    }

    /// Checks every structural invariant of the schema.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] naming the first violation: a
    /// schema version other than [`SCHEMA_VERSION`], array lengths that
    /// disagree, offsets that do not start at 0, decrease, or end at the
    /// number of arcs, a start or target state out of range, a label that
    /// is negative or does not fit in [`Label`](crate::fst::Label), a symbol
    /// list whose length is not the number of tapes, or a non-epsilon label
    /// missing from its tape's symbol table.
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| {
            Err(Error::InvalidOperation(format!(
                "invalid machine arrays: {m}"
            )))
        };
        if self.schema_version != SCHEMA_VERSION {
            return bad(format!(
                "schema version {} (this library reads {SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        let s = self.num_states();
        let a = self.num_arcs();
        if self.arc_offsets.len() != s + 1 {
            return bad(format!(
                "{} arc offsets for {s} states",
                self.arc_offsets.len()
            ));
        }
        if self.arc_weights.len() != a || self.arc_labels.len() != self.num_tapes * a {
            return bad(format!(
                "{a} targets, {} weights, {} labels for {} tapes",
                self.arc_weights.len(),
                self.arc_labels.len(),
                self.num_tapes
            ));
        }
        if self.symbols.len() != self.num_tapes {
            return bad(format!(
                "{} symbol tables for {} tapes",
                self.symbols.len(),
                self.num_tapes
            ));
        }
        if self.arc_offsets[0] != 0 || self.arc_offsets[s] != a as i64 {
            return bad("arc offsets must start at 0 and end at the number of arcs".into());
        }
        if let Some(w) = self.arc_offsets.windows(2).position(|w| w[1] < w[0]) {
            return bad(format!("arc offsets decrease at state {w}"));
        }
        if self.start < -1 || self.start >= s as i64 {
            return bad(format!("start state {} out of range", self.start));
        }
        if let Some(i) = self
            .arc_targets
            .iter()
            .position(|&t| t < 0 || t >= s as i64)
        {
            return bad(format!(
                "arc {i} targets state {} out of range",
                self.arc_targets[i]
            ));
        }
        for t in 0..self.num_tapes {
            for (i, &l) in self.tape_labels(t).iter().enumerate() {
                if l < 0 || l > crate::fst::Label::MAX as i64 {
                    return bad(format!("arc {i} has label {l} on tape {t}"));
                }
                if let Some(table) = &self.symbols[t] {
                    if l != 0 && table.find(l as crate::fst::Label).is_none() {
                        return bad(format!(
                            "arc {i} has label {l} on tape {t}, which its symbol table lacks"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Returns the CSR arc offsets of a machine: `S + 1` entries, the arcs of
/// state `s` having global indices `offsets[s]..offsets[s + 1]`.
pub fn arc_offsets<W: Semiring, F: ExpandedFst<W>>(fst: &F) -> Vec<i64> {
    let mut out = Vec::with_capacity(fst.num_states() + 1);
    let mut total = 0i64;
    out.push(0);
    for s in fst.states() {
        total += fst.arcs_slice(s).len() as i64;
        out.push(total);
    }
    out
}

/// Returns a two-tape machine as arrays, without symbol tables (`symbols`
/// holds `None` for both tapes; [`to_arrays_with_symbols`] fills them).
///
/// # Complexity
///
/// $`O(S + A)`$ time and space.
pub fn to_arrays<W: ArrayWeight, F: ExpandedFst<W>>(fst: &F) -> MachineArrays {
    let s = fst.num_states();
    let a = fst.num_arcs_total();
    let zero = W::zero().to_f64();
    let mut out = MachineArrays {
        schema_version: SCHEMA_VERSION,
        encoding: W::ENCODING,
        num_tapes: 2,
        start: fst.start().map_or(-1, |q| q as i64),
        final_weights: Vec::with_capacity(s),
        arc_offsets: arc_offsets(fst),
        arc_targets: Vec::with_capacity(a),
        arc_labels: vec![0; 2 * a],
        arc_weights: Vec::with_capacity(a),
        symbols: vec![None, None],
    };
    let mut i = 0;
    for q in fst.states() {
        out.final_weights
            .push(fst.final_weight(q).map_or(zero, |w| w.to_f64()));
        for arc in fst.arcs_slice(q) {
            out.arc_targets.push(arc.nextstate as i64);
            out.arc_labels[i] = arc.ilabel as i64;
            out.arc_labels[a + i] = arc.olabel as i64;
            out.arc_weights.push(arc.weight.to_f64());
            i += 1;
        }
    }
    out
}

/// Builds a two-tape machine from arrays, with the arrays' symbol tables
/// when they have them.
///
/// # Errors
///
/// Returns [`Error::InvalidOperation`] when the arrays fail
/// [`MachineArrays::validate`], have a number of tapes other than 2, use
/// an encoding other than `W::ENCODING`, or hold a weight value that
/// [`ArrayWeight::from_f64`] refuses.
///
/// # Complexity
///
/// $`O(S + A)`$ time and space.
pub fn from_arrays<W: ArrayWeight, M: MutableFst<W> + Default>(
    arrays: &MachineArrays,
) -> Result<M> {
    from_arrays_ref(arrays.as_view())
}

/// Builds a two-tape machine from borrowed arrays, copying each value once,
/// into the machine.
///
/// # Errors
///
/// As for [`from_arrays`].
///
/// # Complexity
///
/// $`O(S + A)`$ time; no space beyond the machine.
pub fn from_arrays_ref<W: ArrayWeight, M: MutableFst<W> + Default>(
    arrays: MachineArraysRef<'_>,
) -> Result<M> {
    arrays.validate()?;
    if arrays.num_tapes != 2 {
        return Err(Error::InvalidOperation(format!(
            "a two-tape machine cannot be built from {} tapes",
            arrays.num_tapes
        )));
    }
    if arrays.encoding != W::ENCODING {
        return Err(Error::InvalidOperation(format!(
            "arrays hold {:?} weights; the target semiring stores {:?}",
            arrays.encoding,
            W::ENCODING
        )));
    }
    let mut out = M::default();
    if let [i, o] = arrays.symbols {
        out.set_input_symbols(i.clone().map(std::sync::Arc::new));
        out.set_output_symbols(o.clone().map(std::sync::Arc::new));
    }
    let s = arrays.num_states();
    let a = arrays.num_arcs();
    out.reserve_states(s);
    for _ in 0..s {
        out.add_state();
    }
    if arrays.start >= 0 {
        out.set_start(arrays.start as StateId);
    }
    for q in 0..s {
        let w = W::from_f64(arrays.final_weights[q])?;
        if !Semiring::is_zero(&w) {
            out.set_final(q as StateId, w);
        }
        let (lo, hi) = (
            arrays.arc_offsets[q] as usize,
            arrays.arc_offsets[q + 1] as usize,
        );
        out.reserve_arcs(q as StateId, hi - lo);
        for i in lo..hi {
            out.add_arc(
                q as StateId,
                Arc::new(
                    arrays.arc_labels[i] as crate::fst::Label,
                    arrays.arc_labels[a + i] as crate::fst::Label,
                    W::from_f64(arrays.arc_weights[i])?,
                    arrays.arc_targets[i] as StateId,
                ),
            );
        }
    }
    Ok(out)
}

/// Returns a two-tape machine as arrays together with its symbol tables.
///
/// This is [`to_arrays`] with `symbols` filled from
/// [`Fst::input_symbols`](crate::fst::Fst::input_symbols) and
/// [`Fst::output_symbols`](crate::fst::Fst::output_symbols).
pub fn to_arrays_with_symbols<W, F>(fst: &F) -> MachineArrays
where
    W: ArrayWeight,
    F: ExpandedFst<W>,
{
    let mut a = to_arrays(fst);
    a.symbols = vec![
        fst.input_symbols().map(|s| (**s).clone()),
        fst.output_symbols().map(|s| (**s).clone()),
    ];
    a
}

/// Builds a two-tape machine from arrays and attaches their symbol tables
/// (the same as [`from_arrays`], which attaches them too).
///
/// # Errors
///
/// As for [`from_arrays`].
pub fn from_arrays_with_symbols<W, M>(arrays: &MachineArrays) -> Result<M>
where
    W: ArrayWeight,
    M: MutableFst<W> + Default,
{
    // `from_arrays` attaches the tables
    from_arrays(arrays)
}
