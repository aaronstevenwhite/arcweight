//! Validated rkyv archives for weighted FSTs.
//!
//! Validate an archive to traverse its states and arcs in place, or
//! deserialize it to construct a mutable FST. Validation visits the archived
//! states and arcs. For a file, [`MmapTropicalFst::open`] and
//! [`MmapLogFst::open`] read an owned snapshot and validate it once. The
//! corresponding `open_mapped` constructors validate a file-backed mapping
//! when the caller can keep the file immutable.
//!
//! # Feature Gate
//!
//! Enable the `zero-copy` feature for serialization, archived access, and
//! memory-mapped files.
//!
//! ```toml
//! [dependencies]
//! arcweight = { version = "0.4", features = ["zero-copy"] }
//! ```
//!
//! # Supported Weight Types
//!
//! | Weight Type | Serialize | Deserialize | Zero-Copy Access |
//! |-------------|-----------|-------------|------------------|
//! | TropicalWeight (f32) | Yes | Yes | Yes |
//! | LogWeight (f64) | Yes | Yes | Yes |
//! | Tropical64Weight (f64) | Yes | Yes | Yes |
//!
//! `LogWeight` and `Tropical64Weight` archives share the layout
//! [`RkyvFstF64`]: both hold `f64` costs, and the archive does not record
//! the semiring, so a reader takes the semiring the caller names.
//!
//! # Examples
//!
//! ## Basic Serialization
//!
//! ```no_run
//! # #[cfg(feature = "zero-copy")]
//! # fn example() -> arcweight::Result<()> {
//! use arcweight::prelude::*;
//! use arcweight::io::rkyv_format::{serialize_tropical_fst, deserialize_tropical_fst};
//!
//! // Create an FST
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let s0 = fst.add_state();
//! let s1 = fst.add_state();
//! fst.set_start(s0);
//! fst.set_final(s1, TropicalWeight::one());
//! fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
//!
//! // Serialize to bytes
//! let bytes = serialize_tropical_fst(&fst)?;
//!
//! // Deserialize (materializes a new FST)
//! let loaded: VectorFst<TropicalWeight> = deserialize_tropical_fst(&bytes)?;
//! assert_eq!(fst.num_states(), loaded.num_states());
//! # Ok(())
//! # }
//! ```
//!
//! ## Zero-Copy Access (No Deserialization)
//!
//! ```no_run
//! # #[cfg(feature = "zero-copy")]
//! # fn example() -> arcweight::Result<()> {
//! use arcweight::prelude::*;
//! use arcweight::io::rkyv_format::{serialize_tropical_fst, access_archived_tropical_fst};
//!
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! fst.add_state();
//! fst.set_start(0);
//!
//! let bytes = serialize_tropical_fst(&fst)?;
//!
//! // The archive is read in place, so it must lie aligned: copy the
//! // bytes into an aligned buffer (a memory-mapped file already is)
//! let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
//! aligned.extend_from_slice(&bytes);
//!
//! // Access archived data directly without deserializing
//! let archived = access_archived_tropical_fst(&aligned)?;
//! println!("States: {}", archived.states.len());
//! # Ok(())
//! # }
//! ```
//!
//! ## Opening an Archive File
//!
//! ```no_run
//! # #[cfg(feature = "zero-copy")]
//! # fn example() -> arcweight::Result<()> {
//! use arcweight::prelude::*;
//! use arcweight::io::rkyv_format::MmapTropicalFst;
//! use std::path::Path;
//!
//! // Read and validate an owned snapshot of the file
//! let mmap_fst = MmapTropicalFst::open(Path::new("large_model.fst.rkyv"))?;
//!
//! // Read metadata from the validated archive
//! println!("States: {}", mmap_fst.num_states());
//! if let Some(start) = mmap_fst.start() {
//!     println!("Start state: {}", start);
//! }
//!
//! // Convert to VectorFst if needed (materializes the data)
//! let fst = mmap_fst.to_vector_fst()?;
//! # Ok(())
//! # }
//! ```
//!
//! # File Format
//!
//! The rkyv format stores FST data in a layout optimized for direct memory access:
//!
//! ```text
//! +----------------------------------+
//! | Archived States Vec              |
//! |   - Archived State 0             |
//! |     - final_weight: Option<f32>  |
//! |     - arcs: Vec<ArchivedArc>     |
//! |   - Archived State 1             |
//! |     ...                          |
//! +----------------------------------+
//! | Archived Start State: Option<u32>|
//! +----------------------------------+
//! ```
//!
//! # File-Backed Mappings
//!
//! The caller of [`MmapTropicalFst::open_mapped`] or
//! [`MmapLogFst::open_mapped`] must prevent changes to the mapped file
//! for the lifetime of the archive. For a file that can change, use
//! [`MmapTropicalFst::open`] or [`MmapLogFst::open`] to obtain an owned snapshot.
//!
//! # References
//!
//! - rkyv documentation: <https://rkyv.org/>
//! - Zero-copy deserialization explained: <https://rkyv.org/zero-copy-deserialization.html>

use crate::Error;
use crate::Result;
use crate::semiring::{LogWeight, Semiring, Tropical64Weight, TropicalWeight};

use rkyv::{Archive, Deserialize, Serialize, rancor};

/// Archived representation of an FST arc with f32 weight.
///
/// This struct is used for serializing arcs in [`TropicalWeight`] FSTs.
/// It stores the minimal data needed to reconstruct an arc.
///
/// # Fields
///
/// All fields are public to allow direct access from archived data.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, PartialEq)]
pub struct RkyvArcF32 {
    /// Input label (symbol ID on the input tape).
    pub ilabel: u32,
    /// Output label (symbol ID on the output tape).
    pub olabel: u32,
    /// Weight value as f32 (tropical semiring uses -log probability).
    pub weight: f32,
    /// Destination state ID.
    pub nextstate: u32,
}

/// Archived representation of an FST state with f32 weights.
///
/// This struct stores all data for a single state in a [`TropicalWeight`] FST.
#[derive(Archive, Deserialize, Serialize, Debug, Clone)]
pub struct RkyvStateF32 {
    /// Final weight, or `None` if the state is non-final.
    pub final_weight: Option<f32>,
    /// Outgoing arcs from this state.
    pub arcs: Vec<RkyvArcF32>,
}

/// Archived [`TropicalWeight`] FST representation.
///
/// This is the top-level structure for rkyv-serialized FSTs using the
/// tropical semiring (f32 weights). It can be accessed zero-copy via
/// [`access_archived_tropical_fst`] or materialized to a [`VectorFst`](crate::fst::VectorFst)
/// via [`deserialize_tropical_fst`].
///
/// # Example
///
/// ```no_run
/// use arcweight::io::rkyv_format::{serialize_tropical_fst, access_archived_tropical_fst};
/// use arcweight::prelude::*;
///
/// let fst = VectorFst::<TropicalWeight>::new();
/// let bytes = serialize_tropical_fst(&fst)?;
/// let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
/// aligned.extend_from_slice(&bytes);
/// let archived = access_archived_tropical_fst(&aligned)?;
///
/// // Direct access to archived data
/// println!("States: {}", archived.states.len());
/// # Ok::<(), arcweight::Error>(())
/// ```
#[derive(Archive, Deserialize, Serialize, Debug, Clone)]
pub struct RkyvFstF32 {
    /// All states in the FST, indexed by state ID.
    pub states: Vec<RkyvStateF32>,
    /// Start state ID, or `None` if the FST has no start state.
    pub start: Option<u32>,
}

/// Archived representation of an FST arc with f64 weight.
///
/// This struct is used for serializing arcs in [`LogWeight`] FSTs.
/// It stores the minimal data needed to reconstruct an arc.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, PartialEq)]
pub struct RkyvArcF64 {
    /// Input label (symbol ID on the input tape).
    pub ilabel: u32,
    /// Output label (symbol ID on the output tape).
    pub olabel: u32,
    /// Weight value as f64 (log semiring uses -log probability).
    pub weight: f64,
    /// Destination state ID.
    pub nextstate: u32,
}

/// Archived representation of an FST state with f64 weights.
///
/// This struct stores all data for a single state in a [`LogWeight`] FST.
#[derive(Archive, Deserialize, Serialize, Debug, Clone)]
pub struct RkyvStateF64 {
    /// Final weight, or `None` if the state is non-final.
    pub final_weight: Option<f64>,
    /// Outgoing arcs from this state.
    pub arcs: Vec<RkyvArcF64>,
}

/// Archived [`LogWeight`] FST representation.
///
/// This is the top-level structure for rkyv-serialized FSTs using the
/// log semiring (f64 weights). It can be accessed zero-copy via
/// [`access_archived_log_fst`] or materialized to a [`VectorFst`](crate::fst::VectorFst)
/// via [`deserialize_log_fst`].
#[derive(Archive, Deserialize, Serialize, Debug, Clone)]
pub struct RkyvFstF64 {
    /// All states in the FST, indexed by state ID.
    pub states: Vec<RkyvStateF64>,
    /// Start state ID, or `None` if the FST has no start state.
    pub start: Option<u32>,
}

/// Serializes a [`TropicalWeight`] FST to bytes using rkyv.
///
/// Produces a compact binary representation optimized for zero-copy access.
/// The resulting bytes can be written to a file, stored in memory, or
/// memory-mapped for in-place access to large FSTs.
///
/// # Type Parameters
///
/// * `F` - The FST type, must implement `Fst<TropicalWeight>`
///
/// # Arguments
///
/// * `fst` - Reference to the FST to serialize
///
/// # Returns
///
/// Returns the serialized bytes on success.
///
/// # Errors
///
/// Returns [`Error::Serialization`] if rkyv
/// serialization fails.
///
/// # Complexity
///
/// - **Time:** O(|V| + |E|) where |V| is states and |E| is arcs
/// - **Space:** O(|V| + |E|) for the output bytes
///
/// # Examples
///
/// ```no_run
/// # #[cfg(feature = "zero-copy")]
/// # fn example() -> arcweight::Result<()> {
/// use arcweight::prelude::*;
/// use arcweight::io::rkyv_format::serialize_tropical_fst;
///
/// let fst = VectorFst::<TropicalWeight>::new();
/// let bytes = serialize_tropical_fst(&fst)?;
/// println!("Serialized to {} bytes", bytes.len());
/// # Ok(())
/// # }
/// ```
pub fn serialize_tropical_fst<F>(fst: &F) -> Result<Vec<u8>>
where
    F: crate::fst::Fst<TropicalWeight>,
{
    let rkyv_fst = to_rkyv_fst_tropical(fst);

    let bytes = rkyv::to_bytes::<rancor::Error>(&rkyv_fst)
        .map_err(|e| Error::Serialization(format!("rkyv serialization failed: {}", e)))?;

    Ok(bytes.to_vec())
}

/// Deserializes a [`TropicalWeight`] FST from rkyv bytes.
///
/// Materializes a complete [`VectorFst`](crate::fst::VectorFst) from archived data. The bytes
/// may lie at any address (they are copied to an aligned buffer first when they are not
/// aligned for the archive). For zero-copy access without materialization, use
/// [`access_archived_tropical_fst`] instead.
///
/// # Arguments
///
/// * `bytes` - The rkyv-serialized bytes
///
/// # Returns
///
/// Returns the deserialized FST on success.
///
/// # Errors
///
/// Returns [`Error::Serialization`] if the bytes
/// are not valid rkyv data or do not represent a valid FST.
///
/// # Complexity
///
/// - **Time:** O(|V| + |E|) to construct the FST
/// - **Space:** O(|V| + |E|) for the output FST
///
/// # Examples
///
/// ```no_run
/// # #[cfg(feature = "zero-copy")]
/// # fn example() -> arcweight::Result<()> {
/// use arcweight::prelude::*;
/// use arcweight::io::rkyv_format::{serialize_tropical_fst, deserialize_tropical_fst};
///
/// let original = VectorFst::<TropicalWeight>::new();
/// let bytes = serialize_tropical_fst(&original)?;
/// let loaded = deserialize_tropical_fst(&bytes)?;
/// assert_eq!(original.num_states(), loaded.num_states());
/// # Ok(())
/// # }
/// ```
pub fn deserialize_tropical_fst(bytes: &[u8]) -> Result<crate::fst::VectorFst<TropicalWeight>> {
    with_archive_alignment(bytes, ARCHIVE_ALIGNMENT_F32, |bytes| {
        from_archived_fst_tropical(access_archived_tropical_fst(bytes)?)
    })
}

/// The alignment an archive of [`RkyvFstF32`] needs: that of its widest
/// field (`u32` labels and `f32` weights).
const ARCHIVE_ALIGNMENT_F32: usize = 4;

/// The alignment an archive of [`RkyvFstF64`] needs: that of its `f64`
/// weights.
const ARCHIVE_ALIGNMENT_F64: usize = 8;

/// Calls `read` on `bytes`, or on an aligned copy of them when they do not
/// start at an address with the archive's `alignment`: rkyv reads an
/// archive in place and refuses one out of alignment, and a `Vec<u8>` (from
/// [`serialize_tropical_fst`] or `std::fs::read`) guarantees alignment 1.
fn with_archive_alignment<T>(
    bytes: &[u8],
    alignment: usize,
    read: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    if bytes.as_ptr().addr().is_multiple_of(alignment) {
        read(bytes)
    } else {
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
        aligned.extend_from_slice(bytes);
        read(&aligned)
    }
}

/// Accesses archived [`TropicalWeight`] FST data without deserialization.
///
/// This is the zero-copy access function. It validates and returns a reference
/// to the archived FST data, which can be traversed directly without allocating
/// a new FST structure.
///
/// # Arguments
///
/// * `bytes` - The rkyv-serialized bytes
///
/// # Returns
///
/// Returns a reference to the archived FST data. The returned reference has
/// the same lifetime as the input bytes.
///
/// # Errors
///
/// Returns [`Error::Serialization`] if validation
/// fails: the bytes are not valid rkyv data, or they do not start at an
/// address aligned for [`ArchivedRkyvFstF32`] (4 bytes). The archive is read
/// in place, so it must lie aligned; a `Vec<u8>`, such as the result of
/// [`serialize_tropical_fst`] or `std::fs::read`, guarantees alignment 1
/// only. Copy the bytes into an `rkyv::util::AlignedVec` to align them, use
/// [`MmapTropicalFst`] for a file (a mapping is page-aligned), or use
/// [`deserialize_tropical_fst`], which accepts any address.
///
/// Validation visits the archived states and arcs. The returned reference
/// borrows the validated bytes.
///
/// # Examples
///
/// ```no_run
/// use arcweight::prelude::*;
/// use arcweight::io::rkyv_format::{serialize_tropical_fst, access_archived_tropical_fst};
///
/// let fst = VectorFst::<TropicalWeight>::new();
/// let bytes = serialize_tropical_fst(&fst)?;
/// let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
/// aligned.extend_from_slice(&bytes);
///
/// // Zero-copy access - no FST allocation
/// let archived = access_archived_tropical_fst(&aligned)?;
/// println!("States: {}", archived.states.len());
/// # Ok::<(), arcweight::Error>(())
/// ```
pub fn access_archived_tropical_fst(bytes: &[u8]) -> Result<&ArchivedRkyvFstF32> {
    rkyv::access::<ArchivedRkyvFstF32, rancor::Error>(bytes)
        .map_err(|e| Error::Serialization(format!("rkyv validation failed: {}", e)))
}

/// Serializes a [`LogWeight`] FST to bytes using rkyv.
///
/// Produces a compact binary representation optimized for zero-copy access.
/// This is the f64-weight variant for log semiring FSTs.
///
/// # Type Parameters
///
/// * `F` - The FST type, must implement `Fst<LogWeight>`
///
/// # Arguments
///
/// * `fst` - Reference to the FST to serialize
///
/// # Returns
///
/// Returns the serialized bytes on success.
///
/// # Errors
///
/// Returns [`Error::Serialization`] if rkyv
/// serialization fails.
pub fn serialize_log_fst<F>(fst: &F) -> Result<Vec<u8>>
where
    F: crate::fst::Fst<LogWeight>,
{
    let rkyv_fst = to_rkyv_fst_f64(fst);

    let bytes = rkyv::to_bytes::<rancor::Error>(&rkyv_fst)
        .map_err(|e| Error::Serialization(format!("rkyv serialization failed: {}", e)))?;

    Ok(bytes.to_vec())
}

/// Deserializes a [`LogWeight`] FST from rkyv bytes.
///
/// Materializes a complete [`VectorFst`](crate::fst::VectorFst) from archived data. This is the
/// f64-weight variant for log semiring FSTs. The bytes may lie at any address, as for
/// [`deserialize_tropical_fst`].
///
/// # Arguments
///
/// * `bytes` - The rkyv-serialized bytes
///
/// # Returns
///
/// Returns the deserialized FST on success.
///
/// # Errors
///
/// Returns [`Error::Serialization`] if the bytes
/// are not valid rkyv data.
pub fn deserialize_log_fst(bytes: &[u8]) -> Result<crate::fst::VectorFst<LogWeight>> {
    with_archive_alignment(bytes, ARCHIVE_ALIGNMENT_F64, |bytes| {
        from_archived_fst_f64(access_archived_log_fst(bytes)?)
    })
}

/// Accesses archived [`LogWeight`] FST data without deserialization.
///
/// This is the zero-copy access function for log semiring FSTs.
///
/// # Arguments
///
/// * `bytes` - The rkyv-serialized bytes
///
/// # Returns
///
/// Returns a reference to the archived FST data.
///
/// # Errors
///
/// Returns [`Error::Serialization`] if validation fails: the bytes are not
/// valid rkyv data, or they do not start at an address aligned for
/// [`ArchivedRkyvFstF64`] (8 bytes); see [`access_archived_tropical_fst`]
/// for how to align them.
pub fn access_archived_log_fst(bytes: &[u8]) -> Result<&ArchivedRkyvFstF64> {
    rkyv::access::<ArchivedRkyvFstF64, rancor::Error>(bytes)
        .map_err(|e| Error::Serialization(format!("rkyv validation failed: {}", e)))
}

/// Convert a TropicalWeight FST to RkyvFstF32 representation
fn to_rkyv_fst_tropical<F>(fst: &F) -> RkyvFstF32
where
    F: crate::fst::Fst<TropicalWeight>,
{
    let mut states = Vec::with_capacity(fst.num_states());

    for state_id in 0..fst.num_states() as u32 {
        let final_weight = fst.final_weight(state_id).map(|w| *w.value());
        let arcs: Vec<RkyvArcF32> = fst
            .arcs(state_id)
            .map(|arc| RkyvArcF32 {
                ilabel: arc.ilabel,
                olabel: arc.olabel,
                weight: *arc.weight.value(),
                nextstate: arc.nextstate,
            })
            .collect();

        states.push(RkyvStateF32 { final_weight, arcs });
    }

    RkyvFstF32 {
        states,
        start: fst.start(),
    }
}

/// Converts a machine with `f64` costs (log or tropical64) to
/// [`RkyvFstF64`].
fn to_rkyv_fst_f64<W, F>(fst: &F) -> RkyvFstF64
where
    W: Semiring<Value = f64>,
    F: crate::fst::Fst<W>,
{
    let mut states = Vec::with_capacity(fst.num_states());

    for state_id in 0..fst.num_states() as u32 {
        let final_weight = fst.final_weight(state_id).map(|w| *w.value());
        let arcs: Vec<RkyvArcF64> = fst
            .arcs(state_id)
            .map(|arc| RkyvArcF64 {
                ilabel: arc.ilabel,
                olabel: arc.olabel,
                weight: *arc.weight.value(),
                nextstate: arc.nextstate,
            })
            .collect();

        states.push(RkyvStateF64 { final_weight, arcs });
    }

    RkyvFstF64 {
        states,
        start: fst.start(),
    }
}

/// Convert an archived FST to TropicalWeight VectorFst
fn from_archived_fst_tropical(
    archived: &ArchivedRkyvFstF32,
) -> Result<crate::fst::VectorFst<TropicalWeight>> {
    use crate::arc::Arc;
    use crate::fst::MutableFst;
    use rkyv::option::ArchivedOption;

    let mut fst = crate::fst::VectorFst::new();

    // Add all states
    for _ in 0..archived.states.len() {
        fst.add_state();
    }

    // Set start state
    if let ArchivedOption::Some(start) = &archived.start {
        let start_val: u32 = (*start).into();
        fst.set_start(start_val);
    }

    // Add arcs and final weights
    for (state_id, archived_state) in archived.states.iter().enumerate() {
        let state_id = state_id as u32;

        if let ArchivedOption::Some(weight_val) = &archived_state.final_weight {
            let val: f32 = (*weight_val).into();
            fst.set_final(state_id, TropicalWeight::new(val));
        }

        for archived_arc in archived_state.arcs.iter() {
            let ilabel: u32 = archived_arc.ilabel.into();
            let olabel: u32 = archived_arc.olabel.into();
            let weight: f32 = archived_arc.weight.into();
            let nextstate: u32 = archived_arc.nextstate.into();

            fst.add_arc(
                state_id,
                Arc::new(ilabel, olabel, TropicalWeight::new(weight), nextstate),
            );
        }
    }

    Ok(fst)
}

/// Converts an archived machine with `f64` costs to a [`VectorFst`] of
/// the semiring `W` (log or tropical64).
///
/// [`VectorFst`]: crate::fst::VectorFst
fn from_archived_fst_f64<W: Semiring<Value = f64>>(
    archived: &ArchivedRkyvFstF64,
) -> Result<crate::fst::VectorFst<W>> {
    use crate::arc::Arc;
    use crate::fst::MutableFst;
    use rkyv::option::ArchivedOption;

    let mut fst = crate::fst::VectorFst::new();

    for _ in 0..archived.states.len() {
        fst.add_state();
    }

    if let ArchivedOption::Some(start) = &archived.start {
        let start_val: u32 = (*start).into();
        fst.set_start(start_val);
    }

    for (state_id, archived_state) in archived.states.iter().enumerate() {
        let state_id = state_id as u32;

        if let ArchivedOption::Some(weight_val) = &archived_state.final_weight {
            let val: f64 = (*weight_val).into();
            fst.set_final(state_id, W::new(val));
        }

        for archived_arc in archived_state.arcs.iter() {
            let ilabel: u32 = archived_arc.ilabel.into();
            let olabel: u32 = archived_arc.olabel.into();
            let weight: f64 = archived_arc.weight.into();
            let nextstate: u32 = archived_arc.nextstate.into();

            fst.add_arc(
                state_id,
                Arc::new(ilabel, olabel, W::new(weight), nextstate),
            );
        }
    }

    Ok(fst)
}

/// Writes a [`TropicalWeight`] FST to a file in rkyv format.
///
/// Convenience function that serializes an FST and writes it to a file.
///
/// # Arguments
///
/// * `fst` - Reference to the FST to serialize
/// * `path` - Path to the output file (will be created/overwritten)
///
/// # Returns
///
/// Returns `Ok(())` on success.
///
/// # Errors
///
/// Returns an error if file creation or writing fails.
///
/// # Examples
///
/// ```no_run
/// # #[cfg(feature = "zero-copy")]
/// # fn example() -> arcweight::Result<()> {
/// use arcweight::prelude::*;
/// use arcweight::io::rkyv_format::write_tropical_rkyv;
/// use std::path::Path;
///
/// let fst = VectorFst::<TropicalWeight>::new();
/// write_tropical_rkyv(&fst, Path::new("model.fst.rkyv"))?;
/// # Ok(())
/// # }
/// ```
pub fn write_tropical_rkyv<F>(fst: &F, path: &std::path::Path) -> Result<()>
where
    F: crate::fst::Fst<TropicalWeight>,
{
    use std::io::Write;
    let bytes = serialize_tropical_fst(fst)?;
    let mut file = std::fs::File::create(path)?;
    file.write_all(&bytes)?;
    Ok(())
}

/// Reads a [`TropicalWeight`] FST from a file in rkyv format.
///
/// Convenience function that reads a file and deserializes it to an FST.
/// For zero-copy access to large files, use [`MmapTropicalFst`] instead.
///
/// # Arguments
///
/// * `path` - Path to the rkyv file
///
/// # Returns
///
/// Returns the deserialized FST on success.
///
/// # Errors
///
/// Returns an error if file reading or deserialization fails.
///
/// # Examples
///
/// ```no_run
/// # #[cfg(feature = "zero-copy")]
/// # fn example() -> arcweight::Result<()> {
/// use arcweight::prelude::*;
/// use arcweight::io::rkyv_format::read_tropical_rkyv;
/// use std::path::Path;
///
/// let fst = read_tropical_rkyv(Path::new("model.fst.rkyv"))?;
/// println!("Loaded {} states", fst.num_states());
/// # Ok(())
/// # }
/// ```
pub fn read_tropical_rkyv(path: &std::path::Path) -> Result<crate::fst::VectorFst<TropicalWeight>> {
    let bytes = std::fs::read(path)?;
    deserialize_tropical_fst(&bytes)
}

/// Writes a [`LogWeight`] FST to a file in rkyv format.
///
/// Convenience function that serializes an FST and writes it to a file.
/// This is the f64-weight variant for log semiring FSTs.
///
/// # Arguments
///
/// * `fst` - Reference to the FST to serialize
/// * `path` - Path to the output file (will be created/overwritten)
///
/// # Returns
///
/// Returns `Ok(())` on success.
///
/// # Errors
///
/// Returns an error if file creation or writing fails.
pub fn write_log_rkyv<F>(fst: &F, path: &std::path::Path) -> Result<()>
where
    F: crate::fst::Fst<LogWeight>,
{
    use std::io::Write;
    let bytes = serialize_log_fst(fst)?;
    let mut file = std::fs::File::create(path)?;
    file.write_all(&bytes)?;
    Ok(())
}

/// Reads a [`LogWeight`] FST from a file in rkyv format.
///
/// Convenience function that reads a file and deserializes it to an FST.
/// For zero-copy access to large files, use [`MmapLogFst`] instead.
///
/// # Arguments
///
/// * `path` - Path to the rkyv file
///
/// # Returns
///
/// Returns the deserialized FST on success.
///
/// # Errors
///
/// Returns an error if file reading or deserialization fails.
pub fn read_log_rkyv(path: &std::path::Path) -> Result<crate::fst::VectorFst<LogWeight>> {
    let bytes = std::fs::read(path)?;
    deserialize_log_fst(&bytes)
}

/// Serializes a [`Tropical64Weight`] FST to bytes using rkyv, in the
/// layout [`RkyvFstF64`] that [`LogWeight`] archives share.
///
/// # Errors
///
/// Returns [`Error::Serialization`] if rkyv serialization fails.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "zero-copy")]
/// # fn main() -> arcweight::Result<()> {
/// use arcweight::io::{deserialize_tropical64_fst, serialize_tropical64_fst};
/// use arcweight::prelude::*;
///
/// let mut fst = VectorFst::<Tropical64Weight>::new();
/// let s = fst.add_state();
/// fst.set_start(s);
/// fst.set_final(s, Tropical64Weight::new(1e3 + 1e-9));
/// let back = deserialize_tropical64_fst(&serialize_tropical64_fst(&fst)?)?;
/// assert_eq!(back.final_weight(s), Some(&Tropical64Weight::new(1e3 + 1e-9)));
/// # Ok(())
/// # }
/// # #[cfg(not(feature = "zero-copy"))]
/// # fn main() {}
/// ```
pub fn serialize_tropical64_fst<F>(fst: &F) -> Result<Vec<u8>>
where
    F: crate::fst::Fst<Tropical64Weight>,
{
    let rkyv_fst = to_rkyv_fst_f64(fst);
    let bytes = rkyv::to_bytes::<rancor::Error>(&rkyv_fst)
        .map_err(|e| Error::Serialization(format!("rkyv serialization failed: {}", e)))?;
    Ok(bytes.to_vec())
}

/// Deserializes a [`Tropical64Weight`] FST from rkyv bytes, which may lie
/// at any address, as for [`deserialize_tropical_fst`].
///
/// # Errors
///
/// Returns [`Error::Serialization`] if the bytes are not valid rkyv data.
pub fn deserialize_tropical64_fst(bytes: &[u8]) -> Result<crate::fst::VectorFst<Tropical64Weight>> {
    with_archive_alignment(bytes, ARCHIVE_ALIGNMENT_F64, |bytes| {
        from_archived_fst_f64(access_archived_tropical64_fst(bytes)?)
    })
}

/// Accesses archived [`Tropical64Weight`] FST data without
/// deserialization: the archive is an [`ArchivedRkyvFstF64`] whose weights
/// are the costs.
///
/// # Errors
///
/// Returns [`Error::Serialization`] if validation fails: the bytes are not
/// valid rkyv data, or they do not start at an address aligned for
/// [`ArchivedRkyvFstF64`] (8 bytes); see [`access_archived_tropical_fst`]
/// for how to align them.
pub fn access_archived_tropical64_fst(bytes: &[u8]) -> Result<&ArchivedRkyvFstF64> {
    access_archived_log_fst(bytes)
}

/// Writes a [`Tropical64Weight`] FST to a file in rkyv format.
///
/// # Errors
///
/// Returns an error if file creation or writing fails.
pub fn write_tropical64_rkyv<F>(fst: &F, path: &std::path::Path) -> Result<()>
where
    F: crate::fst::Fst<Tropical64Weight>,
{
    use std::io::Write;
    let bytes = serialize_tropical64_fst(fst)?;
    let mut file = std::fs::File::create(path)?;
    file.write_all(&bytes)?;
    Ok(())
}

/// Reads a [`Tropical64Weight`] FST from a file in rkyv format. A memory
/// map of the file is [`MmapLogFst`] (the archives share their layout); its
/// [`archived`](MmapLogFst::archived) weights are the costs.
///
/// # Errors
///
/// Returns an error if file reading or deserialization fails.
pub fn read_tropical64_rkyv(
    path: &std::path::Path,
) -> Result<crate::fst::VectorFst<Tropical64Weight>> {
    let bytes = std::fs::read(path)?;
    deserialize_tropical64_fst(&bytes)
}

// Memory-mapped FST support
#[cfg(feature = "zero-copy")]
mod mmap_support {
    use super::*;
    use memmap2::Mmap;
    use rkyv::util::AlignedVec;
    use std::fs::File;
    use std::path::Path;

    enum ArchiveBacking {
        Snapshot(AlignedVec<16>),
        Mapping(Mmap),
    }

    impl ArchiveBacking {
        fn read(path: &Path) -> Result<Self> {
            let mut bytes = AlignedVec::new();
            std::io::copy(&mut File::open(path)?, &mut bytes)?;
            Ok(Self::Snapshot(bytes))
        }

        unsafe fn map(path: &Path) -> Result<Self> {
            let file = File::open(path)?;
            // SAFETY: the caller keeps the entire file unchanged from before
            // the mapping is created until the mapping is dropped.
            Ok(Self::Mapping(unsafe { Mmap::map(&file) }?))
        }

        fn as_bytes(&self) -> &[u8] {
            match self {
                Self::Snapshot(bytes) => bytes,
                Self::Mapping(bytes) => bytes,
            }
        }
    }

    /// A validated archive containing [`TropicalWeight`] costs.
    ///
    /// [`open`](Self::open) creates an owned archive snapshot.
    /// [`open_mapped`](Self::open_mapped) uses a file-backed mapping.
    /// Both validate the archived states and arcs once. Metadata such as the
    /// start state and state count is then available in constant time.
    pub struct MmapTropicalFst {
        bytes: ArchiveBacking,
    }

    impl MmapTropicalFst {
        /// Reads the file into an owned, aligned snapshot and validates it.
        ///
        /// Returns an error if the file cannot be read or its bytes do not
        /// form a valid tropical FST archive.
        pub fn open(path: &Path) -> Result<Self> {
            Self::validate(ArchiveBacking::read(path)?)
        }

        /// Maps a file directly and validates its tropical FST archive.
        ///
        /// # Safety
        ///
        /// The caller must prevent writes and truncation by any handle or
        /// process from before this call until the returned archive is dropped.
        pub unsafe fn open_mapped(path: &Path) -> Result<Self> {
            // SAFETY: the caller keeps the file unchanged for this mapping.
            Self::validate(unsafe { ArchiveBacking::map(path) }?)
        }

        fn validate(bytes: ArchiveBacking) -> Result<Self> {
            access_archived_tropical_fst(bytes.as_bytes())?;
            Ok(Self { bytes })
        }

        /// Returns a reference to the validated archive for in-place traversal.
        pub fn archived(&self) -> &ArchivedRkyvFstF32 {
            // SAFETY: construction validated the aligned bytes. The owned
            // snapshot is private and the mapping contract keeps it immutable.
            unsafe { rkyv::access_unchecked(self.bytes.as_bytes()) }
        }

        /// Returns the number of states in the FST.
        pub fn num_states(&self) -> usize {
            self.archived().states.len()
        }

        /// Returns the start state, or `None` if the FST has no start state.
        pub fn start(&self) -> Option<u32> {
            use rkyv::option::ArchivedOption;
            match &self.archived().start {
                ArchivedOption::Some(s) => Some((*s).into()),
                ArchivedOption::None => None,
            }
        }

        /// Returns the bytes of the validated archive.
        pub fn as_bytes(&self) -> &[u8] {
            self.bytes.as_bytes()
        }

        /// Converts to a full [`VectorFst`](crate::fst::VectorFst), materializing the archived data.
        ///
        /// This reads all data from the memory mapping and constructs a
        /// complete FST in memory. Use this when you need to modify the FST
        /// or use it with algorithms that require `MutableFst`.
        ///
        /// # Returns
        ///
        /// Returns the materialized FST on success.
        ///
        /// # Complexity
        ///
        /// - **Time:** O(|V| + |E|)
        /// - **Space:** O(|V| + |E|) for the new FST
        pub fn to_vector_fst(&self) -> Result<crate::fst::VectorFst<TropicalWeight>> {
            from_archived_fst_tropical(self.archived())
        }
    }

    impl std::fmt::Debug for MmapTropicalFst {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MmapTropicalFst")
                .field("num_states", &self.num_states())
                .field("start", &self.start())
                .finish()
        }
    }

    /// A validated archive containing [`LogWeight`] costs.
    ///
    /// See [`MmapTropicalFst`] for the backing options and access costs.
    pub struct MmapLogFst {
        bytes: ArchiveBacking,
    }

    impl MmapLogFst {
        /// Reads the file into an owned, aligned snapshot and validates it.
        ///
        /// Returns an error if the file cannot be read or its bytes do not
        /// form a valid log FST archive.
        pub fn open(path: &Path) -> Result<Self> {
            Self::validate(ArchiveBacking::read(path)?)
        }

        /// Maps a file directly and validates its log FST archive.
        ///
        /// # Safety
        ///
        /// The caller must prevent writes and truncation by any handle or
        /// process from before this call until the returned archive is dropped.
        pub unsafe fn open_mapped(path: &Path) -> Result<Self> {
            // SAFETY: the caller keeps the file unchanged for this mapping.
            Self::validate(unsafe { ArchiveBacking::map(path) }?)
        }

        fn validate(bytes: ArchiveBacking) -> Result<Self> {
            access_archived_log_fst(bytes.as_bytes())?;
            Ok(Self { bytes })
        }

        /// Returns a reference to the validated archive for in-place traversal.
        pub fn archived(&self) -> &ArchivedRkyvFstF64 {
            // SAFETY: construction validated the aligned bytes. The owned
            // snapshot is private and the mapping contract keeps it immutable.
            unsafe { rkyv::access_unchecked(self.bytes.as_bytes()) }
        }

        /// Returns the number of states in the FST.
        pub fn num_states(&self) -> usize {
            self.archived().states.len()
        }

        /// Returns the start state, or `None` if the FST has no start state.
        pub fn start(&self) -> Option<u32> {
            use rkyv::option::ArchivedOption;
            match &self.archived().start {
                ArchivedOption::Some(s) => Some((*s).into()),
                ArchivedOption::None => None,
            }
        }

        /// Converts to a full [`VectorFst`](crate::fst::VectorFst), materializing the archived data.
        pub fn to_vector_fst(&self) -> Result<crate::fst::VectorFst<LogWeight>> {
            from_archived_fst_f64(self.archived())
        }
    }

    impl std::fmt::Debug for MmapLogFst {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MmapLogFst")
                .field("num_states", &self.num_states())
                .field("start", &self.start())
                .finish()
        }
    }
}

#[cfg(feature = "zero-copy")]
pub use mmap_support::{MmapLogFst, MmapTropicalFst};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fst::MutableFst;
    use crate::prelude::*;

    fn create_test_fst() -> VectorFst<TropicalWeight> {
        let mut fst = VectorFst::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::new(0.5));

        fst.add_arc(s0, crate::arc::Arc::new(1, 2, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, crate::arc::Arc::new(3, 4, TropicalWeight::new(2.0), s2));
        fst.add_arc(s0, crate::arc::Arc::new(5, 5, TropicalWeight::new(0.5), s2));

        fst
    }

    #[test]
    fn test_tropical_rkyv_roundtrip() {
        let original = create_test_fst();

        // Serialize
        let bytes = serialize_tropical_fst(&original).expect("Serialization failed");

        // Deserialize
        let loaded = deserialize_tropical_fst(&bytes).expect("Deserialization failed");

        // Verify
        assert_eq!(original.num_states(), loaded.num_states());
        assert_eq!(original.start(), loaded.start());

        for state in 0..original.num_states() as u32 {
            assert_eq!(original.final_weight(state), loaded.final_weight(state));

            let orig_arcs: Vec<_> = original.arcs(state).collect();
            let loaded_arcs: Vec<_> = loaded.arcs(state).collect();
            assert_eq!(orig_arcs, loaded_arcs);
        }
    }

    #[test]
    fn test_zero_copy_access() {
        let fst = create_test_fst();
        let bytes = serialize_tropical_fst(&fst).expect("Serialization failed");
        // zero-copy access reads the archive in place, so it needs a buffer
        // aligned to the archive (a `Vec<u8>` guarantees alignment 1)
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
        aligned.extend_from_slice(&bytes);

        // Access without deserialization
        let archived = access_archived_tropical_fst(&aligned).expect("Access failed");

        // Verify archived data
        assert_eq!(archived.states.len(), 3);
        assert!(archived.start.is_some());
    }

    #[test]
    fn test_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        let bytes = serialize_tropical_fst(&fst).expect("Serialization failed");
        let loaded = deserialize_tropical_fst(&bytes).expect("Deserialization failed");

        assert_eq!(loaded.num_states(), 0);
        assert_eq!(loaded.start(), None);
    }

    #[test]
    fn test_single_state_fst() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::one());

        let bytes = serialize_tropical_fst(&fst).expect("Serialization failed");
        let loaded = deserialize_tropical_fst(&bytes).expect("Deserialization failed");

        assert_eq!(loaded.num_states(), 1);
        assert_eq!(loaded.start(), Some(0));
        assert_eq!(loaded.final_weight(0), Some(&TropicalWeight::one()));
    }

    #[test]
    fn test_log_weight_roundtrip() {
        let mut fst = VectorFst::<LogWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, LogWeight::new(0.5));
        fst.add_arc(s0, crate::arc::Arc::new(1, 1, LogWeight::new(1.0), s1));

        let bytes = serialize_log_fst(&fst).expect("Serialization failed");
        let loaded = deserialize_log_fst(&bytes).expect("Deserialization failed");

        assert_eq!(fst.num_states(), loaded.num_states());
        assert_eq!(fst.start(), loaded.start());
    }

    /// `bytes` copied to each offset 0..16 of a buffer aligned to 16, so
    /// every alignment of the start address occurs.
    fn at_every_offset(bytes: &[u8]) -> Vec<(usize, rkyv::util::AlignedVec<16>)> {
        (0..16)
            .map(|k| {
                let mut v = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len() + k);
                v.extend_from_slice(&vec![0u8; k]);
                v.extend_from_slice(bytes);
                (k, v)
            })
            .collect()
    }

    #[test]
    fn deserializes_wherever_the_bytes_lie() {
        let fst = create_test_fst();
        let bytes = serialize_tropical_fst(&fst).unwrap();
        for (k, v) in at_every_offset(&bytes) {
            let loaded =
                deserialize_tropical_fst(&v[k..]).unwrap_or_else(|e| panic!("offset {k}: {e}"));
            assert_eq!(loaded.num_states(), fst.num_states(), "offset {k}");
            for q in 0..fst.num_states() as u32 {
                assert_eq!(loaded.final_weight(q), fst.final_weight(q), "offset {k}");
                assert_eq!(
                    loaded.arcs(q).collect::<Vec<_>>(),
                    fst.arcs(q).collect::<Vec<_>>(),
                    "offset {k}"
                );
            }
        }
        let mut log = VectorFst::<LogWeight>::new();
        let s0 = log.add_state();
        let s1 = log.add_state();
        log.set_start(s0);
        log.set_final(s1, LogWeight::new(0.25));
        log.add_arc(s0, crate::arc::Arc::new(1, 2, LogWeight::new(1.5), s1));
        let bytes = serialize_log_fst(&log).unwrap();
        for (k, v) in at_every_offset(&bytes) {
            let loaded = deserialize_log_fst(&v[k..]).unwrap_or_else(|e| panic!("offset {k}: {e}"));
            assert_eq!(
                loaded.final_weight(s1),
                Some(&LogWeight::new(0.25)),
                "offset {k}"
            );
            assert_eq!(
                loaded.arcs(s0).collect::<Vec<_>>(),
                log.arcs(s0).collect::<Vec<_>>(),
                "offset {k}"
            );
        }
    }

    #[test]
    fn zero_copy_access_needs_the_archive_alignment() {
        let fst = create_test_fst();
        let bytes = serialize_tropical_fst(&fst).unwrap();
        for (k, v) in at_every_offset(&bytes) {
            let r = access_archived_tropical_fst(&v[k..]);
            if k % ARCHIVE_ALIGNMENT_F32 == 0 {
                assert_eq!(r.unwrap().states.len(), 3, "offset {k}");
            } else {
                // refused, never read out of alignment
                assert!(r.is_err(), "offset {k}");
            }
        }
        let mut log = VectorFst::<LogWeight>::new();
        let s0 = log.add_state();
        log.set_start(s0);
        log.add_arc(s0, crate::arc::Arc::new(1, 2, LogWeight::new(1.5), s0));
        let bytes = serialize_log_fst(&log).unwrap();
        for (k, v) in at_every_offset(&bytes) {
            let r = access_archived_log_fst(&v[k..]);
            assert_eq!(r.is_ok(), k % ARCHIVE_ALIGNMENT_F64 == 0, "offset {k}");
        }
    }
}
