//! OpenFST binary format compatibility layer.
//!
//! This module provides read/write support for the OpenFST binary format,
//! enabling interoperability with the widely-used OpenFST C++ library and
//! its extensive ecosystem of tools.
//!
//! # Overview
//!
//! OpenFST is the de facto standard library for weighted finite-state transducer
//! manipulation, used extensively in:
//!
//! - **Speech recognition:** Kaldi, ESPnet, wav2vec2, Whisper pipelines
//! - **Natural language processing:** Pronunciation lexicons, G2P models
//! - **Machine translation:** Phrase-based and neural hybrid systems
//! - **Text processing:** Tokenization, normalization, transliteration
//!
//! This module ensures seamless integration between ArcWeight and existing
//! OpenFST-based pipelines.
//!
//! # Format Specification
//!
//! The OpenFST binary format uses little-endian byte ordering:
//!
//! ```text
//! +------------------+------------------+
//! | Magic (4B)       | FST Type (4B+n)  |  Header
//! +------------------+------------------+
//! | Arc Type (4B+n)  | Version (4B)     |
//! +------------------+------------------+
//! | Flags (4B)       | Properties (8B)  |
//! +------------------+------------------+
//! | Start State (8B) | Num States (8B)  |
//! +------------------+------------------+
//! | Num Arcs (8B)    |                  |
//! +------------------+------------------+
//! | Symbol tables, when flagged        |
//! +------------------------------------+
//! | State 0: final_weight (4B or 8B)   |  States (vector)
//! |          num_arcs (8B)             |
//! |          arc_0 ... arc_n           |
//! +------------------------------------+
//! | State 1: ...                       |
//! +------------------------------------+
//! ```
//!
//! Each arc contains:
//! - Input label (4 bytes, i32)
//! - Output label (4 bytes, i32)
//! - Weight (4 bytes for `standard` and `log`, 8 for `tropical64` and `log64`)
//! - Next state (4 bytes, i32)
//!
//! ## Header
//!
//! - **Magic number:** 2125659606
//! - **FST type:** a length-prefixed string, `vector` (written and read)
//!   or `const` (read)
//! - **Arc type:** a length-prefixed string, `standard` ([`TropicalWeight`],
//!   32-bit), `tropical64` (64-bit, [`Tropical64Weight`]), `log` (32-bit) or
//!   `log64` (64-bit, [`LogWeight`])
//! - **Version:** 2; flags for input and output symbol tables; the
//!   properties written are `kExpanded | kMutable`
//!
//! A `const` file holds, after the header and symbol tables, one record per
//! state (final weight, first arc, arc count, input- and output-epsilon
//! counts) and then every arc record, laid out as OpenFst's C++ structs. An
//! aligned `const` file (written by OpenFst with `--fst_align`: version 1,
//! or the aligned flag set) pads before each of those two sections to a
//! multiple of 16 bytes, counted in the stream the machine was written to
//! (the archive, for an entry of a FAR archive).
//!
//! # Coverage
//!
//! | Feature | Status |
//! |---------|--------|
//! | Vector machines | Read and written |
//! | Const machines | Read |
//! | Aligned files (`--fst_align`) | Read (vector and const machines, alone and in FAR archives) |
//! | Compact machines | Refused with an error naming the cause |
//! | Tropical (`standard`, `tropical64`), log (`log`, `log64`) | Read; written as `standard`, `tropical64` and `log64` |
//! | Symbol tables | Read and written ([`read_openfst_with_symbols`], [`write_openfst_with_symbols`]) |
//!
//! Every case is checked against files OpenFst wrote and read
//! (`tests/kernel/formats.rs`).
//!
//! # Examples
//!
//! ## Reading OpenFST Files
//!
//! ```no_run
//! use arcweight::prelude::*;
//! use arcweight::io::read_openfst;
//! use std::fs::File;
//!
//! // Read FST created by OpenFST tools (fstcompile, fstdeterminize, etc.)
//! let mut file = File::open("model.fst")?;
//! let fst: VectorFst<TropicalWeight> = read_openfst(&mut file)?;
//!
//! println!("Loaded FST with {} states", fst.num_states());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Writing OpenFST Files
//!
//! ```no_run
//! use arcweight::prelude::*;
//! use arcweight::io::write_openfst;
//! use std::fs::File;
//!
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let s0 = fst.add_state();
//! let s1 = fst.add_state();
//! fst.set_start(s0);
//! fst.set_final(s1, TropicalWeight::one());
//! fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
//!
//! // Write in OpenFST format
//! let mut file = File::create("output.fst")?;
//! write_openfst(&fst, &mut file)?;
//!
//! // Now usable with OpenFST command-line tools:
//! // $ fstinfo output.fst
//! // $ fstdraw output.fst | dot -Tpng > fst.png
//! // $ fstprint output.fst
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Pipeline Integration with Kaldi
//!
//! ```no_run
//! use arcweight::prelude::*;
//! use arcweight::io::{read_openfst, write_openfst};
//! use std::fs::File;
//!
//! // Read lexicon FST from Kaldi
//! let mut file = File::open("L.fst")?;
//! let lexicon: VectorFst<TropicalWeight> = read_openfst(&mut file)?;
//!
//! // Optimize with ArcWeight
//! let optimized: VectorFst<TropicalWeight> = minimize(&lexicon)?;
//!
//! // Write back for use in Kaldi
//! let mut out = File::create("L_opt.fst")?;
//! write_openfst(&optimized, &mut out)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Weight Representation
//!
//! The tropical semiring in OpenFST uses IEEE 754 single-precision floats:
//!
//! | Semiring Element | OpenFST Representation |
//! |------------------|------------------------|
//! | Zero (annihilator) | `+inf` (positive infinity) |
//! | One (identity) | `0.0` |
//! | General weight | float value (lower = better) |
//!
//! # State Numbering
//!
//! - States are numbered consecutively from 0
//! - State IDs are preserved exactly during read/write
//! - The special value -1 indicates "no start state"
//!
//! # References
//!
//! - Allauzen, C., Riley, M., Schalkwyk, J., Skut, W., & Mohri, M. (2007).
//!   OpenFst: A general and efficient weighted finite-state transducer library.
//!   In *Implementation and Application of Automata* (CIAA 2007), pp. 11-23.
//!   Springer. <https://doi.org/10.1007/978-3-540-76336-9_3>
//!
//! - OpenFST Library. <https://www.openfst.org/>
//!
//! - Povey, D., et al. (2011). The Kaldi speech recognition toolkit.
//!   In *IEEE Workshop on Automatic Speech Recognition and Understanding*.

use crate::arc::Arc;
use crate::fst::{Fst, MutableFst, StateId};
use crate::semiring::{LogWeight, Semiring, Tropical64Weight, TropicalWeight};
use crate::utils::SymbolTable;
use crate::{Error, Result};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use std::io::{Read, Write};

const OPENFST_MAGIC: i32 = 2_125_659_606;
const SYMBOL_TABLE_MAGIC: i32 = 2_125_658_996;
const HAS_ISYMBOLS: i32 = 0x1;
const HAS_OSYMBOLS: i32 = 0x2;
const IS_ALIGNED: i32 = 0x4;
/// The file version OpenFst's `VectorFst` writes and reads.
const VECTOR_FILE_VERSION: i32 = 2;
/// `kExpanded | kMutable`: the properties a vector machine always has.
const VECTOR_PROPERTIES: u64 = 0x3;

/// A weight type that OpenFst binary files store, with the arc type names
/// OpenFst gives its arcs.
///
/// [`TropicalWeight`] is written as `standard` (32-bit), and reads
/// `standard`; [`Tropical64Weight`] is written as `tropical64` (OpenFst's
/// `TropicalWeightTpl<double>`), and reads `standard` (widened, exactly) and
/// `tropical64`; [`LogWeight`] is written as `log64` (64-bit, lossless), and
/// reads `log` (32-bit) and `log64`. A 32-bit type does not read a 64-bit
/// file, whose values it would round.
pub trait OpenFstWeight: Semiring {
    /// The arc type written to files.
    const ARC_TYPE: &'static str;

    /// Writes the weight's value in the precision of [`Self::ARC_TYPE`].
    fn write_value<Wr: Write>(&self, writer: &mut Wr) -> Result<()>;

    /// Reads a value stored under `arc_type`; `None` when this weight type
    /// cannot read that arc type.
    fn read_value<R: Read>(arc_type: &str, reader: &mut R) -> Option<Result<Self>>;
}

impl OpenFstWeight for TropicalWeight {
    const ARC_TYPE: &'static str = "standard";

    fn write_value<Wr: Write>(&self, writer: &mut Wr) -> Result<()> {
        writer.write_f32::<LittleEndian>(*self.value())?;
        Ok(())
    }

    fn read_value<R: Read>(arc_type: &str, reader: &mut R) -> Option<Result<Self>> {
        (arc_type == "standard").then(|| {
            reader
                .read_f32::<LittleEndian>()
                .map(TropicalWeight::new)
                .map_err(Error::from)
        })
    }
}

impl OpenFstWeight for Tropical64Weight {
    const ARC_TYPE: &'static str = "tropical64";

    fn write_value<Wr: Write>(&self, writer: &mut Wr) -> Result<()> {
        writer.write_f64::<LittleEndian>(*self.value())?;
        Ok(())
    }

    fn read_value<R: Read>(arc_type: &str, reader: &mut R) -> Option<Result<Self>> {
        match arc_type {
            "standard" => Some(
                reader
                    .read_f32::<LittleEndian>()
                    .map(|v| Tropical64Weight::new(f64::from(v)))
                    .map_err(Error::from),
            ),
            "tropical64" => Some(
                reader
                    .read_f64::<LittleEndian>()
                    .map(Tropical64Weight::new)
                    .map_err(Error::from),
            ),
            _ => None,
        }
    }
}

impl OpenFstWeight for LogWeight {
    const ARC_TYPE: &'static str = "log64";

    fn write_value<Wr: Write>(&self, writer: &mut Wr) -> Result<()> {
        writer.write_f64::<LittleEndian>(*self.value())?;
        Ok(())
    }

    fn read_value<R: Read>(arc_type: &str, reader: &mut R) -> Option<Result<Self>> {
        match arc_type {
            "log" => Some(
                reader
                    .read_f32::<LittleEndian>()
                    .map(|v| LogWeight::new(v as f64))
                    .map_err(Error::from),
            ),
            "log64" => Some(
                reader
                    .read_f64::<LittleEndian>()
                    .map(LogWeight::new)
                    .map_err(Error::from),
            ),
            _ => None,
        }
    }
}

pub(super) fn write_string<Wr: Write>(w: &mut Wr, s: &str) -> Result<()> {
    w.write_i32::<LittleEndian>(s.len() as i32)?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

pub(super) fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let n = r.read_i32::<LittleEndian>()?;
    if !(0..=(1 << 24)).contains(&n) {
        return Err(Error::Serialization(format!("bad string length {n}")));
    }
    let mut buf = vec![0u8; n as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| Error::Serialization(format!("non-UTF-8 string: {e}")))
}

/// Writes a symbol table in OpenFst's binary symbol table format.
fn write_symbols<Wr: Write>(w: &mut Wr, t: &SymbolTable) -> Result<()> {
    w.write_i32::<LittleEndian>(SYMBOL_TABLE_MAGIC)?;
    write_string(w, t.name())?;
    w.write_i64::<LittleEndian>(t.available_key() as i64)?;
    w.write_i64::<LittleEndian>(t.len() as i64)?;
    for (k, sym) in t.iter() {
        write_string(w, sym)?;
        w.write_i64::<LittleEndian>(k as i64)?;
    }
    Ok(())
}

/// Reads a symbol table in OpenFst's binary symbol table format.
fn read_symbols<R: Read>(r: &mut R) -> Result<SymbolTable> {
    if r.read_i32::<LittleEndian>()? != SYMBOL_TABLE_MAGIC {
        return Err(Error::Serialization(
            "invalid OpenFst symbol table magic".into(),
        ));
    }
    let mut t = SymbolTable::empty();
    t.set_name(&read_string(r)?);
    let _available = r.read_i64::<LittleEndian>()?;
    let n = r.read_i64::<LittleEndian>()?;
    for _ in 0..n {
        let sym = read_string(r)?;
        let key = r.read_i64::<LittleEndian>()?;
        let key = crate::fst::Label::try_from(key)
            .map_err(|_| Error::Serialization(format!("symbol key {key} out of range")))?;
        t.add_symbol_with_key(&sym, key)?;
    }
    Ok(t)
}

/// Writes a machine in OpenFst's binary `vector` format with the machine's
/// own symbol tables ([`Fst::input_symbols`], [`Fst::output_symbols`]),
/// when it has them.
///
/// The file is what OpenFst's `VectorFst::Write` produces: the header (magic
/// number, fst type `vector`, arc type [`OpenFstWeight::ARC_TYPE`], version 2,
/// flags, properties, start state or -1, state and arc counts), then each
/// state's final weight (`+inf`, the semiring zero, for non-final states),
/// arc count, and arcs (input label, output label, weight, target). OpenFst
/// tools and `pynini` read it.
///
/// # Errors
///
/// Returns [`Error::Io`] when writing fails.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::io::{read_openfst, write_openfst};
///
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// fst.set_start(s0);
/// fst.set_final(s1, TropicalWeight::one());
/// fst.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(0.5), s1));
///
/// let mut bytes = Vec::new();
/// write_openfst(&fst, &mut bytes)?;
/// let back: VectorFst<TropicalWeight> = read_openfst(&mut bytes.as_slice())?;
/// assert_eq!(back.num_arcs(0), 1);
/// # Ok::<(), arcweight::Error>(())
/// ```
pub fn write_openfst<W, F, Writer>(fst: &F, writer: &mut Writer) -> Result<()>
where
    W: OpenFstWeight,
    F: Fst<W>,
    Writer: Write,
{
    write_openfst_with_symbols(
        fst,
        fst.input_symbols().map(|t| &**t),
        fst.output_symbols().map(|t| &**t),
        writer,
    )
}

/// Writes a machine in OpenFst's binary `vector` format with the given
/// input and output symbol tables (in place of the machine's own) in
/// OpenFst's binary symbol table format.
///
/// # Errors
///
/// Returns [`Error::Io`] when writing fails.
pub fn write_openfst_with_symbols<W, F, Writer>(
    fst: &F,
    isyms: Option<&SymbolTable>,
    osyms: Option<&SymbolTable>,
    writer: &mut Writer,
) -> Result<()>
where
    W: OpenFstWeight,
    F: Fst<W>,
    Writer: Write,
{
    writer.write_i32::<LittleEndian>(OPENFST_MAGIC)?;
    write_string(writer, "vector")?;
    write_string(writer, W::ARC_TYPE)?;
    writer.write_i32::<LittleEndian>(VECTOR_FILE_VERSION)?;
    let flags = if isyms.is_some() { HAS_ISYMBOLS } else { 0 }
        | if osyms.is_some() { HAS_OSYMBOLS } else { 0 };
    writer.write_i32::<LittleEndian>(flags)?;
    writer.write_u64::<LittleEndian>(VECTOR_PROPERTIES)?;
    writer.write_i64::<LittleEndian>(fst.start().map_or(-1, |s| s as i64))?;
    writer.write_i64::<LittleEndian>(fst.num_states() as i64)?;
    let total_arcs: i64 = fst.states().map(|s| fst.num_arcs(s) as i64).sum();
    writer.write_i64::<LittleEndian>(total_arcs)?;
    if let Some(t) = isyms {
        write_symbols(writer, t)?;
    }
    if let Some(t) = osyms {
        write_symbols(writer, t)?;
    }
    let zero = W::zero();
    for state in fst.states() {
        fst.final_weight(state)
            .unwrap_or(&zero)
            .write_value(writer)?;
        writer.write_i64::<LittleEndian>(fst.num_arcs(state) as i64)?;
        for arc in fst.arcs(state) {
            writer.write_i32::<LittleEndian>(arc.ilabel as i32)?;
            writer.write_i32::<LittleEndian>(arc.olabel as i32)?;
            arc.weight.write_value(writer)?;
            writer.write_i32::<LittleEndian>(arc.nextstate as i32)?;
        }
    }
    Ok(())
}

/// Reads a machine in OpenFst's binary `vector` or `const` format.
///
/// Symbol tables stored in the file are given to the machine
/// ([`MutableFst::set_input_symbols`], [`MutableFst::set_output_symbols`]);
/// a machine type that stores no tables drops them, and
/// [`read_openfst_with_symbols`] returns them as well.
///
/// # Errors
///
/// Returns [`Error::Serialization`] for a wrong magic number, an fst type
/// other than `vector` and `const` (OpenFst's compact types are converted
/// with `fstconvert --fst_type=vector`), an arc type that `W` cannot read,
/// a `const` version other than 1 and 2, a state or arc count that is
/// negative, or a start state, arc range or arc target out of range;
/// [`Error::Io`] when reading fails (a truncated file). Aligned files
/// (written with `--fst_align`) are read.
pub fn read_openfst<W, M, Reader>(reader: &mut Reader) -> Result<M>
where
    W: OpenFstWeight,
    M: MutableFst<W> + Default,
    Reader: Read,
{
    read_openfst_with_symbols(reader).map(|(m, _, _)| m)
}

/// Reads a machine in OpenFst's binary `vector` or `const` format and
/// returns it with its input and output symbol tables, when the file has
/// them (the machine holds them too, as [`read_openfst`] describes).
///
/// # Errors
///
/// As for [`read_openfst`], and [`Error::Serialization`] for a malformed
/// symbol table.
pub fn read_openfst_with_symbols<W, M, Reader>(
    reader: &mut Reader,
) -> Result<(M, Option<SymbolTable>, Option<SymbolTable>)>
where
    W: OpenFstWeight,
    M: MutableFst<W> + Default,
    Reader: Read,
{
    read_openfst_at(reader, 0)
}

/// OpenFst's alignment of the sections of an aligned `const` file
/// (`MappedFile::kArchAlignment`), counted from the start of the stream the
/// file is part of.
const ARCH_ALIGNMENT: u64 = 16;

/// A reader that counts the bytes read, so that the padding of aligned
/// files can be skipped: OpenFst pads to a multiple of [`ARCH_ALIGNMENT`]
/// in the position of the whole stream (a FAR archive, for an entry).
struct Counting<'a, R> {
    inner: &'a mut R,
    pos: u64,
}

impl<R: Read> Read for Counting<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl<R: Read> Counting<'_, R> {
    /// Skips the padding up to the next multiple of [`ARCH_ALIGNMENT`].
    fn align(&mut self) -> Result<()> {
        let pad = (ARCH_ALIGNMENT - self.pos % ARCH_ALIGNMENT) % ARCH_ALIGNMENT;
        let mut skip = [0u8; ARCH_ALIGNMENT as usize];
        self.read_exact(&mut skip[..pad as usize])?;
        Ok(())
    }
}

/// [`read_openfst_with_symbols`] for a machine whose first byte is at
/// position `offset` of the stream it was written to (zero for a file of
/// its own; the entry's position for an entry of a FAR archive).
fn read_openfst_at<W, M, Reader>(
    reader: &mut Reader,
    offset: u64,
) -> Result<(M, Option<SymbolTable>, Option<SymbolTable>)>
where
    W: OpenFstWeight,
    M: MutableFst<W> + Default,
    Reader: Read,
{
    let reader = &mut Counting {
        inner: reader,
        pos: offset,
    };
    let bad = |m: String| Err(Error::Serialization(m));
    if reader.read_i32::<LittleEndian>()? != OPENFST_MAGIC {
        return bad("invalid OpenFst magic number".into());
    }
    let fst_type = read_string(reader)?;
    let arc_type = read_string(reader)?;
    if fst_type != "vector" && fst_type != "const" {
        return bad(format!(
            "fst type {fst_type:?} is not supported; convert it to \"vector\" or \"const\" first"
        ));
    }
    // whether `W` reads this arc type at all (asked of an empty reader, so a
    // machine without weights is refused too)
    if W::read_value(&arc_type, &mut std::io::empty()).is_none() {
        return bad(format!(
            "arc type {arc_type:?} cannot be read into this weight type (it reads {:?})",
            W::ARC_TYPE
        ));
    }
    let version = reader.read_i32::<LittleEndian>()?;
    let flags = reader.read_i32::<LittleEndian>()?;
    // a const file is aligned when its version is 1 (OpenFst
    // `kAlignedFileVersion`) or its aligned flag is set (OpenFst reads such a
    // file aligned whatever its version); a vector file with the aligned flag
    // has no padding (OpenFst's vector writer sets the flag and writes the
    // same bytes)
    let aligned = fst_type == "const" && (version == 1 || flags & IS_ALIGNED != 0);
    if fst_type == "const" && version != 1 && version != 2 {
        return bad(format!("const file version {version} is not supported"));
    }
    let _properties = reader.read_u64::<LittleEndian>()?;
    let start = reader.read_i64::<LittleEndian>()?;
    let num_states = reader.read_i64::<LittleEndian>()?;
    let num_arcs = reader.read_i64::<LittleEndian>()?;
    if num_states < 0 {
        return bad(format!("negative state count {num_states}"));
    }
    if start < -1 || start >= num_states.max(0) && start != -1 {
        return bad(format!("start state {start} out of range"));
    }
    let isyms = if flags & HAS_ISYMBOLS != 0 {
        Some(read_symbols(reader)?)
    } else {
        None
    };
    let osyms = if flags & HAS_OSYMBOLS != 0 {
        Some(read_symbols(reader)?)
    } else {
        None
    };
    let read_w = |r: &mut Counting<'_, Reader>| -> Result<W> {
        W::read_value(&arc_type, r).unwrap_or_else(|| {
            Err(Error::Serialization(format!(
                "arc type {arc_type:?} cannot be read into this weight type (it reads {:?})",
                W::ARC_TYPE
            )))
        })
    };
    let n = num_states as usize;
    let mut fst = M::default();
    fst.set_input_symbols(isyms.clone().map(std::sync::Arc::new));
    fst.set_output_symbols(osyms.clone().map(std::sync::Arc::new));
    for _ in 0..n {
        fst.add_state();
    }
    if start >= 0 {
        fst.set_start(start as StateId);
    }
    if fst_type == "const" {
        read_const_body(reader, &mut fst, n, num_arcs, &arc_type, aligned, read_w)?;
        return Ok((fst, isyms, osyms));
    }
    for state in 0..n {
        let fw = read_w(reader)?;
        if !Semiring::is_zero(&fw) {
            fst.set_final(state as StateId, fw);
        }
        let num_arcs = reader.read_i64::<LittleEndian>()?;
        if num_arcs < 0 {
            return bad(format!("negative arc count at state {state}"));
        }
        for _ in 0..num_arcs {
            let ilabel = reader.read_i32::<LittleEndian>()?;
            let olabel = reader.read_i32::<LittleEndian>()?;
            let weight = read_w(reader)?;
            let next = reader.read_i32::<LittleEndian>()?;
            if ilabel < 0 || olabel < 0 {
                return bad(format!("negative label at state {state}"));
            }
            if next < 0 || next as i64 >= num_states {
                return bad(format!("arc target {next} out of range at state {state}"));
            }
            fst.add_arc(
                state as StateId,
                Arc::new(ilabel as u32, olabel as u32, weight, next as StateId),
            );
        }
    }
    Ok((fst, isyms, osyms))
}

/// Reads the body of an OpenFst `const` file: `n` state records (final
/// weight, first arc, arc count, input- and output-epsilon counts, the
/// counts as `u32`), then `num_arcs` arc records (input label, output
/// label, weight, target), laid out as OpenFst's C++ structs: with a 64-bit
/// weight the weight is 8-aligned and the arc record padded to 24 bytes.
/// In an aligned file each of the two sections starts at a multiple of
/// [`ARCH_ALIGNMENT`] in the stream.
fn read_const_body<W, M, R>(
    reader: &mut Counting<'_, R>,
    fst: &mut M,
    n: usize,
    num_arcs: i64,
    arc_type: &str,
    aligned: bool,
    read_w: impl Fn(&mut Counting<'_, R>) -> Result<W>,
) -> Result<()>
where
    W: OpenFstWeight,
    M: MutableFst<W>,
    R: Read,
{
    let bad = |m: String| Err(Error::Serialization(m));
    let wide = arc_type.ends_with("64");
    if num_arcs < 0 {
        return bad(format!("negative arc count {num_arcs}"));
    }
    if aligned {
        reader.align()?;
    }
    let mut ranges = Vec::with_capacity(n);
    for state in 0..n {
        let fw = read_w(reader)?;
        let pos = reader.read_u32::<LittleEndian>()? as i64;
        let narcs = reader.read_u32::<LittleEndian>()? as i64;
        let _niepsilons = reader.read_u32::<LittleEndian>()?;
        let _noepsilons = reader.read_u32::<LittleEndian>()?;
        if pos + narcs > num_arcs {
            return bad(format!("arcs of state {state} out of range"));
        }
        if !Semiring::is_zero(&fw) {
            fst.set_final(state as StateId, fw);
        }
        ranges.push((pos, narcs));
    }
    if aligned {
        reader.align()?;
    }
    let mut arcs = Vec::with_capacity(num_arcs as usize);
    for k in 0..num_arcs {
        let ilabel = reader.read_i32::<LittleEndian>()?;
        let olabel = reader.read_i32::<LittleEndian>()?;
        let weight = read_w(reader)?;
        let next = reader.read_i32::<LittleEndian>()?;
        if wide {
            let _padding = reader.read_u32::<LittleEndian>()?;
        }
        if ilabel < 0 || olabel < 0 {
            return bad(format!("negative label in arc {k}"));
        }
        if next < 0 || next as usize >= n {
            return bad(format!("arc target {next} out of range in arc {k}"));
        }
        arcs.push(Arc::new(
            ilabel as u32,
            olabel as u32,
            weight,
            next as StateId,
        ));
    }
    for (state, &(pos, narcs)) in ranges.iter().enumerate() {
        for a in &arcs[pos as usize..(pos + narcs) as usize] {
            fst.add_arc(state as StateId, a.clone());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;
    use std::io::Cursor;

    #[test]
    fn test_openfst_roundtrip_basic() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::new(1.5));
        fst.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(0.5), s1));

        let buffer = Vec::new();
        let mut cursor = Cursor::new(buffer);
        write_openfst(&fst, &mut cursor).unwrap();

        cursor.set_position(0);
        let read_fst: VectorFst<TropicalWeight> =
            read_openfst::<TropicalWeight, VectorFst<TropicalWeight>, _>(&mut cursor).unwrap();

        assert_eq!(read_fst.num_states(), fst.num_states());
        assert_eq!(read_fst.start(), fst.start());
        assert_eq!(read_fst.num_arcs_total(), fst.num_arcs_total());
    }

    #[test]
    fn test_openfst_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();

        let buffer = Vec::new();
        let mut cursor = Cursor::new(buffer);
        write_openfst(&fst, &mut cursor).unwrap();

        cursor.set_position(0);
        let read_fst: VectorFst<TropicalWeight> =
            read_openfst::<TropicalWeight, VectorFst<TropicalWeight>, _>(&mut cursor).unwrap();

        assert!(read_fst.is_empty());
    }

    #[test]
    fn test_openfst_compatibility() {
        // Test that our format can handle typical OpenFST constructs
        let mut fst = VectorFst::<TropicalWeight>::new();

        // Create a more complex FST structure
        for _i in 0..10 {
            fst.add_state();
        }

        fst.set_start(0);
        fst.set_final(9, TropicalWeight::new(0.0));

        // Add various arc types
        fst.add_arc(0, Arc::new(1, 1, TropicalWeight::new(1.0), 1));
        fst.add_arc(1, Arc::epsilon(TropicalWeight::new(0.0), 2));
        fst.add_arc(2, Arc::new(2, 3, TropicalWeight::new(2.0), 3));

        // Add some parallel arcs
        fst.add_arc(0, Arc::new(4, 4, TropicalWeight::new(3.0), 4));
        fst.add_arc(4, Arc::new(5, 5, TropicalWeight::new(1.0), 9));

        let buffer = Vec::new();
        let mut cursor = Cursor::new(buffer);
        write_openfst(&fst, &mut cursor).unwrap();

        cursor.set_position(0);
        let read_fst: VectorFst<TropicalWeight> =
            read_openfst::<TropicalWeight, VectorFst<TropicalWeight>, _>(&mut cursor).unwrap();

        assert_eq!(read_fst.num_states(), fst.num_states());
        assert_eq!(read_fst.start(), fst.start());

        // Verify specific structural elements
        assert!(read_fst.is_final(9));
        assert_eq!(read_fst.num_arcs(0), 2); // Two outgoing arcs from start
    }
}

/// The archive layouts of OpenFst's FAR files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenFstFarType {
    /// `sttable`: the entries, then the offset of every entry and their
    /// count, so an entry can be found without reading the others. Keys
    /// are in increasing byte order. OpenFst's default.
    STTable,
    /// `stlist`: the entries, ended by an empty key.
    STList,
}

const STTABLE_MAGIC: i32 = 2_125_656_924;
const STLIST_MAGIC: i32 = 5_656_924;
const FAR_VERSION: i32 = 1;

/// Reads an OpenFst FAR archive (`sttable` or `stlist`, told apart by
/// their magic numbers) whose entries are `vector` or `const` machines of
/// an arc type `W` reads; returns the entries in archive order (increasing
/// key order for `sttable`). Symbol tables in the entries are dropped.
///
/// This is OpenFst's container; the crate's own archive layout is read by
/// [`FarReader`](super::FarReader).
///
/// # Errors
///
/// [`Error::Serialization`] for an unknown magic number or version, an
/// entry offset or count out of range, unsorted `sttable` keys, a missing
/// `stlist` terminator, and every error of [`read_openfst`] for an entry.
pub fn read_openfst_far<W, M>(bytes: &[u8]) -> Result<Vec<(String, M)>>
where
    W: OpenFstWeight,
    M: MutableFst<W> + Default,
{
    let bad = |m: String| Err(Error::Serialization(m));
    let mut r = bytes;
    let magic = r.read_i32::<LittleEndian>()?;
    let version = r.read_i32::<LittleEndian>()?;
    if version != FAR_VERSION {
        return bad(format!("FAR version {version} is not supported"));
    }
    let mut out = Vec::new();
    match magic {
        STLIST_MAGIC => loop {
            let key = read_string(&mut r)?;
            if key.is_empty() {
                return Ok(out);
            }
            let at = (bytes.len() - r.len()) as u64;
            let (m, _, _): (M, _, _) = read_openfst_at(&mut r, at)?;
            out.push((key, m));
        },
        STTABLE_MAGIC => {
            if bytes.len() < 16 {
                return bad("truncated sttable archive".into());
            }
            let mut tail = &bytes[bytes.len() - 8..];
            let n = tail.read_i64::<LittleEndian>()?;
            let table = (n.max(0) as usize)
                .checked_mul(8)
                .filter(|&t| n >= 0 && t + 16 <= bytes.len());
            let Some(table) = table else {
                return bad(format!("sttable entry count {n} out of range"));
            };
            let mut positions = &bytes[bytes.len() - 8 - table..bytes.len() - 8];
            let end = bytes.len() - 8 - table;
            for _ in 0..n {
                let pos = positions.read_i64::<LittleEndian>()?;
                if pos < 8 || pos as usize >= end {
                    return bad(format!("sttable entry offset {pos} out of range"));
                }
                let mut e = &bytes[pos as usize..end];
                let key = read_string(&mut e)?;
                if out
                    .last()
                    .is_some_and(|(k, _): &(String, M)| k.as_bytes() >= key.as_bytes())
                {
                    return bad(format!("sttable keys out of order at {key:?}"));
                }
                let at = (end - e.len()) as u64;
                let (m, _, _): (M, _, _) = read_openfst_at(&mut e, at)?;
                out.push((key, m));
            }
            Ok(out)
        }
        other => bad(format!(
            "{other} is not the magic number of an OpenFst FAR archive"
        )),
    }
}

/// Writes `entries` as an OpenFst FAR archive of type `far_type`, each
/// entry a `vector` machine in OpenFst's format.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for an empty key, or, for
/// [`OpenFstFarType::STTable`], keys not in strictly increasing byte order
/// (OpenFst's requirement); [`Error::Io`] when writing fails.
pub fn write_openfst_far<W, F, Wr>(
    entries: &[(&str, &F)],
    far_type: OpenFstFarType,
    writer: &mut Wr,
) -> Result<()>
where
    W: OpenFstWeight,
    F: Fst<W>,
    Wr: Write,
{
    let mut buf: Vec<u8> = Vec::new();
    let magic = match far_type {
        OpenFstFarType::STTable => STTABLE_MAGIC,
        OpenFstFarType::STList => STLIST_MAGIC,
    };
    buf.write_i32::<LittleEndian>(magic)?;
    buf.write_i32::<LittleEndian>(FAR_VERSION)?;
    let mut positions = Vec::with_capacity(entries.len());
    for (i, (key, fst)) in entries.iter().enumerate() {
        if key.is_empty() {
            return Err(Error::InvalidOperation("a FAR key may not be empty".into()));
        }
        if far_type == OpenFstFarType::STTable
            && i > 0
            && entries[i - 1].0.as_bytes() >= key.as_bytes()
        {
            return Err(Error::InvalidOperation(format!(
                "sttable keys must increase: {:?} then {key:?}",
                entries[i - 1].0
            )));
        }
        positions.push(buf.len() as i64);
        write_string(&mut buf, key)?;
        write_openfst(*fst, &mut buf)?;
    }
    match far_type {
        OpenFstFarType::STTable => {
            for p in &positions {
                buf.write_i64::<LittleEndian>(*p)?;
            }
            buf.write_i64::<LittleEndian>(positions.len() as i64)?;
        }
        OpenFstFarType::STList => write_string(&mut buf, "")?,
    }
    writer.write_all(&buf)?;
    Ok(())
}
