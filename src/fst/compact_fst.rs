//! Compact FST implementation optimized for memory-constrained environments.
//!
//! This module provides [`CompactFst`], a compressed FST representation that uses
//! pluggable compression strategies to minimize memory footprint. The design trades
//! computational overhead for space efficiency, making it ideal for deployment on
//! resource-constrained devices or when working with very large automata.
//!
//! # Compression Architecture
//!
//! The [`Compactor`] trait defines the compression interface, allowing custom
//! strategies to be implemented for domain-specific optimizations:
//!
//! ```text
//! CompactFst<W, C>
//! +-------------------+
//! | states            |     CompactState
//! |   [0] ---------> |---> +-------------+
//! +-------------------+     | arcs_start  |
//! | data: Vec<C::Elem>|     | num_arcs    |
//! |  or packed bytes  |     +-------------+
//! |  and weights      |
//! +-------------------+
//! | compactor: C      |---> Compression/decompression logic
//! +-------------------+
//! ```
//!
//! # Available Compactors
//!
//! - [`DefaultCompactor`]: one enum element per arc
//! - [`BitPackCompactor`]: labels and targets packed into fixed bit widths
//! - [`QuantizedCompactor`]: weight quantization (lossy)
//! - [`VarIntCompactor`]: labels and targets as variable-length integers
//! - [`DeltaCompactor`]: each arc as its difference from the arc before it
//! - [`RunLengthCompactor`]: runs of arcs with a constant step
//! - [`HuffmanCompactor`]: labels as Huffman codes
//! - [`LZ4Compactor`]: repeated runs of arcs as references (LZ77)
//! - [`ContextCompactor`]: the cheapest of absolute, delta and predicted
//!   run per arc
//!
//! The varint, delta, Huffman and context compactors pack
//! ([`Compactor::packs`]): [`CompactFst`] stores their elements as one byte
//! array and one array of weights, the bytes of each element as the
//! compactor's [`Compactor::pack`] lays them out. The others store their
//! elements as values of [`Compactor::Element`].
//!
//! ## Measured size
//!
//! [`CompactFst::compression_ratio`] of each compactor (compact storage over
//! the memory of the same machine as a [`VectorFst`](crate::fst::VectorFst),
//! 144 bytes per state record and 16 bytes per arc stored outside it;
//! below 1 is smaller), measured by the test
//! `tests/kernel/formats.rs::compression_ratios_of_the_named_machines` on
//! 64-bit targets with tropical weights. The machines: a trie of 2,000
//! pseudo-random words of 3 to 8 letters (7,640 states, 7,639 arcs), a random
//! machine of 1,000 states with 5 arcs each (labels below 1,000), and a
//! one-state edit transducer over 30 symbols (960 arcs).
//!
//! | compactor | trie | random | edit |
//! | --- | --- | --- | --- |
//! | [`DefaultCompactor`] | 0.303 | 0.861 | 1.240 |
//! | [`BitPackCompactor`] (10, 10, 12 bits) | 0.220 | 0.444 | 0.497 |
//! | [`DeltaCompactor`] | 0.220 | 0.524 | 0.265 |
//! | [`VarIntCompactor`] | 0.220 | 0.501 | 0.435 |
//! | [`RunLengthCompactor`] | 0.445 | 1.710 | 0.367 |
//! | [`HuffmanCompactor`] (codes from the machine) | 0.220 | 0.475 | 0.435 |
//! | [`LZ4Compactor`] | 0.303 | 0.861 | 1.240 |
//! | [`ContextCompactor`] | 0.221 | 0.519 | 0.080 |
//!
//! Most of the trie's saving comes from its one-arc states, which a
//! [`VectorFst`](crate::fst::VectorFst) stores in a record with room for
//! eight arcs; a state of a compact machine is a 16-byte record and its
//! final weight. The packing compactors store an arc of the random machine
//! in 3 to 7 bytes and its weight, against 16 bytes. The edit transducer's
//! arcs step regularly through the labels, so the context compactor stores
//! most of them as predicted runs. The enum elements of the default and
//! LZ4 compactors take 20 bytes per arc, more than a vector machine's 16
//! when every arc is stored outside the state record.
//!
//! # References
//!
//! - Allauzen, C., Riley, M., Schalkwyk, J., Skut, W., & Mohri, M. (2007).
//!   OpenFst: A General and Efficient Weighted Finite-State Transducer Library.
//!   In *Proc. CIAA 2007*, LNCS 4783, pp. 11-23. Springer.
//!
//! - Daciuk, J., Mihov, S., Watson, B. W., & Watson, R. E. (2000). Incremental
//!   Construction of Minimal Acyclic Finite-State Automata. *Computational
//!   Linguistics*, 26(1), 3-16.

use super::traits::*;
use crate::arc::{Arc, ArcIterator};
use crate::properties::FstProperties;
use crate::semiring::Semiring;
use core::fmt::Debug;
use core::marker::PhantomData;
use std::collections::HashMap;

/// Memory-optimized FST implementation with pluggable compression strategies
///
/// `CompactFst` is a specialized FST implementation designed for scenarios where memory
/// efficiency is the primary concern, even at the cost of some computational overhead.
/// It uses customizable compression strategies to reduce the memory footprint of large
/// FSTs, making it suitable for deployment on resource-constrained devices or when
/// working with exceptionally large automata.
///
/// # Design Characteristics
///
/// - **Compression-First:** Prioritizes minimal memory usage over access speed
/// - **Pluggable Compaction:** Customizable compression strategies via the `Compactor` trait
/// - **Trade-off Oriented:** Exchanges computational overhead for reduced memory footprint
/// - **Specialization-Ready:** Supports domain-specific optimizations through custom compactors
/// - **Immutable Structure:** Read-only access pattern for predictable memory usage
///
/// # Performance Profile
///
/// | Operation | Time Complexity | Memory Overhead | Notes |
/// |-----------|----------------|-----------------|-------|
/// | Arc Access | O(1) + decompression | Minimal | Requires decompression per access |
/// | State Access | O(1) | Fixed per state | Direct indexing into state array |
/// | Memory Usage | 0.08 to 1.71 times a VectorFst's, by compactor and machine | Depends on compactor | See the measured table in the module docs |
/// | Construction | O(V + E) | Temporary spike | One-time compression cost |
/// | Cache Performance | Variable | Excellent | Compressed data fits in cache |
///
/// # Memory Layout and Compression
///
/// ```text
/// CompactFst Memory Structure:
/// ┌─────────────────────────────┐
/// │ States Array                │ ← Vec<CompactState>: metadata per state
/// │ [State 0: arcs_start, ...]  │   - arcs_start, weights_start: u32
/// │ [State 1: arcs_start, ...]  │   - num_arcs: u32 (arc count)
/// │ [State N: arcs_start, ...]  │   - num_elements: u32 (element count)
/// └─────────────────────────────┘
/// ┌─────────────────────────────┐
/// │ Compressed Data             │ ← Vec<C::Element>, or packed bytes and
/// │                             │   weights for a compactor that packs
/// │ [Compressed Arc 0]          │   Compactor-specific format
/// │ [Compressed Arc 1]          │   May pack multiple fields together
/// │ [Compressed Weight 0]       │   Custom compression schemes
/// │ [...]                       │
/// └─────────────────────────────┘
/// ```
///
/// # Compression Strategies
///
/// ## Default Compression
/// The `DefaultCompactor` provides a baseline compression approach:
/// - Stores arcs and weights in enumerated format
/// - Maintains full precision of original data
/// - Suitable for general-purpose usage
///
/// ## Custom Compression Examples
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, Compactor};
///
/// // Example: Custom compactor for small alphabets
/// #[derive(Debug)]
/// struct SmallAlphabetCompactor;
///
/// impl Compactor<TropicalWeight> for SmallAlphabetCompactor {
///     type Element = u64; // Pack arc data into single u64
///     
///     fn compact(&self, arc: &Arc<TropicalWeight>) -> u64 {
///         // Pack: 16 bits ilabel + 16 bits olabel + 16 bits nextstate + 16 bits weight
///         let weight_bits = *arc.weight.value() as u64; // Simplified
///         (arc.ilabel as u64) << 48 |
///         (arc.olabel as u64) << 32 |
///         (arc.nextstate as u64) << 16 |
///         weight_bits
///     }
///     
///     fn expand(&self, element: &u64) -> Arc<TropicalWeight> {
///         let ilabel = (element >> 48) as u32;
///         let olabel = ((element >> 32) & 0xFFFF) as u32;
///         let nextstate = ((element >> 16) & 0xFFFF) as u32;
///         let weight_val = (element & 0xFFFF) as f32;
///         Arc::new(ilabel, olabel, TropicalWeight::new(weight_val), nextstate)
///     }
///     
///     fn compact_weight(&self, weight: &TropicalWeight) -> u64 {
///         *weight.value() as u64
///     }
///     
///     fn expand_weight(&self, element: &u64) -> TropicalWeight {
///         TropicalWeight::new(*element as f32)
///     }
/// }
/// ```
///
/// # Use Cases
///
/// ## Mobile/Embedded Deployment
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, DefaultCompactor};
///
/// // Deploy large language model on mobile device
/// fn create_mobile_language_model() -> CompactFst<TropicalWeight, DefaultCompactor<TropicalWeight>> {
///     let base_fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
///     
///     // Compressed representation reduces memory requirements
///     // Suitable for devices with limited RAM
///     base_fst
/// }
///
/// // Memory-conscious processing
/// fn process_on_mobile_device(
///     fst: &CompactFst<TropicalWeight, DefaultCompactor<TropicalWeight>>,
///     input: &[u32]
/// ) {
///     if let Some(start) = fst.start() {
///         let mut current = start;
///         for &label in input {
///             // Each arc access involves decompression
///             // But overall memory usage is minimal
///             for arc in fst.arcs(current) {
///                 if arc.ilabel == label {
///                     current = arc.nextstate;
///                     break;
///                 }
///             }
///         }
///     }
/// }
/// ```
///
/// ## Large-Scale Dictionary Compression
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, DefaultCompactor};
///
/// // Compress massive pronunciation dictionary
/// fn compress_pronunciation_dict(
///     // Input would be a large VectorFst with millions of entries
/// ) -> CompactFst<LogWeight, DefaultCompactor<LogWeight>> {
///     // The compaction process would convert from VectorFst
///     // a trie stores in under a third of a VectorFst's memory (measured, module docs)
///     let compact_dict = CompactFst::new();
///     
///     // Compressed dict can fit in memory where uncompressed cannot
///     compact_dict
/// }
///
/// // Lookup in compressed dictionary
/// fn lookup_pronunciation(
///     dict: &CompactFst<LogWeight, DefaultCompactor<LogWeight>>,
///     word: &str
/// ) -> Vec<String> {
///     let mut pronunciations = Vec::new();
///     
///     if let Some(start) = dict.start() {
///         // Traverse compressed FST
///         // Decompression happens transparently during access
///         let mut current = start;
///         for ch in word.chars() {
///             for arc in dict.arcs(current) {
///                 if arc.ilabel == ch as u32 {
///                     current = arc.nextstate;
///                     break;
///                 }
///             }
///         }
///         
///         // Extract pronunciations from final states
///         // (Implementation details omitted for brevity)
///     }
///     
///     pronunciations
/// }
/// ```
///
/// ## Cloud Storage Optimization
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, DefaultCompactor};
///
/// // Optimize FSTs for cloud storage and transmission
/// fn optimize_for_cloud_storage() -> CompactFst<ProbabilityWeight, DefaultCompactor<ProbabilityWeight>> {
///     let compact_fst = CompactFst::new();
///     
///     // Benefits:
///     // - Reduced storage costs (smaller files)
///     // - Faster network transmission
///     // - Lower bandwidth usage
///     // - Reduced I/O operations
///     
///     compact_fst
/// }
///
/// // Efficient batch processing of compressed FSTs
/// fn batch_process_compressed_fsts(
///     fsts: &[CompactFst<ProbabilityWeight, DefaultCompactor<ProbabilityWeight>>]
/// ) {
///     for fst in fsts {
///         // Process multiple compressed FSTs in memory simultaneously
///         // Memory efficiency allows larger batch sizes
///         process_single_fst(fst);
///     }
/// }
///
/// fn process_single_fst(
///     fst: &CompactFst<ProbabilityWeight, DefaultCompactor<ProbabilityWeight>>
/// ) {
///     // FST processing logic
///     // Compression overhead amortized across batch processing
/// }
/// ```
///
/// ## Memory-Constrained Analysis
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, DefaultCompactor};
///
/// // Analyze very large FSTs within memory constraints
/// fn analyze_large_fst_efficiently(
///     fst: &CompactFst<BooleanWeight, DefaultCompactor<BooleanWeight>>
/// ) -> AnalysisResult {
///     let mut result = AnalysisResult::new();
///     
///     // Memory-efficient traversal
///     for state in fst.states() {
///         // Analyze state properties
///         result.state_count += 1;
///         
///         // Count arcs with minimal memory overhead
///         for arc in fst.arcs(state) {
///             result.arc_count += 1;
///             
///             // Decompression cost amortized over analysis
///             if arc.ilabel == 0 {
///                 result.epsilon_count += 1;
///             }
///         }
///     }
///     
///     result
/// }
///
/// #[derive(Default)]
/// struct AnalysisResult {
///     state_count: usize,
///     arc_count: usize,
///     epsilon_count: usize,
/// }
///
/// impl AnalysisResult {
///     fn new() -> Self { Self::default() }
/// }
/// ```
///
/// # Compactor Implementation Patterns
///
/// ## Domain-Specific Compression
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::fst::{Compactor, CompactFst};
///
/// // Example: Pronunciation-specific compactor
/// #[derive(Debug)]
/// struct PhonemeCompactor;
///
/// impl Compactor<TropicalWeight> for PhonemeCompactor {
///     type Element = CompactPhoneme;
///     
///     fn compact(&self, arc: &Arc<TropicalWeight>) -> CompactPhoneme {
///         // Custom compression for phoneme data
///         // Could map common phoneme combinations to single values
///         CompactPhoneme {
///             phoneme_code: map_to_phoneme_code(arc.ilabel, arc.olabel),
///             weight_class: quantize_weight(&arc.weight),
///             next_state: arc.nextstate,
///         }
///     }
///     
///     fn expand(&self, element: &CompactPhoneme) -> Arc<TropicalWeight> {
///         let (ilabel, olabel) = expand_phoneme_code(element.phoneme_code);
///         let weight = dequantize_weight(element.weight_class);
///         Arc::new(ilabel, olabel, weight, element.next_state)
///     }
///     
///     fn compact_weight(&self, weight: &TropicalWeight) -> CompactPhoneme {
///         // Weight-only compression
///         CompactPhoneme {
///             phoneme_code: 0,
///             weight_class: quantize_weight(weight),
///             next_state: 0,
///         }
///     }
///     
///     fn expand_weight(&self, element: &CompactPhoneme) -> TropicalWeight {
///         dequantize_weight(element.weight_class)
///     }
/// }
///
/// #[derive(Clone, Debug)]
/// struct CompactPhoneme {
///     phoneme_code: u16,  // Compressed phoneme pair
///     weight_class: u8,   // Quantized weight
///     next_state: u32,
/// }
///
/// fn map_to_phoneme_code(ilabel: u32, olabel: u32) -> u16 {
///     // Domain-specific compression logic
///     ((ilabel & 0xFF) << 8 | (olabel & 0xFF)) as u16
/// }
///
/// fn expand_phoneme_code(code: u16) -> (u32, u32) {
///     ((code >> 8) as u32, (code & 0xFF) as u32)
/// }
///
/// fn quantize_weight(weight: &TropicalWeight) -> u8 {
///     // Quantize weight to 256 levels
///     (weight.value().clamp(0.0, 25.5) * 10.0) as u8
/// }
///
/// fn dequantize_weight(quantized: u8) -> TropicalWeight {
///     TropicalWeight::new(quantized as f32 / 10.0)
/// }
/// ```
///
/// # Performance Optimization Guidelines
///
/// ## When to Use CompactFst
/// - ✅ Memory is severely constrained (embedded systems, mobile devices)
/// - ✅ Very large FSTs that don't fit in memory uncompressed
/// - ✅ Network transmission or storage optimization is critical
/// - ✅ Batch processing where memory efficiency enables larger batches
/// - ✅ Long-running applications where compression amortizes over time
///
/// ## When NOT to Use CompactFst
/// - ❌ Real-time applications requiring minimal latency
/// - ❌ Frequent random access patterns
/// - ❌ Small FSTs where compression overhead exceeds benefits
/// - ❌ Applications that modify FSTs frequently
/// - ❌ CPU-constrained environments where decompression is expensive
///
/// ## Memory vs. Performance Trade-offs
/// 1. **Compression Ratio:** Higher compression = more CPU overhead
/// 2. **Access Patterns:** Sequential access amortizes decompression cost
/// 3. **Cache Behavior:** Compressed data may improve cache hit rates
/// 4. **Batch Processing:** Compression overhead amortized across operations
///
/// # Limitations and Considerations
///
/// ## Current Implementation Limitations
/// - `final_weight()` method requires redesign to avoid reference issues
/// - Limited set of built-in compaction strategies
/// - No automatic compression strategy selection
/// - Compression is lossy with some compactors (quantization)
///
/// ## Design Considerations
/// - **Compactor Choice:** Critical for achieving desired compression ratio
/// - **Data Characteristics:** Compression effectiveness varies by FST structure
/// - **Access Patterns:** Random access amplifies decompression overhead
/// - **Precision Requirements:** Some compactors may reduce precision
///
/// # Future Enhancements
///
/// - **Adaptive Compression:** Automatic selection of optimal compaction strategy
/// - **Streaming Support:** Support for FSTs larger than available memory
/// - **Lossy Compression:** Options for approximate FSTs with higher compression
/// - **Incremental Updates:** Support for modifying compressed FSTs efficiently
///
/// # Available Compression Strategies
///
/// - **DefaultCompactor:** Enum-based storage with moderate compression
/// - **BitPackCompactor:** Bit-packing for small label/state spaces
/// - **QuantizedCompactor:** Weight quantization for lossy compression
/// - **DeltaCompactor:** Delta encoding for sequential patterns
/// - **VarIntCompactor:** Variable-length integer encoding
///
/// # See Also
///
/// - [`VectorFst`] for mutable, uncompressed FSTs
/// - [`ConstFst`] for read-only, optimized FSTs without compression
/// - [`CacheFst`] for caching expensive computations
/// - [Memory Management Guide](../../docs/architecture/memory-management.md) for memory optimization strategies
/// - [Performance Tuning](../../docs/architecture/performance.md) for trade-off analysis
///
/// [`VectorFst`]: crate::fst::VectorFst
/// [`ConstFst`]: crate::fst::ConstFst
/// [`CacheFst`]: crate::fst::CacheFst
#[derive(Debug, Clone)]
pub struct CompactFst<W: Semiring, C: Compactor<W>> {
    states: Vec<CompactState>,
    /// the stored elements, for a compactor that does not pack
    data: Vec<C::Element>,
    /// the packed elements' bytes, for a compactor that packs
    bytes: Vec<u8>,
    /// the packed elements' weights, for a compactor that packs
    weights: Vec<W>,
    /// the number of stored elements (of either form)
    element_count: usize,
    /// Uncompressed final weights for direct reference access
    final_weights: Vec<Option<W>>,
    start: Option<StateId>,
    properties: FstProperties,
    /// Store the compactor instance to access its configuration
    compactor: C,
    /// expanded arcs per state, filled on first `arcs_slice` read
    cache: ArcCache<W>,
    /// input and output symbol tables
    symbols: [Option<std::sync::Arc<crate::utils::SymbolTable>>; 2],
    /// the file holding spilled states' arcs, when external storage is enabled
    spill: Option<SpillStore<W>>,
    /// the limits of `enable_streaming` and `enable_adaptive_compression`
    limits: Limits,
    _phantom: PhantomData<W>,
}

/// Where spilled states' arcs are: a shared append-only file, one span per
/// state, and the codec captured when the storage was enabled.
#[derive(Clone)]
struct SpillStore<W: Semiring> {
    file: std::sync::Arc<SpillFile>,
    /// per state: byte offset and length of its arcs in the file
    spans: Vec<Option<(u64, u64)>>,
    encode: fn(&[Arc<W>]) -> std::result::Result<Vec<u8>, String>,
    decode: fn(&[u8]) -> std::result::Result<Vec<Arc<W>>, String>,
}

impl<W: Semiring> Debug for SpillStore<W> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SpillStore")
            .field("path", &self.file.path)
            .field(
                "spilled",
                &self.spans.iter().filter(|s| s.is_some()).count(),
            )
            .finish()
    }
}

/// A temporary file, removed when the last machine sharing it is dropped.
#[derive(Debug)]
struct SpillFile {
    path: std::path::PathBuf,
    /// the open file and its length
    file: std::sync::Mutex<(std::fs::File, u64)>,
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl SpillFile {
    fn append(&self, bytes: &[u8]) -> std::io::Result<u64> {
        use std::io::{Seek, SeekFrom, Write};
        let mut g = self.file.lock().unwrap_or_else(|e| e.into_inner());
        let offset = g.1;
        g.0.seek(SeekFrom::Start(offset))?;
        g.0.write_all(bytes)?;
        g.1 = offset + bytes.len() as u64;
        Ok(offset)
    }

    fn read(&self, offset: u64, len: u64) -> std::io::Result<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut g = self.file.lock().unwrap_or_else(|e| e.into_inner());
        g.0.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0; len as usize];
        g.0.read_exact(&mut buf)?;
        Ok(buf)
    }
}

/// The limits stored by [`CompactFst::enable_streaming`] and
/// [`CompactFst::enable_adaptive_compression`].
#[derive(Debug, Clone, Default)]
struct Limits {
    streaming: Option<StreamingConfig>,
    adaptive: Option<AdaptiveConfig>,
    arcs_since_check: usize,
}

/// The expanded arcs of each state, filled on first read and dropped by
/// any change to that state's arcs.
#[derive(Debug)]
struct ArcCache<W: Semiring> {
    entries: Vec<std::sync::OnceLock<Box<[Arc<W>]>>>,
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
    prefetch: bool,
}

impl<W: Semiring> Default for ArcCache<W> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            hits: 0.into(),
            misses: 0.into(),
            prefetch: false,
        }
    }
}

impl<W: Semiring> Clone for ArcCache<W> {
    fn clone(&self) -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        Self {
            entries: self.entries.clone(),
            hits: self.hits.load(Relaxed).into(),
            misses: self.misses.load(Relaxed).into(),
            prefetch: self.prefetch,
        }
    }
}

impl<W: Semiring> ArcCache<W> {
    fn invalidate(&mut self, state: usize) {
        if let Some(e) = self.entries.get_mut(state) {
            e.take();
        }
    }
}

/// The record of one state: where its stored elements are and how many
/// arcs they hold.
///
/// The states' ranges follow the state order and are contiguous, so a
/// state's range ends where the next state's begins.
#[derive(Debug, Clone)]
struct CompactState {
    /// Start of the state's elements: an index into the element array, or,
    /// for a compactor that packs ([`Compactor::packs`]), a byte offset
    /// into the packed bytes
    arcs_start: u32,
    /// Start of the state's weights in the packed weights (packing
    /// compactors only; 0 otherwise)
    weights_start: u32,
    /// Number of arcs from this state
    num_arcs: u32,
    /// Number of stored elements holding those arcs (fewer than the arcs
    /// when the compactor groups arcs)
    num_elements: u32,
}

/// Trait for implementing custom arc compression strategies
///
/// The `Compactor` trait defines the interface for compression algorithms that can
/// reduce the memory footprint of FST arcs and weights. Implementations can range
/// from simple enumeration-based approaches to domain-specific
/// compression schemes that exploit patterns in the data.
///
/// # Design Principles
///
/// - **Lossless by Default:** Preserve full information unless explicitly designed for lossy compression
/// - **Domain Awareness:** Leverage knowledge of data patterns for optimal compression
/// - **Performance Balance:** Balance compression ratio against decompression overhead
/// - **Type Safety:** Ensure compressed and uncompressed data maintain semantic equivalence
///
/// # Implementation Guidelines
///
/// When implementing a custom compactor:
/// 1. Ensure `expand(compact(arc))` returns an equivalent arc
/// 2. Handle edge cases like epsilon transitions and special weights
/// 3. Consider alignment and packing for optimal memory usage
/// 4. Validate that compression provides meaningful space savings
///
/// # Thread Safety
///
/// All compactor implementations must be thread-safe (`Send + Sync`) to enable
/// concurrent access to compressed FSTs.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::fst::{Compactor, CompactFst};
///
/// // Simple bit-packing compactor for small label spaces
/// #[derive(Debug)]
/// struct BitPackCompactor;
///
/// impl Compactor<BooleanWeight> for BitPackCompactor {
///     type Element = u32;
///     
///     fn compact(&self, arc: &Arc<BooleanWeight>) -> u32 {
///         // Pack into 32 bits: 8+8+8+8 = ilabel, olabel, nextstate, weight
///         let weight_bit = if *arc.weight.value() { 1u32 } else { 0u32 };
///         ((arc.ilabel & 0xFF) << 24) |
///         ((arc.olabel & 0xFF) << 16) |
///         ((arc.nextstate & 0xFF) << 8) |
///         weight_bit
///     }
///     
///     fn expand(&self, element: &u32) -> Arc<BooleanWeight> {
///         let ilabel = (element >> 24) & 0xFF;
///         let olabel = (element >> 16) & 0xFF;
///         let nextstate = (element >> 8) & 0xFF;
///         let weight = BooleanWeight::new((element & 1) != 0);
///         Arc::new(ilabel, olabel, weight, nextstate)
///     }
///     
///     fn compact_weight(&self, weight: &BooleanWeight) -> u32 {
///         if *weight.value() { 1 } else { 0 }
///     }
///     
///     fn expand_weight(&self, element: &u32) -> BooleanWeight {
///         BooleanWeight::new(*element != 0)
///     }
/// }
/// ```
pub trait Compactor<W: Semiring>: Debug + Send + Sync + 'static {
    /// Compressed element type that stores arc or weight data
    ///
    /// This type should be chosen to maximize compression while maintaining
    /// reasonable decompression performance. Common choices include:
    /// - `u32` or `u64` for bit-packed representations
    /// - Custom structs for domain-specific compression
    /// - Enum types for storing different kinds of compressed data
    type Element: Clone + Debug + Send + Sync;

    /// Compress an arc into the compact element format
    ///
    /// Transforms a full `Arc<W>` into a compressed representation. The
    /// implementation should preserve all essential information needed
    /// to reconstruct the original arc via `expand()`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use arcweight::prelude::*;
    /// # use arcweight::fst::{Compactor, DefaultCompactor};
    /// let arc = Arc::new(1, 2, TropicalWeight::new(3.5), 4);
    /// let compactor = DefaultCompactor::<TropicalWeight>::default();
    /// let compressed = compactor.compact(&arc);
    /// // `compressed` now contains all arc information in compact form
    /// ```
    fn compact(&self, arc: &Arc<W>) -> Self::Element;

    /// Expand a compressed element back into a full arc
    ///
    /// Reconstructs the original arc from its compressed representation.
    /// This operation should be the inverse of `compact()`, producing
    /// semantically equivalent arcs.
    ///
    /// # Examples
    ///
    /// ```
    /// # use arcweight::prelude::*;
    /// # use arcweight::fst::{Compactor, DefaultCompactor};
    /// let original = Arc::new(1, 2, TropicalWeight::new(3.5), 4);
    /// let compactor = DefaultCompactor::<TropicalWeight>::default();
    /// let compressed = compactor.compact(&original);
    /// let expanded = compactor.expand(&compressed);
    /// assert_eq!(original.ilabel, expanded.ilabel);
    /// assert_eq!(original.olabel, expanded.olabel);
    /// assert_eq!(original.nextstate, expanded.nextstate);
    /// ```
    fn expand(&self, element: &Self::Element) -> Arc<W>;

    /// Compress a semiring weight into the compact element format
    ///
    /// Compresses standalone weights (such as final state weights) into
    /// the same element format used for arcs. This enables unified storage
    /// of both arcs and weights in the compressed data array.
    fn compact_weight(&self, weight: &W) -> Self::Element;

    /// Expand a compressed element back into a semiring weight
    ///
    /// Reconstructs a weight from its compressed representation. This is
    /// the inverse operation of `compact_weight()`.
    fn expand_weight(&self, element: &Self::Element) -> W;

    /// Returns the number of arcs `element` stands for.
    ///
    /// An element produced by [`compact`](Compactor::compact) stands for one
    /// arc. Compactors that group arcs, such as [`RunLengthCompactor`],
    /// return the length of the group for the elements that
    /// [`compact_arcs`](Compactor::compact_arcs) produces. The default
    /// returns one.
    fn arcs_in(&self, element: &Self::Element) -> u32 {
        let _ = element;
        1
    }

    /// Returns arc `k` of the group `element` stands for, `k` counted from
    /// zero and below [`arcs_in`](Compactor::arcs_in).
    ///
    /// The default returns [`expand`](Compactor::expand) of the element,
    /// which is right for compactors whose elements stand for one arc.
    fn expand_nth(&self, element: &Self::Element, k: u32) -> Arc<W> {
        let _ = k;
        self.expand(element)
    }

    /// Returns arc `k` of the group `element` stands for, given the arcs of
    /// the same state decoded before it, in order (`previous` ends with arc
    /// `k - 1` of this element when `k > 0`).
    ///
    /// Compactors whose elements refer to earlier arcs of the state
    /// ([`LZ4Compactor`]'s references, [`ContextCompactor`]'s deltas and
    /// predicted runs) decode here and return `true` from
    /// [`reads_previous_arcs`](Compactor::reads_previous_arcs). The default
    /// ignores `previous` and returns
    /// [`expand_nth`](Compactor::expand_nth).
    fn expand_nth_after(&self, element: &Self::Element, k: u32, previous: &[Arc<W>]) -> Arc<W> {
        let _ = previous;
        self.expand_nth(element, k)
    }

    /// Returns whether decoding reads earlier arcs of the state through
    /// [`expand_nth_after`](Compactor::expand_nth_after). The default is
    /// `false`; [`CompactArcIterator`] keeps the decoded arcs of the state
    /// only when it is `true`.
    fn reads_previous_arcs(&self) -> bool {
        false
    }

    /// Returns the bytes `element` holds on the heap (for example the bytes
    /// of a variable-length integer), which [`CompactFst::storage_bytes`]
    /// adds to the elements' inline size. The default is 0.
    fn heap_bytes(&self, element: &Self::Element) -> usize {
        let _ = element;
        0
    }

    /// Appends the elements for one state's arcs, in order, to `out`.
    ///
    /// Expanding the appended elements in order, each element `e` giving
    /// arcs `0..arcs_in(e)` through [`expand_nth`](Compactor::expand_nth),
    /// gives back `arcs` (exactly, for a lossless compactor). The default
    /// appends one element per arc, made by [`compact`](Compactor::compact).
    /// [`CompactFst`] calls this method when it builds a state's storage in
    /// [`CompactFst::from_fst`] and [`CompactFst::force_recompress`];
    /// [`MutableFst::add_arc`] appends the one-arc element of
    /// [`compact`](Compactor::compact).
    fn compact_arcs(&self, arcs: &[Arc<W>], out: &mut Vec<Self::Element>) {
        out.extend(arcs.iter().map(|a| self.compact(a)));
    }

    /// Returns whether [`CompactFst`] stores this compactor's elements
    /// packed, as bytes and weights ([`pack`](Compactor::pack)), instead of
    /// as values of [`Element`](Compactor::Element). The default is `false`.
    ///
    /// A compactor that returns `true` implements
    /// [`pack`](Compactor::pack) and [`unpack`](Compactor::unpack) so that
    /// unpacking what an element packs to gives the element back, with the
    /// bytes and weights it packed to.
    fn packs(&self) -> bool {
        false
    }

    /// Appends the packed form of `element`: its bytes to `bytes` and the
    /// weights it holds to `weights`. Called only when
    /// [`packs`](Compactor::packs) is `true`; the default appends nothing.
    fn pack(&self, element: &Self::Element, bytes: &mut Vec<u8>, weights: &mut Vec<W>) {
        let _ = (element, bytes, weights);
    }

    /// Reads one packed element from the front of `bytes` and `weights` and
    /// returns it with the number of bytes and of weights it took; `None`
    /// when the front is not a packed element of this compactor. Called
    /// only when [`packs`](Compactor::packs) is `true`; the default returns
    /// `None`.
    fn unpack(&self, bytes: &[u8], weights: &[W]) -> Option<(Self::Element, usize, usize)> {
        let _ = (bytes, weights);
        None
    }
}

/// Default compactor implementation using enumerated storage
///
/// `DefaultCompactor` provides a baseline compression strategy that stores arcs
/// and weights in an enumerated format. While it doesn't achieve the highest
/// compression ratios possible, it offers several advantages:
///
/// - **Lossless:** Preserves all original data with perfect fidelity
/// - **General Purpose:** Works with any semiring type without customization
/// - **Simple:** Straightforward implementation with minimal complexity
/// - **Debuggable:** Easy to inspect and understand compressed data
///
/// # Compression Approach
///
/// The default compactor uses a tagged union approach where each compressed
/// element is either an arc or a weight, distinguished by the enum variant.
/// This provides modest space savings through:
/// - Elimination of separate storage for different data types
/// - Potential for enum layout optimizations by the compiler
/// - Unified data array reducing pointer indirection
///
/// # Performance Characteristics
///
/// - **Compression Ratio:** measured 0.303 (trie), 0.861 (random machine) and
///   1.240 (one-state edit transducer) of a `VectorFst` (module docs)
/// - **Decompression Speed:** Fast (simple enum matching)
/// - **Memory Layout:** Cache-friendly with unified data array
/// - **Overhead:** Minimal per-element tagging cost
///
/// # Usage
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, DefaultCompactor};
///
/// // Create a compact FST with default compression
/// let compact_fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
///
/// // The DefaultCompactor will handle compression transparently
/// // providing modest space savings with excellent compatibility
/// ```
#[derive(Clone, Debug)]
pub struct DefaultCompactor<W: Semiring> {
    _phantom: PhantomData<W>,
}

impl<W: Semiring> Default for DefaultCompactor<W> {
    fn default() -> Self {
        Self {
            _phantom: PhantomData,
        }
    }
}

impl<W: Semiring> Compactor<W> for DefaultCompactor<W> {
    type Element = CompactElement<W>;

    fn compact(&self, arc: &Arc<W>) -> Self::Element {
        CompactElement::Arc {
            ilabel: arc.ilabel,
            olabel: arc.olabel,
            weight: arc.weight.clone(),
            nextstate: arc.nextstate,
        }
    }

    /// # Panics
    ///
    /// Panics if the element is not an arc type, which indicates
    /// incorrect usage of the compactor.
    fn expand(&self, element: &Self::Element) -> Arc<W> {
        match element {
            CompactElement::Arc {
                ilabel,
                olabel,
                weight,
                nextstate,
            } => Arc::new(*ilabel, *olabel, weight.clone(), *nextstate),
            _ => panic!("Expected arc element"),
        }
    }

    fn compact_weight(&self, weight: &W) -> Self::Element {
        CompactElement::Weight(weight.clone())
    }

    /// # Panics
    ///
    /// Panics if the element is not a weight type, which indicates
    /// incorrect usage of the compactor.
    fn expand_weight(&self, element: &Self::Element) -> W {
        match element {
            CompactElement::Weight(w) => w.clone(),
            _ => panic!("Expected weight element"),
        }
    }
}

/// Enumerated storage format for compressed arcs and weights
///
/// `CompactElement` represents the compressed format used by `DefaultCompactor`
/// to store both arcs and standalone weights in a unified data structure.
/// The enum-based approach allows for type-safe storage while maintaining
/// the ability to reconstruct original data with perfect fidelity.
///
/// # Variants
///
/// - **Arc:** Complete arc information including labels, weight, and target state
/// - **Weight:** Standalone weight values (typically for final states)
///
/// # Memory Layout
///
/// The enum uses Rust's standard enum layout optimizations, which may include:
/// - Tag compression when possible
/// - Alignment optimization for contained data
/// - Potential niche optimizations for certain weight types
#[derive(Clone, Debug)]
pub enum CompactElement<W: Semiring> {
    /// Compressed arc with full transition information
    Arc {
        /// Input label for the transition
        ilabel: Label,
        /// Output label for the transition
        olabel: Label,
        /// Transition weight
        weight: W,
        /// Target state of the transition
        nextstate: StateId,
    },
    /// Standalone weight value (e.g., final state weight)
    Weight(W),
}

/// Bit-packing compactor for FSTs with small label/state spaces
///
/// `BitPackCompactor` achieves high compression ratios by packing multiple fields
/// into fixed-size integers when the FST has limited label alphabets and state counts.
/// This strategy is ideal for phoneme FSTs, character-based automata, or any FST
/// where labels and state IDs fit in small bit widths.
///
/// # Compression Approach
///
/// Packs arc data into 64-bit integers using a configurable bit layout:
/// - Configurable bits for ilabel (e.g., 16 bits for 65K symbols)
/// - Configurable bits for olabel
/// - Configurable bits for nextstate
/// - Remaining bits for quantized weight
///
/// # Usage Example
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, BitPackCompactor};
///
/// // Configure for ASCII FST (7-bit labels, 10-bit states)
/// let compactor = BitPackCompactor::<TropicalWeight>::new(7, 7, 10);
/// let fst = CompactFst::with_compactor(compactor);
/// ```
#[derive(Debug, Clone)]
pub struct BitPackCompactor<W: Semiring> {
    ilabel_bits: u8,
    olabel_bits: u8,
    state_bits: u8,
    weight_bits: u8,
    _phantom: PhantomData<W>,
}

impl<W: Semiring> BitPackCompactor<W> {
    /// Create a new bit-packing compactor with specified bit widths
    ///
    /// # Parameters
    /// - `ilabel_bits`: Bits for input labels (max 32)
    /// - `olabel_bits`: Bits for output labels (max 32)
    /// - `state_bits`: Bits for state IDs (max 32)
    ///
    /// # Panics
    /// Panics if total bits exceed 64 or any field exceeds 32 bits
    pub fn new(ilabel_bits: u8, olabel_bits: u8, state_bits: u8) -> Self {
        let total_bits = ilabel_bits as u32 + olabel_bits as u32 + state_bits as u32;
        assert!(
            total_bits <= 48,
            "Label and state bits must fit in 48 bits, leaving 16 for weight"
        );
        assert!(ilabel_bits <= 32 && olabel_bits <= 32 && state_bits <= 32);

        Self {
            ilabel_bits,
            olabel_bits,
            state_bits,
            weight_bits: 64 - total_bits as u8,
            _phantom: PhantomData,
        }
    }
}

impl<W: Semiring> Default for BitPackCompactor<W> {
    fn default() -> Self {
        // Default to 16 bits for each field
        Self::new(16, 16, 16)
    }
}

/// Conversion of a weight's stored value to and from `f64`, used by the
/// compactors that store weights as numbers ([`BitPackCompactor`],
/// [`QuantizedCompactor`]).
pub trait WeightConverter<T> {
    /// Returns `value` as an `f64` (exact for `f32` and `f64`).
    fn to_f64(value: &T) -> f64;
    /// Returns the value nearest `value` (rounded to the nearest `f32` for
    /// `f32`).
    fn from_f64(value: f64) -> T;
}

impl WeightConverter<f32> for f32 {
    fn to_f64(value: &f32) -> f64 {
        *value as f64
    }

    fn from_f64(value: f64) -> f32 {
        value as f32
    }
}

impl WeightConverter<f64> for f64 {
    fn to_f64(value: &f64) -> f64 {
        *value
    }

    fn from_f64(value: f64) -> f64 {
        value
    }
}

impl<W: Semiring> Compactor<W> for BitPackCompactor<W>
where
    W::Value: WeightConverter<W::Value> + Copy,
{
    type Element = u64;

    fn compact(&self, arc: &Arc<W>) -> Self::Element {
        // Use the compactor instance configuration
        let ilabel_bits = self.ilabel_bits;
        let olabel_bits = self.olabel_bits;
        let state_bits = self.state_bits;
        let weight_bits = self.weight_bits;

        // Extract and validate fields fit in allocated bits
        let ilabel = arc.ilabel & ((1u32 << ilabel_bits) - 1);
        let olabel = arc.olabel & ((1u32 << olabel_bits) - 1);
        let nextstate = arc.nextstate & ((1u32 << state_bits) - 1);

        // Quantize weight to fit in weight_bits
        let weight_val = W::Value::to_f64(arc.weight.value());
        let quantized_weight = if weight_val.is_infinite() {
            (1u64 << weight_bits) - 1 // Max value for infinity
        } else {
            // Clamp to [0, 2^weight_bits - 2] range
            let max_weight = (1u64 << weight_bits) - 2;
            let clamped = weight_val.max(0.0).min(max_weight as f64);
            clamped as u64
        };

        // Pack fields into u64
        ((ilabel as u64) << (olabel_bits + state_bits + weight_bits))
            | ((olabel as u64) << (state_bits + weight_bits))
            | ((nextstate as u64) << weight_bits)
            | quantized_weight
    }

    fn expand(&self, element: &Self::Element) -> Arc<W> {
        // Use the compactor instance configuration
        let ilabel_bits = self.ilabel_bits;
        let olabel_bits = self.olabel_bits;
        let state_bits = self.state_bits;
        let weight_bits = self.weight_bits;

        // Create bit masks
        let weight_mask = (1u64 << weight_bits) - 1;
        let state_mask = (1u64 << state_bits) - 1;
        let olabel_mask = (1u64 << olabel_bits) - 1;
        let ilabel_mask = (1u64 << ilabel_bits) - 1;

        // Extract fields
        let quantized_weight = element & weight_mask;
        let nextstate = ((element >> weight_bits) & state_mask) as u32;
        let olabel = ((element >> (weight_bits + state_bits)) & olabel_mask) as u32;
        let ilabel = ((element >> (weight_bits + state_bits + olabel_bits)) & ilabel_mask) as u32;

        // Dequantize weight
        let weight = if quantized_weight == ((1u64 << weight_bits) - 1) {
            W::zero() // Infinity maps to semiring zero
        } else {
            let weight_val = W::Value::from_f64(quantized_weight as f64);
            W::new(weight_val)
        };

        Arc::new(ilabel, olabel, weight, nextstate)
    }

    fn compact_weight(&self, weight: &W) -> Self::Element {
        // Pack weight-only into lower bits
        let weight_val = W::Value::to_f64(weight.value());

        if weight_val.is_infinite() {
            u64::MAX
        } else {
            // Use more precision for weight-only storage
            let clamped = weight_val.max(0.0).min((u64::MAX - 1) as f64);
            clamped as u64
        }
    }

    fn expand_weight(&self, element: &Self::Element) -> W {
        if *element == u64::MAX {
            W::zero() // Infinity
        } else {
            let weight_val = W::Value::from_f64(*element as f64);
            W::new(weight_val)
        }
    }
}

/// Weight quantization compactor: lossy storage of float weights in 16-bit
/// codes.
///
/// Each arc weight's value `v` (as `f64`) is stored as one of `levels`
/// codes. Three codes are reserved: `levels - 1` for `+∞`, `levels - 2` for
/// `-∞`, and `levels - 3` for NaN, so infinities and NaN are stored exactly.
/// The other `levels - 3` codes `0..=n` (`n = levels - 4`) are spread over
/// `[min, max]`:
///
/// - [`QuantizationMode::Linear`]: code `round(n (v - min) / (max - min))`,
///   read back as `min + code (max - min) / n`, so a value in `[min, max]`
///   comes back within `(max - min) / (2n)` of itself.
/// - [`QuantizationMode::Logarithmic`]: the same on `ln v` over
///   `[ln min, ln max]`, so a value in `[min, max]` comes back within a
///   factor `exp(ln(max / min) / (2n))` of itself.
///
/// Finite values outside `[min, max]` are clamped to the nearer end (in the
/// logarithmic mode, values at or below `min`, zero and negative values
/// included, are stored as `min`). Labels and target states are stored
/// exactly, and [`CompactFst`] keeps final weights uncompressed.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::fst::{Compactor, QuantizationMode, QuantizedCompactor};
///
/// // 256 codes: 253 for values in [0, 100], step 100 / 252
/// let q = QuantizedCompactor::<TropicalWeight>::new(
///     QuantizationMode::Linear { min: 0.0, max: 100.0 },
///     256,
/// );
/// let back = q.expand(&q.compact(&Arc::new(1, 2, TropicalWeight::new(42.0), 3)));
/// assert!((back.weight.value() - 42.0).abs() <= 100.0 / 504.0);
/// let inf = q.expand(&q.compact(&Arc::new(1, 2, TropicalWeight::new(f32::NEG_INFINITY), 3)));
/// assert_eq!(*inf.weight.value(), f32::NEG_INFINITY);
/// ```
#[derive(Debug, Clone)]
pub struct QuantizedCompactor<W: Semiring> {
    mode: QuantizationMode,
    levels: u32,
    _phantom: PhantomData<W>,
}

/// Quantization mode for weight compression
///
/// Defines how continuous weight values are mapped to discrete quantization levels.
/// Different modes are suitable for different weight distributions and precision requirements.
#[derive(Debug, Clone)]
pub enum QuantizationMode {
    /// Linear quantization between min and max values
    Linear {
        /// Minimum value in the quantization range
        min: f64,
        /// Maximum value in the quantization range
        max: f64,
    },
    /// Logarithmic quantization for better dynamic range
    Logarithmic {
        /// Minimum value in the quantization range (must be positive)
        min: f64,
        /// Maximum value in the quantization range
        max: f64,
    },
}

impl<W: Semiring> QuantizedCompactor<W> {
    /// Returns a compactor with the given mode and number of codes.
    ///
    /// # Panics
    ///
    /// Panics when [`try_new`](Self::try_new) would return an error.
    pub fn new(mode: QuantizationMode, levels: u32) -> Self {
        match Self::try_new(mode, levels) {
            Ok(c) => c,
            Err(e) => panic!("{e}"),
        }
    }

    /// Returns a compactor with the given mode and number of codes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`](crate::Error::InvalidOperation)
    /// when `levels` is not between 4 and 65,536 (three codes are reserved
    /// for `+∞`, `-∞` and NaN), when `min` or `max` is not finite, when
    /// `min >= max`, or, in the logarithmic mode, when `min <= 0`.
    pub fn try_new(mode: QuantizationMode, levels: u32) -> crate::Result<Self> {
        let bad = |m: String| Err(crate::Error::InvalidOperation(m));
        if !(4..=65_536).contains(&levels) {
            return bad(format!("Levels must be between 4 and 65536, got {levels}"));
        }
        let (QuantizationMode::Linear { min, max } | QuantizationMode::Logarithmic { min, max }) =
            mode;
        if !(min.is_finite() && max.is_finite() && min < max) {
            return bad(format!(
                "quantization range must be finite with min < max, got [{min}, {max}]"
            ));
        }
        if matches!(mode, QuantizationMode::Logarithmic { .. }) && min <= 0.0 {
            return bad(format!("logarithmic quantization needs min > 0, got {min}"));
        }
        Ok(Self {
            mode,
            levels,
            _phantom: PhantomData,
        })
    }
}

impl<W: Semiring> Default for QuantizedCompactor<W> {
    fn default() -> Self {
        // Default to linear quantization with reasonable range
        Self::new(
            QuantizationMode::Linear {
                min: 0.0,
                max: 100.0,
            },
            256,
        )
    }
}

impl<W: Semiring> Compactor<W> for QuantizedCompactor<W>
where
    W::Value: WeightConverter<W::Value> + Copy,
{
    type Element = QuantizedArc;

    fn compact(&self, arc: &Arc<W>) -> Self::Element {
        // Use the compactor instance configuration
        let weight_val = W::Value::to_f64(arc.weight.value());
        let quantized_weight = Self::quantize_weight_value(weight_val, &self.mode, self.levels);

        QuantizedArc {
            ilabel: arc.ilabel,
            olabel: arc.olabel,
            quantized_weight,
            nextstate: arc.nextstate,
        }
    }

    fn expand(&self, element: &Self::Element) -> Arc<W> {
        // Use the compactor instance configuration
        let weight_val =
            Self::dequantize_weight_value(element.quantized_weight, &self.mode, self.levels);
        let weight = W::new(W::Value::from_f64(weight_val));

        Arc::new(element.ilabel, element.olabel, weight, element.nextstate)
    }

    fn compact_weight(&self, weight: &W) -> Self::Element {
        let weight_val = W::Value::to_f64(weight.value());
        let quantized_weight = Self::quantize_weight_value(weight_val, &self.mode, self.levels);

        QuantizedArc {
            ilabel: 0,
            olabel: 0,
            quantized_weight,
            nextstate: 0,
        }
    }

    fn expand_weight(&self, element: &Self::Element) -> W {
        let weight_val =
            Self::dequantize_weight_value(element.quantized_weight, &self.mode, self.levels);
        W::new(W::Value::from_f64(weight_val))
    }
}

impl<W: Semiring> QuantizedCompactor<W>
where
    W::Value: WeightConverter<W::Value> + Copy,
{
    /// Quantize a weight value according to the specified mode and levels
    fn quantize_weight_value(weight: f64, mode: &QuantizationMode, levels: u32) -> u16 {
        if weight.is_nan() {
            return (levels - 3) as u16;
        }
        if weight == f64::INFINITY {
            return (levels - 1) as u16;
        }
        if weight == f64::NEG_INFINITY {
            return (levels - 2) as u16;
        }
        let n = f64::from(levels - 4);
        let t = match *mode {
            QuantizationMode::Linear { min, max } => (weight - min) / (max - min),
            QuantizationMode::Logarithmic { min, max } => {
                if weight <= min {
                    0.0
                } else {
                    (weight / min).ln() / (max / min).ln()
                }
            }
        };
        (t.clamp(0.0, 1.0) * n).round() as u16
    }

    /// Dequantize a quantized value back to a weight
    fn dequantize_weight_value(quantized: u16, mode: &QuantizationMode, levels: u32) -> f64 {
        let code = u32::from(quantized);
        if code == levels - 1 {
            return f64::INFINITY;
        }
        if code == levels - 2 {
            return f64::NEG_INFINITY;
        }
        if code == levels - 3 {
            return f64::NAN;
        }
        let n = levels - 4;
        let t = if n == 0 {
            0.0
        } else {
            f64::from(code) / f64::from(n)
        };
        match *mode {
            QuantizationMode::Linear { min, max } => {
                if code == n && n > 0 {
                    max
                } else {
                    min + t * (max - min)
                }
            }
            QuantizationMode::Logarithmic { min, max } => {
                if code == n && n > 0 {
                    max
                } else {
                    min * (t * (max / min).ln()).exp()
                }
            }
        }
    }
}

/// One stored arc of a [`QuantizedCompactor`]: the labels and target as
/// they are, the weight as a 16-bit code.
#[derive(Debug, Clone)]
pub struct QuantizedArc {
    ilabel: u32,
    olabel: u32,
    quantized_weight: u16,
    nextstate: u32,
}

/// Delta encoding compactor for FSTs with sequential patterns
///
/// `DeltaCompactor` exploits sequential patterns in FST structure by storing
/// differences rather than absolute values. This is particularly effective
/// for FSTs with sequential state numbering or incremental label sequences.
///
/// # Compression Approach
///
/// - Stores the first arc of a state absolute, then each later arc as its
///   difference from the arc before it when the differences fit `i16`
///   (absolute otherwise), with no weight when the weight repeats
/// - Packs the differences as zigzag variable-length integers, so a
///   difference below 64 in magnitude takes one byte
/// - Lossless
///
/// # Best Use Cases
///
/// - Deterministic FSTs with sorted arc lists
/// - Sequential state numbering patterns
/// - Language model FSTs with incremental labels
#[derive(Clone, Debug)]
pub struct DeltaCompactor<W: Semiring> {
    _phantom: PhantomData<W>,
}

impl<W: Semiring> Default for DeltaCompactor<W> {
    fn default() -> Self {
        Self {
            _phantom: PhantomData,
        }
    }
}

impl<W: Semiring> Compactor<W> for DeltaCompactor<W> {
    type Element = DeltaElement<W>;

    fn compact(&self, arc: &Arc<W>) -> Self::Element {
        DeltaElement::Absolute {
            ilabel: arc.ilabel,
            olabel: arc.olabel,
            weight: arc.weight.clone(),
            nextstate: arc.nextstate,
        }
    }

    /// Returns the arc of an absolute element, or of a delta taken from the
    /// arc `(0, 0, 1̄, 0)` (the base of a delta with no arc before it).
    ///
    /// # Panics
    ///
    /// Panics for a delta that takes a field below zero from that base,
    /// which [`compact_arcs`](Compactor::compact_arcs) never stores.
    fn expand(&self, element: &Self::Element) -> Arc<W> {
        Self::apply_delta(&Arc::new(0, 0, W::one(), 0), element)
            .expect("a delta from the arc (0, 0, one, 0) stays in range")
    }

    fn compact_weight(&self, weight: &W) -> Self::Element {
        DeltaElement::Absolute {
            ilabel: 0,
            olabel: 0,
            weight: weight.clone(),
            nextstate: 0,
        }
    }

    /// Returns the weight of an absolute element or of a delta that stores
    /// its weight, and one for a delta that takes its base's weight.
    fn expand_weight(&self, element: &Self::Element) -> W {
        match element {
            DeltaElement::Absolute { weight, .. } => weight.clone(),
            DeltaElement::Delta { weight, .. } => weight.clone().unwrap_or_else(W::one),
        }
    }

    /// Returns the arc of `element`, a delta taken from the arc before it
    /// (the last of `previous`), or from `(0, 0, 1̄, 0)` when there is none.
    fn expand_nth_after(&self, element: &Self::Element, k: u32, previous: &[Arc<W>]) -> Arc<W> {
        let _ = k;
        match previous.last() {
            Some(base) => Self::apply_delta(base, element)
                .expect("a stored delta stays in range of the arc before it"),
            None => self.expand(element),
        }
    }

    fn reads_previous_arcs(&self) -> bool {
        true
    }

    /// Stores the first arc absolute and each later arc as its difference
    /// from the arc before it ([`compute_delta`](Self::compute_delta)):
    /// a delta when the three differences fit `i16`, otherwise absolute.
    fn compact_arcs(&self, arcs: &[Arc<W>], out: &mut Vec<Self::Element>) {
        for (i, arc) in arcs.iter().enumerate() {
            out.push(match i {
                0 => self.compact(arc),
                _ => Self::compute_delta(arc, &arcs[i - 1]),
            });
        }
    }

    /// Returns `true`: elements are stored as a header byte, variable-length
    /// integers and the weights they hold.
    fn packs(&self) -> bool {
        true
    }

    /// Appends a header byte (0 absolute; 1 delta, with bit 2 set when the
    /// delta stores its weight), then for an absolute arc its labels and
    /// target as LEB128 integers and its weight, for a delta the three
    /// differences in zigzag form as LEB128 integers and the weight when
    /// stored.
    fn pack(&self, element: &Self::Element, bytes: &mut Vec<u8>, weights: &mut Vec<W>) {
        match element {
            DeltaElement::Absolute {
                ilabel,
                olabel,
                weight,
                nextstate,
            } => {
                bytes.push(0);
                push_varint(bytes, *ilabel);
                push_varint(bytes, *olabel);
                push_varint(bytes, *nextstate);
                weights.push(weight.clone());
            }
            DeltaElement::Delta {
                ilabel_delta,
                olabel_delta,
                weight,
                nextstate_delta,
            } => {
                bytes.push(1 | if weight.is_some() { 4 } else { 0 });
                for d in [ilabel_delta, olabel_delta, nextstate_delta] {
                    push_varint(bytes, zigzag(*d));
                }
                weights.extend(weight.iter().cloned());
            }
        }
    }

    fn unpack(&self, bytes: &[u8], weights: &[W]) -> Option<(Self::Element, usize, usize)> {
        let header = *bytes.first()?;
        let mut n = 1;
        let mut next = || -> Option<u32> {
            let (v, k) = read_varint(&bytes[n..])?;
            n += k;
            Some(v)
        };
        let (element, nw) = match header {
            0 => {
                let (ilabel, olabel, nextstate) = (next()?, next()?, next()?);
                (
                    DeltaElement::Absolute {
                        ilabel,
                        olabel,
                        weight: weights.first()?.clone(),
                        nextstate,
                    },
                    1,
                )
            }
            1 | 5 => {
                let ilabel_delta = unzigzag(next()?)?;
                let olabel_delta = unzigzag(next()?)?;
                let nextstate_delta = unzigzag(next()?)?;
                let weight = if header == 5 {
                    Some(weights.first()?.clone())
                } else {
                    None
                };
                let nw = usize::from(weight.is_some());
                (
                    DeltaElement::Delta {
                        ilabel_delta,
                        olabel_delta,
                        weight,
                        nextstate_delta,
                    },
                    nw,
                )
            }
            _ => return None,
        };
        Some((element, n, nw))
    }
}

impl<W: Semiring> DeltaCompactor<W> {
    /// Returns `current_arc` as a difference from `previous_arc`: a
    /// [`DeltaElement::Delta`] when the differences of the input label, the
    /// output label and the target all fit `i16` (its weight `None` when
    /// the two weights are equal), otherwise [`DeltaElement::Absolute`].
    ///
    /// [`apply_delta`](Self::apply_delta) of the result to `previous_arc`
    /// gives `current_arc` back.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::{DeltaCompactor, DeltaElement};
    ///
    /// let a = Arc::new(10, 20, TropicalWeight::new(1.0), 5);
    /// let b = Arc::new(12, 19, TropicalWeight::new(1.0), 6);
    /// let d = DeltaCompactor::compute_delta(&b, &a);
    /// assert_eq!(
    ///     d,
    ///     DeltaElement::Delta { ilabel_delta: 2, olabel_delta: -1, weight: None, nextstate_delta: 1 }
    /// );
    /// assert_eq!(DeltaCompactor::apply_delta(&a, &d), Some(b));
    /// ```
    pub fn compute_delta(current_arc: &Arc<W>, previous_arc: &Arc<W>) -> DeltaElement<W> {
        let d = |x: u32, y: u32| i16::try_from(i64::from(x) - i64::from(y)).ok();
        match (
            d(current_arc.ilabel, previous_arc.ilabel),
            d(current_arc.olabel, previous_arc.olabel),
            d(current_arc.nextstate, previous_arc.nextstate),
        ) {
            (Some(ilabel_delta), Some(olabel_delta), Some(nextstate_delta)) => {
                DeltaElement::Delta {
                    ilabel_delta,
                    olabel_delta,
                    weight: (current_arc.weight != previous_arc.weight)
                        .then(|| current_arc.weight.clone()),
                    nextstate_delta,
                }
            }
            _ => DeltaElement::Absolute {
                ilabel: current_arc.ilabel,
                olabel: current_arc.olabel,
                weight: current_arc.weight.clone(),
                nextstate: current_arc.nextstate,
            },
        }
    }

    /// Returns the arc `delta` stands for when taken from `base_arc`: an
    /// absolute element's arc, or `base_arc`'s fields plus the differences
    /// with the delta's weight (`base_arc`'s when the delta stores none);
    /// `None` when a field would leave the range of `u32`.
    pub fn apply_delta(base_arc: &Arc<W>, delta: &DeltaElement<W>) -> Option<Arc<W>> {
        match delta {
            DeltaElement::Absolute {
                ilabel,
                olabel,
                weight,
                nextstate,
            } => Some(Arc::new(*ilabel, *olabel, weight.clone(), *nextstate)),
            DeltaElement::Delta {
                ilabel_delta,
                olabel_delta,
                weight,
                nextstate_delta,
            } => {
                let f = |x: u32, d: i16| u32::try_from(i64::from(x) + i64::from(d)).ok();
                Some(Arc::new(
                    f(base_arc.ilabel, *ilabel_delta)?,
                    f(base_arc.olabel, *olabel_delta)?,
                    weight.clone().unwrap_or_else(|| base_arc.weight.clone()),
                    f(base_arc.nextstate, *nextstate_delta)?,
                ))
            }
        }
    }
}

/// A stored element of [`DeltaCompactor`].
#[derive(Debug, Clone, PartialEq)]
pub enum DeltaElement<W: Semiring> {
    /// An arc with absolute fields.
    Absolute {
        /// Input label.
        ilabel: u32,
        /// Output label.
        olabel: u32,
        /// Weight.
        weight: W,
        /// Target state.
        nextstate: u32,
    },
    /// An arc as differences from a base arc (the arc before it).
    Delta {
        /// Difference of the input label.
        ilabel_delta: i16,
        /// Difference of the output label.
        olabel_delta: i16,
        /// The weight, or `None` when it equals the base arc's.
        weight: Option<W>,
        /// Difference of the target state.
        nextstate_delta: i16,
    },
}

/// Variable-length integer compactor for diverse value ranges
///
/// `VarIntCompactor` uses variable-length encoding (similar to protobuf varints)
/// to efficiently encode integers that vary widely in magnitude. Small values
/// use fewer bytes while large values expand as needed.
///
/// # Compression Approach
///
/// - Small values (< 128) use 1 byte
/// - Medium values (< 16384) use 2 bytes
/// - Larger values use 3-5 bytes as needed
/// - Effective for FSTs with mixed small/large values
///
/// # Best Use Cases
///
/// - FSTs with mostly small labels/states but occasional large values
/// - Sparse FSTs where most values are near zero
/// - General-purpose compression when value distribution is unknown
#[derive(Debug, Clone)]
pub struct VarIntCompactor<W: Semiring> {
    _phantom: PhantomData<W>,
}

impl<W: Semiring> Default for VarIntCompactor<W> {
    fn default() -> Self {
        Self {
            _phantom: PhantomData,
        }
    }
}

impl<W: Semiring> Compactor<W> for VarIntCompactor<W> {
    type Element = VarIntElement<W>;

    fn compact(&self, arc: &Arc<W>) -> Self::Element {
        VarIntElement {
            ilabel: arc.ilabel,
            olabel: arc.olabel,
            weight: arc.weight.clone(),
            nextstate: arc.nextstate,
        }
    }

    fn expand(&self, element: &Self::Element) -> Arc<W> {
        Arc::new(
            element.ilabel,
            element.olabel,
            element.weight.clone(),
            element.nextstate,
        )
    }

    fn compact_weight(&self, weight: &W) -> Self::Element {
        VarIntElement {
            ilabel: 0,
            olabel: 0,
            weight: weight.clone(),
            nextstate: 0,
        }
    }

    fn expand_weight(&self, element: &Self::Element) -> W {
        element.weight.clone()
    }

    /// Returns `true`: the labels and target are stored as variable-length
    /// integers in the packed bytes.
    fn packs(&self) -> bool {
        true
    }

    /// Appends the input label, the output label and the target as LEB128
    /// variable-length integers (one to five bytes each) and the weight.
    fn pack(&self, element: &Self::Element, bytes: &mut Vec<u8>, weights: &mut Vec<W>) {
        push_varint(bytes, element.ilabel);
        push_varint(bytes, element.olabel);
        push_varint(bytes, element.nextstate);
        weights.push(element.weight.clone());
    }

    fn unpack(&self, bytes: &[u8], weights: &[W]) -> Option<(Self::Element, usize, usize)> {
        let (ilabel, a) = read_varint(bytes)?;
        let (olabel, b) = read_varint(&bytes[a..])?;
        let (nextstate, c) = read_varint(&bytes[a + b..])?;
        let weight = weights.first()?.clone();
        Some((
            VarIntElement {
                ilabel,
                olabel,
                weight,
                nextstate,
            },
            a + b + c,
            1,
        ))
    }
}

/// A stored element of [`VarIntCompactor`]: the arc's labels, target and
/// weight. [`CompactFst`] stores it packed: the labels and the target as
/// LEB128 variable-length integers, the weight in the packed weights.
#[derive(Debug, Clone, PartialEq)]
pub struct VarIntElement<W: Semiring> {
    ilabel: u32,
    olabel: u32,
    weight: W,
    nextstate: u32,
}

/// Returns the number of bytes the LEB128 encoding of `value` takes (one
/// per seven bits, at least one).
fn varint_len(value: u32) -> usize {
    (32 - (value | 1).leading_zeros() as usize).div_ceil(7)
}

/// Appends `value` as an LEB128 variable-length integer: seven bits per
/// byte, least significant first, the high bit set on every byte but the
/// last.
fn push_varint(out: &mut Vec<u8>, value: u32) {
    let mut val = value;
    while val >= 0x80 {
        out.push((val & 0x7F) as u8 | 0x80);
        val >>= 7;
    }
    out.push(val as u8);
}

/// Reads an LEB128 variable-length integer from the front of `bytes`;
/// returns it with the number of bytes it took, or `None` when `bytes`
/// ends inside it or it does not fit 32 bits.
fn read_varint(bytes: &[u8]) -> Option<(u32, usize)> {
    let mut result = 0u64;
    for (i, &byte) in bytes.iter().enumerate().take(5) {
        result |= u64::from(byte & 0x7F) << (7 * i);
        if byte & 0x80 == 0 {
            return u32::try_from(result).ok().map(|v| (v, i + 1));
        }
    }
    None
}

/// Maps a signed difference to an unsigned one, small magnitudes to small
/// values: 0, -1, 1, -2, ... to 0, 1, 2, 3, ... (zigzag encoding).
fn zigzag(d: i16) -> u32 {
    ((i32::from(d) << 1) ^ (i32::from(d) >> 15)) as u32
}

/// Inverts [`zigzag`]; `None` for a value no `i16` maps to.
fn unzigzag(v: u32) -> Option<i16> {
    let d = ((v >> 1) as i32) ^ -((v & 1) as i32);
    i16::try_from(d).ok()
}

/// Run-length encoding compactor: one element per run of regularly spaced
/// arcs.
///
/// A *run* is a maximal sequence of two or more consecutive arcs of one
/// state whose input labels, output labels and target states each change by
/// a constant step from one arc to the next (the steps may be zero and may
/// differ between the three fields), and whose weights group with the first
/// arc's weight. The run is stored as one [`RunLengthElement::Run`]: the
/// first arc, the number of arcs, and the three steps. An arc in no run is
/// stored as [`RunLengthElement::Single`]. Typical runs are the arcs of a
/// character class into one state (`a`..`z`, input and output step one,
/// target step zero), parallel copies of one arc (all steps zero), and the
/// arcs of a state into a block of consecutively numbered states.
///
/// Weights group when they are equal, or, with a positive
/// `similarity_threshold`, when [`Semiring::approx_eq`] holds for the first
/// arc's weight with that tolerance; every arc of a run then carries the
/// first arc's weight. With the default threshold of zero the encoding is
/// lossless; with a positive threshold each weight is replaced by one within
/// the threshold of it.
///
/// Runs are formed by [`CompactFst::from_fst`] and
/// [`CompactFst::force_recompress`]; [`MutableFst::add_arc`] stores each
/// added arc as a single element until the next recompression.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, RunLengthCompactor};
///
/// // one state reading any of 26 letters into one final state
/// let mut v = VectorFst::<TropicalWeight>::new();
/// let s = v.add_state();
/// let t = v.add_state();
/// v.set_start(s);
/// v.set_final(t, TropicalWeight::one());
/// for letter in 1..=26 {
///     v.add_arc(s, Arc::new(letter, letter, TropicalWeight::new(0.5), t));
/// }
/// let c = CompactFst::<TropicalWeight, RunLengthCompactor<TropicalWeight>>::from_fst(&v);
/// assert_eq!(c.num_elements(), 1);
/// assert_eq!(c.num_arcs(s), 26);
/// assert!(c.arcs(s).eq(v.arcs(s)));
/// ```
#[derive(Clone, Debug)]
pub struct RunLengthCompactor<W: Semiring> {
    /// tolerance within which weights group (zero: equal weights only)
    similarity_threshold: f32,
    _phantom: PhantomData<W>,
}

impl<W: Semiring> Default for RunLengthCompactor<W> {
    /// Returns the lossless compactor (threshold zero).
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl<W: Semiring> RunLengthCompactor<W> {
    /// Returns a compactor that groups weights within `similarity_threshold`
    /// of a run's first weight (zero: equal weights only, lossless).
    ///
    /// # Panics
    ///
    /// Panics when `similarity_threshold` is negative or not finite; use
    /// [`try_new`](Self::try_new) for an error instead.
    pub fn new(similarity_threshold: f32) -> Self {
        match Self::try_new(similarity_threshold) {
            Ok(c) => c,
            Err(e) => panic!("{e}"),
        }
    }

    /// Returns a compactor that groups weights within `similarity_threshold`
    /// of a run's first weight.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`](crate::Error::InvalidOperation)
    /// when `similarity_threshold` is negative or not finite.
    pub fn try_new(similarity_threshold: f32) -> crate::Result<Self> {
        if !(similarity_threshold.is_finite() && similarity_threshold >= 0.0) {
            return Err(crate::Error::InvalidOperation(format!(
                "run-length similarity threshold must be finite and non-negative, got {similarity_threshold}"
            )));
        }
        Ok(Self {
            similarity_threshold,
            _phantom: PhantomData,
        })
    }

    /// Returns the tolerance within which weights group.
    pub fn similarity_threshold(&self) -> f32 {
        self.similarity_threshold
    }

    fn groups(&self, base: &W, w: &W) -> bool {
        base == w
            || (self.similarity_threshold > 0.0
                && base.approx_eq(w, f64::from(self.similarity_threshold)))
    }
}

fn step(from: u32, to: u32) -> i64 {
    i64::from(to) - i64::from(from)
}

fn advance(base: u32, step: i64, k: u32) -> u32 {
    // the run was formed from arcs whose fields are all u32, so every
    // intermediate value fits
    (i64::from(base) + step * i64::from(k)) as u32
}

impl<W: Semiring> Compactor<W> for RunLengthCompactor<W> {
    type Element = RunLengthElement<W>;

    fn compact(&self, arc: &Arc<W>) -> Self::Element {
        RunLengthElement::Single(arc.clone())
    }

    /// Returns the single arc, or the first arc of a run.
    ///
    /// # Panics
    ///
    /// Panics on a [`RunLengthElement::WeightRun`], which holds no arc.
    fn expand(&self, element: &Self::Element) -> Arc<W> {
        self.expand_nth(element, 0)
    }

    fn compact_weight(&self, weight: &W) -> Self::Element {
        RunLengthElement::WeightRun {
            weight: weight.clone(),
            count: 1,
        }
    }

    fn expand_weight(&self, element: &Self::Element) -> W {
        match element {
            RunLengthElement::Single(arc) => arc.weight.clone(),
            RunLengthElement::Run { base_arc, .. } => base_arc.weight.clone(),
            RunLengthElement::WeightRun { weight, .. } => weight.clone(),
        }
    }

    fn arcs_in(&self, element: &Self::Element) -> u32 {
        match element {
            RunLengthElement::Run { count, .. } => *count,
            RunLengthElement::Single(_) => 1,
            RunLengthElement::WeightRun { .. } => 0,
        }
    }

    fn expand_nth(&self, element: &Self::Element, k: u32) -> Arc<W> {
        match element {
            RunLengthElement::Single(arc) => arc.clone(),
            RunLengthElement::Run {
                base_arc,
                ilabel_step,
                olabel_step,
                nextstate_step,
                ..
            } => Arc::new(
                advance(base_arc.ilabel, *ilabel_step, k),
                advance(base_arc.olabel, *olabel_step, k),
                base_arc.weight.clone(),
                advance(base_arc.nextstate, *nextstate_step, k),
            ),
            RunLengthElement::WeightRun { .. } => {
                panic!("a weight run holds no arc")
            }
        }
    }

    fn compact_arcs(&self, arcs: &[Arc<W>], out: &mut Vec<Self::Element>) {
        let mut i = 0;
        while i < arcs.len() {
            let base = &arcs[i];
            let mut j = i + 1;
            if j < arcs.len() && self.groups(&base.weight, &arcs[j].weight) {
                let di = step(base.ilabel, arcs[j].ilabel);
                let d_o = step(base.olabel, arcs[j].olabel);
                let dn = step(base.nextstate, arcs[j].nextstate);
                j += 1;
                while j < arcs.len()
                    && (j - i) < u32::MAX as usize
                    && step(arcs[j - 1].ilabel, arcs[j].ilabel) == di
                    && step(arcs[j - 1].olabel, arcs[j].olabel) == d_o
                    && step(arcs[j - 1].nextstate, arcs[j].nextstate) == dn
                    && self.groups(&base.weight, &arcs[j].weight)
                {
                    j += 1;
                }
                out.push(RunLengthElement::Run {
                    base_arc: base.clone(),
                    count: (j - i) as u32,
                    ilabel_step: di,
                    olabel_step: d_o,
                    nextstate_step: dn,
                });
            } else {
                out.push(RunLengthElement::Single(base.clone()));
            }
            i = j;
        }
    }
}

/// One stored element of a [`RunLengthCompactor`].
#[derive(Debug, Clone)]
pub enum RunLengthElement<W: Semiring> {
    /// An arc in no run.
    Single(Arc<W>),
    /// `count` arcs: arc `k` has input label `base_arc.ilabel + k ilabel_step`,
    /// output label `base_arc.olabel + k olabel_step`, target
    /// `base_arc.nextstate + k nextstate_step`, and `base_arc`'s weight.
    Run {
        /// The first arc of the run.
        base_arc: Arc<W>,
        /// The number of arcs, at least two.
        count: u32,
        /// The change of the input label from one arc to the next.
        ilabel_step: i64,
        /// The change of the output label from one arc to the next.
        olabel_step: i64,
        /// The change of the target state from one arc to the next.
        nextstate_step: i64,
    },
    /// A weight with a repeat count, as [`Compactor::compact_weight`]
    /// returns it; it stands for no arc.
    WeightRun {
        /// The weight.
        weight: W,
        /// The repeat count.
        count: u32,
    },
}

/// Huffman coding compactor for FSTs with skewed label distributions
///
/// `HuffmanCompactor` builds frequency tables for labels and uses Huffman
/// encoding to assign shorter codes to more frequent labels.
///
/// # Compression Approach
///
/// - Analyzes label frequencies during construction
/// - Assigns variable-length codes (shorter for frequent labels)
/// - Can achieve excellent compression for skewed distributions
///
/// # Best Use Cases
///
/// - Natural language FSTs (frequent letters/phonemes)
/// - FSTs with highly skewed label usage
/// - Large vocabulary FSTs with Zipfian distribution
///
/// # References
///
/// \[1\] Huffman, D. A. 1952. A method for the construction of
///     minimum-redundancy codes. *Proceedings of the IRE* 40, 9, 1098–1101.
///     <https://doi.org/10.1109/JRPROC.1952.273898>
#[derive(Clone, Debug)]
pub struct HuffmanCompactor<W: Semiring> {
    /// Frequency table for input labels
    ilabel_frequencies: HashMap<u32, u32>,
    /// Frequency table for output labels
    olabel_frequencies: HashMap<u32, u32>,
    /// Huffman code (bits, length) of each input label
    ilabel_codes: HashMap<u32, (u64, u8)>,
    /// Huffman code (bits, length) of each output label
    olabel_codes: HashMap<u32, (u64, u8)>,
    /// input label of each code
    ilabel_decode: HashMap<(u64, u8), u32>,
    /// output label of each code
    olabel_decode: HashMap<(u64, u8), u32>,
    _phantom: PhantomData<W>,
}

impl<W: Semiring> Default for HuffmanCompactor<W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<W: Semiring> HuffmanCompactor<W> {
    /// Create a new HuffmanCompactor with default settings
    pub fn new() -> Self {
        Self {
            ilabel_frequencies: HashMap::new(),
            olabel_frequencies: HashMap::new(),
            ilabel_codes: HashMap::new(),
            olabel_codes: HashMap::new(),
            ilabel_decode: HashMap::new(),
            olabel_decode: HashMap::new(),
            _phantom: PhantomData,
        }
    }

    /// Build Huffman tables from FST analysis
    pub fn analyze_fst<F: Fst<W>>(&mut self, fst: &F) {
        // Collect label frequencies
        for state in fst.states() {
            for arc in fst.arcs(state) {
                *self.ilabel_frequencies.entry(arc.ilabel).or_insert(0) += 1;
                *self.olabel_frequencies.entry(arc.olabel).or_insert(0) += 1;
            }
        }

        self.rebuild_codes();
    }

    /// Builds the codes and decoding tables from the frequency tables.
    fn rebuild_codes(&mut self) {
        self.ilabel_codes = build_huffman_codes(&self.ilabel_frequencies);
        self.olabel_codes = build_huffman_codes(&self.olabel_frequencies);
        self.ilabel_decode = self.ilabel_codes.iter().map(|(l, c)| (*c, *l)).collect();
        self.olabel_decode = self.olabel_codes.iter().map(|(l, c)| (*c, *l)).collect();
    }

    /// Returns the Huffman code of input label `label` as `(bits, length)`,
    /// the code's bits in the low `length` bits, most significant first;
    /// `None` for a label [`analyze_fst`](Self::analyze_fst) has not seen.
    pub fn ilabel_code(&self, label: u32) -> Option<(u64, u8)> {
        self.ilabel_codes.get(&label).copied()
    }

    /// Returns the Huffman code of output label `label`, as
    /// [`ilabel_code`](Self::ilabel_code) does for input labels.
    pub fn olabel_code(&self, label: u32) -> Option<(u64, u8)> {
        self.olabel_codes.get(&label).copied()
    }

    fn encode_label(codes: &HashMap<u32, (u64, u8)>, label: u32) -> LabelCode {
        match codes.get(&label) {
            Some(&(bits, len)) => LabelCode::Huffman { bits, len },
            None => LabelCode::Raw(label),
        }
    }

    fn decode_label(decode: &HashMap<(u64, u8), u32>, code: &LabelCode) -> u32 {
        match code {
            LabelCode::Huffman { bits, len } => *decode
                .get(&(*bits, *len))
                .expect("a Huffman code made by this compactor"),
            LabelCode::Raw(label) => *label,
        }
    }
}

impl<W: Semiring> Compactor<W> for HuffmanCompactor<W> {
    type Element = HuffmanElement<W>;

    fn compact(&self, arc: &Arc<W>) -> Self::Element {
        HuffmanElement {
            encoded_ilabel: Self::encode_label(&self.ilabel_codes, arc.ilabel),
            encoded_olabel: Self::encode_label(&self.olabel_codes, arc.olabel),
            weight: arc.weight.clone(),
            nextstate: arc.nextstate,
        }
    }

    fn expand(&self, element: &Self::Element) -> Arc<W> {
        Arc::new(
            Self::decode_label(&self.ilabel_decode, &element.encoded_ilabel),
            Self::decode_label(&self.olabel_decode, &element.encoded_olabel),
            element.weight.clone(),
            element.nextstate,
        )
    }

    fn compact_weight(&self, weight: &W) -> Self::Element {
        HuffmanElement {
            encoded_ilabel: LabelCode::Raw(0),
            encoded_olabel: LabelCode::Raw(0),
            weight: weight.clone(),
            nextstate: 0,
        }
    }

    fn expand_weight(&self, element: &Self::Element) -> W {
        element.weight.clone()
    }

    /// Returns `true`: the labels are stored as a bit string in the packed
    /// bytes.
    fn packs(&self) -> bool {
        true
    }

    /// Appends the labels as one bit string, most significant bit first:
    /// a flag bit per label (1: coded), then each label's Huffman code, or
    /// its 32 bits for a label without a code; the string is padded with
    /// zeros to a whole byte, and the target follows as an LEB128 integer.
    /// The weight goes to `weights`.
    fn pack(&self, element: &Self::Element, bytes: &mut Vec<u8>, weights: &mut Vec<W>) {
        let mut bits = BitWriter::new(bytes);
        let coded = |c: &LabelCode| matches!(c, LabelCode::Huffman { .. });
        bits.push(u64::from(coded(&element.encoded_ilabel)), 1);
        bits.push(u64::from(coded(&element.encoded_olabel)), 1);
        for c in [&element.encoded_ilabel, &element.encoded_olabel] {
            match c {
                LabelCode::Huffman { bits: b, len } => bits.push(*b, *len),
                LabelCode::Raw(label) => bits.push(u64::from(*label), 32),
            }
        }
        push_varint(bytes, element.nextstate);
        weights.push(element.weight.clone());
    }

    fn unpack(&self, bytes: &[u8], weights: &[W]) -> Option<(Self::Element, usize, usize)> {
        let mut bits = BitReader::new(bytes);
        let (ic, oc) = (bits.read(1)? == 1, bits.read(1)? == 1);
        let mut label = |coded: bool, decode: &HashMap<(u64, u8), u32>| -> Option<LabelCode> {
            if !coded {
                return Some(LabelCode::Raw(u32::try_from(bits.read(32)?).ok()?));
            }
            // prefix-free codes: read until the bits read are a code
            let (mut code, mut len) = (0u64, 0u8);
            while len < 64 {
                code = (code << 1) | bits.read(1)?;
                len += 1;
                if decode.contains_key(&(code, len)) {
                    return Some(LabelCode::Huffman { bits: code, len });
                }
            }
            None
        };
        let encoded_ilabel = label(ic, &self.ilabel_decode)?;
        let encoded_olabel = label(oc, &self.olabel_decode)?;
        let n = bits.bytes_used();
        let (nextstate, m) = read_varint(&bytes[n..])?;
        Some((
            HuffmanElement {
                encoded_ilabel,
                encoded_olabel,
                weight: weights.first()?.clone(),
                nextstate,
            },
            n + m,
            1,
        ))
    }
}

/// Appends bit strings to a byte vector, most significant bit first.
struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    /// bits of the last byte in use (0 when a new byte starts)
    used: u8,
}

impl<'a> BitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out, used: 0 }
    }

    /// Appends the low `len` bits of `value`, most significant first.
    fn push(&mut self, value: u64, len: u8) {
        for i in (0..len).rev() {
            if self.used == 0 {
                self.out.push(0);
            }
            let bit = ((value >> i) & 1) as u8;
            let last = self.out.last_mut().expect("a byte was pushed");
            *last |= bit << (7 - self.used);
            self.used = (self.used + 1) % 8;
        }
    }
}

/// Reads bit strings written by [`BitWriter`].
struct BitReader<'a> {
    bytes: &'a [u8],
    /// bits read so far
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    /// Reads `len` bits (at most 64) as the low bits of a value; `None`
    /// past the end of the bytes.
    fn read(&mut self, len: u8) -> Option<u64> {
        let mut v = 0u64;
        for _ in 0..len {
            let byte = *self.bytes.get(self.pos / 8)?;
            v = (v << 1) | u64::from((byte >> (7 - self.pos % 8)) & 1);
            self.pos += 1;
        }
        Some(v)
    }

    /// Returns the whole bytes the bits read so far occupy.
    fn bytes_used(&self) -> usize {
        self.pos.div_ceil(8)
    }
}

/// A stored element of [`HuffmanCompactor`]: the labels as Huffman codes
/// (or as themselves for labels without a code), the weight and the target
/// state. [`CompactFst`] stores it packed (see [`Compactor::pack`] of
/// [`HuffmanCompactor`]).
#[derive(Debug, Clone, PartialEq)]
pub struct HuffmanElement<W: Semiring> {
    encoded_ilabel: LabelCode,
    encoded_olabel: LabelCode,
    weight: W,
    nextstate: StateId,
}

/// A label as a Huffman code, or as itself for a label without a code.
#[derive(Debug, Clone, PartialEq, Eq)]
enum LabelCode {
    Huffman { bits: u64, len: u8 },
    Raw(u32),
}

/// Compactor that stores repeated runs of arcs as references to their
/// earlier occurrence (LZ77 over a state's arcs, as LZ4 does over bytes).
///
/// Within one state's arc list, [`compact_arcs`](Compactor::compact_arcs)
/// parses greedily from the left: at arc `i` it finds the longest earlier
/// run `arcs[j..j + len] == arcs[i..i + len]` that starts at most
/// `dictionary_size` arcs back (the run may overlap position `i`, as in
/// LZ77, so a block repeated many times becomes one reference; on equal
/// lengths the nearest start wins) and stores it as
/// [`LZ4Element::Reference`] `{ offset: i - j, length: len }` when `len` is
/// at least `min_match_length`; otherwise the arc is an
/// [`LZ4Element::Literal`]. Decoding copies each referenced arc from
/// `offset` positions before it. The encoding is lossless.
/// [`MutableFst::add_arc`] appends a literal; references form when a
/// state's storage is built ([`CompactFst::from_fst`],
/// [`CompactFst::force_recompress`]).
///
/// # Complexity
///
/// Compression of a state with `k` arcs: $`O(k \cdot d \cdot m)`$ for
/// dictionary size `d` and match length `m`; decoding: $`O(k)`$.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, LZ4Compactor, LZ4Element};
///
/// let mut f = VectorFst::<TropicalWeight>::new();
/// let q = f.add_state();
/// f.set_start(q);
/// for _ in 0..4 {
///     f.add_arc(q, Arc::new(1, 1, TropicalWeight::one(), q));
///     f.add_arc(q, Arc::new(2, 2, TropicalWeight::one(), q));
/// }
/// let c = CompactFst::<_, LZ4Compactor<_>>::from_fst(&f);
/// // two literals, then one reference repeating them three more times
/// assert_eq!(c.num_elements(), 3);
/// assert!(matches!(c.state_elements(q)[2], LZ4Element::Reference { offset: 2, length: 6 }));
/// assert_eq!(c.arcs(q).collect::<Vec<_>>(), f.arcs(q).collect::<Vec<_>>());
/// ```
///
/// # References
///
/// \[1\] Ziv, J. and Lempel, A. 1977. A universal algorithm for sequential
///     data compression. *IEEE Transactions on Information Theory* 23, 3,
///     337–343. <https://doi.org/10.1109/TIT.1977.1055714>
#[derive(Clone, Debug)]
pub struct LZ4Compactor<W: Semiring> {
    /// How far back, in arcs, a reference may start.
    dictionary_size: usize,
    /// The shortest run stored as a reference (at least 1).
    min_match_length: usize,
    _phantom: PhantomData<W>,
}

impl<W: Semiring> Default for LZ4Compactor<W> {
    /// Returns a compactor with a window of 1,024 arcs and runs of at least
    /// 4 arcs.
    fn default() -> Self {
        Self::new(1024, 4)
    }
}

impl<W: Semiring> LZ4Compactor<W> {
    /// Returns a compactor whose references start at most
    /// `dictionary_size` arcs back and cover at least `min_match_length`
    /// arcs (a value of 0 is taken as 1).
    pub fn new(dictionary_size: usize, min_match_length: usize) -> Self {
        Self {
            dictionary_size,
            min_match_length: min_match_length.max(1),
            _phantom: PhantomData,
        }
    }

    /// Returns how far back, in arcs, a reference may start.
    pub fn dictionary_size(&self) -> usize {
        self.dictionary_size
    }

    /// Returns the shortest run stored as a reference.
    pub fn min_match_length(&self) -> usize {
        self.min_match_length
    }
}

impl<W: Semiring> Compactor<W> for LZ4Compactor<W> {
    type Element = LZ4Element<W>;

    fn compact(&self, arc: &Arc<W>) -> Self::Element {
        LZ4Element::Literal(arc.clone())
    }

    /// Returns the arc of a literal.
    ///
    /// # Panics
    ///
    /// Panics for a reference, which only
    /// [`expand_nth_after`](Compactor::expand_nth_after) can decode, and for
    /// a weight literal.
    fn expand(&self, element: &Self::Element) -> Arc<W> {
        match element {
            LZ4Element::Literal(arc) => arc.clone(),
            LZ4Element::Reference { .. } => {
                panic!("an LZ4 reference decodes only after the arcs it refers to")
            }
            LZ4Element::WeightLiteral(_) => panic!("cannot expand a weight literal as an arc"),
        }
    }

    fn compact_weight(&self, weight: &W) -> Self::Element {
        LZ4Element::WeightLiteral(weight.clone())
    }

    fn expand_weight(&self, element: &Self::Element) -> W {
        match element {
            LZ4Element::Literal(arc) => arc.weight.clone(),
            LZ4Element::WeightLiteral(weight) => weight.clone(),
            LZ4Element::Reference { .. } => {
                panic!("an LZ4 reference decodes only after the arcs it refers to")
            }
        }
    }

    fn arcs_in(&self, element: &Self::Element) -> u32 {
        match element {
            LZ4Element::Reference { length, .. } => *length,
            _ => 1,
        }
    }

    fn expand_nth_after(&self, element: &Self::Element, k: u32, previous: &[Arc<W>]) -> Arc<W> {
        match element {
            LZ4Element::Reference { offset, .. } => {
                previous[previous.len() - *offset as usize].clone()
            }
            _ => self.expand_nth(element, k),
        }
    }

    fn reads_previous_arcs(&self) -> bool {
        true
    }

    fn compact_arcs(&self, arcs: &[Arc<W>], out: &mut Vec<Self::Element>) {
        let mut i = 0;
        while i < arcs.len() {
            let (mut best, mut best_j) = (0, 0);
            for j in i.saturating_sub(self.dictionary_size)..i {
                let mut l = 0;
                while i + l < arcs.len() && arcs[j + l] == arcs[i + l] {
                    l += 1;
                }
                // on equal lengths the later (nearer) start wins
                if l >= best {
                    best = l;
                    best_j = j;
                }
            }
            if best >= self.min_match_length {
                out.push(LZ4Element::Reference {
                    offset: (i - best_j) as u32,
                    length: best as u32,
                });
                i += best;
            } else {
                out.push(LZ4Element::Literal(arcs[i].clone()));
                i += 1;
            }
        }
    }
}

/// A stored element of [`LZ4Compactor`].
#[derive(Debug, Clone, PartialEq)]
pub enum LZ4Element<W: Semiring> {
    /// One arc, stored as it is.
    Literal(Arc<W>),
    /// `length` arcs, each equal to the arc `offset` positions before it in
    /// the same state (so a reference may repeat arcs it produces itself).
    Reference {
        /// Distance back, in arcs, to the first copied arc (at least 1).
        offset: u32,
        /// Number of arcs the reference stands for.
        length: u32,
    },
    /// A weight stored as it is (final weights).
    WeightLiteral(W),
}

/// Compactor that encodes each arc relative to the arcs before it in its
/// state, choosing per arc among an absolute, a delta and a predicted-run
/// encoding.
///
/// The context of arc `i` is the `context_size` arcs before it in its
/// state. [`compact_arcs`](Compactor::compact_arcs) stores, from the left:
///
/// - [`ContextData::RunLength`] `{ count }` when the arc and the `count - 1`
///   arcs after it each repeat the step (differences of input label, output
///   label and target, with an equal weight) between the two arcs before it:
///   the context predicts them;
/// - otherwise [`ContextData::Delta`] `{ back, deltas, weight }`, the
///   differences from the context arc `back` positions back that give the
///   smallest encoding, with `weight` `None` when the weight equals that
///   arc's, when every difference fits an `i16` and the delta's size is at
///   most `1 - adaptation_threshold` times the absolute encoding's size;
/// - otherwise [`ContextData::VarInt`], the arc's fields as
///   variable-length integers and its weight.
///
/// Sizes are counted in bytes: one per varint byte, two per difference, one
/// for `back`, and the weight's size when a weight is stored. Every
/// encoding is lossless; [`MutableFst::add_arc`] appends an absolute
/// element and the context encodings form when a state's storage is built
/// ([`CompactFst::from_fst`], [`CompactFst::force_recompress`]).
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, ContextCompactor, ContextData};
///
/// let mut f = VectorFst::<TropicalWeight>::new();
/// for _ in 0..11 {
///     f.add_state();
/// }
/// f.set_start(0);
/// for k in 0..10 {
///     f.add_arc(0, Arc::new(1 + k, 1 + k, TropicalWeight::one(), 1 + k));
/// }
/// let c = CompactFst::<_, ContextCompactor<_>>::from_fst(&f);
/// // absolute, delta from the first arc, then a run predicted by their step
/// let e = c.state_elements(0);
/// assert_eq!(e.len(), 3);
/// assert!(matches!(e[2].data(), ContextData::RunLength { count: 8 }));
/// assert_eq!(c.arcs(0).collect::<Vec<_>>(), f.arcs(0).collect::<Vec<_>>());
/// ```
#[derive(Clone, Debug)]
pub struct ContextCompactor<W: Semiring> {
    /// How many arcs before an arc a delta may refer to (at least 1).
    context_size: usize,
    /// The fraction of the absolute size a delta must save to be chosen.
    adaptation_threshold: f32,
    _phantom: PhantomData<W>,
}

impl<W: Semiring> Default for ContextCompactor<W> {
    /// Returns a compactor with a context of 4 arcs and threshold 0.2.
    fn default() -> Self {
        Self::new(4, 0.2)
    }
}

impl<W: Semiring> ContextCompactor<W> {
    /// Returns a compactor whose deltas refer to one of the `context_size`
    /// arcs before an arc (0 is taken as 1) and are chosen when they save at
    /// least the fraction `adaptation_threshold` of the absolute size
    /// (clamped to `[0, 1]`; NaN is taken as 0).
    pub fn new(context_size: usize, adaptation_threshold: f32) -> Self {
        let t = if adaptation_threshold.is_nan() {
            0.0
        } else {
            adaptation_threshold.clamp(0.0, 1.0)
        };
        Self {
            context_size: context_size.clamp(1, 255),
            adaptation_threshold: t,
            _phantom: PhantomData,
        }
    }

    /// Returns how many arcs back a delta may refer to.
    pub fn context_size(&self) -> usize {
        self.context_size
    }

    /// Returns the fraction of the absolute size a delta must save.
    pub fn adaptation_threshold(&self) -> f32 {
        self.adaptation_threshold
    }

    /// The packed size of `arc` as an absolute element: the header byte,
    /// three variable-length integers and the weight.
    fn varint_size(arc: &Arc<W>) -> usize {
        1 + varint_len(arc.ilabel)
            + varint_len(arc.olabel)
            + varint_len(arc.nextstate)
            + std::mem::size_of::<W>()
    }

    /// The packed size of a delta element: the header byte, the distance
    /// back and the three differences as variable-length integers, and the
    /// weight when it is stored.
    fn delta_size(back: usize, deltas: [i16; 3], weight: bool) -> usize {
        1 + varint_len(back as u32)
            + deltas.iter().map(|d| varint_len(zigzag(*d))).sum::<usize>()
            + if weight { std::mem::size_of::<W>() } else { 0 }
    }

    fn step(a: &Arc<W>, b: &Arc<W>) -> Option<[i16; 3]> {
        let d = |x: u32, y: u32| i16::try_from(i64::from(y) - i64::from(x)).ok();
        Some([
            d(a.ilabel, b.ilabel)?,
            d(a.olabel, b.olabel)?,
            d(a.nextstate, b.nextstate)?,
        ])
    }

    fn apply(a: &Arc<W>, d: [i16; 3], weight: W) -> Arc<W> {
        let f = |x: u32, d: i16| (i64::from(x) + i64::from(d)) as u32;
        Arc::new(
            f(a.ilabel, d[0]),
            f(a.olabel, d[1]),
            weight,
            f(a.nextstate, d[2]),
        )
    }

    /// The mode the context selects for `arcs[i]` given the earlier arcs.
    fn encode_one(&self, arcs: &[Arc<W>], i: usize) -> ContextElement<W> {
        let arc = &arcs[i];
        let absolute = Self::varint_size(arc) as f64;
        let mut best: Option<(usize, ContextData<W>)> = None;
        for back in 1..=self.context_size.min(i) {
            let base = &arcs[i - back];
            if let Some(deltas) = Self::step(base, arc) {
                let weight = (base.weight != arc.weight).then(|| arc.weight.clone());
                let size = Self::delta_size(back, deltas, weight.is_some());
                if best.as_ref().is_none_or(|(s, _)| size < *s) {
                    best = Some((
                        size,
                        ContextData::Delta {
                            back: back as u8,
                            deltas,
                            weight,
                        },
                    ));
                }
            }
        }
        match best {
            Some((size, data))
                if size as f64 <= (1.0 - f64::from(self.adaptation_threshold)) * absolute =>
            {
                ContextElement {
                    mode: CompressionMode::Delta,
                    data,
                }
            }
            _ => self.compact(arc),
        }
    }
}

impl<W: Semiring> Compactor<W> for ContextCompactor<W> {
    type Element = ContextElement<W>;

    fn compact(&self, arc: &Arc<W>) -> Self::Element {
        ContextElement {
            mode: CompressionMode::VarInt,
            data: ContextData::VarInt {
                ilabel: arc.ilabel,
                olabel: arc.olabel,
                weight: arc.weight.clone(),
                nextstate: arc.nextstate,
            },
        }
    }

    /// Returns the arc of an absolute element.
    ///
    /// # Panics
    ///
    /// Panics for a delta or a run, which only
    /// [`expand_nth_after`](Compactor::expand_nth_after) can decode.
    fn expand(&self, element: &Self::Element) -> Arc<W> {
        match &element.data {
            ContextData::VarInt {
                ilabel,
                olabel,
                weight,
                nextstate,
            } => Arc::new(*ilabel, *olabel, weight.clone(), *nextstate),
            _ => panic!("a context delta or run decodes only after the arcs it refers to"),
        }
    }

    fn compact_weight(&self, weight: &W) -> Self::Element {
        self.compact(&Arc::new(0, 0, weight.clone(), 0))
    }

    /// Returns the weight of an absolute element.
    ///
    /// # Panics
    ///
    /// Panics for a delta or a run.
    fn expand_weight(&self, element: &Self::Element) -> W {
        match &element.data {
            ContextData::VarInt { weight, .. } => weight.clone(),
            _ => panic!("a context delta or run decodes only after the arcs it refers to"),
        }
    }

    fn arcs_in(&self, element: &Self::Element) -> u32 {
        match &element.data {
            ContextData::RunLength { count } => *count,
            _ => 1,
        }
    }

    fn expand_nth_after(&self, element: &Self::Element, k: u32, previous: &[Arc<W>]) -> Arc<W> {
        let n = previous.len();
        match &element.data {
            ContextData::VarInt { .. } => self.expand(element),
            ContextData::Delta {
                back,
                deltas,
                weight,
            } => {
                let base = &previous[n - *back as usize];
                let w = weight.clone().unwrap_or_else(|| base.weight.clone());
                Self::apply(base, *deltas, w)
            }
            ContextData::RunLength { .. } => {
                let _ = k;
                let (a, b) = (&previous[n - 2], &previous[n - 1]);
                let step = Self::step(a, b).expect("a predicted run follows a step that fits");
                Self::apply(b, step, b.weight.clone())
            }
        }
    }

    fn reads_previous_arcs(&self) -> bool {
        true
    }

    /// Returns `true`: elements are stored as a header byte, variable-length
    /// integers and the weights they hold.
    fn packs(&self) -> bool {
        true
    }

    /// Appends a header byte (the mode in the low two bits: 0 absolute,
    /// 1 delta, 2 run; bit 2 set when a delta stores its weight), then for
    /// an absolute arc its labels and target as LEB128 integers and its
    /// weight; for a delta the distance back and the three differences in
    /// zigzag form as LEB128 integers, and the weight when stored; for a
    /// run its count as an LEB128 integer.
    fn pack(&self, element: &Self::Element, bytes: &mut Vec<u8>, weights: &mut Vec<W>) {
        match &element.data {
            ContextData::VarInt {
                ilabel,
                olabel,
                weight,
                nextstate,
            } => {
                bytes.push(0);
                push_varint(bytes, *ilabel);
                push_varint(bytes, *olabel);
                push_varint(bytes, *nextstate);
                weights.push(weight.clone());
            }
            ContextData::Delta {
                back,
                deltas,
                weight,
            } => {
                bytes.push(1 | if weight.is_some() { 4 } else { 0 });
                push_varint(bytes, u32::from(*back));
                for d in deltas {
                    push_varint(bytes, zigzag(*d));
                }
                weights.extend(weight.iter().cloned());
            }
            ContextData::RunLength { count } => {
                bytes.push(2);
                push_varint(bytes, *count);
            }
        }
    }

    fn unpack(&self, bytes: &[u8], weights: &[W]) -> Option<(Self::Element, usize, usize)> {
        let header = *bytes.first()?;
        let mut n = 1;
        let mut next = || -> Option<u32> {
            let (v, k) = read_varint(&bytes[n..])?;
            n += k;
            Some(v)
        };
        let (mode, data, nw) = match header {
            0 => {
                let (ilabel, olabel, nextstate) = (next()?, next()?, next()?);
                let weight = weights.first()?.clone();
                (
                    CompressionMode::VarInt,
                    ContextData::VarInt {
                        ilabel,
                        olabel,
                        weight,
                        nextstate,
                    },
                    1,
                )
            }
            1 | 5 => {
                let back = u8::try_from(next()?).ok()?;
                let deltas = [unzigzag(next()?)?, unzigzag(next()?)?, unzigzag(next()?)?];
                let weight = if header == 5 {
                    Some(weights.first()?.clone())
                } else {
                    None
                };
                let nw = usize::from(weight.is_some());
                (
                    CompressionMode::Delta,
                    ContextData::Delta {
                        back,
                        deltas,
                        weight,
                    },
                    nw,
                )
            }
            2 => (
                CompressionMode::RunLength,
                ContextData::RunLength { count: next()? },
                0,
            ),
            _ => return None,
        };
        Some((ContextElement { mode, data }, n, nw))
    }

    fn compact_arcs(&self, arcs: &[Arc<W>], out: &mut Vec<Self::Element>) {
        let mut i = 0;
        while i < arcs.len() {
            // a run predicted by the step between the two arcs before i
            if i >= 2 {
                if let Some(step) = Self::step(&arcs[i - 2], &arcs[i - 1]) {
                    let mut count = 0;
                    while i + count < arcs.len() {
                        let prev = &arcs[i + count - 1];
                        let next = &arcs[i + count];
                        if next.weight == prev.weight && Self::step(prev, next) == Some(step) {
                            count += 1;
                        } else {
                            break;
                        }
                    }
                    if count > 0 && arcs[i - 1].weight == arcs[i - 2].weight {
                        out.push(ContextElement {
                            mode: CompressionMode::RunLength,
                            data: ContextData::RunLength {
                                count: count as u32,
                            },
                        });
                        i += count;
                        continue;
                    }
                }
            }
            out.push(self.encode_one(arcs, i));
            i += 1;
        }
    }
}

/// A stored element of [`ContextCompactor`]: the mode the context selected
/// and the data in that mode.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextElement<W: Semiring> {
    mode: CompressionMode,
    data: ContextData<W>,
}

impl<W: Semiring> ContextElement<W> {
    /// Returns the mode the context selected for this element.
    pub fn mode(&self) -> &CompressionMode {
        &self.mode
    }

    /// Returns the element's data.
    pub fn data(&self) -> &ContextData<W> {
        &self.data
    }
}

/// An encoding mode of [`ContextCompactor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompressionMode {
    /// Absolute fields as variable-length integers.
    VarInt,
    /// Differences from an earlier arc of the state.
    Delta,
    /// Arcs predicted by the step between the two arcs before them.
    RunLength,
    /// Huffman codes ([`HuffmanCompactor`]); [`ContextCompactor`] does not
    /// select it.
    Huffman,
}

/// The data of a [`ContextElement`].
#[derive(Debug, Clone, PartialEq)]
pub enum ContextData<W: Semiring> {
    /// One arc with absolute fields, packed as variable-length integers.
    VarInt {
        /// Input label.
        ilabel: u32,
        /// Output label.
        olabel: u32,
        /// The arc's weight.
        weight: W,
        /// Target state.
        nextstate: u32,
    },
    /// One arc as differences from the arc `back` positions before it.
    Delta {
        /// Distance back to the base arc (1 to the context size).
        back: u8,
        /// Differences of input label, output label and target.
        deltas: [i16; 3],
        /// The weight when it differs from the base arc's.
        weight: Option<W>,
    },
    /// `count` arcs, each the previous arc plus the step between the two
    /// arcs before the run, with the previous arc's weight.
    RunLength {
        /// Number of arcs the element stands for.
        count: u32,
    },
}

/// Returns a Huffman code (see [`HuffmanCompactor`]) for the symbols of `frequencies`:
/// the two least frequent subtrees are merged until one tree is left (ties
/// broken by the smaller symbol, so the code is deterministic), and each
/// symbol's code is its path from the root, 0 for the first child. A single
/// symbol gets the one-bit code 0. A code of length `d` needs a total
/// frequency of at least the Fibonacci number `F(d + 2)`, so codes fit the
/// 64 bits they are stored in while fewer than `F(66)`, about `2.8e13`,
/// labels are counted (asserted).
fn build_huffman_codes(frequencies: &HashMap<u32, u32>) -> HashMap<u32, (u64, u8)> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut symbols: Vec<(u32, u32)> = frequencies.iter().map(|(&l, &n)| (l, n)).collect();
    symbols.sort_unstable();
    let mut codes = HashMap::new();
    match symbols.len() {
        0 => return codes,
        1 => {
            codes.insert(symbols[0].0, (0, 1));
            return codes;
        }
        _ => {}
    }
    // nodes: leaves first, then merged nodes with their two children
    let mut children: Vec<Option<(usize, usize)>> = vec![None; symbols.len()];
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = symbols
        .iter()
        .enumerate()
        .map(|(i, &(_, n))| Reverse((u64::from(n), i)))
        .collect();
    while heap.len() > 1 {
        let Reverse((a, i)) = heap.pop().expect("two nodes");
        let Reverse((b, j)) = heap.pop().expect("two nodes");
        children.push(Some((i, j)));
        heap.push(Reverse((a + b, children.len() - 1)));
    }
    let mut stack = vec![(children.len() - 1, 0u64, 0u8)];
    while let Some((node, bits, len)) = stack.pop() {
        match children[node] {
            Some((l, r)) => {
                assert!(len < 63, "a Huffman code longer than 63 bits");
                stack.push((l, bits << 1, len + 1));
                stack.push((r, (bits << 1) | 1, len + 1));
            }
            None => {
                codes.insert(symbols[node].0, (bits, len));
            }
        }
    }
    codes
}

impl<W: Semiring, C: Compactor<W> + Default> Default for CompactFst<W, C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<W: Semiring, C: Compactor<W>> CompactFst<W, C> {
    /// Create a new empty compact FST
    ///
    /// Initializes an empty `CompactFst` with the default compactor strategy.
    /// The FST will use the compactor to compress arcs and weights as they
    /// are added to the structure.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::{CompactFst, DefaultCompactor};
    ///
    /// // Create an empty compact FST with default compression
    /// let fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
    ///
    /// // FST is initially empty
    /// assert_eq!(fst.num_states(), 0);
    /// assert!(fst.start().is_none());
    /// ```
    ///
    /// # Performance
    ///
    /// This operation is O(1) and allocates minimal memory for the initial
    /// empty state and data vectors.
    pub fn new() -> Self
    where
        C: Default,
    {
        Self::with_compactor(C::default())
    }

    /// Create a new compact FST with a specific compactor configuration
    ///
    /// This constructor allows specification of the compactor strategy to use.
    /// Note that the compactor parameter is used only for type specification
    /// since the current Compactor trait is stateless.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::{CompactFst, BitPackCompactor, QuantizedCompactor, QuantizationMode};
    ///
    /// // Create with bit-packing compactor
    /// let bit_packed = CompactFst::with_compactor(BitPackCompactor::<TropicalWeight>::new(8, 8, 16));
    ///
    /// // Create with quantized compactor
    /// let quantized = CompactFst::with_compactor(
    ///     QuantizedCompactor::<TropicalWeight>::new(
    ///         QuantizationMode::Linear { min: 0.0, max: 100.0 },
    ///         256
    ///     )
    /// );
    /// ```
    pub fn with_compactor(compactor: C) -> Self {
        Self {
            states: Vec::new(),
            data: Vec::new(),
            bytes: Vec::new(),
            weights: Vec::new(),
            element_count: 0,
            final_weights: Vec::new(),
            start: None,
            properties: FstProperties::default(),
            compactor,
            cache: ArcCache::default(),
            symbols: [None, None],
            spill: None,
            limits: Limits::default(),
            _phantom: PhantomData,
        }
    }

    /// Convert a VectorFst to a CompactFst with compression
    ///
    /// Creates a new CompactFst by compressing all arcs and weights from the source FST.
    /// This is the primary way to create a compressed FST from existing data.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::{CompactFst, DefaultCompactor};
    ///
    /// // Create a VectorFst
    /// let mut vector_fst = VectorFst::<TropicalWeight>::new();
    /// let s0 = vector_fst.add_state();
    /// let s1 = vector_fst.add_state();
    /// vector_fst.set_start(s0);
    /// vector_fst.set_final(s1, TropicalWeight::one());
    /// vector_fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
    ///
    /// // Convert to CompactFst
    /// let compact_fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::from_fst(&vector_fst);
    ///
    /// // Verify same structure
    /// assert_eq!(compact_fst.num_states(), vector_fst.num_states());
    /// assert_eq!(compact_fst.start(), vector_fst.start());
    /// ```
    ///
    /// # Performance
    ///
    /// - **Time Complexity:** O(V + E) where V = states, E = arcs
    /// - **Space Complexity:** O(V + E) for compressed storage
    /// - **Compression Ratio:** Depends on compactor strategy and data characteristics
    pub fn from_fst<F: Fst<W>>(fst: &F) -> Self
    where
        C: Default,
    {
        let mut compact_fst = Self::new();

        // Add all states
        for _ in 0..fst.num_states() {
            compact_fst.add_state();
        }

        // Set start state
        compact_fst.start = fst.start();
        compact_fst.symbols = [fst.input_symbols().cloned(), fst.output_symbols().cloned()];

        // Copy final weights
        for state_idx in 0..fst.num_states() {
            let state = state_idx as StateId;
            if let Some(weight) = fst.final_weight(state) {
                compact_fst.set_final_weight(state, Some(weight.clone()));
            }
        }

        // compress and store each state's arcs
        let mut arcs = Vec::new();
        let mut store = Store::default();
        for state_idx in 0..fst.num_states() {
            arcs.clear();
            arcs.extend(fst.arcs(state_idx as StateId));
            let mut elements = Vec::new();
            compact_fst.compactor.compact_arcs(&arcs, &mut elements);
            let st = &mut compact_fst.states[state_idx];
            store.push_state(&compact_fst.compactor, st, &elements);
            st.num_arcs = arcs.len() as u32;
        }
        compact_fst.install(store);

        compact_fst
    }

    /// Helper method to set a final weight for a state
    ///
    /// This is primarily for testing and prototype purposes since CompactFst
    /// doesn't currently implement MutableFst. In a full implementation,
    /// final weights would be set during the compression process.
    pub fn set_final_weight(&mut self, state: StateId, weight: Option<W>) {
        let state_idx = state as usize;
        // Ensure final_weights vector is large enough
        if self.final_weights.len() <= state_idx {
            self.final_weights.resize(state_idx + 1, None);
        }
        self.final_weights[state_idx] = weight;
    }

    /// Adds a state without arcs and returns its id (the same as
    /// [`MutableFst::add_state`]).
    pub fn add_state(&mut self) -> StateId {
        <Self as MutableFst<W>>::add_state(self)
    }

    /// Returns the compactor that stores the machine's arcs.
    pub fn compactor(&self) -> &C {
        &self.compactor
    }

    /// Returns the number of stored elements: one per arc for compactors that
    /// store arcs one by one, one per run for [`RunLengthCompactor`].
    pub fn num_elements(&self) -> usize {
        self.element_count
    }

    /// Returns the stored elements of `state`'s arcs, in order.
    ///
    /// Expanding them in order, each through
    /// [`Compactor::expand_nth_after`] with the arcs before it, gives the
    /// state's arcs.
    ///
    /// For a compactor that packs ([`Compactor::packs`]) the elements are
    /// unpacked from the state's bytes and weights, so the result is owned;
    /// otherwise it borrows the stored elements.
    ///
    /// # Panics
    ///
    /// Panics if `state` is not a state of the machine.
    pub fn state_elements(&self, state: StateId) -> std::borrow::Cow<'_, [C::Element]> {
        self.elements(state as usize)
    }

    /// Returns the bytes the compressed storage takes: the inline size of
    /// every element, state record and final weight, plus the heap bytes
    /// the compactor reports for each element ([`Compactor::heap_bytes`]);
    /// for a compactor that packs, the packed bytes and the inline size of
    /// the packed weights in place of the elements. The arc cache is not
    /// counted.
    pub fn storage_bytes(&self) -> usize {
        std::mem::size_of_val(&*self.data)
            + self.bytes.len()
            + std::mem::size_of_val(&*self.weights)
            + std::mem::size_of_val(&*self.states)
            + std::mem::size_of_val(&*self.final_weights)
            + self
                .data
                .iter()
                .map(|e| self.compactor.heap_bytes(e))
                .sum::<usize>()
    }

    /// Returns the end of `state`'s packed bytes and weights: where the
    /// next state's begin, or the ends of the arrays for the last state.
    fn packed_end(&self, state: usize) -> (usize, usize) {
        match self.states.get(state + 1) {
            Some(next) => (next.arcs_start as usize, next.weights_start as usize),
            None => (self.bytes.len(), self.weights.len()),
        }
    }

    /// The stored elements of `state`'s arcs.
    fn elements(&self, state: usize) -> std::borrow::Cow<'_, [C::Element]> {
        let s = &self.states[state];
        let start = s.arcs_start as usize;
        if !self.compactor.packs() {
            return std::borrow::Cow::Borrowed(&self.data[start..start + s.num_elements as usize]);
        }
        let (bend, wend) = self.packed_end(state);
        let (mut b, mut w) = (
            &self.bytes[start..bend],
            &self.weights[s.weights_start as usize..wend],
        );
        let mut out = Vec::with_capacity(s.num_elements as usize);
        for _ in 0..s.num_elements {
            let (e, nb, nw) = self
                .compactor
                .unpack(b, w)
                .expect("packed elements written by the same compactor");
            out.push(e);
            b = &b[nb..];
            w = &w[nw..];
        }
        std::borrow::Cow::Owned(out)
    }

    /// Replaces the element storage by `store`, built in state order.
    fn install(&mut self, store: Store<W, C::Element>) {
        self.data = store.data;
        self.bytes = store.bytes;
        self.weights = store.weights;
        self.element_count = store.count;
    }

    /// Rebuilds the element storage in state order, state `q` holding
    /// `elements_of(self, q)` (its arc count unchanged), without spare
    /// capacity.
    fn rebuild(&mut self, mut elements_of: impl FnMut(&Self, usize) -> Vec<C::Element>) {
        let all: Vec<Vec<C::Element>> = (0..self.states.len())
            .map(|q| elements_of(self, q))
            .collect();
        let mut store = Store::default();
        for (st, elements) in self.states.iter_mut().zip(&all) {
            store.push_state(&self.compactor, st, elements);
        }
        store.data.shrink_to_fit();
        store.bytes.shrink_to_fit();
        store.weights.shrink_to_fit();
        self.install(store);
        self.states.shrink_to_fit();
    }

    /// Decodes `state`'s arcs in order.
    fn decode_state(&self, state: usize) -> Vec<Arc<W>> {
        if let Some((sp, (offset, len))) = self
            .spill
            .as_ref()
            .and_then(|sp| sp.spans[state].map(|span| (sp, span)))
        {
            let bytes = sp.file.read(offset, len).unwrap_or_else(|e| {
                panic!(
                    "cannot read external storage {}: {e}",
                    sp.file.path.display()
                )
            });
            return (sp.decode)(&bytes).unwrap_or_else(|e| {
                panic!("corrupt external storage {}: {e}", sp.file.path.display())
            });
        }
        let mut out = Vec::with_capacity(self.states[state].num_arcs as usize);
        for e in self.elements(state).iter() {
            for k in 0..self.compactor.arcs_in(e) {
                let arc = self.compactor.expand_nth_after(e, k, &out);
                out.push(arc);
            }
        }
        out
    }

    /// Replaces `state`'s stored elements by `elements` holding `num_arcs`
    /// arcs, shifting the ranges of the later states.
    fn splice_state(&mut self, state: usize, elements: Vec<C::Element>, num_arcs: usize) {
        self.replace_elements(state, false, elements);
        self.states[state].num_arcs = num_arcs as u32;
    }

    /// Stores `elements` in place of `state`'s elements, or after them when
    /// `append` is set, shifting the ranges of the later states (the ranges
    /// follow the state order, so every later range starts at or after the
    /// end of this one, including empty ranges that start exactly there).
    fn replace_elements(&mut self, state: usize, append: bool, elements: Vec<C::Element>) {
        let st = &self.states[state];
        let old = if append { 0 } else { st.num_elements as usize };
        let new = elements.len();
        let (shift_b, shift_w): (isize, isize) = if self.compactor.packs() {
            let (bend, wend) = self.packed_end(state);
            let (bstart, wstart) = if append {
                (bend, wend)
            } else {
                (st.arcs_start as usize, st.weights_start as usize)
            };
            let (mut b, mut w) = (Vec::new(), Vec::new());
            for e in &elements {
                self.compactor.pack(e, &mut b, &mut w);
            }
            let shift = (
                b.len() as isize - (bend - bstart) as isize,
                w.len() as isize - (wend - wstart) as isize,
            );
            self.bytes.splice(bstart..bend, b);
            self.weights.splice(wstart..wend, w);
            shift
        } else {
            let start = (st.arcs_start + st.num_elements) as usize - old;
            self.data.splice(start..start + old, elements);
            (new as isize - old as isize, 0)
        };
        let st = &mut self.states[state];
        st.num_elements = (st.num_elements as usize - old + new) as u32;
        self.element_count = self.element_count - old + new;
        for later in &mut self.states[state + 1..] {
            later.arcs_start = (later.arcs_start as isize + shift_b) as u32;
            later.weights_start = (later.weights_start as isize + shift_w) as u32;
        }
        self.cache.invalidate(state);
    }
}

/// Element storage under construction, appended state by state.
struct Store<W, E> {
    data: Vec<E>,
    bytes: Vec<u8>,
    weights: Vec<W>,
    count: usize,
}

impl<W, E> Default for Store<W, E> {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            bytes: Vec::new(),
            weights: Vec::new(),
            count: 0,
        }
    }
}

impl<W: Semiring, E> Store<W, E> {
    /// Appends one state's elements, packed when `compactor` packs, and
    /// points the state's record at them.
    fn push_state<C: Compactor<W, Element = E>>(
        &mut self,
        compactor: &C,
        st: &mut CompactState,
        elements: &[E],
    ) where
        E: Clone,
    {
        if compactor.packs() {
            st.arcs_start = self.bytes.len() as u32;
            st.weights_start = self.weights.len() as u32;
            for e in elements {
                compactor.pack(e, &mut self.bytes, &mut self.weights);
            }
        } else {
            st.arcs_start = self.data.len() as u32;
            st.weights_start = 0;
            self.data.extend_from_slice(elements);
        }
        st.num_elements = elements.len() as u32;
        self.count += elements.len();
    }
}

/// High-performance arc iterator for compressed FST data
///
/// Provides iterator access to arcs from a specific state in a `CompactFst`,
/// handling decompression transparently during iteration. The iterator maintains
/// a reference to the compressed data array and performs on-demand expansion
/// of compressed elements into full arc structures.
///
/// # Performance Characteristics
///
/// - **Decompression Overhead:** Each arc access requires decompression
/// - **Memory Access:** Sequential access to compressed data array
/// - **Cache Efficiency:** Good locality when compressed data is smaller
/// - **Allocation:** Zero allocations during iteration (decompression may allocate)
///
/// # Usage
///
/// This iterator is created automatically by `CompactFst::arcs()` and should
/// not be constructed directly. It implements the standard Iterator pattern
/// while handling the compression layer transparently.
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{CompactFst, DefaultCompactor};
///
/// # fn example() {
/// let fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
///
/// // Iteration handles decompression automatically
/// for arc in fst.arcs(0) {
///     println!("Decompressed arc: {} -> {}", arc.ilabel, arc.olabel);
/// }
/// # }
/// ```
#[derive(Debug)]
pub struct CompactArcIterator<'a, W: Semiring, C: Compactor<W>> {
    /// the state's stored elements (unpacked when the compactor packs)
    data: std::borrow::Cow<'a, [C::Element]>,
    /// Reference to the compactor for decompression
    compactor: &'a C,
    /// current element
    pos: usize,
    /// next arc within the current element
    k: u32,
    /// the arcs returned so far, kept only when the compactor reads them
    history: Vec<Arc<W>>,
    /// decoded arcs to return before any element (a spilled state's arcs)
    decoded: &'a [Arc<W>],
    /// next decoded arc
    dpos: usize,
    /// Phantom data for weight type constraints
    _phantom: PhantomData<W>,
}

impl<'a, W: Semiring, C: Compactor<W>> CompactArcIterator<'a, W, C> {
    fn new(data: std::borrow::Cow<'a, [C::Element]>, compactor: &'a C) -> Self {
        Self {
            data,
            compactor,
            pos: 0,
            k: 0,
            history: Vec::new(),
            decoded: &[],
            dpos: 0,
            _phantom: PhantomData,
        }
    }
}

impl<W: Semiring, C: Compactor<W>> ArcIterator<W> for CompactArcIterator<'_, W, C> {
    fn reset(&mut self) {
        self.pos = 0;
        self.k = 0;
        self.history.clear();
        self.dpos = 0;
    }
}

impl<W: Semiring, C: Compactor<W>> Iterator for CompactArcIterator<'_, W, C> {
    type Item = Arc<W>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(a) = self.decoded.get(self.dpos) {
            self.dpos += 1;
            return Some(a.clone());
        }
        while let Some(e) = self.data.get(self.pos) {
            if self.k < self.compactor.arcs_in(e) {
                let arc = self.compactor.expand_nth_after(e, self.k, &self.history);
                self.k += 1;
                if self.compactor.reads_previous_arcs() {
                    self.history.push(arc.clone());
                }
                return Some(arc);
            }
            self.pos += 1;
            self.k = 0;
        }
        None
    }
}

impl<W: Semiring, C: Compactor<W>> Fst<W> for CompactFst<W, C> {
    type ArcIter<'a>
        = CompactArcIterator<'a, W, C>
    where
        W: 'a,
        C: 'a;

    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[0].as_ref()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[1].as_ref()
    }

    fn stored_arcs(&self, state: StateId) -> Option<&[Arc<W>]> {
        Some(ExpandedFst::arcs_slice(self, state))
    }

    fn start(&self) -> Option<StateId> {
        self.start
    }

    fn final_weight(&self, state: StateId) -> Option<&W> {
        self.final_weights
            .get(state as usize)
            .and_then(|weight| weight.as_ref())
    }

    fn num_arcs(&self, state: StateId) -> usize {
        self.states
            .get(state as usize)
            .map(|s| s.num_arcs as usize)
            .unwrap_or(0)
    }

    fn num_states(&self) -> usize {
        self.states.len()
    }

    fn properties(&self) -> FstProperties {
        self.properties
    }

    fn arcs(&self, state: StateId) -> Self::ArcIter<'_> {
        let q = state as usize;
        if q < self.states.len() && self.is_spilled(q) {
            let mut it = CompactArcIterator::new(std::borrow::Cow::Borrowed(&[]), &self.compactor);
            it.decoded = self.arcs_slice(state);
            return it;
        }
        let data = if q < self.states.len() {
            self.elements(q)
        } else {
            std::borrow::Cow::Borrowed(&[][..])
        };
        CompactArcIterator::new(data, &self.compactor)
    }
}

/// Implementation of MutableFst for CompactFst with dynamic recompression
///
/// This implementation allows CompactFst to be modified while maintaining
/// compression benefits. When modifications are made, the FST intelligently
/// recompresses data to maintain optimal space usage.
///
/// # Dynamic Recompression Strategy
///
/// - **Lazy Recompression:** Modifications are batched and compressed periodically
/// - **Adaptive Triggers:** Recompression occurs when efficiency drops below threshold
/// - **Incremental Updates:** Small changes are applied without full recompression
/// - **Smart Caching:** Frequently accessed data is kept uncompressed temporarily
///
/// # Performance Characteristics
///
/// - **Add Operations:** O(1) amortized with batching, O(n) worst case during recompression
/// - **Memory Usage:** May temporarily increase during modification, returns to compressed size
/// - **Recompression Cost:** Proportional to modified data size, not entire FST
impl<W: Semiring, C: Compactor<W>> MutableFst<W> for CompactFst<W, C> {
    fn set_input_symbols(&mut self, table: Option<std::sync::Arc<crate::utils::SymbolTable>>) {
        self.symbols[0] = table;
    }

    fn set_output_symbols(&mut self, table: Option<std::sync::Arc<crate::utils::SymbolTable>>) {
        self.symbols[1] = table;
    }

    fn add_state(&mut self) -> StateId {
        let new_state_id = self.states.len() as StateId;

        // Add new compact state with default values
        let (arcs_start, weights_start) = if self.compactor.packs() {
            (self.bytes.len() as u32, self.weights.len() as u32)
        } else {
            (self.data.len() as u32, 0)
        };
        self.states.push(CompactState {
            arcs_start,
            weights_start,
            num_arcs: 0,
            num_elements: 0,
        });

        // Add corresponding final weight slot
        self.final_weights.push(None);
        self.cache.entries.push(std::sync::OnceLock::new());
        if let Some(sp) = &mut self.spill {
            sp.spans.push(None);
        }

        // Mark for potential recompression if we're growing significantly
        if self.states.len().is_multiple_of(1000) {
            self.maybe_recompress();
        }

        new_state_id
    }

    fn add_arc(&mut self, state: StateId, arc: Arc<W>) {
        let state_idx = state as usize;
        if state_idx >= self.states.len() {
            return; // Invalid state
        }
        self.unspill(state_idx);

        // the one-arc element of the new arc goes after the state's elements
        let compact_arc = self.compactor.compact(&arc);
        self.replace_elements(state_idx, true, vec![compact_arc]);
        self.states[state_idx].num_arcs += 1;

        // Trigger recompression if data array is getting fragmented
        if self.element_count > self.states.len() * 10 {
            self.maybe_recompress();
        }
        self.check_limits();
    }

    fn set_start(&mut self, state: StateId) {
        if (state as usize) < self.states.len() {
            self.start = Some(state);
        }
    }

    fn set_final(&mut self, state: StateId, weight: W) {
        let state_idx = state as usize;
        if state_idx < self.final_weights.len() {
            self.final_weights[state_idx] = Some(weight);
        }
    }

    fn delete_arcs(&mut self, state: StateId) {
        let state_idx = state as usize;
        if state_idx >= self.states.len() {
            return;
        }

        if self.states[state_idx].num_arcs == 0 {
            return;
        }
        if let Some(sp) = &mut self.spill {
            sp.spans[state_idx] = None;
        }
        self.splice_state(state_idx, Vec::new(), 0);

        // Consider recompression after bulk deletion
        self.maybe_recompress();
    }

    fn delete_arc(&mut self, state: StateId, arc_idx: usize) {
        let state_idx = state as usize;
        if state_idx >= self.states.len() {
            return;
        }

        if arc_idx >= self.states[state_idx].num_arcs as usize {
            return; // Invalid arc index
        }

        // decode the state's arcs, drop one, and store the rest again
        self.unspill(state_idx);
        let mut arcs = self.decode_state(state_idx);
        arcs.remove(arc_idx);
        let mut elements = Vec::new();
        self.compactor.compact_arcs(&arcs, &mut elements);
        self.splice_state(state_idx, elements, arcs.len());
    }

    fn reserve_states(&mut self, n: usize) {
        self.states.reserve(n);
        self.final_weights.reserve(n);
    }

    fn reserve_arcs(&mut self, _state: StateId, n: usize) {
        // room for one element per arc
        if self.compactor.packs() {
            self.weights.reserve(n);
        } else {
            self.data.reserve(n);
        }
    }

    fn clear(&mut self) {
        self.states.clear();
        self.data.clear();
        self.bytes.clear();
        self.weights.clear();
        self.element_count = 0;
        self.final_weights.clear();
        self.cache.entries.clear();
        if let Some(sp) = &mut self.spill {
            sp.spans.clear();
        }
        self.start = None;
        // Keep the compactor and properties but reset the data
    }
}

impl<W: Semiring, C: Compactor<W>> CompactFst<W, C> {
    /// Check if recompression would be beneficial and perform it if needed
    ///
    /// This method implements the adaptive recompression strategy by analyzing
    /// the current data layout and determining if reorganization would improve
    /// space efficiency or access patterns.
    fn maybe_recompress(&mut self) {
        // Simple heuristic: recompress if we have significant fragmentation
        let total_arcs: usize = self.states.iter().map(|s| s.num_arcs as usize).sum();
        let data_overhead = self.element_count.saturating_sub(total_arcs);

        // Recompress if overhead exceeds 20% of useful data
        if data_overhead > total_arcs / 5 {
            self.recompress_data();
        }
    }

    /// Perform full recompression of the FST data
    ///
    /// This method rebuilds the compressed data array with optimal layout,
    /// eliminating fragmentation and applying the most effective compression
    /// strategy for the current data distribution.
    fn recompress_data(&mut self) {
        // decode each state's arcs and store them again, letting the
        // compactor group them; spilled states keep no elements
        self.rebuild(|m, q| {
            let mut elements = Vec::new();
            if !m.is_spilled(q) {
                m.compactor.compact_arcs(&m.decode_state(q), &mut elements);
            }
            elements
        });
    }

    /// Returns the size of the compressed storage relative to the arcs and
    /// states uncompressed.
    ///
    /// The numerator is [`storage_bytes`](Self::storage_bytes) (elements
    /// with their heap bytes, state records, final weights); the denominator
    /// is the memory of the same machine as a [`VectorFst`](crate::fst::VectorFst):
    /// one state record per state, which holds up to eight arcs inline, and
    /// the arcs of states with more than eight on the heap. Below 1 the
    /// compact form is smaller. Spilled states count only their records.
    /// Measured values for named machines are in the module documentation.
    ///
    /// The denominator is computed from a byte model of the
    /// [`VectorFst`](crate::fst::VectorFst) layout, from the size and
    /// alignment of `W` and the pointer width: an arc is three 4-byte fields
    /// and the weight, padded to the weight's alignment; a state record is
    /// the final weight with a presence flag padded to a word, a count word,
    /// and room for eight arcs. The model gives the same value on every
    /// target of one pointer width and under every compiler, and on 64-bit
    /// targets it equals the actual layout for the built-in weights (144
    /// bytes per record and 16 per arc with tropical weights).
    pub fn compression_ratio(&self) -> f64 {
        let compressed_size = self.storage_bytes();

        // the same machine as a VectorFst
        let estimated_uncompressed = super::vector_fst::vector_fst_bytes::<W>(
            self.states.iter().map(|s| s.num_arcs as usize),
        );

        if estimated_uncompressed == 0 {
            1.0
        } else {
            compressed_size as f64 / estimated_uncompressed as f64
        }
    }

    /// Force immediate recompression
    ///
    /// This method bypasses the adaptive triggering and immediately performs
    /// a full recompression of the FST data. Useful for optimizing before
    /// long-running read-heavy operations.
    pub fn force_recompress(&mut self) {
        self.recompress_data();
    }

    /// Stores `config` and applies it as arcs are added through
    /// [`MutableFst::add_arc`].
    ///
    /// Every `config.analysis_window` arcs added, the machine is
    /// recompressed ([`force_recompress`](Self::force_recompress)) when its
    /// [`compression_ratio`](Self::compression_ratio) is above
    /// `config.compression_threshold`, so compactors that group arcs
    /// ([`RunLengthCompactor`], [`LZ4Compactor`], [`ContextCompactor`]),
    /// whose [`add_arc`](MutableFst::add_arc) appends one element per arc,
    /// regroup them. With `config.enable_streaming`, `config.memory_limit`
    /// is checked at the same points as
    /// [`enable_streaming`](Self::enable_streaming) checks its limit. The
    /// compactor type of a machine is fixed; which compactor suits a machine
    /// best is measured by
    /// [`analyze_compression_patterns`](Self::analyze_compression_patterns).
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::{AdaptiveConfig, CompactFst, RunLengthCompactor};
    ///
    /// let mut fst = CompactFst::<TropicalWeight, RunLengthCompactor<TropicalWeight>>::new();
    /// fst.enable_adaptive_compression(AdaptiveConfig {
    ///     enable_streaming: false,
    ///     memory_limit: usize::MAX,
    ///     compression_threshold: 0.0,
    ///     analysis_window: 26,
    /// });
    /// let q = fst.add_state();
    /// for k in 0..26 {
    ///     fst.add_arc(q, Arc::new(k + 1, k + 1, TropicalWeight::one(), q));
    /// }
    /// // the 26th arc triggered the check, which regrouped the arcs into one run
    /// assert_eq!(fst.num_elements(), 1);
    /// ```
    pub fn enable_adaptive_compression(&mut self, config: AdaptiveConfig) {
        self.limits.adaptive = Some(config);
    }

    /// Stores `config` and applies its memory limit as arcs are added
    /// through [`MutableFst::add_arc`].
    ///
    /// Every `config.chunk_size` arcs added, when `config.memory_limit` is
    /// set and [`memory_bytes`](Self::memory_bytes) exceeds it, the machine
    /// is recompressed and, if still above the limit and external storage
    #[cfg_attr(
        feature = "serde",
        doc = " is enabled ([`enable_external_storage`](Self::enable_external_storage)),"
    )]
    #[cfg_attr(
        not(feature = "serde"),
        doc = " is enabled (`enable_external_storage`, with the `serde` feature),"
    )]
    /// its states are written to the storage file. Since
    /// [`add_arc`](MutableFst::add_arc) cannot report an error, a limit that
    /// cannot be met (no storage, or a write that fails) leaves the arcs in
    /// memory, where they stay correct;
    /// [`stream_construct`](Self::stream_construct) and
    /// [`spill_to_external_storage`](Self::spill_to_external_storage) report
    /// the same conditions as errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::{CompactFst, DefaultCompactor, StreamingConfig};
    ///
    /// let mut fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
    /// fst.enable_streaming(StreamingConfig {
    ///     chunk_size: 1_000,
    ///     memory_limit: Some(500_000_000),
    ///     ..StreamingConfig::default()
    /// });
    /// let q = fst.add_state();
    /// fst.add_arc(q, Arc::new(1, 1, TropicalWeight::one(), q));
    /// assert_eq!(fst.num_arcs(q), 1);
    /// ```
    pub fn enable_streaming(&mut self, config: StreamingConfig) {
        self.limits.streaming = Some(config);
    }

    /// Analyze data patterns and recommend optimal compression strategy
    ///
    /// This method examines the current FST data to determine which compression
    /// strategy would be most effective, considering both compression ratio
    /// and access performance.
    ///
    /// # Returns
    ///
    /// A `CompressionAnalysis` struct containing recommendations and statistics
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use arcweight::prelude::*;
    /// # use arcweight::fst::{CompactFst, DefaultCompactor};
    /// let fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
    /// let analysis = fst.analyze_compression_patterns();
    ///
    /// println!("Recommended strategy: {:?}", analysis.recommended_strategy);
    /// println!("Expected compression ratio: {:.2}", analysis.expected_ratio);
    /// ```
    pub fn analyze_compression_patterns(&self) -> CompressionAnalysis {
        // Analyze current data patterns
        let total_arcs: usize = self.states.iter().map(|s| s.num_arcs as usize).sum();
        let avg_arcs_per_state = if self.states.is_empty() {
            0.0
        } else {
            total_arcs as f64 / self.states.len() as f64
        };

        // Analyze label distribution patterns
        let mut label_distribution = HashMap::new();
        for state in 0..self.states.len() {
            let arcs = self.expanded_arcs(state as StateId);
            for arc in arcs {
                *label_distribution.entry(arc.ilabel).or_insert(0) += 1;
            }
        }

        // Calculate entropy and skewness for compression strategy recommendation
        let _total_labels = label_distribution.values().sum::<u32>() as f64;
        let unique_labels = label_distribution.len();

        // measure every strategy on this machine's arcs
        let arcs: Vec<Vec<Arc<W>>> = (0..self.states.len())
            .map(|q| self.decode_state(q))
            .collect();
        fn measure<W: Semiring, D: Compactor<W>>(arcs: &[Vec<Arc<W>>], compactor: D) -> f64 {
            let mut c = CompactFst::<W, D>::with_compactor(compactor);
            for _ in 0..arcs.len() {
                MutableFst::add_state(&mut c);
            }
            for (q, a) in arcs.iter().enumerate() {
                for arc in a {
                    MutableFst::add_arc(&mut c, q as StateId, arc.clone());
                }
            }
            c.force_recompress();
            c.compression_ratio()
        }
        let mut huffman = HuffmanCompactor::<W>::new();
        for a in arcs.iter().flatten() {
            *huffman.ilabel_frequencies.entry(a.ilabel).or_insert(0) += 1;
            *huffman.olabel_frequencies.entry(a.olabel).or_insert(0) += 1;
        }
        huffman.rebuild_codes();
        let ratios = vec![
            (
                CompressionStrategy::Default,
                measure(&arcs, DefaultCompactor::<W>::default()),
            ),
            (
                CompressionStrategy::VarInt,
                measure(&arcs, VarIntCompactor::<W>::default()),
            ),
            (
                CompressionStrategy::RunLength,
                measure(&arcs, RunLengthCompactor::<W>::default()),
            ),
            (CompressionStrategy::Huffman, measure(&arcs, huffman)),
            (
                CompressionStrategy::LZ4,
                measure(&arcs, LZ4Compactor::<W>::default()),
            ),
            (
                CompressionStrategy::Context,
                measure(&arcs, ContextCompactor::<W>::default()),
            ),
        ];
        let (recommended_strategy, expected_ratio) = ratios
            .iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .cloned()
            .expect("six strategies");
        let _ = avg_arcs_per_state;

        CompressionAnalysis {
            recommended_strategy,
            expected_ratio,
            ratios,
            current_ratio: self.compression_ratio(),
            data_characteristics: DataCharacteristics {
                total_states: self.states.len(),
                total_arcs,
                avg_arcs_per_state,
                unique_labels,
                label_entropy: calculate_entropy(&label_distribution),
                has_repetitive_patterns: detect_repetitive_patterns(&self.states),
            },
            memory_usage: std::mem::size_of_val(&*self.data)
                + self.bytes.len()
                + std::mem::size_of_val(&*self.weights)
                + std::mem::size_of_val(&*self.states),
        }
    }

    /// Adds a stream of arcs to the machine, chunk by chunk, keeping memory
    /// under `config.memory_limit` by moving states to external storage.
    ///
    /// Each item is a [`StreamedArc`]: `(source, arc)` adds `arc` to
    /// `source`; a plain arc ([`StreamedArc::Next`]) leaves the state the
    /// previous item's arc entered, and the first plain arc leaves the start
    /// state (state 0, made the start, when there is none), so an iterator of
    /// plain arcs is a path. States are created as needed for both ends of
    /// every arc; the arcs of a state keep the order of the stream.
    ///
    /// After every `config.chunk_size` items the progress callback receives
    /// the number of items read, and when `config.memory_limit` is set and
    /// [`memory_bytes`](Self::memory_bytes) exceeds it, the machine is
    /// recompressed and, if still above the limit, its states are written
    /// to external storage ([`spill_to_external_storage`](Self::spill_to_external_storage)).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when the
    /// memory limit is exceeded and external storage is not enabled
    #[cfg_attr(
        feature = "serde",
        doc = " ([`enable_external_storage`](Self::enable_external_storage)), and"
    )]
    #[cfg_attr(
        not(feature = "serde"),
        doc = " (`enable_external_storage`, with the `serde` feature), and"
    )]
    /// when the storage cannot be written. The arcs read before the error
    /// stay in the machine.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::{CompactFst, DefaultCompactor, StreamingConfig};
    ///
    /// let mut fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
    /// // a path of 100 arcs, 0 -> 1 -> ... -> 100
    /// let path = (0..100).map(|i| Arc::new(i + 1, i + 1, TropicalWeight::one(), i + 1));
    /// let config = StreamingConfig { memory_limit: None, ..StreamingConfig::default() };
    /// assert_eq!(fst.stream_construct(path, config.clone())?, 100);
    /// assert_eq!(fst.num_states(), 101);
    ///
    /// // arcs with their source states, in any order of states
    /// let more = vec![(100, Arc::new(7, 7, TropicalWeight::one(), 0)), (3, Arc::new(8, 8, TropicalWeight::one(), 5))];
    /// fst.stream_construct(more, config)?;
    /// assert_eq!(fst.num_arcs(3), 2);
    /// # Ok::<(), arcweight::Error>(())
    /// ```
    pub fn stream_construct<I, T>(
        &mut self,
        input_stream: I,
        config: StreamingConfig,
    ) -> crate::Result<usize>
    where
        I: IntoIterator<Item = T>,
        T: Into<StreamedArc<W>>,
    {
        let chunk = config.chunk_size.max(1);
        let mut previous_target: Option<StateId> = None;
        let mut read = 0usize;
        for item in input_stream {
            let (source, arc) = match item.into() {
                StreamedArc::From(source, arc) => (source, arc),
                StreamedArc::Next(arc) => {
                    let source = match previous_target.or(self.start) {
                        Some(q) => q,
                        None => {
                            if self.states.is_empty() {
                                self.add_state();
                            }
                            self.start = Some(0);
                            0
                        }
                    };
                    (source, arc)
                }
            };
            let needed = source.max(arc.nextstate) as usize + 1;
            while self.states.len() < needed {
                self.add_state();
            }
            previous_target = Some(arc.nextstate);
            self.add_arc_unchecked(source, arc);
            read += 1;
            if read.is_multiple_of(chunk) {
                if let Some(callback) = config.progress_callback {
                    callback(read);
                }
                if let Some(limit) = config.memory_limit {
                    self.relieve_memory(limit, true)?;
                }
            }
        }
        if let Some(limit) = config.memory_limit {
            self.relieve_memory(limit, true)?;
        }
        Ok(read)
    }

    /// Adds an arc without the limit checks of [`MutableFst::add_arc`].
    fn add_arc_unchecked(&mut self, state: StateId, arc: Arc<W>) {
        let limits = std::mem::take(&mut self.limits);
        MutableFst::add_arc(self, state, arc);
        self.limits = limits;
    }

    /// Recompresses, then spills, while the memory exceeds `limit`; with
    /// `strict`, refuses when it stays above the limit for want of storage.
    fn relieve_memory(&mut self, limit: usize, strict: bool) -> crate::Result<()> {
        if self.memory_bytes() <= limit {
            return Ok(());
        }
        self.clear_arc_cache();
        self.force_recompress();
        if self.memory_bytes() <= limit {
            return Ok(());
        }
        if self.spill.is_some() {
            self.spill_to_external_storage()?;
        } else if strict {
            return Err(crate::Error::InvalidOperation(format!(
                "the machine takes {} bytes, over the memory limit of {limit}; call \
                 enable_external_storage to move states to disk, or raise the limit",
                self.memory_bytes()
            )));
        }
        Ok(())
    }

    /// Runs the checks of `enable_streaming` and `enable_adaptive_compression`
    /// after an arc is added.
    fn check_limits(&mut self) {
        if self.limits.streaming.is_none() && self.limits.adaptive.is_none() {
            return;
        }
        self.limits.arcs_since_check += 1;
        let n = self.limits.arcs_since_check;
        let mut limit = None;
        if let Some(c) = &self.limits.streaming {
            if n.is_multiple_of(c.chunk_size.max(1)) {
                limit = c.memory_limit;
            }
        }
        let mut recompress = false;
        if let Some(a) = &self.limits.adaptive {
            if n.is_multiple_of(a.analysis_window.max(1)) {
                recompress = self.compression_ratio() > a.compression_threshold;
                if a.enable_streaming {
                    limit = Some(limit.map_or(a.memory_limit, |l| l.min(a.memory_limit)));
                }
            }
        }
        if recompress {
            self.force_recompress();
        }
        if let Some(limit) = limit {
            // add_arc cannot fail: a failed spill leaves the arcs in memory,
            // where they are correct
            let _ = self.relieve_memory(limit, false);
        }
    }

    /// Returns the bytes the machine holds in memory: its compressed
    /// storage ([`storage_bytes`](Self::storage_bytes)) plus the arcs in the
    /// arc cache.
    pub fn memory_bytes(&self) -> usize {
        self.storage_bytes() + self.cache_stats().memory_usage
    }

    /// Returns whether `state`'s arcs are in external storage.
    fn is_spilled(&self, state: usize) -> bool {
        self.spill
            .as_ref()
            .is_some_and(|sp| sp.spans.get(state).is_some_and(|s| s.is_some()))
    }

    /// Reads a spilled state's arcs back into memory.
    fn unspill(&mut self, state: usize) {
        if !self.is_spilled(state) {
            return;
        }
        let arcs = self.decode_state(state);
        if let Some(sp) = &mut self.spill {
            sp.spans[state] = None;
        }
        let mut elements = Vec::new();
        self.compactor.compact_arcs(&arcs, &mut elements);
        self.splice_state(state, elements, arcs.len());
    }

    /// Returns whether external storage is enabled.
    pub fn has_external_storage(&self) -> bool {
        self.spill.is_some()
    }

    /// Returns the number of states whose arcs are in external storage.
    pub fn num_spilled_states(&self) -> usize {
        self.spill
            .as_ref()
            .map_or(0, |sp| sp.spans.iter().filter(|s| s.is_some()).count())
    }

    /// Writes the arcs of every state still held in memory to external
    /// storage and drops their compressed elements; returns how many states
    /// moved.
    ///
    /// Spilled states read as before: [`Fst::arcs`],
    /// [`ExpandedFst::arcs_slice`] and the algorithms read them back from
    /// the file through the arc cache (clear it with
    /// [`clear_arc_cache`](Self::clear_arc_cache) to release that memory
    /// again), and a change to a state's arcs reads them back into memory
    /// first. Final weights stay in memory.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when
    /// external storage is not enabled or the file cannot be written.
    pub fn spill_to_external_storage(&mut self) -> crate::Result<usize> {
        let Some(sp) = &self.spill else {
            return Err(crate::Error::InvalidOperation(
                "external storage is not enabled; call enable_external_storage first".into(),
            ));
        };
        let (file, encode) = (sp.file.clone(), sp.encode);
        let mut moved = 0;
        for q in 0..self.states.len() {
            if self.states[q].num_arcs == 0 || self.is_spilled(q) {
                continue;
            }
            let arcs = self.decode_state(q);
            let bytes = encode(&arcs).map_err(crate::Error::InvalidOperation)?;
            let offset = file.append(&bytes).map_err(|e| {
                crate::Error::InvalidOperation(format!(
                    "cannot write external storage {}: {e}",
                    file.path.display()
                ))
            })?;
            if let Some(sp) = &mut self.spill {
                sp.spans[q] = Some((offset, bytes.len() as u64));
            }
            moved += 1;
        }
        if moved > 0 {
            // drop the spilled states' elements
            self.rebuild(|m, q| {
                if m.is_spilled(q) {
                    Vec::new()
                } else {
                    m.elements(q).into_owned()
                }
            });
            self.clear_arc_cache();
        }
        Ok(moved)
    }

    /// Enables external storage: a new file in `dir` (created if missing)
    /// that [`spill_to_external_storage`](Self::spill_to_external_storage),
    /// [`stream_construct`](Self::stream_construct) and the limits of
    /// [`enable_streaming`](Self::enable_streaming) write states' arcs to.
    ///
    /// The file holds the arcs in the crate's binary layout of the weight
    /// type; it is shared by clones of the machine and removed when the last
    /// of them is dropped. Enabling storage again starts a new file (states
    /// already spilled are read back first).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when the
    /// directory or the file cannot be created.
    #[cfg(feature = "serde")]
    #[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
    pub fn enable_external_storage(&mut self, dir: impl AsRef<std::path::Path>) -> crate::Result<()>
    where
        W: serde::Serialize + serde::de::DeserializeOwned,
    {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        for q in 0..self.states.len() {
            self.unspill(q);
        }
        let dir = dir.as_ref();
        let io = |e: std::io::Error| {
            crate::Error::InvalidOperation(format!(
                "cannot create external storage in {}: {e}",
                dir.display()
            ))
        };
        std::fs::create_dir_all(dir).map_err(io)?;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!(
            "arcweight-compact-{}-{nanos}-{n}.spill",
            std::process::id()
        ));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(io)?;
        fn encode<W: Semiring + serde::Serialize>(
            arcs: &[Arc<W>],
        ) -> std::result::Result<Vec<u8>, String> {
            crate::io::legacy_bincode::encode(arcs).map_err(|e| e.to_string())
        }
        fn decode<W: Semiring + serde::de::DeserializeOwned>(
            bytes: &[u8],
        ) -> std::result::Result<Vec<Arc<W>>, String> {
            crate::io::legacy_bincode::decode::<Vec<Arc<W>>>(bytes)
                .map(|(v, _)| v)
                .map_err(|e| e.to_string())
        }
        self.spill = Some(SpillStore {
            file: std::sync::Arc::new(SpillFile {
                path,
                file: std::sync::Mutex::new((file, 0)),
            }),
            spans: vec![None; self.states.len()],
            encode: encode::<W>,
            decode: decode::<W>,
        });
        Ok(())
    }
}

/// An item of [`CompactFst::stream_construct`]: an arc with its source
/// state, or an arc that continues the path of the previous item.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamedArc<W: Semiring> {
    /// An arc leaving the state the previous item's arc entered (the start
    /// state for the first item).
    Next(Arc<W>),
    /// An arc leaving the given state.
    From(StateId, Arc<W>),
}

impl<W: Semiring> From<Arc<W>> for StreamedArc<W> {
    fn from(arc: Arc<W>) -> Self {
        StreamedArc::Next(arc)
    }
}

impl<W: Semiring> From<(StateId, Arc<W>)> for StreamedArc<W> {
    fn from((state, arc): (StateId, Arc<W>)) -> Self {
        StreamedArc::From(state, arc)
    }
}

impl<W: Semiring, C: Compactor<W>> CompactFst<W, C> {}

/// Implementation of [`ExpandedFst`] for [`CompactFst`] by decompression on
/// first read.
///
/// [`arcs_slice`](ExpandedFst::arcs_slice) decodes a state's arcs the first
/// time they are read and keeps them in a per-state cache, so later reads of
/// the same state return the same slice without decoding. A change to a
/// state's arcs drops its cached arcs; [`CompactFst::clear_arc_cache`] drops
/// them all. The cache holds at most one copy of each state's arcs, so its
/// memory is bounded by the size of the uncompressed machine.
///
/// # Complexity
///
/// First read of a state: O(k) for its k arcs. Later reads: O(1).
impl<W: Semiring, C: Compactor<W>> ExpandedFst<W> for CompactFst<W, C> {
    fn arcs_slice(&self, state: StateId) -> &[Arc<W>] {
        use std::sync::atomic::Ordering::Relaxed;
        let q = state as usize;
        let Some(entry) = self.cache.entries.get(q) else {
            return &[];
        };
        if let Some(arcs) = entry.get() {
            self.cache.hits.fetch_add(1, Relaxed);
            return arcs;
        }
        let arcs = entry.get_or_init(|| {
            self.cache.misses.fetch_add(1, Relaxed);
            self.decode_state(q).into_boxed_slice()
        });
        if self.cache.prefetch {
            // the targets of this state's arcs are the states read next by
            // any traversal that follows arcs
            for a in arcs.iter() {
                if let Some(e) = self.cache.entries.get(a.nextstate as usize) {
                    e.get_or_init(|| self.decode_state(a.nextstate as usize).into_boxed_slice());
                }
            }
        }
        arcs
    }
}

impl<W: Semiring, C: Compactor<W>> CompactFst<W, C> {
    /// Returns the arcs of `state`, decoded, as an owned vector.
    ///
    /// Returns an empty vector for a state that does not exist. The cache of
    /// [`arcs_slice`](ExpandedFst::arcs_slice) is neither read nor filled.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use arcweight::prelude::*;
    /// # use arcweight::fst::{CompactFst, DefaultCompactor};
    /// let mut fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
    /// let s = fst.add_state();
    /// fst.add_arc(s, Arc::new(1, 2, TropicalWeight::new(0.5), s));
    /// assert_eq!(fst.expanded_arcs(s), vec![Arc::new(1, 2, TropicalWeight::new(0.5), s)]);
    /// assert!(fst.expanded_arcs(7).is_empty());
    /// ```
    pub fn expanded_arcs(&self, state: StateId) -> Vec<Arc<W>> {
        if state as usize >= self.states.len() {
            return Vec::new();
        }
        self.decode_state(state as usize)
    }

    /// Returns the arcs of `state` as an owned vector, read through the
    /// cache of [`arcs_slice`](ExpandedFst::arcs_slice) (decoded and cached
    /// on the first read of the state).
    pub fn expanded_arcs_cached(&self, state: StateId) -> Vec<Arc<W>> {
        self.arcs_slice(state).to_vec()
    }

    /// Decodes the arcs of each state in `states` into the cache, so that
    /// later reads through [`arcs_slice`](ExpandedFst::arcs_slice) do not
    /// decode. States that do not exist are skipped. Prefetched states count
    /// as cache misses in [`cache_stats`](Self::cache_stats).
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use arcweight::prelude::*;
    /// # use arcweight::fst::{CompactFst, DefaultCompactor};
    /// let mut fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
    /// for _ in 0..10 {
    ///     fst.add_state();
    /// }
    /// fst.prefetch_arcs(0..10);
    /// assert_eq!(fst.cache_stats().cache_size, 10);
    /// for state in 0..10 {
    ///     assert!(fst.arcs_slice(state).is_empty());
    /// }
    /// assert_eq!(fst.cache_stats().cache_hits, 10);
    /// ```
    pub fn prefetch_arcs<I>(&self, states: I)
    where
        I: IntoIterator<Item = StateId>,
    {
        use std::sync::atomic::Ordering::Relaxed;
        for state in states {
            if let Some(e) = self.cache.entries.get(state as usize) {
                e.get_or_init(|| {
                    self.cache.misses.fetch_add(1, Relaxed);
                    self.decode_state(state as usize).into_boxed_slice()
                });
            }
        }
    }

    /// Drops every cached state's decoded arcs and resets the cache
    /// statistics.
    ///
    /// Takes `&mut self` because slices returned by
    /// [`arcs_slice`](ExpandedFst::arcs_slice) borrow the cache.
    pub fn clear_arc_cache(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        for e in &mut self.cache.entries {
            e.take();
        }
        self.cache.hits.store(0, Relaxed);
        self.cache.misses.store(0, Relaxed);
    }

    /// Returns the statistics of the decoded-arc cache: reads answered from
    /// the cache (`cache_hits`), states decoded into it (`cache_misses`,
    /// including prefetches), states held (`cache_size`), and the bytes of
    /// the arcs held (`memory_usage`). The cache never evicts a state while
    /// the machine is borrowed, so `evictions` is zero; entries are dropped
    /// by changes to a state's arcs and by
    /// [`clear_arc_cache`](Self::clear_arc_cache).
    pub fn cache_stats(&self) -> CacheStats {
        use std::sync::atomic::Ordering::Relaxed;
        let mut cache_size = 0;
        let mut memory_usage = 0;
        for arcs in self.cache.entries.iter().filter_map(|e| e.get()) {
            cache_size += 1;
            memory_usage += std::mem::size_of_val(&**arcs);
        }
        CacheStats {
            cache_hits: self.cache.hits.load(Relaxed),
            cache_misses: self.cache.misses.load(Relaxed),
            cache_size,
            memory_usage,
            evictions: 0,
        }
    }

    /// Turns prefetching on or off. With prefetching on, decoding a state
    /// into the cache through [`arcs_slice`](ExpandedFst::arcs_slice) also
    /// decodes the targets of its arcs, the states a traversal along arcs
    /// reads next. Off by default.
    pub fn set_prefetching(&mut self, enabled: bool) {
        self.cache.prefetch = enabled;
    }

    /// Batch decompress multiple states efficiently
    ///
    /// This method processes multiple states together to amortize
    /// decompression overhead and enable vectorized operations.
    ///
    /// # Arguments
    ///
    /// * `states` - Slice of state IDs to decompress
    ///
    /// # Returns
    ///
    /// HashMap mapping state IDs to their expanded arc vectors
    pub fn batch_expand_arcs(&self, states: &[StateId]) -> HashMap<StateId, Vec<Arc<W>>> {
        let mut result = HashMap::with_capacity(states.len());

        for &state in states {
            if (state as usize) < self.states.len() {
                result.insert(state, self.expanded_arcs(state));
            }
        }

        result
    }

    /// Check if ExpandedFst functionality is efficiently supported
    ///
    /// Returns true if this CompactFst instance can efficiently provide
    /// ExpandedFst operations, or false if operations will be slow due
    /// to compression overhead.
    pub fn supports_efficient_expansion(&self) -> bool {
        // Simple heuristic: if the FST is small or uses lightweight compression,
        // expansion operations will be reasonably efficient
        let total_arcs: usize = self.states.iter().map(|s| s.num_arcs as usize).sum();
        let avg_arcs_per_state = if self.states.is_empty() {
            0.0
        } else {
            total_arcs as f64 / self.states.len() as f64
        };

        // Consider expansion efficient if average arcs per state is reasonable
        // and we don't have too many states (avoiding too much cache pressure)
        avg_arcs_per_state <= 100.0 && self.states.len() <= 10000
    }
}

/// Statistics for arc expansion cache performance
#[derive(Debug, Clone, Default)]
pub struct CacheStats {
    /// Number of cache hits
    pub cache_hits: u64,
    /// Number of cache misses
    pub cache_misses: u64,
    /// Current number of cached states
    pub cache_size: usize,
    /// Memory used by cache in bytes
    pub memory_usage: usize,
    /// Number of cache evictions performed
    pub evictions: u64,
}

impl CacheStats {
    /// Calculate cache hit rate as a percentage
    pub fn hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            (self.cache_hits as f64 / total as f64) * 100.0
        }
    }

    /// Check if cache performance is good
    pub fn is_performing_well(&self) -> bool {
        self.hit_rate() > 80.0 && self.memory_usage < 100 * 1024 * 1024 // < 100MB
    }
}

/// Configuration for adaptive compression behavior
#[derive(Debug, Clone)]
pub struct AdaptiveConfig {
    /// Enable streaming support for very large datasets
    pub enable_streaming: bool,
    /// Memory limit in bytes before external storage is used
    pub memory_limit: usize,
    /// Compression ratio threshold for strategy switching
    pub compression_threshold: f64,
    /// Window size for pattern analysis
    pub analysis_window: usize,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            enable_streaming: false,
            memory_limit: 100_000_000, // 100MB
            compression_threshold: 0.7,
            analysis_window: 1000,
        }
    }
}

/// Configuration for streaming FST operations
#[derive(Debug, Clone)]
pub struct StreamingConfig {
    /// Number of arcs to process in each chunk
    pub chunk_size: usize,
    /// Directory for external storage: pass it to
    #[cfg_attr(
        feature = "serde",
        doc = " [`CompactFst::enable_external_storage`] (storage needs the weight's"
    )]
    #[cfg_attr(
        not(feature = "serde"),
        doc = " `CompactFst::enable_external_storage` (storage needs the weight's"
    )]
    /// serde bounds, which the streaming methods do not require, so they do
    /// not create it themselves)
    pub temp_dir: String,
    /// Maximum memory usage before flushing to disk
    pub memory_limit: Option<usize>,
    /// Optional progress callback for long operations
    pub progress_callback: Option<fn(usize)>,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            chunk_size: 10000,
            temp_dir: "/tmp/arcweight".to_string(),
            memory_limit: Some(500_000_000), // 500MB
            progress_callback: None,
        }
    }
}

/// A compactor [`CompactFst::analyze_compression_patterns`] measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompressionStrategy {
    /// Default enumerated compression
    Default,
    /// Variable-length integer encoding
    VarInt,
    /// Run-length encoding for repetitive patterns
    RunLength,
    /// Huffman coding for skewed distributions
    Huffman,
    /// LZ4-style compression for complex patterns
    LZ4,
    /// Context-aware adaptive compression
    Context,
}

/// What [`CompactFst::analyze_compression_patterns`] measured: the ratio of
/// every strategy on the machine, the smallest, and the machine's label
/// statistics.
#[derive(Debug, Clone)]
pub struct CompressionAnalysis {
    /// Recommended compression strategy
    pub recommended_strategy: CompressionStrategy,
    /// The measured [`CompactFst::compression_ratio`] of the recommended
    /// strategy on this machine
    pub expected_ratio: f64,
    /// The measured ratio of every strategy on this machine, in the order
    /// default, varint, run-length, Huffman (codes from this machine's
    /// labels), LZ4, context; the recommended strategy has the smallest
    pub ratios: Vec<(CompressionStrategy, f64)>,
    /// Current compression ratio
    pub current_ratio: f64,
    /// Detailed data characteristics
    pub data_characteristics: DataCharacteristics,
    /// Current memory usage in bytes
    pub memory_usage: usize,
}

/// Label and arc statistics of a machine, reported by
/// [`CompactFst::analyze_compression_patterns`].
#[derive(Debug, Clone)]
pub struct DataCharacteristics {
    /// Total number of states
    pub total_states: usize,
    /// Total number of arcs
    pub total_arcs: usize,
    /// Average arcs per state
    pub avg_arcs_per_state: f64,
    /// Number of unique labels
    pub unique_labels: usize,
    /// Entropy of label distribution
    pub label_entropy: f64,
    /// Whether repetitive patterns are detected
    pub has_repetitive_patterns: bool,
}

// Helper functions for compression analysis

/// Calculate entropy of label distribution
fn calculate_entropy(distribution: &HashMap<u32, u32>) -> f64 {
    let total: u32 = distribution.values().sum();
    if total == 0 {
        return 0.0;
    }

    let mut entropy = 0.0;
    for &count in distribution.values() {
        if count > 0 {
            let probability = count as f64 / total as f64;
            entropy -= probability * probability.log2();
        }
    }
    entropy
}

/// Detect repetitive patterns in state structure
fn detect_repetitive_patterns(states: &[CompactState]) -> bool {
    if states.len() < 10 {
        return false;
    }

    // Simple heuristic: check if many states have the same number of arcs
    let mut arc_count_freq = HashMap::new();
    for state in states {
        *arc_count_freq.entry(state.num_arcs).or_insert(0) += 1;
    }

    // If more than 50% of states have the same arc count, consider it repetitive
    let max_freq = arc_count_freq.values().max().unwrap_or(&0);
    (*max_freq as f64 / states.len() as f64) > 0.5
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_compact_fst_new() {
        let fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();

        assert_eq!(fst.num_states(), 0);
        assert!(fst.start().is_none());
        assert_eq!(fst.states.len(), 0);
        assert_eq!(fst.data.len(), 0);
        assert_eq!(fst.final_weights.len(), 0);
    }

    #[test]
    fn test_compact_fst_add_state() {
        let mut fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();

        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        assert_eq!(s0, 0);
        assert_eq!(s1, 1);
        assert_eq!(s2, 2);
        assert_eq!(fst.num_states(), 3);
        assert_eq!(fst.states.len(), 3);
        assert_eq!(fst.final_weights.len(), 3);
    }

    #[test]
    fn test_compact_fst_start_state() {
        let mut fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();

        // Initially no start state
        assert!(fst.start().is_none());

        let s0 = fst.add_state();
        let s1 = fst.add_state();

        // Start state is not automatically set
        assert!(fst.start().is_none());

        // Start state would be set via set_start in full implementation
        fst.start = Some(s0);
        assert_eq!(fst.start(), Some(s0));

        fst.start = Some(s1);
        assert_eq!(fst.start(), Some(s1));
    }

    #[test]
    fn test_compact_fst_final_weights() {
        let mut fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();

        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        // Initially no final weights
        assert!(fst.final_weight(s0).is_none());
        assert!(fst.final_weight(s1).is_none());
        assert!(fst.final_weight(s2).is_none());

        // Set final weights
        fst.set_final_weight(s0, Some(TropicalWeight::new(1.5)));
        fst.set_final_weight(s2, Some(TropicalWeight::one()));

        assert_eq!(fst.final_weight(s0), Some(&TropicalWeight::new(1.5)));
        assert!(fst.final_weight(s1).is_none());
        assert_eq!(fst.final_weight(s2), Some(&TropicalWeight::one()));

        // Update final weight
        fst.set_final_weight(s0, Some(TropicalWeight::new(2.5)));
        assert_eq!(fst.final_weight(s0), Some(&TropicalWeight::new(2.5)));

        // Remove final weight
        fst.set_final_weight(s0, None);
        assert!(fst.final_weight(s0).is_none());
    }

    #[test]
    fn test_compact_fst_final_weight_bounds() {
        let mut fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();

        let _s0 = fst.add_state();

        // Test accessing non-existent state
        assert!(fst.final_weight(10).is_none());

        // Test setting final weight for high state ID (should expand vector)
        fst.set_final_weight(5, Some(TropicalWeight::new(std::f32::consts::PI)));
        assert_eq!(fst.final_weights.len(), 6); // 0-5 inclusive
        assert_eq!(
            fst.final_weight(5),
            Some(&TropicalWeight::new(std::f32::consts::PI))
        );

        // Check intermediate states are None
        for i in 1..5 {
            assert!(fst.final_weight(i).is_none());
        }
    }

    #[test]
    fn test_compact_fst_num_arcs() {
        let fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();

        // Empty FST
        assert_eq!(fst.num_arcs(0), 0);
        assert_eq!(fst.num_arcs(100), 0);

        let mut fst = fst;
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        // States with no arcs
        assert_eq!(fst.num_arcs(s0), 0);
        assert_eq!(fst.num_arcs(s1), 0);

        // Modify num_arcs for testing (in full implementation this would be set during arc addition)
        fst.states[s0 as usize].num_arcs = 3;
        fst.states[s1 as usize].num_arcs = 1;

        assert_eq!(fst.num_arcs(s0), 3);
        assert_eq!(fst.num_arcs(s1), 1);
    }

    #[test]
    fn test_compact_fst_properties() {
        let fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();

        let props = fst.properties();
        // Default properties - check individual fields since FstProperties doesn't implement PartialEq
        let default_props = FstProperties::default();
        assert_eq!(props.known, default_props.known);
        assert_eq!(props.properties, default_props.properties);
    }

    #[test]
    fn test_compact_fst_arcs_empty() {
        let mut fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
        let s0 = fst.add_state();

        let arcs: Vec<_> = fst.arcs(s0).collect();
        assert_eq!(arcs.len(), 0);

        // Test non-existent state
        let arcs: Vec<_> = fst.arcs(100).collect();
        assert_eq!(arcs.len(), 0);
    }

    #[test]
    fn test_compact_fst_with_boolean_weights() {
        let mut fst = CompactFst::<BooleanWeight, DefaultCompactor<BooleanWeight>>::new();

        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_final_weight(s0, Some(BooleanWeight::one()));
        fst.set_final_weight(s1, Some(BooleanWeight::zero()));

        assert_eq!(fst.final_weight(s0), Some(&BooleanWeight::one()));
        assert_eq!(fst.final_weight(s1), Some(&BooleanWeight::zero()));
        assert_eq!(fst.num_states(), 2);
    }

    #[test]
    fn test_compact_fst_with_log_weights() {
        let mut fst = CompactFst::<LogWeight, DefaultCompactor<LogWeight>>::new();

        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_final_weight(s0, Some(LogWeight::new(std::f64::consts::E)));
        fst.set_final_weight(s1, Some(LogWeight::one()));

        assert_eq!(
            fst.final_weight(s0),
            Some(&LogWeight::new(std::f64::consts::E))
        );
        assert_eq!(fst.final_weight(s1), Some(&LogWeight::one()));
    }

    #[test]
    fn test_default_compactor_arc_compression() {
        let arc = Arc::new(10, 20, TropicalWeight::new(1.5), 30);
        let compactor = DefaultCompactor::<TropicalWeight>::default();

        let compressed = compactor.compact(&arc);
        let expanded = compactor.expand(&compressed);

        assert_eq!(arc.ilabel, expanded.ilabel);
        assert_eq!(arc.olabel, expanded.olabel);
        assert_eq!(arc.weight, expanded.weight);
        assert_eq!(arc.nextstate, expanded.nextstate);
    }

    #[test]
    fn test_default_compactor_weight_compression() {
        let weight = TropicalWeight::new(std::f32::consts::PI);
        let compactor = DefaultCompactor::<TropicalWeight>::default();

        let compressed = compactor.compact_weight(&weight);
        let expanded = compactor.expand_weight(&compressed);

        assert_eq!(weight, expanded);
    }

    #[test]
    fn test_default_compactor_zero_one_weights() {
        let zero = TropicalWeight::zero();
        let one = TropicalWeight::one();
        let compactor = DefaultCompactor::<TropicalWeight>::default();

        // Test zero weight compression
        let compressed_zero = compactor.compact_weight(&zero);
        let expanded_zero = compactor.expand_weight(&compressed_zero);
        assert_eq!(zero, expanded_zero);
        assert!(crate::semiring::Semiring::is_zero(&expanded_zero));

        // Test one weight compression
        let compressed_one = compactor.compact_weight(&one);
        let expanded_one = compactor.expand_weight(&compressed_one);
        assert_eq!(one, expanded_one);
        assert!(crate::semiring::Semiring::is_one(&expanded_one));
    }

    #[test]
    fn test_default_compactor_epsilon_arc() {
        let epsilon_arc = Arc::epsilon(TropicalWeight::new(0.5), 42);
        let compactor = DefaultCompactor::<TropicalWeight>::default();

        let compressed = compactor.compact(&epsilon_arc);
        let expanded = compactor.expand(&compressed);

        assert_eq!(epsilon_arc.ilabel, 0);
        assert_eq!(epsilon_arc.olabel, 0);
        assert_eq!(expanded.ilabel, 0);
        assert_eq!(expanded.olabel, 0);
        assert_eq!(expanded.weight, epsilon_arc.weight);
        assert_eq!(expanded.nextstate, 42);
    }

    #[test]
    fn test_default_compactor_large_labels() {
        let large_arc = Arc::new(
            u32::MAX - 1,
            u32::MAX,
            TropicalWeight::new(1000.0),
            u32::MAX - 2,
        );
        let compactor = DefaultCompactor::<TropicalWeight>::default();

        let compressed = compactor.compact(&large_arc);
        let expanded = compactor.expand(&compressed);

        assert_eq!(large_arc.ilabel, expanded.ilabel);
        assert_eq!(large_arc.olabel, expanded.olabel);
        assert_eq!(large_arc.weight, expanded.weight);
        assert_eq!(large_arc.nextstate, expanded.nextstate);
    }

    #[test]
    fn test_compact_element_arc_variant() {
        let element = CompactElement::Arc {
            ilabel: 100,
            olabel: 200,
            weight: TropicalWeight::new(2.5),
            nextstate: 300,
        };

        if let CompactElement::Arc {
            ilabel,
            olabel,
            weight,
            nextstate,
        } = element
        {
            assert_eq!(ilabel, 100);
            assert_eq!(olabel, 200);
            assert_eq!(weight, TropicalWeight::new(2.5));
            assert_eq!(nextstate, 300);
        } else {
            panic!("Expected Arc variant");
        }
    }

    #[test]
    fn test_compact_element_weight_variant() {
        let element = CompactElement::Weight(TropicalWeight::new(42.0));

        if let CompactElement::Weight(weight) = element {
            assert_eq!(weight, TropicalWeight::new(42.0));
        } else {
            panic!("Expected Weight variant");
        }
    }

    #[test]
    #[should_panic(expected = "Expected arc element")]
    fn test_default_compactor_expand_panic_on_weight() {
        let weight_element = CompactElement::Weight(TropicalWeight::new(1.0));
        let compactor = DefaultCompactor::<TropicalWeight>::default();
        compactor.expand(&weight_element);
    }

    #[test]
    #[should_panic(expected = "Expected weight element")]
    fn test_default_compactor_expand_weight_panic_on_arc() {
        let arc_element = CompactElement::Arc {
            ilabel: 1,
            olabel: 2,
            weight: TropicalWeight::new(1.0),
            nextstate: 3,
        };
        let compactor = DefaultCompactor::<TropicalWeight>::default();
        compactor.expand_weight(&arc_element);
    }

    #[test]
    fn test_compact_state_structure() {
        let state = CompactState {
            arcs_start: 100,
            weights_start: 7,
            num_arcs: 5,
            num_elements: 5,
        };

        assert_eq!(state.arcs_start, 100);
        assert_eq!(state.weights_start, 7);
        assert_eq!(state.num_arcs, 5);

        let empty = CompactState {
            arcs_start: 0,
            weights_start: 0,
            num_arcs: 0,
            num_elements: 0,
        };

        assert_eq!(empty.arcs_start, 0);
        assert_eq!(empty.num_arcs, 0);
        // four 32-bit fields; final weights are kept in their own array
        assert_eq!(std::mem::size_of::<CompactState>(), 16);
    }

    #[test]
    fn test_compact_arc_iterator_empty() {
        let data: Vec<CompactElement<TropicalWeight>> = vec![];
        let compactor = DefaultCompactor::<TropicalWeight>::default();
        let mut iter: CompactArcIterator<'_, TropicalWeight, DefaultCompactor<TropicalWeight>> =
            CompactArcIterator::new(std::borrow::Cow::Borrowed(&data[..]), &compactor);

        assert_eq!(iter.next(), None);
        assert_eq!(iter.next(), None); // Should stay None

        // Test reset
        iter.reset();
        assert_eq!(iter.next(), None);
    }

    #[test]
    fn test_compact_arc_iterator_with_data() {
        let arc1 = Arc::new(1, 2, TropicalWeight::new(1.0), 10);
        let arc2 = Arc::new(3, 4, TropicalWeight::new(2.0), 20);

        let compactor = DefaultCompactor::<TropicalWeight>::default();
        let data = [compactor.compact(&arc1), compactor.compact(&arc2)];

        let mut iter: CompactArcIterator<'_, TropicalWeight, DefaultCompactor<TropicalWeight>> =
            CompactArcIterator::new(std::borrow::Cow::Borrowed(&data[..]), &compactor);

        // First arc
        let first = iter.next().unwrap();
        assert_eq!(first.ilabel, arc1.ilabel);
        assert_eq!(first.olabel, arc1.olabel);
        assert_eq!(first.weight, arc1.weight);
        assert_eq!(first.nextstate, arc1.nextstate);

        // Second arc
        let second = iter.next().unwrap();
        assert_eq!(second.ilabel, arc2.ilabel);
        assert_eq!(second.olabel, arc2.olabel);
        assert_eq!(second.weight, arc2.weight);
        assert_eq!(second.nextstate, arc2.nextstate);

        // No more arcs
        assert_eq!(iter.next(), None);
    }

    #[test]
    fn test_compact_arc_iterator_reset() {
        let arc = Arc::new(1, 2, TropicalWeight::new(1.0), 10);
        let compactor = DefaultCompactor::<TropicalWeight>::default();
        let data = [compactor.compact(&arc)];

        let mut iter: CompactArcIterator<'_, TropicalWeight, DefaultCompactor<TropicalWeight>> =
            CompactArcIterator::new(std::borrow::Cow::Borrowed(&data[..]), &compactor);

        // Consume the iterator
        assert!(iter.next().is_some());
        assert!(iter.next().is_none());

        // Reset and try again
        iter.reset();
        assert!(iter.next().is_some());
        assert!(iter.next().is_none());
    }

    #[test]
    fn test_compact_arc_iterator_partial_range() {
        let arcs = [
            Arc::new(1, 1, TropicalWeight::new(1.0), 1),
            Arc::new(2, 2, TropicalWeight::new(2.0), 2),
            Arc::new(3, 3, TropicalWeight::new(3.0), 3),
            Arc::new(4, 4, TropicalWeight::new(4.0), 4),
        ];

        let compactor = DefaultCompactor::<TropicalWeight>::default();
        let data: Vec<_> = arcs.iter().map(|arc| compactor.compact(arc)).collect();

        // Iterator for arcs 1-2 (middle range): a state's iterator holds its
        // own elements
        let mut iter: CompactArcIterator<'_, TropicalWeight, DefaultCompactor<TropicalWeight>> =
            CompactArcIterator::new(std::borrow::Cow::Borrowed(&data[1..3]), &compactor);

        // Should get arc 2 (index 1)
        let first = iter.next().unwrap();
        assert_eq!(first.ilabel, 2);
        assert_eq!(first.weight, TropicalWeight::new(2.0));

        // Should get arc 3 (index 2)
        let second = iter.next().unwrap();
        assert_eq!(second.ilabel, 3);
        assert_eq!(second.weight, TropicalWeight::new(3.0));

        // Should be done
        assert!(iter.next().is_none());

        // reset goes back to the state's first arc, not the first arc of the
        // machine (the iterator used to reset to element 0 of all the data)
        iter.reset();
        assert_eq!(iter.next().unwrap().ilabel, 2);
    }

    #[test]
    fn test_compact_fst_default_trait() {
        let fst1 = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::default();
        let fst2 = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();

        assert_eq!(fst1.num_states(), fst2.num_states());
        assert_eq!(fst1.start(), fst2.start());
        assert_eq!(fst1.states.len(), fst2.states.len());
        assert_eq!(fst1.data.len(), fst2.data.len());
    }

    #[test]
    fn test_compact_fst_memory_efficiency_concept() {
        // This test demonstrates the concept of memory efficiency
        // In practice, CompactFst should use less memory than VectorFst
        // for large FSTs due to compression

        let mut compact_fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
        let mut vector_fst = VectorFst::<TropicalWeight>::new();

        // Add same states to both
        for _ in 0..10 {
            compact_fst.add_state();
            vector_fst.add_state();
        }

        compact_fst.set_final_weight(9, Some(TropicalWeight::new(1.0)));
        vector_fst.set_final(9, TropicalWeight::new(1.0));

        assert_eq!(compact_fst.num_states(), vector_fst.num_states());

        // Both should have the same final weight
        assert_eq!(
            compact_fst.final_weight(9).copied(),
            vector_fst.final_weight(9).copied()
        );
    }

    #[test]
    fn test_compact_fst_type_compatibility() {
        // Test that CompactFst works with different semiring types

        // TropicalWeight
        let _tropical_fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();

        // LogWeight
        let _log_fst = CompactFst::<LogWeight, DefaultCompactor<LogWeight>>::new();

        // BooleanWeight
        let _bool_fst = CompactFst::<BooleanWeight, DefaultCompactor<BooleanWeight>>::new();

        // ProbabilityWeight
        let _prob_fst = CompactFst::<ProbabilityWeight, DefaultCompactor<ProbabilityWeight>>::new();

        // All should compile and create successfully
        // Test passes if no panic occurs
    }

    #[test]
    fn test_bit_pack_compactor_creation() {
        // Test bit-packing compactor with various configurations

        // Small alphabet (7-bit ASCII)
        let ascii_compactor = BitPackCompactor::<TropicalWeight>::new(7, 7, 10);
        assert_eq!(ascii_compactor.ilabel_bits, 7);
        assert_eq!(ascii_compactor.olabel_bits, 7);
        assert_eq!(ascii_compactor.state_bits, 10);
        assert_eq!(ascii_compactor.weight_bits, 40); // 64 - 7 - 7 - 10

        // Phoneme FST (8-bit labels, 12-bit states)
        let phoneme_compactor = BitPackCompactor::<TropicalWeight>::new(8, 8, 12);
        assert_eq!(phoneme_compactor.ilabel_bits, 8);
        assert_eq!(phoneme_compactor.olabel_bits, 8);
        assert_eq!(phoneme_compactor.state_bits, 12);
        assert_eq!(phoneme_compactor.weight_bits, 36); // 64 - 8 - 8 - 12

        // Maximum valid configuration (16-bit each, total 48 bits)
        let max_compactor = BitPackCompactor::<TropicalWeight>::new(16, 16, 16);
        assert_eq!(max_compactor.weight_bits, 16); // 64 - 48
    }

    #[test]
    #[should_panic(expected = "Label and state bits must fit in 48 bits")]
    fn test_bit_pack_compactor_too_many_bits() {
        // Should panic if total bits exceed 48 (leaving < 16 for weight)
        BitPackCompactor::<TropicalWeight>::new(20, 20, 20); // 60 bits total
    }

    #[test]
    fn test_quantized_compactor_creation() {
        // Linear quantization
        let linear_compactor = QuantizedCompactor::<TropicalWeight>::new(
            QuantizationMode::Linear {
                min: 0.0,
                max: 100.0,
            },
            256,
        );
        assert_eq!(linear_compactor.levels, 256);

        // Logarithmic quantization
        let log_compactor = QuantizedCompactor::<TropicalWeight>::new(
            QuantizationMode::Logarithmic {
                min: 0.001,
                max: 1000.0,
            },
            1024,
        );
        assert_eq!(log_compactor.levels, 1024);

        // Maximum levels
        let max_compactor = QuantizedCompactor::<TropicalWeight>::new(
            QuantizationMode::Linear {
                min: -1.0,
                max: 1.0,
            },
            65_536,
        );
        assert_eq!(max_compactor.levels, 65_536);
    }

    #[test]
    #[should_panic(expected = "Levels must be between 4 and 65536")]
    fn test_quantized_compactor_invalid_levels() {
        // too few levels: three codes are reserved for +inf, -inf and NaN,
        // so at least one more is needed for finite values
        QuantizedCompactor::<TropicalWeight>::new(
            QuantizationMode::Linear { min: 0.0, max: 1.0 },
            3,
        );
    }

    #[test]
    fn test_delta_compactor_elements() {
        let arc = Arc::new(100, 200, TropicalWeight::new(1.5), 300);
        let compactor = DeltaCompactor::<TropicalWeight>::default();

        // Test absolute encoding
        let absolute = compactor.compact(&arc);
        match &absolute {
            DeltaElement::Absolute {
                ilabel,
                olabel,
                weight,
                nextstate,
            } => {
                assert_eq!(*ilabel, 100);
                assert_eq!(*olabel, 200);
                assert_eq!(*weight, TropicalWeight::new(1.5));
                assert_eq!(*nextstate, 300);
            }
            _ => panic!("Expected Absolute variant"),
        }

        // Test expansion
        let expanded = compactor.expand(&absolute);
        assert_eq!(expanded.ilabel, arc.ilabel);
        assert_eq!(expanded.olabel, arc.olabel);
        assert_eq!(expanded.weight, arc.weight);
        assert_eq!(expanded.nextstate, arc.nextstate);

        // a lone delta is taken from the arc (0, 0, one, 0): (10, 5, 0.5, 1)
        let delta = DeltaElement::Delta {
            ilabel_delta: 10,
            olabel_delta: 5,
            weight: Some(TropicalWeight::new(0.5)),
            nextstate_delta: 1,
        };
        assert_eq!(
            compactor.expand(&delta),
            Arc::new(10, 5, TropicalWeight::new(0.5), 1)
        );
        // without a weight it takes the base's, one
        let delta = DeltaElement::Delta {
            ilabel_delta: 10,
            olabel_delta: 5,
            weight: None,
            nextstate_delta: 1,
        };
        assert_eq!(
            compactor.expand(&delta),
            Arc::new(10, 5, TropicalWeight::one(), 1)
        );
        // after an arc it is taken from that arc: (100 + 10, 200 + 5, 1.5, 300 + 1)
        assert_eq!(
            compactor.expand_nth_after(&delta, 0, std::slice::from_ref(&arc)),
            Arc::new(110, 205, TropicalWeight::new(1.5), 301)
        );
        // a difference that leaves the range of u32 has no arc: 0 - 5 < 0
        let below = DeltaElement::Delta {
            ilabel_delta: 10,
            olabel_delta: -5,
            weight: None,
            nextstate_delta: 1,
        };
        assert_eq!(
            DeltaCompactor::apply_delta(&Arc::new(0, 0, TropicalWeight::one(), 0), &below),
            None
        );
    }

    #[test]
    #[should_panic(expected = "stays in range")]
    fn test_delta_compactor_refuses_a_delta_below_zero() {
        // 0 - 5 is not a label: the element was not stored by compact_arcs
        let compactor = DeltaCompactor::<TropicalWeight>::default();
        compactor.expand(&DeltaElement::Delta {
            ilabel_delta: 10,
            olabel_delta: -5,
            weight: None,
            nextstate_delta: 1,
        });
    }

    #[test]
    fn test_delta_compactor_stores_deltas() {
        // arcs 1 -> 2 -> 3 with one weight, then a jump past i16 and a new
        // weight: absolute, delta (1, 1, None, 1), delta (1, 1, None, 1),
        // absolute (70000 - 3 > 32767), delta (1, 0, Some(2), 0)
        let w = TropicalWeight::new;
        let arcs = vec![
            Arc::new(1, 1, w(1.0), 1),
            Arc::new(2, 2, w(1.0), 2),
            Arc::new(3, 3, w(1.0), 3),
            Arc::new(70_000, 3, w(1.0), 3),
            Arc::new(70_001, 3, w(2.0), 3),
        ];
        let compactor = DeltaCompactor::<TropicalWeight>::default();
        let mut out = Vec::new();
        compactor.compact_arcs(&arcs, &mut out);
        let unit = DeltaElement::Delta {
            ilabel_delta: 1,
            olabel_delta: 1,
            weight: None,
            nextstate_delta: 1,
        };
        assert!(matches!(out[0], DeltaElement::Absolute { ilabel: 1, .. }));
        assert_eq!(out[1], unit);
        assert_eq!(out[2], unit);
        assert!(matches!(
            out[3],
            DeltaElement::Absolute { ilabel: 70_000, .. }
        ));
        assert_eq!(
            out[4],
            DeltaElement::Delta {
                ilabel_delta: 1,
                olabel_delta: 0,
                weight: Some(w(2.0)),
                nextstate_delta: 0,
            }
        );
        // packed: header and one byte per difference for a delta without a
        // weight (4 bytes); header, 3 + 1 + 1 varint bytes and a weight for
        // the absolute 70000 (70000 needs 17 bits, 3 bytes)
        let (mut bytes, mut weights) = (Vec::new(), Vec::new());
        compactor.pack(&out[1], &mut bytes, &mut weights);
        assert_eq!((bytes.len(), weights.len()), (4, 0));
        bytes.clear();
        compactor.pack(&out[3], &mut bytes, &mut weights);
        assert_eq!((bytes.len(), weights.len()), (6, 1));
        // and the machine decodes them
        let mut f = crate::fst::VectorFst::<TropicalWeight>::new();
        let q = f.add_state();
        f.add_state();
        f.add_state();
        f.add_state();
        for a in &arcs {
            f.add_arc(q, a.clone());
        }
        let c = CompactFst::<_, DeltaCompactor<_>>::from_fst(&f);
        assert_eq!(c.arcs(q).collect::<Vec<_>>(), arcs);
        assert_eq!(&c.state_elements(q)[..], &out[..]);
    }

    fn encode_varint(value: u32) -> Vec<u8> {
        let mut out = Vec::new();
        push_varint(&mut out, value);
        assert_eq!(out.len(), varint_len(value));
        out
    }

    fn decode_varint(bytes: &[u8]) -> u32 {
        let (v, n) = read_varint(bytes).expect("a whole varint");
        assert_eq!(n, bytes.len());
        v
    }

    #[test]
    fn test_varint_encoding() {
        // Test small values (1 byte)
        assert_eq!(encode_varint(0), vec![0x00]);
        assert_eq!(encode_varint(127), vec![0x7F]);

        // Test medium values (2 bytes)
        assert_eq!(encode_varint(128), vec![0x80, 0x01]);
        assert_eq!(encode_varint(300), vec![0xAC, 0x02]);

        // Test larger values
        assert_eq!(encode_varint(16_384), vec![0x80, 0x80, 0x01]);

        // Test round-trip encoding/decoding
        for value in [0, 1, 127, 128, 255, 256, 1000, 10_000, 100_000, 1_000_000] {
            let encoded = encode_varint(value);
            let decoded = decode_varint(&encoded);
            assert_eq!(decoded, value, "Round-trip failed for {value}");
        }
    }

    #[test]
    fn test_varint_compactor() {
        let arc = Arc::new(42, 128, TropicalWeight::new(std::f32::consts::PI), 1000);
        let compactor = VarIntCompactor::<TropicalWeight>::default();

        // Test compression
        let compressed = compactor.compact(&arc);
        assert_eq!(compressed.ilabel, 42);
        assert_eq!(compressed.olabel, 128);
        assert_eq!(compressed.weight, TropicalWeight::new(std::f32::consts::PI));
        assert_eq!(compressed.nextstate, 1000);
        // packed: 42 in one byte, 128 = 0b1_0000000 as [0x80, 0x01], 1000 =
        // 0b111_1101000 as [0xE8, 0x07]; the weight apart
        let (mut bytes, mut weights) = (Vec::new(), Vec::new());
        compactor.pack(&compressed, &mut bytes, &mut weights);
        assert_eq!(bytes, vec![42, 0x80, 0x01, 0xE8, 0x07]);
        assert_eq!(weights, vec![TropicalWeight::new(std::f32::consts::PI)]);
        assert_eq!(
            compactor.unpack(&bytes, &weights),
            Some((compressed.clone(), 5, 1))
        );
        // a truncated element is refused
        assert_eq!(compactor.unpack(&bytes[..2], &weights), None);

        // Test expansion
        let expanded = compactor.expand(&compressed);
        assert_eq!(expanded.ilabel, arc.ilabel);
        assert_eq!(expanded.olabel, arc.olabel);
        assert_eq!(expanded.weight, arc.weight);
        assert_eq!(expanded.nextstate, arc.nextstate);
    }

    #[test]
    fn test_varint_compactor_large_values() {
        // Test with maximum u32 values
        let large_arc = Arc::new(
            u32::MAX,
            u32::MAX - 1,
            TropicalWeight::new(999.9),
            u32::MAX - 2,
        );
        let compactor = VarIntCompactor::<TropicalWeight>::default();

        let compressed = compactor.compact(&large_arc);
        let expanded = compactor.expand(&compressed);

        assert_eq!(expanded.ilabel, large_arc.ilabel);
        assert_eq!(expanded.olabel, large_arc.olabel);
        assert_eq!(expanded.weight, large_arc.weight);
        assert_eq!(expanded.nextstate, large_arc.nextstate);
    }

    #[test]
    fn test_multiple_compactor_types() {
        // Verify that different compactor types can be used with CompactFst

        // Default compactor
        let _default_fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();

        // Delta compactor
        let _delta_fst = CompactFst::<TropicalWeight, DeltaCompactor<TropicalWeight>>::new();

        // VarInt compactor
        let _varint_fst = CompactFst::<TropicalWeight, VarIntCompactor<TropicalWeight>>::new();

        // All should compile and create successfully
    }

    #[test]
    fn test_quantization_mode_variants() {
        // Test that both quantization modes can be created
        let linear_mode = QuantizationMode::Linear {
            min: -10.0,
            max: 10.0,
        };
        let log_mode = QuantizationMode::Logarithmic {
            min: 0.001,
            max: 1000.0,
        };

        match linear_mode {
            QuantizationMode::Linear { min, max } => {
                assert_eq!(min, -10.0);
                assert_eq!(max, 10.0);
            }
            _ => panic!("Expected Linear variant"),
        }

        match log_mode {
            QuantizationMode::Logarithmic { min, max } => {
                assert_eq!(min, 0.001);
                assert_eq!(max, 1000.0);
            }
            _ => panic!("Expected Logarithmic variant"),
        }
    }

    #[test]
    fn test_bitpack_compactor_round_trip() {
        // Test round-trip compression with BitPackCompactor for TropicalWeight
        let original_arc = Arc::new(100, 200, TropicalWeight::new(5.5), 300);
        let compactor = BitPackCompactor::<TropicalWeight>::default();

        let compressed = compactor.compact(&original_arc);
        let expanded = compactor.expand(&compressed);

        // Labels and nextstate should be preserved (masked to 16 bits)
        assert_eq!(expanded.ilabel, 100);
        assert_eq!(expanded.olabel, 200);
        assert_eq!(expanded.nextstate, 300);

        // Weight will be quantized but should be close
        let weight_diff = (expanded.weight.value() - 5.5).abs();
        assert!(
            weight_diff <= 1.0,
            "Weight should be reasonably close after quantization"
        );
    }

    #[test]
    fn test_bitpack_compactor_large_values() {
        // Test with values that exceed 16-bit limits
        let large_arc = Arc::new(0x1_FFFF, 0x2_FFFF, TropicalWeight::new(99_999.0), 0x3_FFFF);
        let compactor = BitPackCompactor::<TropicalWeight>::default();

        let compressed = compactor.compact(&large_arc);
        let expanded = compactor.expand(&compressed);

        // Values should be masked to 16 bits
        assert_eq!(expanded.ilabel, 0x1FFFF & 0xFFFF); // Lower 16 bits
        assert_eq!(expanded.olabel, 0x2FFFF & 0xFFFF);
        assert_eq!(expanded.nextstate, 0x3FFFF & 0xFFFF);
    }

    #[test]
    fn test_bitpack_compactor_infinity_weight() {
        let inf_arc = Arc::new(1, 2, TropicalWeight::zero(), 3); // zero() is infinity in tropical
        let compactor = BitPackCompactor::<TropicalWeight>::default();

        let compressed = compactor.compact(&inf_arc);
        let expanded = compactor.expand(&compressed);

        // Infinity should map back to zero (infinity in tropical semiring)
        assert!(num_traits::Zero::is_zero(&expanded.weight));
    }

    #[test]
    fn test_quantized_compactor_linear_mode() {
        let mode = QuantizationMode::Linear {
            min: 0.0,
            max: 10.0,
        };
        let levels = 256u32;

        // Test various weight values
        let test_weights = [0.0, 2.5, 5.0, 7.5, 10.0, 15.0]; // Last one exceeds range

        for &weight_val in &test_weights {
            let quantized = QuantizedCompactor::<TropicalWeight>::quantize_weight_value(
                weight_val, &mode, levels,
            );
            let dequantized = QuantizedCompactor::<TropicalWeight>::dequantize_weight_value(
                quantized, &mode, levels,
            );

            // Values within range should be close after round-trip
            if (0.0..=10.0).contains(&weight_val) {
                let error = (dequantized - weight_val).abs();
                assert!(
                    error <= 0.1,
                    "Round-trip error too large: {weight_val} -> {quantized} -> {dequantized}"
                );
            }
        }
    }

    #[test]
    fn test_quantized_compactor_logarithmic_mode() {
        let mode = QuantizationMode::Logarithmic {
            min: 0.1,
            max: 100.0,
        };
        let levels = 1024u32;

        let test_weights = [0.1, 1.0, 10.0, 100.0];

        for &weight_val in &test_weights {
            let quantized = QuantizedCompactor::<TropicalWeight>::quantize_weight_value(
                weight_val, &mode, levels,
            );
            let dequantized = QuantizedCompactor::<TropicalWeight>::dequantize_weight_value(
                quantized, &mode, levels,
            );

            // Logarithmic mode should preserve relative precision
            let relative_error = ((dequantized - weight_val) / weight_val).abs();
            assert!(
                relative_error <= 0.05,
                "Relative error too large: {} -> {} ({}% error)",
                weight_val,
                dequantized,
                relative_error * 100.0
            );
        }
    }

    #[test]
    fn test_quantized_compactor_infinity_handling() {
        let mode = QuantizationMode::Linear {
            min: 0.0,
            max: 100.0,
        };
        let levels = 256u32;

        // Test infinity quantization
        let quantized = QuantizedCompactor::<TropicalWeight>::quantize_weight_value(
            f64::INFINITY,
            &mode,
            levels,
        );
        assert_eq!(quantized, (levels - 1) as u16);

        let dequantized =
            QuantizedCompactor::<TropicalWeight>::dequantize_weight_value(quantized, &mode, levels);
        assert!(dequantized.is_infinite());
    }

    #[test]
    fn test_delta_compactor_small_deltas() {
        let base_arc = Arc::new(100, 200, TropicalWeight::new(1.0), 300);
        let next_arc = Arc::new(101, 199, TropicalWeight::new(1.5), 302);

        let delta = DeltaCompactor::<TropicalWeight>::compute_delta(&next_arc, &base_arc);

        // Should use delta encoding for small differences
        match delta {
            DeltaElement::Delta {
                ilabel_delta,
                olabel_delta,
                nextstate_delta,
                ..
            } => {
                assert_eq!(ilabel_delta, 1); // 101 - 100
                assert_eq!(olabel_delta, -1); // 199 - 200
                assert_eq!(nextstate_delta, 2); // 302 - 300
            }
            _ => panic!("Expected Delta variant for small differences"),
        }

        // Test applying delta
        let applied =
            DeltaCompactor::<TropicalWeight>::apply_delta(&base_arc, &delta).expect("in range");
        assert_eq!(applied.ilabel, next_arc.ilabel);
        assert_eq!(applied.olabel, next_arc.olabel);
        assert_eq!(applied.nextstate, next_arc.nextstate);
        assert_eq!(applied.weight, next_arc.weight);
    }

    #[test]
    fn test_delta_compactor_large_deltas() {
        let base_arc = Arc::new(100, 200, TropicalWeight::new(1.0), 300);
        let far_arc = Arc::new(70_000, 80_000, TropicalWeight::new(2.0), 90_000);

        let delta = DeltaCompactor::<TropicalWeight>::compute_delta(&far_arc, &base_arc);

        // Should fall back to absolute encoding for large differences
        match delta {
            DeltaElement::Absolute {
                ilabel,
                olabel,
                nextstate,
                ..
            } => {
                assert_eq!(ilabel, 70_000);
                assert_eq!(olabel, 80_000);
                assert_eq!(nextstate, 90_000);
            }
            _ => panic!("Expected Absolute variant for large differences"),
        }
    }

    #[test]
    fn test_compact_fst_from_vector_fst() {
        // Create a simple VectorFst
        let mut vector_fst = VectorFst::<TropicalWeight>::new();
        let s0 = vector_fst.add_state();
        let s1 = vector_fst.add_state();
        let s2 = vector_fst.add_state();

        vector_fst.set_start(s0);
        vector_fst.set_final(s2, TropicalWeight::new(2.0));

        vector_fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
        vector_fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2));
        vector_fst.add_arc(s0, Arc::new(3, 3, TropicalWeight::new(1.5), s2));

        // Convert to CompactFst
        let compact_fst =
            CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::from_fst(&vector_fst);

        // Verify structure preservation
        assert_eq!(compact_fst.num_states(), vector_fst.num_states());
        assert_eq!(compact_fst.start(), vector_fst.start());

        // Verify final weights
        assert_eq!(compact_fst.final_weight(s2), vector_fst.final_weight(s2));
        assert!(compact_fst.final_weight(s0).is_none());
        assert!(compact_fst.final_weight(s1).is_none());

        // Verify arc counts
        assert_eq!(compact_fst.num_arcs(s0), vector_fst.num_arcs(s0));
        assert_eq!(compact_fst.num_arcs(s1), vector_fst.num_arcs(s1));
        assert_eq!(compact_fst.num_arcs(s2), vector_fst.num_arcs(s2));

        // Verify arcs are preserved (order might differ due to compression)
        let compact_arcs_s0: Vec<_> = compact_fst.arcs(s0).collect();
        let vector_arcs_s0: Vec<_> = vector_fst.arcs(s0).collect();
        assert_eq!(compact_arcs_s0.len(), vector_arcs_s0.len());
    }

    #[test]
    fn test_compact_fst_with_compactor() {
        // Test creating CompactFst with different compactors
        let _default_fst = CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::new();
        let _bit_packed_fst =
            CompactFst::with_compactor(BitPackCompactor::<TropicalWeight>::new(8, 8, 16));
        let _quantized_fst = CompactFst::with_compactor(QuantizedCompactor::<TropicalWeight>::new(
            QuantizationMode::Linear {
                min: 0.0,
                max: 100.0,
            },
            256,
        ));

        // All should create successfully
    }

    #[test]
    fn test_compression_ratio_concept() {
        // This test demonstrates the concept of compression
        // In practice, compression effectiveness varies by data characteristics

        let mut large_fst = VectorFst::<TropicalWeight>::new();

        // Create FST with many states and arcs
        for _i in 0..100 {
            large_fst.add_state();
        }
        large_fst.set_start(0);
        large_fst.set_final(99, TropicalWeight::one());

        // Add many arcs with small labels (good for bit-packing)
        for i in 0..99 {
            large_fst.add_arc(
                i,
                Arc::new(i % 10, i % 10, TropicalWeight::new((i % 20) as f32), i + 1),
            );
        }

        // Convert with different compactors
        let default_compact =
            CompactFst::<TropicalWeight, DefaultCompactor<TropicalWeight>>::from_fst(&large_fst);
        let bitpack_compact =
            CompactFst::<TropicalWeight, BitPackCompactor<TropicalWeight>>::from_fst(&large_fst);

        // Both should have same logical structure
        assert_eq!(default_compact.num_states(), bitpack_compact.num_states());
        assert_eq!(default_compact.start(), bitpack_compact.start());

        // Memory usage would differ in practice (CompactElement vs u64)
        assert_eq!(default_compact.data.len(), bitpack_compact.data.len());
    }

    #[test]
    fn test_varint_encoding_edge_cases() {
        // Test edge cases for varint encoding
        let edge_cases = [0, 1, 127, 128, 255, 256, 16_383, 16_384, u32::MAX];

        for &value in &edge_cases {
            let encoded = encode_varint(value);
            let decoded = decode_varint(&encoded);
            assert_eq!(decoded, value, "Varint round-trip failed for {value}");

            // Check expected encoding lengths
            match value {
                0..=127 => assert_eq!(encoded.len(), 1, "Single byte expected for {value}"),
                128..=16_383 => assert_eq!(encoded.len(), 2, "Two bytes expected for {value}"),
                16_384..=2_097_151 => {
                    assert_eq!(encoded.len(), 3, "Three bytes expected for {value}")
                }
                _ => assert!(encoded.len() <= 5, "Max 5 bytes for any u32"),
            }
        }
    }

    #[test]
    fn test_semiring_compatibility() {
        // Test that compression works with different semiring types

        // TropicalWeight (f32)
        let tropical_arc = Arc::new(1, 2, TropicalWeight::new(std::f32::consts::PI), 4);
        let compactor = BitPackCompactor::<TropicalWeight>::default();
        let _tropical_compressed = compactor.compact(&tropical_arc);

        // LogWeight (f64) - would need trait bound adjustments
        // This demonstrates the need for proper semiring compatibility

        // Test weight-only compression
        let weight = TropicalWeight::new(42.0);
        let compressed_weight = compactor.compact_weight(&weight);
        let expanded_weight = compactor.expand_weight(&compressed_weight);

        // Should be close after quantization
        let weight_diff = (expanded_weight.value() - 42.0).abs();
        assert!(
            weight_diff <= 1.0,
            "Weight round-trip should be reasonably accurate"
        );
    }
}
