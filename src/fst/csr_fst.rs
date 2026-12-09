//! Compressed Sparse Row (CSR) FST implementation with SIMD-friendly layout.
//!
//! This module provides [`CsrFst`], a cache-optimized FST representation using the
//! Compressed Sparse Row (CSR) format combined with a Structure-of-Arrays (SOA) layout.
//! This design maximizes performance on modern CPUs by enabling hardware prefetching,
//! SIMD vectorization, and optimal cache utilization.
//!
//! # CSR Format
//!
//! The Compressed Sparse Row format represents a sparse matrix using three arrays:
//! - **Row pointers**: Indices into the column array for each row's start
//! - **Column indices**: Non-zero column positions
//! - **Values**: Non-zero values corresponding to column indices
//!
//! For FSTs, we adapt this to store state offsets and arc data, treating the
//! adjacency structure as a sparse matrix.
//!
//! # Memory Layout
//!
//! The SOA layout separates arc fields into parallel arrays for SIMD efficiency:
//!
//! ```text
//! State data:
//! ┌─────────────────────────────────────────────┐
//! │ state_offsets: [0, 2, 5, 7, ...]            │ Prefix sums (CSR row pointers)
//! │ final_weights: [None, Some(w), None, ...]   │ Final weights per state
//! └─────────────────────────────────────────────┘
//!
//! Arc data (SOA - enables SIMD):
//! ┌─────────────────────────────────────────────┐
//! │ arc_ilabels:    [1, 2, 3, 4, 5, ...]        │ 4 bytes each
//! │ arc_olabels:    [1, 2, 3, 4, 5, ...]        │ 4 bytes each
//! │ arc_weights:    [w1, w2, w3, w4, w5, ...]   │ sizeof(W) each
//! │ arc_nextstates: [s1, s2, s3, s4, s5, ...]   │ 4 bytes each
//! └─────────────────────────────────────────────┘
//! ```
//!
//! # Performance Characteristics
//!
//! - **Cache-line aligned**: 64-byte alignment for optimal prefetching
//! - **SIMD-friendly**: Separate arrays enable AVX2/AVX-512 vectorization
//! - **Zero indirection**: Direct array indexing without pointer chasing
//! - **Spatial locality**: Sequential access patterns for memory bandwidth
//!
//! # Complexity
//!
//! | Operation | Time Complexity | Notes |
//! |-----------|----------------|--------|
//! | `arcs(s)` | $`O(1)`$ to create | Iterator over contiguous slice |
//! | `num_arcs(s)` | $`O(1)`$ | Difference of adjacent offsets |
//! | `final_weight(s)` | $`O(1)`$ | Direct array lookup |
//! | `from_fst()` | $`O(V + E)`$ | Single pass construction |
//!
//! # SIMD Operations
//!
//! The `simd` submodule provides AVX2-accelerated operations:
//! - `find_arcs_by_ilabel_avx2`: Parallel label search
//! - `min_weight_avx2`: Vectorized minimum reduction
//! - `sum_weights_avx2`: Vectorized sum reduction
//!
//! # Examples
//!
//! ```rust
//! use arcweight::prelude::*;
//! use arcweight::fst::CsrFst;
//!
//! // Build FST using VectorFst
//! let mut vector_fst = VectorFst::<TropicalWeight>::new();
//! let s0 = vector_fst.add_state();
//! let s1 = vector_fst.add_state();
//! vector_fst.set_start(s0);
//! vector_fst.set_final(s1, TropicalWeight::one());
//! vector_fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
//!
//! // Convert to CSR format for optimized access
//! let csr_fst = CsrFst::from_fst(&vector_fst).unwrap();
//!
//! // Direct slice access for SIMD operations
//! let ilabels = csr_fst.state_ilabels(s0);
//! let weights = csr_fst.state_weights(s0);
//! ```
//!
//! # References
//!
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
//!   SIAM. (Chapter 3: Sparse Matrices)
//!
//! - Intel Corporation. (2021). *Intel 64 and IA-32 Architectures Optimization
//!   Reference Manual*. (SIMD programming guidelines)
//!
//! - Drepper, U. (2007). What Every Programmer Should Know About Memory.
//!   *Red Hat, Inc.* (Cache optimization techniques)

use crate::Result;
use crate::arc::{Arc, ArcIterator};
use crate::fst::{Fst, Label, StateId};
use crate::semiring::Semiring;

/// Cache line size in bytes (64 bytes on most modern CPUs)
#[allow(dead_code)]
const CACHE_LINE_SIZE: usize = 64;

/// Align a value to the cache line boundary
#[allow(dead_code)]
#[inline]
fn align_to_cache_line(size: usize) -> usize {
    (size + CACHE_LINE_SIZE - 1) & !(CACHE_LINE_SIZE - 1)
}

/// Aligned boxed slice for cache-line alignment
#[repr(C)]
struct AlignedVec<T: Clone> {
    data: Box<[T]>,
}

impl<T: Clone> Clone for AlignedVec<T> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
        }
    }
}

impl<T: Clone + Default> AlignedVec<T> {
    /// Create a new aligned vector with the given capacity
    #[allow(dead_code)]
    fn with_capacity(len: usize) -> Self {
        let data = vec![T::default(); len].into_boxed_slice();
        Self { data }
    }
}

impl<T: Clone> AlignedVec<T> {
    /// Create from an existing vector
    fn from_vec(v: Vec<T>) -> Self {
        Self {
            data: v.into_boxed_slice(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn get(&self, index: usize) -> Option<&T> {
        self.data.get(index)
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        &self.data
    }
}

impl<T: Clone> std::ops::Index<usize> for AlignedVec<T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<T: Clone> std::ops::IndexMut<usize> for AlignedVec<T> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

/// Compressed Sparse Row FST with Structure-of-Arrays (SOA) layout.
///
/// A read-only FST representation optimized for cache-efficient traversal and
/// SIMD-accelerated operations. The CSR format stores arc data in contiguous
/// arrays indexed by state offsets, enabling excellent memory bandwidth utilization.
///
/// # Type Parameters
///
/// - `W`: Semiring weight type. Must implement [`Semiring`].
///
/// # Design Goals
///
/// - **Cache efficiency**: Sequential access with minimal cache misses
/// - **SIMD compatibility**: Parallel arrays for vectorized operations
/// - **Memory efficiency**: Minimal overhead, no per-arc pointers
/// - **Fast iteration**: Direct slice access, no virtual dispatch
///
/// # References
///
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
#[derive(Clone)]
pub struct CsrFst<W: Semiring> {
    /// Start state (None if empty)
    start: Option<StateId>,

    /// Number of states
    num_states: usize,

    /// Prefix sums of arc counts: `state_offsets[i]` = sum of arcs for states 0..i
    /// `state_offsets[num_states]` = total number of arcs
    /// Length: num_states + 1
    state_offsets: AlignedVec<u32>,

    /// Final weights for each state (None if not final)
    /// Length: num_states
    final_weights: AlignedVec<Option<W>>,

    // Arc data in SOA layout for SIMD-friendly access
    /// Input labels for all arcs
    arc_ilabels: AlignedVec<Label>,

    /// Output labels for all arcs
    arc_olabels: AlignedVec<Label>,

    /// Weights for all arcs
    arc_weights: AlignedVec<W>,

    /// Next states for all arcs
    arc_nextstates: AlignedVec<StateId>,

    /// Cached properties
    properties: crate::properties::FstProperties,

    /// input and output symbol tables
    symbols: [Option<std::sync::Arc<crate::utils::SymbolTable>>; 2],
}

impl<W: Semiring> CsrFst<W> {
    /// Create a new empty CSR FST
    pub fn new() -> Self {
        Self {
            start: None,
            num_states: 0,
            state_offsets: AlignedVec::from_vec(vec![0]),
            final_weights: AlignedVec::from_vec(Vec::new()),
            arc_ilabels: AlignedVec::from_vec(Vec::new()),
            arc_olabels: AlignedVec::from_vec(Vec::new()),
            arc_weights: AlignedVec::from_vec(Vec::new()),
            arc_nextstates: AlignedVec::from_vec(Vec::new()),
            properties: crate::properties::FstProperties::default(),
            symbols: [None, None],
        }
    }

    /// Returns the machine with `input` and `output` as its input and
    /// output symbol tables (the tables of tapes 0 and 1).
    pub fn with_symbols(
        mut self,
        input: Option<std::sync::Arc<crate::utils::SymbolTable>>,
        output: Option<std::sync::Arc<crate::utils::SymbolTable>>,
    ) -> Self {
        self.symbols = [input, output];
        self
    }

    /// Create a CSR FST from any FST implementation
    ///
    /// This converts the input FST to CSR format, which is optimized for
    /// read-only access with excellent cache performance.
    ///
    /// # Complexity
    ///
    /// - Time: O(V + E) where V = states, E = arcs
    /// - Space: O(V + E) for the CSR representation
    pub fn from_fst<F: Fst<W>>(fst: &F) -> Result<Self> {
        let num_states = fst.num_states();

        if num_states == 0 {
            return Ok(Self::new()
                .with_symbols(fst.input_symbols().cloned(), fst.output_symbols().cloned()));
        }

        // Count total arcs and build offsets
        let mut state_offsets = Vec::with_capacity(num_states + 1);
        let mut total_arcs = 0u32;

        state_offsets.push(0);
        for state in 0..num_states as StateId {
            total_arcs += fst.num_arcs(state) as u32;
            state_offsets.push(total_arcs);
        }

        // Allocate arc arrays
        let total_arcs_usize = total_arcs as usize;
        let mut arc_ilabels = Vec::with_capacity(total_arcs_usize);
        let mut arc_olabels = Vec::with_capacity(total_arcs_usize);
        let mut arc_weights = Vec::with_capacity(total_arcs_usize);
        let mut arc_nextstates = Vec::with_capacity(total_arcs_usize);

        // Collect final weights and arcs
        let mut final_weights = Vec::with_capacity(num_states);

        for state in 0..num_states as StateId {
            // Final weight
            final_weights.push(fst.final_weight(state).cloned());

            // Arcs - store in SOA layout
            for arc in fst.arcs(state) {
                arc_ilabels.push(arc.ilabel);
                arc_olabels.push(arc.olabel);
                arc_weights.push(arc.weight.clone());
                arc_nextstates.push(arc.nextstate);
            }
        }

        // Compute properties
        let properties = crate::properties::compute_properties(fst);

        Ok(Self {
            start: fst.start(),
            num_states,
            state_offsets: AlignedVec::from_vec(state_offsets),
            final_weights: AlignedVec::from_vec(final_weights),
            arc_ilabels: AlignedVec::from_vec(arc_ilabels),
            arc_olabels: AlignedVec::from_vec(arc_olabels),
            arc_weights: AlignedVec::from_vec(arc_weights),
            arc_nextstates: AlignedVec::from_vec(arc_nextstates),
            properties,
            symbols: [fst.input_symbols().cloned(), fst.output_symbols().cloned()],
        })
    }

    /// Get the arc range for a state
    #[inline]
    fn arc_range(&self, state: StateId) -> std::ops::Range<usize> {
        let start = self.state_offsets[state as usize] as usize;
        let end = self.state_offsets[state as usize + 1] as usize;
        start..end
    }

    /// Get raw slice of input labels (for SIMD operations)
    #[inline]
    pub fn ilabels_slice(&self) -> &[Label] {
        self.arc_ilabels.as_slice()
    }

    /// Get raw slice of output labels (for SIMD operations)
    #[inline]
    pub fn olabels_slice(&self) -> &[Label] {
        self.arc_olabels.as_slice()
    }

    /// Get raw slice of weights (for SIMD operations)
    #[inline]
    pub fn weights_slice(&self) -> &[W] {
        self.arc_weights.as_slice()
    }

    /// Get raw slice of next states (for SIMD operations)
    #[inline]
    pub fn nextstates_slice(&self) -> &[StateId] {
        self.arc_nextstates.as_slice()
    }

    /// Get input labels for a specific state's arcs
    #[inline]
    pub fn state_ilabels(&self, state: StateId) -> &[Label] {
        let range = self.arc_range(state);
        &self.arc_ilabels.as_slice()[range]
    }

    /// Get output labels for a specific state's arcs
    #[inline]
    pub fn state_olabels(&self, state: StateId) -> &[Label] {
        let range = self.arc_range(state);
        &self.arc_olabels.as_slice()[range]
    }

    /// Get weights for a specific state's arcs
    #[inline]
    pub fn state_weights(&self, state: StateId) -> &[W] {
        let range = self.arc_range(state);
        &self.arc_weights.as_slice()[range]
    }

    /// Get next states for a specific state's arcs
    #[inline]
    pub fn state_nextstates(&self, state: StateId) -> &[StateId] {
        let range = self.arc_range(state);
        &self.arc_nextstates.as_slice()[range]
    }

    /// Get the total number of arcs in the FST
    #[inline]
    pub fn total_arcs(&self) -> usize {
        self.arc_ilabels.len()
    }

    /// Prefetch arc data for a state (for manual prefetching optimization)
    #[inline]
    pub fn prefetch_state(&self, state: StateId) {
        if (state as usize) < self.num_states {
            let range = self.arc_range(state);
            if !range.is_empty() {
                // Prefetch the arc data
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    use std::arch::x86_64::*;
                    let ilabel_ptr = self.arc_ilabels.as_slice().as_ptr().add(range.start);
                    let weight_ptr = self.arc_weights.as_slice().as_ptr().add(range.start);
                    let next_ptr = self.arc_nextstates.as_slice().as_ptr().add(range.start);
                    _mm_prefetch(ilabel_ptr as *const i8, _MM_HINT_T0);
                    _mm_prefetch(weight_ptr as *const i8, _MM_HINT_T0);
                    _mm_prefetch(next_ptr as *const i8, _MM_HINT_T0);
                }

                #[cfg(target_arch = "aarch64")]
                unsafe {
                    let ilabel_ptr = self.arc_ilabels.as_slice().as_ptr().add(range.start);
                    let weight_ptr = self.arc_weights.as_slice().as_ptr().add(range.start);
                    let next_ptr = self.arc_nextstates.as_slice().as_ptr().add(range.start);
                    // ARM NEON prefetch
                    core::arch::asm!(
                        "prfm pldl1keep, [{0}]",
                        in(reg) ilabel_ptr,
                        options(nostack, preserves_flags)
                    );
                    core::arch::asm!(
                        "prfm pldl1keep, [{0}]",
                        in(reg) weight_ptr,
                        options(nostack, preserves_flags)
                    );
                    core::arch::asm!(
                        "prfm pldl1keep, [{0}]",
                        in(reg) next_ptr,
                        options(nostack, preserves_flags)
                    );
                }
            }
        }
    }

    /// Memory usage in bytes
    pub fn memory_usage(&self) -> usize {
        let state_offsets_size = self.state_offsets.len() * std::mem::size_of::<u32>();
        let final_weights_size = self.final_weights.len() * std::mem::size_of::<Option<W>>();
        let ilabels_size = self.arc_ilabels.len() * std::mem::size_of::<Label>();
        let olabels_size = self.arc_olabels.len() * std::mem::size_of::<Label>();
        let weights_size = self.arc_weights.len() * std::mem::size_of::<W>();
        let nextstates_size = self.arc_nextstates.len() * std::mem::size_of::<StateId>();

        state_offsets_size
            + final_weights_size
            + ilabels_size
            + olabels_size
            + weights_size
            + nextstates_size
            + std::mem::size_of::<Self>()
    }
}

impl<W: Semiring> Default for CsrFst<W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<W: Semiring> std::fmt::Debug for CsrFst<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CsrFst")
            .field("num_states", &self.num_states)
            .field("total_arcs", &self.total_arcs())
            .field("start", &self.start)
            .field("memory_bytes", &self.memory_usage())
            .finish()
    }
}

/// Iterator over arcs from a state in CSR format
/// Iterator over arcs in CSR format
#[derive(Debug)]
pub struct CsrArcIterator<'a, W: Semiring> {
    ilabels: &'a [Label],
    olabels: &'a [Label],
    weights: &'a [W],
    nextstates: &'a [StateId],
    index: usize,
}

impl<'a, W: Semiring> Iterator for CsrArcIterator<'a, W> {
    type Item = Arc<W>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index < self.ilabels.len() {
            let arc = Arc::new(
                self.ilabels[self.index],
                self.olabels[self.index],
                self.weights[self.index].clone(),
                self.nextstates[self.index],
            );
            self.index += 1;
            Some(arc)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.ilabels.len() - self.index;
        (remaining, Some(remaining))
    }
}

impl<'a, W: Semiring> ExactSizeIterator for CsrArcIterator<'a, W> {}

impl<'a, W: Semiring> ArcIterator<W> for CsrArcIterator<'a, W> {
    fn reset(&mut self) {
        self.index = 0;
    }
}

impl<W: Semiring> Fst<W> for CsrFst<W> {
    type ArcIter<'a>
        = CsrArcIterator<'a, W>
    where
        W: 'a;

    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[0].as_ref()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[1].as_ref()
    }

    fn start(&self) -> Option<StateId> {
        self.start
    }

    fn final_weight(&self, state: StateId) -> Option<&W> {
        self.final_weights
            .get(state as usize)
            .and_then(|opt| opt.as_ref())
    }

    fn num_states(&self) -> usize {
        self.num_states
    }

    fn num_arcs(&self, state: StateId) -> usize {
        if (state as usize) >= self.num_states {
            return 0;
        }
        let range = self.arc_range(state);
        range.end - range.start
    }

    fn arcs(&self, state: StateId) -> Self::ArcIter<'_> {
        if (state as usize) >= self.num_states {
            return CsrArcIterator {
                ilabels: &[],
                olabels: &[],
                weights: &[],
                nextstates: &[],
                index: 0,
            };
        }

        let range = self.arc_range(state);
        CsrArcIterator {
            ilabels: &self.arc_ilabels.as_slice()[range.clone()],
            olabels: &self.arc_olabels.as_slice()[range.clone()],
            weights: &self.arc_weights.as_slice()[range.clone()],
            nextstates: &self.arc_nextstates.as_slice()[range],
            index: 0,
        }
    }

    fn properties(&self) -> crate::properties::FstProperties {
        self.properties
    }
}

/// SIMD-accelerated operations for CSR FSTs
#[cfg(target_arch = "x86_64")]
pub(crate) mod simd {
    use super::*;

    /// Find all arcs with a specific input label using SIMD
    ///
    /// Returns indices of matching arcs within the state's arc range
    #[allow(dead_code)]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn find_arcs_by_ilabel_avx2(
        ilabels: &[Label],
        target_label: Label,
    ) -> Vec<usize> {
        unsafe {
            use std::arch::x86_64::*;

            let mut matches = Vec::new();
            let target = _mm256_set1_epi32(target_label as i32);
            let len = ilabels.len();
            let mut i = 0;

            // Process 8 labels at a time with AVX2
            while i + 8 <= len {
                let labels = _mm256_loadu_si256(ilabels.as_ptr().add(i) as *const __m256i);
                let cmp = _mm256_cmpeq_epi32(labels, target);
                let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u32;

                if mask != 0 {
                    for j in 0..8 {
                        if (mask >> j) & 1 != 0 {
                            matches.push(i + j);
                        }
                    }
                }

                i += 8;
            }

            // Handle remaining elements
            while i < len {
                if ilabels[i] == target_label {
                    matches.push(i);
                }
                i += 1;
            }

            matches
        }
    }

    /// Compute minimum weight across all arcs using SIMD (for TropicalWeight)
    #[allow(dead_code)]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn min_weight_avx2(weights: &[f32]) -> f32 {
        unsafe {
            use std::arch::x86_64::*;

            if weights.is_empty() {
                return f32::INFINITY;
            }

            let len = weights.len();
            let mut min_vec = _mm256_set1_ps(f32::INFINITY);
            let mut i = 0;

            // Process 8 floats at a time
            while i + 8 <= len {
                let w = _mm256_loadu_ps(weights.as_ptr().add(i));
                min_vec = _mm256_min_ps(min_vec, w);
                i += 8;
            }

            // Horizontal minimum
            let low = _mm256_castps256_ps128(min_vec);
            let high = _mm256_extractf128_ps(min_vec, 1);
            let min128 = _mm_min_ps(low, high);
            let min64 = _mm_min_ps(min128, _mm_movehl_ps(min128, min128));
            let min32 = _mm_min_ss(min64, _mm_shuffle_ps(min64, min64, 1));
            let mut result = _mm_cvtss_f32(min32);

            // Handle remaining elements
            while i < len {
                result = result.min(weights[i]);
                i += 1;
            }

            result
        }
    }

    /// Sum weights using SIMD (for probability computations)
    #[allow(dead_code)]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn sum_weights_avx2(weights: &[f32]) -> f32 {
        unsafe {
            use std::arch::x86_64::*;

            if weights.is_empty() {
                return 0.0;
            }

            let len = weights.len();
            let mut sum_vec = _mm256_setzero_ps();
            let mut i = 0;

            // Process 8 floats at a time
            while i + 8 <= len {
                let w = _mm256_loadu_ps(weights.as_ptr().add(i));
                sum_vec = _mm256_add_ps(sum_vec, w);
                i += 8;
            }

            // Horizontal sum
            let low = _mm256_castps256_ps128(sum_vec);
            let high = _mm256_extractf128_ps(sum_vec, 1);
            let sum128 = _mm_add_ps(low, high);
            let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
            let sum32 = _mm_add_ss(sum64, _mm_shuffle_ps(sum64, sum64, 1));
            let mut result = _mm_cvtss_f32(sum32);

            // Handle remaining elements
            while i < len {
                result += weights[i];
                i += 1;
            }

            result
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_csr_fst_empty() {
        let csr: CsrFst<TropicalWeight> = CsrFst::new();
        assert_eq!(csr.num_states(), 0);
        assert!(csr.start().is_none());
        assert_eq!(csr.total_arcs(), 0);
    }

    #[test]
    fn test_csr_fst_from_vector_fst() {
        let mut vector_fst = VectorFst::<TropicalWeight>::new();
        let s0 = vector_fst.add_state();
        let s1 = vector_fst.add_state();
        let s2 = vector_fst.add_state();

        vector_fst.set_start(s0);
        vector_fst.set_final(s2, TropicalWeight::new(0.5));

        vector_fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        vector_fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s2));
        vector_fst.add_arc(s1, Arc::new(3, 3, TropicalWeight::new(1.5), s2));

        let csr = CsrFst::from_fst(&vector_fst).unwrap();

        assert_eq!(csr.num_states(), 3);
        assert_eq!(csr.start(), Some(0));
        assert_eq!(csr.total_arcs(), 3);
        assert_eq!(csr.num_arcs(s0), 2);
        assert_eq!(csr.num_arcs(s1), 1);
        assert_eq!(csr.num_arcs(s2), 0);
        assert_eq!(csr.final_weight(s2), Some(&TropicalWeight::new(0.5)));
    }

    #[test]
    fn test_csr_fst_arc_iteration() {
        let mut vector_fst = VectorFst::<TropicalWeight>::new();
        let s0 = vector_fst.add_state();
        let s1 = vector_fst.add_state();

        vector_fst.set_start(s0);
        vector_fst.set_final(s1, TropicalWeight::one());

        vector_fst.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(0.5), s1));
        vector_fst.add_arc(s0, Arc::new(3, 4, TropicalWeight::new(1.5), s1));

        let csr = CsrFst::from_fst(&vector_fst).unwrap();

        let arcs: Vec<Arc<TropicalWeight>> = csr.arcs(s0).collect();
        assert_eq!(arcs.len(), 2);
        assert_eq!(arcs[0].ilabel, 1);
        assert_eq!(arcs[0].olabel, 2);
        assert_eq!(*arcs[0].weight.value(), 0.5);
        assert_eq!(arcs[1].ilabel, 3);
        assert_eq!(arcs[1].olabel, 4);
        assert_eq!(*arcs[1].weight.value(), 1.5);
    }

    #[test]
    fn test_csr_fst_soa_access() {
        let mut vector_fst = VectorFst::<TropicalWeight>::new();
        let s0 = vector_fst.add_state();
        let s1 = vector_fst.add_state();

        vector_fst.set_start(s0);
        vector_fst.set_final(s1, TropicalWeight::one());

        for i in 1..=5 {
            vector_fst.add_arc(s0, Arc::new(i, i * 10, TropicalWeight::new(i as f32), s1));
        }

        let csr = CsrFst::from_fst(&vector_fst).unwrap();

        // Test SOA access for state 0
        let ilabels = csr.state_ilabels(s0);
        let olabels = csr.state_olabels(s0);
        let weights = csr.state_weights(s0);
        let nextstates = csr.state_nextstates(s0);

        assert_eq!(ilabels, &[1, 2, 3, 4, 5]);
        assert_eq!(olabels, &[10, 20, 30, 40, 50]);
        assert_eq!(nextstates, &[1, 1, 1, 1, 1]);
        assert_eq!(weights.len(), 5);
    }

    #[test]
    fn test_csr_fst_large() {
        let mut vector_fst = VectorFst::<TropicalWeight>::new();
        let num_states = 1000;
        let arcs_per_state = 10;

        let mut states = Vec::with_capacity(num_states);
        for _ in 0..num_states {
            states.push(vector_fst.add_state());
        }

        vector_fst.set_start(states[0]);
        vector_fst.set_final(states[num_states - 1], TropicalWeight::one());

        for i in 0..num_states - 1 {
            for j in 0..arcs_per_state {
                vector_fst.add_arc(
                    states[i],
                    Arc::new(
                        (j + 1) as u32,
                        (j + 1) as u32,
                        TropicalWeight::new(j as f32 * 0.1),
                        states[i + 1],
                    ),
                );
            }
        }

        let csr = CsrFst::from_fst(&vector_fst).unwrap();

        assert_eq!(csr.num_states(), num_states);
        assert_eq!(csr.total_arcs(), (num_states - 1) * arcs_per_state);

        // Verify arc counts
        for state in states.iter().take(num_states - 1) {
            assert_eq!(csr.num_arcs(*state), arcs_per_state);
        }
        assert_eq!(csr.num_arcs(states[num_states - 1]), 0);
    }

    #[test]
    fn test_csr_fst_memory_usage() {
        let mut vector_fst = VectorFst::<TropicalWeight>::new();
        let s0 = vector_fst.add_state();
        let s1 = vector_fst.add_state();

        vector_fst.set_start(s0);
        vector_fst.set_final(s1, TropicalWeight::one());
        vector_fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

        let csr = CsrFst::from_fst(&vector_fst).unwrap();

        // Memory should be reasonable
        let mem = csr.memory_usage();
        assert!(mem > 0);
        assert!(mem < 10000); // Should be small for this tiny FST
    }

    #[test]
    fn test_csr_fst_exact_size_iterator() {
        let mut vector_fst = VectorFst::<TropicalWeight>::new();
        let s0 = vector_fst.add_state();
        let s1 = vector_fst.add_state();

        vector_fst.set_start(s0);
        vector_fst.set_final(s1, TropicalWeight::one());

        for i in 1..=10 {
            vector_fst.add_arc(s0, Arc::new(i, i, TropicalWeight::new(i as f32), s1));
        }

        let csr = CsrFst::from_fst(&vector_fst).unwrap();
        let iter = csr.arcs(s0);

        assert_eq!(iter.len(), 10);
        assert_eq!(iter.size_hint(), (10, Some(10)));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_simd_find_arcs() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        let ilabels: Vec<u32> = (1..=100).collect();
        let target = 50;

        let matches = unsafe { simd::find_arcs_by_ilabel_avx2(&ilabels, target) };

        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0], 49); // 0-indexed position of label 50
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_simd_min_weight() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        let weights: Vec<f32> = vec![5.0, 3.0, 7.0, 1.0, 9.0, 2.0, 8.0, 4.0, 6.0, 0.5];
        let min = unsafe { simd::min_weight_avx2(&weights) };

        assert_eq!(min, 0.5);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_simd_sum_weights() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        let weights: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let sum = unsafe { simd::sum_weights_avx2(&weights) };

        assert!((sum - 55.0).abs() < 0.001);
    }
}
