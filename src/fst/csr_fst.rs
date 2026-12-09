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
//! # Arc search
//!
//! [`CsrFst::find_arcs`] returns the positions of a state's arcs with a given
//! input label; for tropical weights, [`CsrFst::best_arc`] finds the cheapest
//! arc, and [`CsrFst::arc_weight_sum`] and [`CsrFst::arc_weight_product`]
//! give the semiring sum and product of a state's arc weights. On x86_64
//! with AVX2, detected when called, each reads eight labels or costs at a
//! time from the parallel arrays; the results are the same on every
//! platform.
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
use crate::semiring::{Semiring, TropicalWeight};
use num_traits::Zero;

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

    /// Returns the positions of `state`'s arcs whose input label is
    /// `ilabel`, in ascending order. A position counts the state's arcs in
    /// the order [`arcs`](Fst::arcs) yields them, and indexes
    /// [`state_ilabels`](Self::state_ilabels) and the other per-state
    /// slices.
    ///
    /// The arcs need not be sorted. On x86_64 with AVX2 (detected when
    /// called) the labels are compared eight at a time; the result is the
    /// same on every platform.
    ///
    /// # Complexity
    ///
    /// $`O(d)`$ for a state with $`d`$ arcs.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::CsrFst;
    ///
    /// let mut f = VectorFst::<TropicalWeight>::new();
    /// let s = f.add_state();
    /// for label in [3, 1, 3, 2] {
    ///     f.add_arc(s, Arc::new(label, label, TropicalWeight::one(), s));
    /// }
    /// let csr = CsrFst::from_fst(&f)?;
    /// assert_eq!(csr.find_arcs(s, 3), vec![0, 2]);
    /// assert!(csr.find_arcs(s, 4).is_empty());
    /// # Ok::<(), arcweight::Error>(())
    /// ```
    pub fn find_arcs(&self, state: StateId, ilabel: Label) -> Vec<usize> {
        let labels = self.state_ilabels(state);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return unsafe { simd::find_arcs_by_ilabel_avx2(labels, ilabel) };
        }
        scalar::find_arcs_by_ilabel(labels, ilabel)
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

/// The costs of tropical weights: a [`TropicalWeight`] is one `f32` in
/// memory (`#[repr(transparent)]` over `OrderedFloat<f32>`, itself
/// transparent over `f32`).
fn costs(weights: &[TropicalWeight]) -> &[f32] {
    const _: () = assert!(
        std::mem::size_of::<TropicalWeight>() == std::mem::size_of::<f32>()
            && std::mem::align_of::<TropicalWeight>() == std::mem::align_of::<f32>()
    );
    // SAFETY: `TropicalWeight` is transparent over `f32` (checked above),
    // and every `f32` bit pattern is a valid weight.
    unsafe { std::slice::from_raw_parts(weights.as_ptr().cast::<f32>(), weights.len()) }
}

impl CsrFst<TropicalWeight> {
    /// Returns the position of `state`'s cheapest arc: the first arc whose
    /// cost is the least among the arcs whose cost is not NaN. Returns
    /// `None` when the state has no such arc. Positions are as in
    /// [`find_arcs`](Self::find_arcs).
    ///
    /// The arc's weight is [`arc_weight_sum`](Self::arc_weight_sum), the
    /// semiring sum of the state's arc weights, whenever there is one. On
    /// x86_64 with AVX2 (detected when called) the costs are compared eight
    /// at a time; the result is the same on every platform.
    ///
    /// # Complexity
    ///
    /// $`O(d)`$ for a state with $`d`$ arcs.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::CsrFst;
    ///
    /// let mut f = VectorFst::<TropicalWeight>::new();
    /// let s = f.add_state();
    /// for cost in [2.0, 0.5, 3.0, 0.5] {
    ///     f.add_arc(s, Arc::new(1, 1, TropicalWeight::new(cost), s));
    /// }
    /// let csr = CsrFst::from_fst(&f)?;
    /// assert_eq!(csr.best_arc(s), Some(1));
    /// assert_eq!(csr.arc_weight_sum(s), TropicalWeight::new(0.5));
    /// # Ok::<(), arcweight::Error>(())
    /// ```
    pub fn best_arc(&self, state: StateId) -> Option<usize> {
        let costs = costs(self.state_weights(state));
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return unsafe { simd::first_min_avx2(costs) };
        }
        scalar::first_min(costs)
    }

    /// Returns the semiring sum ($`\oplus`$, the least cost) of `state`'s
    /// arc weights: the weight of [`best_arc`](Self::best_arc), or the zero
    /// (cost `+∞`) when there is none. It equals folding
    /// [`plus`](Semiring::plus) over the arcs from the zero, bit for bit:
    /// of two equal costs the earlier arc's is kept (`-0` before `+0` gives
    /// `-0`), and a NaN cost is never the sum.
    ///
    /// # Complexity
    ///
    /// $`O(d)`$ for a state with $`d`$ arcs.
    pub fn arc_weight_sum(&self, state: StateId) -> TropicalWeight {
        match self.best_arc(state) {
            Some(p) => self.state_weights(state)[p],
            None => TropicalWeight::zero(),
        }
    }

    /// Returns the semiring product ($`\otimes`$, the total cost) of
    /// `state`'s arc weights, the one (cost `0`) for a state without arcs.
    /// A zero (cost `+∞`) among them makes the product zero, as in
    /// [`times`](Semiring::times), even beside a cost of `-∞`.
    ///
    /// Float addition is not associative, so the order of the additions is
    /// fixed and the same on every platform: the arcs before the last
    /// multiple of eight are multiplied into eight partial products (arc
    /// $`p`$ into product $`p \bmod 8`$, in order, each from the one), the
    /// partial products are combined as $`((q_0 q_4)(q_2 q_6))((q_1
    /// q_5)(q_3 q_7))`$, and the remaining arcs are multiplied in, in order.
    /// For a state with fewer than eight arcs this is the left-to-right
    /// product. The result can differ in the last bits from a left-to-right
    /// product of a longer row; a NaN result's payload is unspecified. On
    /// x86_64 with AVX2 (detected when called) the eight partial products
    /// are computed at once.
    ///
    /// # Complexity
    ///
    /// $`O(d)`$ for a state with $`d`$ arcs.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::CsrFst;
    ///
    /// let mut f = VectorFst::<TropicalWeight>::new();
    /// let s = f.add_state();
    /// for cost in [2.0, 0.5, 3.0] {
    ///     f.add_arc(s, Arc::new(1, 1, TropicalWeight::new(cost), s));
    /// }
    /// let csr = CsrFst::from_fst(&f)?;
    /// assert_eq!(csr.arc_weight_product(s), TropicalWeight::new(5.5));
    /// # Ok::<(), arcweight::Error>(())
    /// ```
    pub fn arc_weight_product(&self, state: StateId) -> TropicalWeight {
        let costs = costs(self.state_weights(state));
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return TropicalWeight::new(unsafe { simd::tropical_product_avx2(costs) });
        }
        TropicalWeight::new(scalar::tropical_product(costs))
    }
}

/// The arc searches on every platform; the AVX2 forms in [`simd`] return
/// the same results.
pub(crate) mod scalar {
    use super::Label;

    /// Positions of `ilabels` equal to `target`, ascending.
    pub(crate) fn find_arcs_by_ilabel(ilabels: &[Label], target: Label) -> Vec<usize> {
        ilabels
            .iter()
            .enumerate()
            .filter_map(|(p, &l)| (l == target).then_some(p))
            .collect()
    }

    /// Position of the first least cost that is not NaN.
    pub(crate) fn first_min(costs: &[f32]) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (p, &c) in costs.iter().enumerate() {
            if !c.is_nan() && best.is_none_or(|(_, b)| c < b) {
                best = Some((p, c));
            }
        }
        best.map(|(p, _)| p)
    }

    /// The tropical product of two costs: `+inf` (the zero) annihilates.
    #[inline]
    pub(crate) fn times(a: f32, b: f32) -> f32 {
        if a == f32::INFINITY || b == f32::INFINITY {
            f32::INFINITY
        } else {
            a + b
        }
    }

    /// Combines eight partial products in the fixed order
    /// `((q0 q4)(q2 q6))((q1 q5)(q3 q7))`.
    #[inline]
    pub(crate) fn combine(q: [f32; 8]) -> f32 {
        times(
            times(times(q[0], q[4]), times(q[2], q[6])),
            times(times(q[1], q[5]), times(q[3], q[7])),
        )
    }

    /// The tropical product of `costs` in the association documented at
    /// [`CsrFst::arc_weight_product`](super::CsrFst::arc_weight_product).
    pub(crate) fn tropical_product(costs: &[f32]) -> f32 {
        let body = costs.len() - costs.len() % 8;
        let mut q = [0.0f32; 8];
        for (p, &c) in costs[..body].iter().enumerate() {
            q[p % 8] = times(q[p % 8], c);
        }
        let mut r = combine(q);
        for &c in &costs[body..] {
            r = times(r, c);
        }
        r
    }
}

/// AVX2 forms of the arc searches in [`scalar`], with the same results.
#[cfg(target_arch = "x86_64")]
pub(crate) mod simd {
    use super::Label;
    use super::scalar::{combine, times};
    use std::arch::x86_64::*;

    /// Positions of `ilabels` equal to `target`, ascending.
    ///
    /// # Safety
    ///
    /// The CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn find_arcs_by_ilabel_avx2(ilabels: &[Label], target: Label) -> Vec<usize> {
        let mut matches = Vec::new();
        let wanted = _mm256_set1_epi32(target as i32);
        let len = ilabels.len();
        let mut i = 0;
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len`, and the load is unaligned.
            let labels = unsafe { _mm256_loadu_si256(ilabels.as_ptr().add(i).cast::<__m256i>()) };
            let cmp = _mm256_cmpeq_epi32(labels, wanted);
            let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u32;
            let mut m = mask;
            while m != 0 {
                matches.push(i + m.trailing_zeros() as usize);
                m &= m - 1;
            }
            i += 8;
        }
        matches.extend((i..len).filter(|&p| ilabels[p] == target));
        matches
    }

    /// Position of the first least cost that is not NaN.
    ///
    /// Each lane keeps the first least cost among its positions (and that
    /// position); the lanes are then compared by cost, ties going to the
    /// earlier position, and the remaining costs are scanned in order.
    ///
    /// # Safety
    ///
    /// The CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn first_min_avx2(costs: &[f32]) -> Option<usize> {
        let len = costs.len();
        if len > i32::MAX as usize {
            return super::scalar::first_min(costs);
        }
        let unset = _mm256_set1_epi32(-1);
        let mut acc = _mm256_set1_ps(f32::INFINITY);
        let mut idx = unset;
        let mut pos = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let eight = _mm256_set1_epi32(8);
        let mut i = 0;
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len`, and the load is unaligned.
            let w = unsafe { _mm256_loadu_ps(costs.as_ptr().add(i)) };
            // strictly less (false for NaN), or the lane's first cost that is not NaN
            let less = _mm256_cmp_ps::<_CMP_LT_OQ>(w, acc);
            let first = _mm256_and_ps(
                _mm256_castsi256_ps(_mm256_cmpeq_epi32(idx, unset)),
                _mm256_cmp_ps::<_CMP_ORD_Q>(w, w),
            );
            let take = _mm256_or_ps(less, first);
            acc = _mm256_blendv_ps(acc, w, take);
            idx = _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(idx),
                _mm256_castsi256_ps(pos),
                take,
            ));
            pos = _mm256_add_epi32(pos, eight);
            i += 8;
        }
        let mut lane_costs = [0.0f32; 8];
        let mut lane_pos = [0i32; 8];
        // SAFETY: both arrays hold eight lanes, and the stores are unaligned.
        unsafe {
            _mm256_storeu_ps(lane_costs.as_mut_ptr(), acc);
            _mm256_storeu_si256(lane_pos.as_mut_ptr().cast::<__m256i>(), idx);
        }
        let mut best: Option<(usize, f32)> = None;
        for (&p, &c) in lane_pos.iter().zip(&lane_costs) {
            if p < 0 {
                continue;
            }
            let p = p as usize;
            if best.is_none_or(|(bp, b)| c < b || (c == b && p < bp)) {
                best = Some((p, c));
            }
        }
        for (p, &c) in costs.iter().enumerate().skip(i) {
            if !c.is_nan() && best.is_none_or(|(_, b)| c < b) {
                best = Some((p, c));
            }
        }
        best.map(|(p, _)| p)
    }

    /// The tropical product of `costs` in the association of
    /// [`tropical_product`](super::scalar::tropical_product): eight lanes of
    /// partial products, each step `+inf` when either side is `+inf`.
    ///
    /// # Safety
    ///
    /// The CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn tropical_product_avx2(costs: &[f32]) -> f32 {
        let len = costs.len();
        let inf = _mm256_set1_ps(f32::INFINITY);
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len`, and the load is unaligned.
            let w = unsafe { _mm256_loadu_ps(costs.as_ptr().add(i)) };
            let zero = _mm256_or_ps(
                _mm256_cmp_ps::<_CMP_EQ_OQ>(acc, inf),
                _mm256_cmp_ps::<_CMP_EQ_OQ>(w, inf),
            );
            acc = _mm256_blendv_ps(_mm256_add_ps(acc, w), inf, zero);
            i += 8;
        }
        let mut q = [0.0f32; 8];
        // SAFETY: the array holds eight lanes, and the store is unaligned.
        unsafe { _mm256_storeu_ps(q.as_mut_ptr(), acc) };
        let mut r = combine(q);
        for &c in &costs[i..] {
            r = times(r, c);
        }
        r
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

    /// Costs drawn from the values where the rules differ: both zeros, both
    /// infinities, NaN, small integers (exact sums), fractions and values
    /// near overflow; rows long enough for several SIMD blocks and a tail.
    /// One row in five holds only zeros, NaN and `+inf`, and one only NaN
    /// and `+inf`.
    fn cost_rows() -> impl proptest::strategy::Strategy<Value = Vec<f32>> {
        use proptest::prelude::*;
        let cost = prop_oneof![
            Just(0.0f32),
            Just(-0.0f32),
            Just(f32::INFINITY),
            Just(f32::NEG_INFINITY),
            Just(f32::NAN),
            Just(f32::MAX),
            (-4i8..5).prop_map(f32::from),
            any::<f32>(),
            (-1.0e3f32..1.0e3),
        ];
        // rows of zeros, NaN and +inf only, where ties and the rule for a
        // least cost of +inf decide the result
        let edge = prop_oneof![
            Just(0.0f32),
            Just(-0.0f32),
            Just(f32::INFINITY),
            Just(f32::NAN),
        ];
        prop_oneof![
            3 => prop::collection::vec(cost, 0..41),
            1 => prop::collection::vec(edge, 0..41),
            1 => prop::collection::vec(prop_oneof![Just(f32::INFINITY), Just(f32::NAN)], 0..41),
        ]
    }

    /// Equal bits, or both NaN (a NaN's payload is unspecified).
    fn same_cost(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// The scalar forms against folds of the semiring operations.
    mod scalar_forms {
        use super::super::scalar;
        use super::{cost_rows, same_cost};
        use crate::semiring::{Semiring, TropicalWeight};
        use num_traits::{One, Zero};
        use proptest::prelude::*;

        proptest! {
            #![proptest_config(ProptestConfig { cases: 1024, ..ProptestConfig::default() })]

            #[test]
            fn first_min_gives_the_semiring_sum(costs in cost_rows()) {
                let fold = costs
                    .iter()
                    .fold(TropicalWeight::zero(), |a, &c| a.plus(&TropicalWeight::new(c)));
                let got = scalar::first_min(&costs).map_or(f32::INFINITY, |p| costs[p]);
                prop_assert_eq!(got.to_bits(), fold.value().to_bits());
                if let Some(p) = scalar::first_min(&costs) {
                    // no earlier cost is as small, no later one smaller
                    prop_assert!(costs[..p].iter().all(|&c| c.is_nan() || c > costs[p]));
                    prop_assert!(costs[p..].iter().all(|&c| c.is_nan() || c >= costs[p]));
                } else {
                    prop_assert!(costs.iter().all(|c| c.is_nan()));
                }
            }

            #[test]
            fn the_product_is_the_semiring_product(costs in cost_rows()) {
                let fold = costs
                    .iter()
                    .fold(TropicalWeight::one(), |a, &c| a.times(&TropicalWeight::new(c)));
                let got = scalar::tropical_product(&costs);
                if costs.len() < 8 || costs.iter().all(|c| c.fract() == 0.0 && c.abs() <= 4.0) {
                    // left to right, or exact sums: the association cannot show
                    prop_assert!(same_cost(got, *fold.value()), "{} vs {}", got, fold.value());
                }
                if costs.contains(&f32::INFINITY) {
                    prop_assert_eq!(got, f32::INFINITY);
                }
            }

            #[test]
            fn label_search_finds_every_match(labels in prop::collection::vec(0u32..4, 0..41), t in 0u32..4) {
                let got = scalar::find_arcs_by_ilabel(&labels, t);
                let want: Vec<usize> = (0..labels.len()).filter(|&p| labels[p] == t).collect();
                prop_assert_eq!(got, want);
            }
        }

        #[test]
        fn the_partial_products_combine_in_the_documented_order() {
            // 1e8 + 1 rounds back to 1e8 in f32 (the spacing there is 8), so
            // the order shows: the left fold stays at 1e8, while the partial
            // products add the ones in pairs and reach 1e8 + 8
            let mut costs = vec![1.0f32; 16];
            costs[0] = 1.0e8;
            let q0 = (0..2).fold(0.0f32, |a, k| scalar::times(a, costs[8 * k]));
            let mut q = [q0; 8];
            for (j, slot) in q.iter_mut().enumerate().skip(1) {
                *slot = scalar::times(costs[j], costs[j + 8]);
            }
            let want = scalar::times(
                scalar::times(scalar::times(q[0], q[4]), scalar::times(q[2], q[6])),
                scalar::times(scalar::times(q[1], q[5]), scalar::times(q[3], q[7])),
            );
            assert_eq!(scalar::tropical_product(&costs), want);
            let left = costs.iter().fold(0.0f32, |a, &c| scalar::times(a, c));
            assert_eq!(left, 1.0e8);
            assert_eq!(want, 1.0e8 + 8.0);
        }
    }

    /// The AVX2 forms against the scalar forms. Without AVX2 the forms
    /// cannot run; `ARCWEIGHT_REQUIRE_AVX2=1` makes that a failure.
    #[cfg(target_arch = "x86_64")]
    mod avx2_forms {
        use super::super::{scalar, simd};
        use super::{cost_rows, same_cost};
        use proptest::prelude::*;

        fn avx2() -> bool {
            let present = std::arch::is_x86_feature_detected!("avx2");
            assert!(
                present || std::env::var_os("ARCWEIGHT_REQUIRE_AVX2").is_none(),
                "ARCWEIGHT_REQUIRE_AVX2 is set and this CPU has no AVX2"
            );
            present
        }

        proptest! {
            #![proptest_config(ProptestConfig { cases: 2048, ..ProptestConfig::default() })]

            #[test]
            fn avx2_search_matches_the_scalar_search(
                labels in prop::collection::vec(0u32..4, 0..41),
                t in 0u32..4,
            ) {
                if avx2() {
                    // SAFETY: AVX2 is present.
                    let got = unsafe { simd::find_arcs_by_ilabel_avx2(&labels, t) };
                    prop_assert_eq!(got, scalar::find_arcs_by_ilabel(&labels, t));
                }
            }

            #[test]
            fn avx2_first_min_matches_the_scalar_one(costs in cost_rows()) {
                if avx2() {
                    // SAFETY: AVX2 is present.
                    let got = unsafe { simd::first_min_avx2(&costs) };
                    prop_assert_eq!(got, scalar::first_min(&costs));
                }
            }

            #[test]
            fn avx2_product_matches_the_scalar_one(costs in cost_rows()) {
                if avx2() {
                    // SAFETY: AVX2 is present.
                    let got = unsafe { simd::tropical_product_avx2(&costs) };
                    let want = scalar::tropical_product(&costs);
                    prop_assert!(same_cost(got, want), "{} vs {}", got, want);
                }
            }
        }

        #[test]
        fn avx2_first_min_breaks_ties_by_position_across_lanes() {
            if !avx2() {
                return;
            }
            // +0 in lane 3 of the first block, -0 in lane 1 of the second:
            // the earlier +0 is the sum, though -0 sits in a lower lane
            let mut costs = vec![5.0f32; 16];
            costs[3] = 0.0;
            costs[9] = -0.0;
            // SAFETY: AVX2 is present.
            assert_eq!(unsafe { simd::first_min_avx2(&costs) }, Some(3));
            costs.swap(3, 9);
            // SAFETY: as above.
            assert_eq!(unsafe { simd::first_min_avx2(&costs) }, Some(3));
        }

        #[test]
        fn avx2_first_min_finds_a_least_cost_of_infinity() {
            if !avx2() {
                return;
            }
            // the sum is +inf, the first arc that is not NaN carries it
            let mut costs = vec![f32::INFINITY; 16];
            costs[0] = f32::NAN;
            costs[1] = f32::NAN;
            // SAFETY: AVX2 is present.
            assert_eq!(unsafe { simd::first_min_avx2(&costs) }, Some(2));
            assert_eq!(scalar::first_min(&costs), Some(2));
            // SAFETY: as above.
            assert_eq!(unsafe { simd::first_min_avx2(&[f32::NAN; 9]) }, None);
        }
    }
}
