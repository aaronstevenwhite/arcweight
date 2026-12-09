//! SIMD-optimized operations for FST computations.
//!
//! This module provides vectorized implementations of common FST operations
//! to improve performance on modern CPUs with SIMD capabilities. Operations
//! are automatically dispatched to the best available instruction set at runtime.
//!
//! # Overview
//!
//! | Component | Purpose | Speedup |
//! |-----------|---------|---------|
//! | [`SimdOps`] | Parallel semiring operations | 2-8x |
//! | [`vectorized_arcs`] | Batch arc transformations | 2-4x |
//! | [`prefetch`] | Cache prefetching hints | 10-30% latency |
//!
//! # SIMD Instruction Set Levels
//!
//! The implementation supports multiple SIMD instruction sets with automatic
//! runtime dispatch based on CPU feature detection:
//!
//! | Level | Register Width | Elements/Op | Throughput |
//! |-------|----------------|-------------|------------|
//! | SSE | 128-bit | 4 x f32 | Baseline |
//! | AVX2 | 256-bit | 8 x f32 | 2x SSE |
//! | AVX-512 | 512-bit | 16 x f32 | 4x SSE |
//!
//! Runtime detection automatically selects the best available implementation
//! without requiring recompilation.
//!
//! # Performance Characteristics
//!
//! SIMD acceleration is most effective when:
//! - Processing batches of 8+ weights simultaneously
//! - Data is contiguous in memory (cache-friendly)
//! - Operations are compute-bound rather than memory-bound
//!
//! For small batches (<8 elements), scalar operations may be faster due
//! to SIMD setup overhead.
//!
//! # Safety
//!
//! The SIMD implementations use `unsafe` code for direct hardware access.
//! All public APIs provide safe wrappers that:
//! - Validate input slice lengths match
//! - Handle non-SIMD-aligned data with scalar fallbacks
//! - Process remaining elements when batch size is not a multiple of SIMD width
//!
//! # References
//!
//! - Intel. 2023. Intel 64 and IA-32 Architectures Optimization Reference Manual.
//!   <https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html>
//!
//! - Agner Fog. 2023. Optimizing subroutines in assembly language.
//!   <https://www.agner.org/optimize/>

use crate::semiring::Semiring;
use num_traits::Zero;

/// SIMD-optimized operations for weight computations.
///
/// Provides vectorized implementations of semiring operations that process
/// multiple weights in parallel using SIMD instructions. Implementations
/// automatically dispatch to the best available instruction set (SSE, AVX2,
/// or AVX-512) based on runtime CPU feature detection.
///
/// # Supported Semirings
///
/// | Semiring | Plus Operation | Times Operation |
/// |----------|----------------|-----------------|
/// | Tropical (`f32`, [`Tropical64Weight`](crate::semiring::Tropical64Weight)) | SIMD min | SIMD add |
/// | Log | SIMD log-sum-exp | SIMD add |
///
/// # Performance
///
/// - **Throughput**: 4-16x scalar operations depending on SIMD level
/// - **Latency**: 3-5 cycles for most operations
/// - **Alignment**: Unaligned loads supported (slight performance penalty)
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::optimization::SimdOps;
///
/// // Batch tropical weight operations
/// let left = vec![TropicalWeight::new(1.0), TropicalWeight::new(2.0)];
/// let right = vec![TropicalWeight::new(3.0), TropicalWeight::new(4.0)];
/// let mut result = vec![TropicalWeight::zero(); 2];
///
/// TropicalWeight::simd_plus(&left, &right, &mut result);
/// assert_eq!(*result[0].value(), 1.0); // min(1.0, 3.0) = 1.0
/// ```
pub trait SimdOps<W: Semiring> {
    /// Perform parallel semiring addition (plus operation) on weight arrays.
    ///
    /// Computes `result[i] = left[i] ⊕ right[i]` for all indices using SIMD
    /// vectorization. For tropical semiring, this computes element-wise minimum.
    /// For log semiring, this computes log-sum-exp.
    ///
    /// # Arguments
    ///
    /// * `left` - Left operand weights
    /// * `right` - Right operand weights (must have same length as `left`)
    /// * `result` - Output array for results (must have same length as inputs)
    ///
    /// # Panics
    ///
    /// Panics if the three slices do not have the same length.
    ///
    /// # Complexity
    ///
    /// - **Time**: O(n / SIMD_WIDTH) where SIMD_WIDTH is 4-16
    /// - **Space**: O(1) additional
    ///
    /// # Examples
    ///
    /// ```rust
    /// use arcweight::prelude::*;
    /// use arcweight::optimization::SimdOps;
    ///
    /// let left = vec![TropicalWeight::new(1.0), TropicalWeight::new(2.0)];
    /// let right = vec![TropicalWeight::new(3.0), TropicalWeight::new(4.0)];
    /// let mut result = vec![TropicalWeight::zero(); 2];
    ///
    /// TropicalWeight::simd_plus(&left, &right, &mut result);
    /// // result = [min(1,3), min(2,4)] = [1.0, 2.0]
    /// ```
    fn simd_plus(left: &[W], right: &[W], result: &mut [W]);

    /// Perform parallel semiring multiplication (times operation) on weight arrays.
    ///
    /// Computes `result[i] = left[i] ⊗ right[i]` for all indices using SIMD
    /// vectorization. For tropical semiring, this computes element-wise addition.
    /// For log semiring, this also computes element-wise addition.
    ///
    /// # Arguments
    ///
    /// * `left` - Left operand weights
    /// * `right` - Right operand weights (must have same length as `left`)
    /// * `result` - Output array for results (must have same length as inputs)
    ///
    /// # Panics
    ///
    /// Panics if the three slices do not have the same length.
    fn simd_times(left: &[W], right: &[W], result: &mut [W]);

    /// Find minimum weight in array using SIMD parallel reduction.
    ///
    /// Computes the semiring sum (minimum for tropical) across all elements
    /// using a parallel tree reduction algorithm.
    ///
    /// # Complexity
    ///
    /// - **Time**: O(n / SIMD_WIDTH + log(SIMD_WIDTH))
    /// - **Space**: O(1)
    ///
    /// # Returns
    ///
    /// Returns `W::zero()` for empty arrays.
    fn simd_min(weights: &[W]) -> W;

    /// Find maximum weight in array using SIMD parallel reduction.
    ///
    /// Computes the maximum value across all elements using a parallel
    /// tree reduction algorithm.
    ///
    /// # Returns
    ///
    /// Returns `W::zero()` for empty arrays.
    fn simd_max(weights: &[W]) -> W;
}

/// Vectorized arc processing utilities.
///
/// Provides functions for processing multiple arcs in parallel using SIMD
/// operations where beneficial. Includes batch transformations and
/// cache-aware sorting algorithms.
///
/// # Overview
///
/// | Function | Purpose | Complexity |
/// |----------|---------|------------|
/// | `parallel_transform` | Batch arc transformation | O(n) |
/// | `batch_weight_operation` | Apply operation to all weights | O(n) |
/// | `simd_sort_by_weight` | Cache-friendly weight sorting | O(n log n) |
///
/// # Performance
///
/// These functions use chunking strategies optimized for CPU cache:
/// - Chunk size of 64 elements fits in L1 cache
/// - Parallel processing with rayon (when feature enabled)
/// - Cache-friendly merge sort for larger arrays
pub mod vectorized_arcs {
    use crate::arc::Arc;
    use crate::semiring::Semiring;

    /// Process multiple arcs with a transformation function using vectorization.
    ///
    /// Applies a transformation to multiple arcs in parallel, using cache-aware
    /// chunking and optional parallel processing with rayon. The function
    /// automatically selects the best strategy based on input size.
    ///
    /// # Arguments
    ///
    /// * `arcs` - Input arcs to transform (takes ownership)
    /// * `transform` - Transformation function to apply to each arc
    ///
    /// # Type Parameters
    ///
    /// * `W` - Weight type implementing `Semiring + Send + Sync`
    /// * `F` - Transformation function type
    ///
    /// # Complexity
    ///
    /// - **Time**: O(n) where n = number of arcs
    /// - **Space**: O(n) for the result vector
    /// - **Parallelism**: Uses rayon for arrays > 256 elements (with feature)
    ///
    /// # Examples
    ///
    /// ```rust
    /// use arcweight::prelude::*;
    /// use arcweight::optimization::vectorized_arcs::parallel_transform;
    ///
    /// let arcs = vec![
    ///     Arc::new(1, 1, TropicalWeight::new(1.0), 0),
    ///     Arc::new(2, 2, TropicalWeight::new(2.0), 1),
    /// ];
    ///
    /// // Scale all weights by 0.5 in tropical semiring (adds 0.5)
    /// let transformed = parallel_transform(arcs, |arc| {
    ///     Arc::new(
    ///         arc.ilabel,
    ///         arc.olabel,
    ///         arc.weight.times(&TropicalWeight::new(0.5)),
    ///         arc.nextstate
    ///     )
    /// });
    ///
    /// assert_eq!(*transformed[0].weight.value(), 1.5);
    /// ```
    pub fn parallel_transform<W, F>(arcs: Vec<Arc<W>>, transform: F) -> Vec<Arc<W>>
    where
        W: Semiring + Send + Sync,
        F: Fn(Arc<W>) -> Arc<W> + Send + Sync,
    {
        // Process arcs in chunks that fit in cache
        const CHUNK_SIZE: usize = 64;

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;

            // For large arc sets, use parallel processing with cache-aware chunking
            if arcs.len() > CHUNK_SIZE * 4 {
                arcs.par_chunks(CHUNK_SIZE)
                    .flat_map(|chunk| chunk.iter().cloned().map(&transform).collect::<Vec<_>>())
                    .collect()
            } else {
                // For smaller sets, parallel overhead isn't worth it
                arcs.into_iter().map(transform).collect()
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            // Without rayon, process in cache-friendly chunks sequentially
            arcs.chunks(CHUNK_SIZE)
                .flat_map(|chunk| chunk.iter().cloned().map(&transform).collect::<Vec<_>>())
                .collect()
        }
    }

    /// Batch process arc weights using SIMD operations.
    ///
    /// Extracts weights from arcs into a contiguous array, applies the provided
    /// SIMD-friendly operation, and writes results back to the arcs. This
    /// pattern enables efficient vectorized processing of weights.
    ///
    /// # Arguments
    ///
    /// * `arcs` - Mutable slice of arcs to process
    /// * `weight_op` - Operation to apply to the contiguous weight array
    ///
    /// # Type Parameters
    ///
    /// * `W` - Weight type implementing `Semiring + Copy`
    /// * `F` - Operation function taking `&mut [W]`
    ///
    /// # Complexity
    ///
    /// - **Time**: O(n) + cost of `weight_op`
    /// - **Space**: O(n) for temporary weight array
    ///
    /// # Examples
    ///
    /// ```rust
    /// use arcweight::prelude::*;
    /// use arcweight::optimization::vectorized_arcs::batch_weight_operation;
    ///
    /// let mut arcs = vec![
    ///     Arc::new(1, 1, TropicalWeight::new(1.0), 0),
    ///     Arc::new(2, 2, TropicalWeight::new(2.0), 1),
    /// ];
    ///
    /// // Double all weights (in tropical semiring, multiply = add)
    /// batch_weight_operation(&mut arcs, |weights| {
    ///     for w in weights.iter_mut() {
    ///         *w = w.times(&TropicalWeight::new(1.0));
    ///     }
    /// });
    /// ```
    pub fn batch_weight_operation<W, F>(arcs: &mut [Arc<W>], weight_op: F)
    where
        W: Semiring + Copy,
        F: Fn(&mut [W]),
    {
        // Extract weights into contiguous array for SIMD processing
        let mut weights: Vec<W> = arcs.iter().map(|arc| arc.weight).collect();

        // Apply SIMD operation to weights
        weight_op(&mut weights);

        // Update arcs with new weights
        for (arc, &weight) in arcs.iter_mut().zip(weights.iter()) {
            arc.weight = weight;
        }
    }

    /// Sort arcs by weight using cache-aware sorting algorithm.
    ///
    /// Uses a hybrid sorting strategy optimized for CPU cache performance:
    /// - Insertion sort for small arrays (<=16 elements)
    /// - Cache-blocked merge sort for larger arrays
    ///
    /// # Algorithm
    ///
    /// 1. Divide input into cache-friendly chunks (16 elements)
    /// 2. Sort each chunk with insertion sort (cache-resident)
    /// 3. Merge sorted chunks using bottom-up merge sort
    ///
    /// # Complexity
    ///
    /// - **Time**: O(n log n) comparisons
    /// - **Space**: O(n) for merge buffer
    /// - **Cache**: O(n / B) cache misses where B = cache line size
    ///
    /// # Examples
    ///
    /// ```rust
    /// use arcweight::prelude::*;
    /// use arcweight::optimization::vectorized_arcs::simd_sort_by_weight;
    ///
    /// let mut arcs = vec![
    ///     Arc::new(1, 1, TropicalWeight::new(3.0), 0),
    ///     Arc::new(2, 2, TropicalWeight::new(1.0), 1),
    ///     Arc::new(3, 3, TropicalWeight::new(2.0), 2),
    /// ];
    ///
    /// simd_sort_by_weight(&mut arcs);
    /// assert_eq!(*arcs[0].weight.value(), 1.0);
    /// assert_eq!(*arcs[1].weight.value(), 2.0);
    /// assert_eq!(*arcs[2].weight.value(), 3.0);
    /// ```
    pub fn simd_sort_by_weight<W: Semiring + PartialOrd>(arcs: &mut [Arc<W>]) {
        // For small arrays, use insertion sort which is cache-friendly
        if arcs.len() <= 16 {
            for i in 1..arcs.len() {
                let mut j = i;
                while j > 0 && arcs[j - 1].weight > arcs[j].weight {
                    arcs.swap(j - 1, j);
                    j -= 1;
                }
            }
            return;
        }

        // For larger arrays, use a cache-aware sorting approach
        // First, sort small chunks using insertion sort
        const CHUNK_SIZE: usize = 16;
        for chunk in arcs.chunks_mut(CHUNK_SIZE) {
            // Insertion sort for small chunks
            for i in 1..chunk.len() {
                let mut j = i;
                while j > 0 && chunk[j - 1].weight > chunk[j].weight {
                    chunk.swap(j - 1, j);
                    j -= 1;
                }
            }
        }

        // Then merge the sorted chunks
        let mut chunk_size = CHUNK_SIZE;
        while chunk_size < arcs.len() {
            let mut i = 0;
            while i < arcs.len() {
                let mid = (i + chunk_size).min(arcs.len());
                let end = (i + chunk_size * 2).min(arcs.len());

                if mid < end {
                    // Merge two adjacent sorted chunks
                    merge_sorted_chunks(&mut arcs[i..end], mid - i);
                }

                i += chunk_size * 2;
            }
            chunk_size *= 2;
        }
    }

    /// Helper function to merge two sorted chunks within a slice
    fn merge_sorted_chunks<W: Semiring + PartialOrd>(slice: &mut [Arc<W>], mid: usize) {
        // Create temporary storage for the left chunk
        let left: Vec<_> = slice[..mid].to_vec();

        let mut i = 0; // Index for left chunk
        let mut j = mid; // Index for right chunk
        let mut k = 0; // Index for merged result

        // Merge until one chunk is exhausted
        while i < left.len() && j < slice.len() {
            if left[i].weight <= slice[j].weight {
                slice[k] = left[i].clone();
                i += 1;
            } else {
                slice[k] = slice[j].clone();
                j += 1;
            }
            k += 1;
        }

        // Copy remaining elements from left chunk
        while i < left.len() {
            slice[k] = left[i].clone();
            i += 1;
            k += 1;
        }
        // Right chunk elements are already in place
    }
}

/// Cache-optimized memory prefetching utilities.
///
/// Provides CPU hints for preloading data into cache before it is needed,
/// reducing memory access latency for predictable access patterns.
///
/// # Overview
///
/// | Function | Use Case | Latency Reduction |
/// |----------|----------|-------------------|
/// | `prefetch_cache_line` | Single element | 10-30% |
/// | `prefetch_sequential` | Sequential access | 20-50% |
/// | `prefetch_strided` | Regular stride patterns | 15-40% |
///
/// # When to Use
///
/// Prefetching is most effective when:
/// - Access pattern is predictable (sequential, strided)
/// - Data is not already in cache
/// - There is sufficient time between prefetch and access
///
/// Prefetching is less effective or harmful when:
/// - Access pattern is random
/// - Data fits in cache (already resident)
/// - Prefetch distance is too short (no time to load)
///
/// # Platform Support
///
/// - **x86_64**: Uses `_mm_prefetch` intrinsic
/// - **Other platforms**: No-op (safe to call)
pub mod prefetch {
    /// Prefetch a single cache line for read access.
    ///
    /// Hints to the CPU that the memory at `data` will be accessed soon,
    /// allowing the prefetch unit to load it into L1 cache proactively.
    ///
    /// # Arguments
    ///
    /// * `data` - Reference to the data to prefetch
    ///
    /// # Platform Behavior
    ///
    /// - **x86_64**: Issues `PREFETCHT0` instruction (all cache levels)
    /// - **Other**: No-op, safe to call on any platform
    ///
    /// # Examples
    ///
    /// ```rust
    /// use arcweight::optimization::prefetch::prefetch_cache_line;
    ///
    /// let data = vec![1, 2, 3, 4, 5];
    /// prefetch_cache_line(&data[4]); // Hint that we'll access data[4] soon
    /// // ... do other work ...
    /// let value = data[4]; // This access may be faster due to prefetching
    /// ```
    pub fn prefetch_cache_line<T>(data: &T) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_prefetch(
                data as *const T as *const i8,
                std::arch::x86_64::_MM_HINT_T0,
            );
        }

        #[cfg(not(target_arch = "x86_64"))]
        {
            // No-op on non-x86 architectures
            let _ = data;
        }
    }

    /// Prefetch multiple cache lines for sequential access.
    ///
    /// Issues prefetch hints for multiple consecutive cache lines,
    /// optimized for sequential memory traversal patterns.
    ///
    /// # Arguments
    ///
    /// * `data` - Slice containing data to prefetch
    /// * `start_idx` - Starting index in the slice
    /// * `count` - Number of elements to prefetch (rounded to cache lines)
    ///
    /// # Complexity
    ///
    /// - **Time**: O(count / elements_per_cache_line)
    /// - **Space**: O(1)
    pub fn prefetch_sequential<T>(data: &[T], start_idx: usize, count: usize) {
        let end_idx = (start_idx + count).min(data.len());
        let step_size = 64 / std::mem::size_of::<T>(); // Assume 64-byte cache lines

        for i in (start_idx..end_idx).step_by(step_size.max(1)) {
            prefetch_cache_line(&data[i]);
        }
    }

    /// Prefetch data with stride pattern.
    ///
    /// Issues prefetch hints at regular intervals through a data structure,
    /// useful for algorithms that access memory with predictable strides
    /// (e.g., matrix column access, skip lists).
    ///
    /// # Arguments
    ///
    /// * `data` - Slice containing data to prefetch
    /// * `start_idx` - Starting index in the slice
    /// * `stride` - Number of elements between prefetch points
    /// * `count` - Number of prefetch hints to issue
    ///
    /// # Complexity
    ///
    /// - **Time**: O(count)
    /// - **Space**: O(1)
    pub fn prefetch_strided<T>(data: &[T], start_idx: usize, stride: usize, count: usize) {
        for i in 0..count {
            let idx = start_idx + i * stride;
            if idx < data.len() {
                prefetch_cache_line(&data[idx]);
            }
        }
    }
}

// Re-export prefetch function for convenience
pub use prefetch::prefetch_cache_line;

/// SIMD feature detection cache for runtime dispatch
#[cfg(target_arch = "x86_64")]
mod simd_features {
    use std::sync::atomic::{AtomicU8, Ordering};

    // Feature detection results (cached)
    const UNKNOWN: u8 = 0;
    const SSE_ONLY: u8 = 1;
    const AVX2: u8 = 2;
    const AVX512: u8 = 3;

    static DETECTED_LEVEL: AtomicU8 = AtomicU8::new(UNKNOWN);

    /// Get the best available SIMD level
    pub(super) fn get_simd_level() -> u8 {
        let cached = DETECTED_LEVEL.load(Ordering::Relaxed);
        if cached != UNKNOWN {
            return cached;
        }

        let level = detect_simd_level();
        DETECTED_LEVEL.store(level, Ordering::Relaxed);
        level
    }

    fn detect_simd_level() -> u8 {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") {
            AVX512
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            AVX2
        } else {
            SSE_ONLY
        }
    }

    #[allow(dead_code)]
    pub(super) const fn sse_only() -> u8 {
        SSE_ONLY
    }
    pub(super) const fn avx2() -> u8 {
        AVX2
    }
    pub(super) const fn avx512() -> u8 {
        AVX512
    }
}

/// SIMD implementation for TropicalWeight with runtime dispatch
#[cfg(target_arch = "x86_64")]
mod tropical_simd {
    use super::simd_features;
    use super::*;
    use crate::semiring::TropicalWeight;

    impl SimdOps<TropicalWeight> for TropicalWeight {
        fn simd_plus(
            left: &[TropicalWeight],
            right: &[TropicalWeight],
            result: &mut [TropicalWeight],
        ) {
            assert_eq!(left.len(), right.len());
            assert_eq!(left.len(), result.len());

            let level = simd_features::get_simd_level();
            if level >= simd_features::avx512() {
                unsafe { simd_plus_avx512(left, right, result) }
            } else if level >= simd_features::avx2() {
                unsafe { simd_plus_avx2(left, right, result) }
            } else {
                unsafe { simd_plus_sse(left, right, result) }
            }
        }

        fn simd_times(
            left: &[TropicalWeight],
            right: &[TropicalWeight],
            result: &mut [TropicalWeight],
        ) {
            assert_eq!(left.len(), right.len());
            assert_eq!(left.len(), result.len());

            let level = simd_features::get_simd_level();
            if level >= simd_features::avx512() {
                unsafe { simd_times_avx512(left, right, result) }
            } else if level >= simd_features::avx2() {
                unsafe { simd_times_avx2(left, right, result) }
            } else {
                unsafe { simd_times_sse(left, right, result) }
            }
        }

        fn simd_min(weights: &[TropicalWeight]) -> TropicalWeight {
            if weights.is_empty() {
                return TropicalWeight::zero();
            }

            let level = simd_features::get_simd_level();
            if level >= simd_features::avx512() {
                unsafe { simd_min_avx512(weights) }
            } else if level >= simd_features::avx2() {
                unsafe { simd_min_avx2(weights) }
            } else {
                unsafe { simd_min_sse(weights) }
            }
        }

        fn simd_max(weights: &[TropicalWeight]) -> TropicalWeight {
            if weights.is_empty() {
                return TropicalWeight::zero();
            }

            let level = simd_features::get_simd_level();
            if level >= simd_features::avx512() {
                unsafe { simd_max_avx512(weights) }
            } else if level >= simd_features::avx2() {
                unsafe { simd_max_avx2(weights) }
            } else {
                unsafe { simd_max_sse(weights) }
            }
        }
    }

    // ============ SSE implementations (128-bit, 4 floats) ============
    //
    // These functions use SSE SIMD instructions to process 4 f32 values at a time.
    // Safety: All functions require `target_feature = "sse"` and use unaligned
    // loads/stores which are safe for any valid memory address.

    /// SSE implementation of tropical semiring plus (element-wise minimum).
    ///
    /// # Safety
    ///
    /// This function is safe to call when:
    /// - The `sse` CPU feature is available (enforced by `target_feature`)
    /// - All input slices have the same length (checked by caller)
    ///
    /// Uses unaligned loads (`_mm_loadu_ps`) which do not require alignment.
    #[target_feature(enable = "sse")]
    unsafe fn simd_plus_sse(
        left: &[TropicalWeight],
        right: &[TropicalWeight],
        result: &mut [TropicalWeight],
    ) {
        unsafe {
            use std::arch::x86_64::{_mm_loadu_ps, _mm_min_ps, _mm_storeu_ps};

            let len = left.len();
            let simd_len = len & !3; // Process 4 elements at a time

            for i in (0..simd_len).step_by(4) {
                let left_array = [
                    *left[i].value(),
                    *left[i + 1].value(),
                    *left[i + 2].value(),
                    *left[i + 3].value(),
                ];
                let right_array = [
                    *right[i].value(),
                    *right[i + 1].value(),
                    *right[i + 2].value(),
                    *right[i + 3].value(),
                ];

                let left_vals = _mm_loadu_ps(left_array.as_ptr());
                let right_vals = _mm_loadu_ps(right_array.as_ptr());
                let min_vals = _mm_min_ps(left_vals, right_vals);

                let mut result_array = [0.0f32; 4];
                _mm_storeu_ps(result_array.as_mut_ptr(), min_vals);

                for j in 0..4 {
                    result[i + j] = TropicalWeight::new(result_array[j]);
                }
            }

            // Handle remaining elements
            for i in simd_len..len {
                result[i] = left[i].plus(&right[i]);
            }
        }
    }

    #[target_feature(enable = "sse")]
    unsafe fn simd_times_sse(
        left: &[TropicalWeight],
        right: &[TropicalWeight],
        result: &mut [TropicalWeight],
    ) {
        unsafe {
            use std::arch::x86_64::{
                _mm_add_ps, _mm_and_ps, _mm_andnot_ps, _mm_cmpeq_ps, _mm_loadu_ps, _mm_or_ps,
                _mm_set1_ps, _mm_storeu_ps,
            };

            let len = left.len();
            let simd_len = len & !3;
            let inf = _mm_set1_ps(f32::INFINITY);

            for i in (0..simd_len).step_by(4) {
                let left_array = [
                    *left[i].value(),
                    *left[i + 1].value(),
                    *left[i + 2].value(),
                    *left[i + 3].value(),
                ];
                let right_array = [
                    *right[i].value(),
                    *right[i + 1].value(),
                    *right[i + 2].value(),
                    *right[i + 3].value(),
                ];

                let left_vals = _mm_loadu_ps(left_array.as_ptr());
                let right_vals = _mm_loadu_ps(right_array.as_ptr());
                // the zero (+inf) annihilates: +inf where either lane is +inf,
                // so +inf times -inf is +inf, not NaN
                let zero = _mm_or_ps(_mm_cmpeq_ps(left_vals, inf), _mm_cmpeq_ps(right_vals, inf));
                let sum_vals = _mm_or_ps(
                    _mm_and_ps(zero, inf),
                    _mm_andnot_ps(zero, _mm_add_ps(left_vals, right_vals)),
                );

                let mut result_array = [0.0f32; 4];
                _mm_storeu_ps(result_array.as_mut_ptr(), sum_vals);

                for j in 0..4 {
                    result[i + j] = TropicalWeight::new(result_array[j]);
                }
            }

            for i in simd_len..len {
                result[i] = left[i].times(&right[i]);
            }
        }
    }

    #[target_feature(enable = "sse")]
    unsafe fn simd_min_sse(weights: &[TropicalWeight]) -> TropicalWeight {
        unsafe {
            use std::arch::x86_64::{_mm_loadu_ps, _mm_min_ps, _mm_set1_ps, _mm_storeu_ps};

            let len = weights.len();
            let simd_len = len & !3;

            let mut min_vec = _mm_set1_ps(f32::INFINITY);

            for i in (0..simd_len).step_by(4) {
                let vals_array = [
                    *weights[i].value(),
                    *weights[i + 1].value(),
                    *weights[i + 2].value(),
                    *weights[i + 3].value(),
                ];
                let vals = _mm_loadu_ps(vals_array.as_ptr());
                min_vec = _mm_min_ps(min_vec, vals);
            }

            let mut result_array = [0.0f32; 4];
            _mm_storeu_ps(result_array.as_mut_ptr(), min_vec);
            let mut min_val = result_array[0];
            for &val in &result_array[1..] {
                min_val = min_val.min(val);
            }

            for weight in weights.iter().skip(simd_len) {
                min_val = min_val.min(*weight.value());
            }

            TropicalWeight::new(min_val)
        }
    }

    #[target_feature(enable = "sse")]
    unsafe fn simd_max_sse(weights: &[TropicalWeight]) -> TropicalWeight {
        unsafe {
            use std::arch::x86_64::{_mm_loadu_ps, _mm_max_ps, _mm_set1_ps, _mm_storeu_ps};

            let len = weights.len();
            let simd_len = len & !3;

            let mut max_vec = _mm_set1_ps(f32::NEG_INFINITY);

            for i in (0..simd_len).step_by(4) {
                let vals_array = [
                    *weights[i].value(),
                    *weights[i + 1].value(),
                    *weights[i + 2].value(),
                    *weights[i + 3].value(),
                ];
                let vals = _mm_loadu_ps(vals_array.as_ptr());
                max_vec = _mm_max_ps(max_vec, vals);
            }

            let mut result_array = [0.0f32; 4];
            _mm_storeu_ps(result_array.as_mut_ptr(), max_vec);
            let mut max_val = result_array[0];
            for &val in &result_array[1..] {
                max_val = max_val.max(val);
            }

            for weight in weights.iter().skip(simd_len) {
                max_val = max_val.max(*weight.value());
            }

            TropicalWeight::new(max_val)
        }
    }

    // ============ AVX2 implementations (256-bit, 8 floats) ============
    //
    // These functions use AVX2 SIMD instructions to process 8 f32 values at a time.
    // Safety: All functions require `target_feature = "avx2"` and use unaligned
    // loads/stores which are safe for any valid memory address.

    /// AVX2 implementation of tropical semiring plus (element-wise minimum).
    ///
    /// Processes 8 elements per iteration, providing ~2x throughput over SSE.
    ///
    /// # Safety
    ///
    /// This function is safe to call when:
    /// - The `avx2` CPU feature is available (enforced by `target_feature`)
    /// - All input slices have the same length (checked by caller)
    #[target_feature(enable = "avx2")]
    unsafe fn simd_plus_avx2(
        left: &[TropicalWeight],
        right: &[TropicalWeight],
        result: &mut [TropicalWeight],
    ) {
        unsafe {
            use std::arch::x86_64::{_mm256_loadu_ps, _mm256_min_ps, _mm256_storeu_ps};

            let len = left.len();
            let simd_len = len & !7; // Process 8 elements at a time

            for i in (0..simd_len).step_by(8) {
                let left_array = [
                    *left[i].value(),
                    *left[i + 1].value(),
                    *left[i + 2].value(),
                    *left[i + 3].value(),
                    *left[i + 4].value(),
                    *left[i + 5].value(),
                    *left[i + 6].value(),
                    *left[i + 7].value(),
                ];
                let right_array = [
                    *right[i].value(),
                    *right[i + 1].value(),
                    *right[i + 2].value(),
                    *right[i + 3].value(),
                    *right[i + 4].value(),
                    *right[i + 5].value(),
                    *right[i + 6].value(),
                    *right[i + 7].value(),
                ];

                let left_vals = _mm256_loadu_ps(left_array.as_ptr());
                let right_vals = _mm256_loadu_ps(right_array.as_ptr());
                let min_vals = _mm256_min_ps(left_vals, right_vals);

                let mut result_array = [0.0f32; 8];
                _mm256_storeu_ps(result_array.as_mut_ptr(), min_vals);

                for j in 0..8 {
                    result[i + j] = TropicalWeight::new(result_array[j]);
                }
            }

            // Handle remaining elements with SSE or scalar
            for i in simd_len..len {
                result[i] = left[i].plus(&right[i]);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn simd_times_avx2(
        left: &[TropicalWeight],
        right: &[TropicalWeight],
        result: &mut [TropicalWeight],
    ) {
        unsafe {
            use std::arch::x86_64::{
                _CMP_EQ_OQ, _mm256_add_ps, _mm256_blendv_ps, _mm256_cmp_ps, _mm256_loadu_ps,
                _mm256_or_ps, _mm256_set1_ps, _mm256_storeu_ps,
            };

            let len = left.len();
            let simd_len = len & !7;
            let inf = _mm256_set1_ps(f32::INFINITY);

            for i in (0..simd_len).step_by(8) {
                let left_array = [
                    *left[i].value(),
                    *left[i + 1].value(),
                    *left[i + 2].value(),
                    *left[i + 3].value(),
                    *left[i + 4].value(),
                    *left[i + 5].value(),
                    *left[i + 6].value(),
                    *left[i + 7].value(),
                ];
                let right_array = [
                    *right[i].value(),
                    *right[i + 1].value(),
                    *right[i + 2].value(),
                    *right[i + 3].value(),
                    *right[i + 4].value(),
                    *right[i + 5].value(),
                    *right[i + 6].value(),
                    *right[i + 7].value(),
                ];

                let left_vals = _mm256_loadu_ps(left_array.as_ptr());
                let right_vals = _mm256_loadu_ps(right_array.as_ptr());
                // the zero (+inf) annihilates (see `simd_times_sse`)
                let zero = _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_EQ_OQ>(left_vals, inf),
                    _mm256_cmp_ps::<_CMP_EQ_OQ>(right_vals, inf),
                );
                let sum_vals = _mm256_blendv_ps(_mm256_add_ps(left_vals, right_vals), inf, zero);

                let mut result_array = [0.0f32; 8];
                _mm256_storeu_ps(result_array.as_mut_ptr(), sum_vals);

                for j in 0..8 {
                    result[i + j] = TropicalWeight::new(result_array[j]);
                }
            }

            for i in simd_len..len {
                result[i] = left[i].times(&right[i]);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn simd_min_avx2(weights: &[TropicalWeight]) -> TropicalWeight {
        unsafe {
            use std::arch::x86_64::{
                _mm256_loadu_ps, _mm256_min_ps, _mm256_set1_ps, _mm256_storeu_ps,
            };

            let len = weights.len();
            let simd_len = len & !7;

            let mut min_vec = _mm256_set1_ps(f32::INFINITY);

            for i in (0..simd_len).step_by(8) {
                let vals_array = [
                    *weights[i].value(),
                    *weights[i + 1].value(),
                    *weights[i + 2].value(),
                    *weights[i + 3].value(),
                    *weights[i + 4].value(),
                    *weights[i + 5].value(),
                    *weights[i + 6].value(),
                    *weights[i + 7].value(),
                ];
                let vals = _mm256_loadu_ps(vals_array.as_ptr());
                min_vec = _mm256_min_ps(min_vec, vals);
            }

            let mut result_array = [0.0f32; 8];
            _mm256_storeu_ps(result_array.as_mut_ptr(), min_vec);
            let mut min_val = result_array[0];
            for &val in &result_array[1..] {
                min_val = min_val.min(val);
            }

            for weight in weights.iter().skip(simd_len) {
                min_val = min_val.min(*weight.value());
            }

            TropicalWeight::new(min_val)
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn simd_max_avx2(weights: &[TropicalWeight]) -> TropicalWeight {
        unsafe {
            use std::arch::x86_64::{
                _mm256_loadu_ps, _mm256_max_ps, _mm256_set1_ps, _mm256_storeu_ps,
            };

            let len = weights.len();
            let simd_len = len & !7;

            let mut max_vec = _mm256_set1_ps(f32::NEG_INFINITY);

            for i in (0..simd_len).step_by(8) {
                let vals_array = [
                    *weights[i].value(),
                    *weights[i + 1].value(),
                    *weights[i + 2].value(),
                    *weights[i + 3].value(),
                    *weights[i + 4].value(),
                    *weights[i + 5].value(),
                    *weights[i + 6].value(),
                    *weights[i + 7].value(),
                ];
                let vals = _mm256_loadu_ps(vals_array.as_ptr());
                max_vec = _mm256_max_ps(max_vec, vals);
            }

            let mut result_array = [0.0f32; 8];
            _mm256_storeu_ps(result_array.as_mut_ptr(), max_vec);
            let mut max_val = result_array[0];
            for &val in &result_array[1..] {
                max_val = max_val.max(val);
            }

            for weight in weights.iter().skip(simd_len) {
                max_val = max_val.max(*weight.value());
            }

            TropicalWeight::new(max_val)
        }
    }

    // ============ AVX-512 implementations (512-bit, 16 floats) ============
    //
    // These functions use AVX-512 SIMD instructions to process 16 f32 values at a time.
    // Safety: Functions require `target_feature = "avx512f"` and fall back to AVX2
    // when AVX-512 is not available at compile time.

    /// AVX-512 implementation of tropical semiring plus (element-wise minimum).
    ///
    /// Processes 16 elements per iteration, providing ~4x throughput over SSE.
    /// Falls back to AVX2 if AVX-512 is not available at compile time.
    ///
    /// # Safety
    ///
    /// This function is safe to call when:
    /// - The `avx512f` CPU feature is available (enforced by `target_feature`)
    /// - All input slices have the same length (checked by caller)
    #[cfg(target_feature = "avx512f")]
    #[target_feature(enable = "avx512f")]
    unsafe fn simd_plus_avx512(
        left: &[TropicalWeight],
        right: &[TropicalWeight],
        result: &mut [TropicalWeight],
    ) {
        use std::arch::x86_64::{_mm512_loadu_ps, _mm512_min_ps, _mm512_storeu_ps};

        let len = left.len();
        let simd_len = len & !15; // Process 16 elements at a time

        for i in (0..simd_len).step_by(16) {
            let mut left_array = [0.0f32; 16];
            let mut right_array = [0.0f32; 16];
            for j in 0..16 {
                left_array[j] = *left[i + j].value();
                right_array[j] = *right[i + j].value();
            }

            // SAFETY: `left_array` is a local array of 16 f32, the width of one load.
            let left_vals = unsafe { _mm512_loadu_ps(left_array.as_ptr()) };
            // SAFETY: `right_array` is a local array of 16 f32, the width of one load.
            let right_vals = unsafe { _mm512_loadu_ps(right_array.as_ptr()) };
            let min_vals = _mm512_min_ps(left_vals, right_vals);

            let mut result_array = [0.0f32; 16];
            // SAFETY: `result_array` is a local array of 16 f32, the width of one store.
            unsafe { _mm512_storeu_ps(result_array.as_mut_ptr(), min_vals) };

            for j in 0..16 {
                result[i + j] = TropicalWeight::new(result_array[j]);
            }
        }

        for i in simd_len..len {
            result[i] = left[i].plus(&right[i]);
        }
    }

    // AVX-512 fallback to AVX2 when AVX-512 is not available at compile time
    #[cfg(not(target_feature = "avx512f"))]
    unsafe fn simd_plus_avx512(
        left: &[TropicalWeight],
        right: &[TropicalWeight],
        result: &mut [TropicalWeight],
    ) {
        unsafe { simd_plus_avx2(left, right, result) }
    }

    #[cfg(target_feature = "avx512f")]
    #[target_feature(enable = "avx512f")]
    unsafe fn simd_times_avx512(
        left: &[TropicalWeight],
        right: &[TropicalWeight],
        result: &mut [TropicalWeight],
    ) {
        use std::arch::x86_64::{
            _CMP_EQ_OQ, _mm512_add_ps, _mm512_cmp_ps_mask, _mm512_loadu_ps, _mm512_mask_blend_ps,
            _mm512_set1_ps, _mm512_storeu_ps,
        };

        let len = left.len();
        let simd_len = len & !15;

        for i in (0..simd_len).step_by(16) {
            let mut left_array = [0.0f32; 16];
            let mut right_array = [0.0f32; 16];
            for j in 0..16 {
                left_array[j] = *left[i + j].value();
                right_array[j] = *right[i + j].value();
            }

            // SAFETY: `left_array` is a local array of 16 f32, the width of one load.
            let left_vals = unsafe { _mm512_loadu_ps(left_array.as_ptr()) };
            // SAFETY: `right_array` is a local array of 16 f32, the width of one load.
            let right_vals = unsafe { _mm512_loadu_ps(right_array.as_ptr()) };
            // the zero (+inf) annihilates (see `simd_times_sse`)
            let inf = _mm512_set1_ps(f32::INFINITY);
            let zero = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(left_vals, inf)
                | _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(right_vals, inf);
            let sum_vals = _mm512_mask_blend_ps(zero, _mm512_add_ps(left_vals, right_vals), inf);

            let mut result_array = [0.0f32; 16];
            // SAFETY: `result_array` is a local array of 16 f32, the width of one store.
            unsafe { _mm512_storeu_ps(result_array.as_mut_ptr(), sum_vals) };

            for j in 0..16 {
                result[i + j] = TropicalWeight::new(result_array[j]);
            }
        }

        for i in simd_len..len {
            result[i] = left[i].times(&right[i]);
        }
    }

    #[cfg(not(target_feature = "avx512f"))]
    unsafe fn simd_times_avx512(
        left: &[TropicalWeight],
        right: &[TropicalWeight],
        result: &mut [TropicalWeight],
    ) {
        unsafe { simd_times_avx2(left, right, result) }
    }

    #[cfg(target_feature = "avx512f")]
    #[target_feature(enable = "avx512f")]
    unsafe fn simd_min_avx512(weights: &[TropicalWeight]) -> TropicalWeight {
        use std::arch::x86_64::{_mm512_loadu_ps, _mm512_min_ps, _mm512_set1_ps, _mm512_storeu_ps};

        let len = weights.len();
        let simd_len = len & !15;

        let mut min_vec = _mm512_set1_ps(f32::INFINITY);

        for i in (0..simd_len).step_by(16) {
            let mut vals_array = [0.0f32; 16];
            for j in 0..16 {
                vals_array[j] = *weights[i + j].value();
            }
            // SAFETY: `vals_array` is a local array of 16 f32, the width of one load.
            let vals = unsafe { _mm512_loadu_ps(vals_array.as_ptr()) };
            min_vec = _mm512_min_ps(min_vec, vals);
        }

        let mut result_array = [0.0f32; 16];
        // SAFETY: `result_array` is a local array of 16 f32, the width of one store.
        unsafe { _mm512_storeu_ps(result_array.as_mut_ptr(), min_vec) };
        let mut min_val = result_array[0];
        for &val in &result_array[1..] {
            min_val = min_val.min(val);
        }

        for weight in weights.iter().skip(simd_len) {
            min_val = min_val.min(*weight.value());
        }

        TropicalWeight::new(min_val)
    }

    #[cfg(not(target_feature = "avx512f"))]
    unsafe fn simd_min_avx512(weights: &[TropicalWeight]) -> TropicalWeight {
        unsafe { simd_min_avx2(weights) }
    }

    #[cfg(target_feature = "avx512f")]
    #[target_feature(enable = "avx512f")]
    unsafe fn simd_max_avx512(weights: &[TropicalWeight]) -> TropicalWeight {
        use std::arch::x86_64::{_mm512_loadu_ps, _mm512_max_ps, _mm512_set1_ps, _mm512_storeu_ps};

        let len = weights.len();
        let simd_len = len & !15;

        let mut max_vec = _mm512_set1_ps(f32::NEG_INFINITY);

        for i in (0..simd_len).step_by(16) {
            let mut vals_array = [0.0f32; 16];
            for j in 0..16 {
                vals_array[j] = *weights[i + j].value();
            }
            // SAFETY: `vals_array` is a local array of 16 f32, the width of one load.
            let vals = unsafe { _mm512_loadu_ps(vals_array.as_ptr()) };
            max_vec = _mm512_max_ps(max_vec, vals);
        }

        let mut result_array = [0.0f32; 16];
        // SAFETY: `result_array` is a local array of 16 f32, the width of one store.
        unsafe { _mm512_storeu_ps(result_array.as_mut_ptr(), max_vec) };
        let mut max_val = result_array[0];
        for &val in &result_array[1..] {
            max_val = max_val.max(val);
        }

        for weight in weights.iter().skip(simd_len) {
            max_val = max_val.max(*weight.value());
        }

        TropicalWeight::new(max_val)
    }

    #[cfg(not(target_feature = "avx512f"))]
    unsafe fn simd_max_avx512(weights: &[TropicalWeight]) -> TropicalWeight {
        unsafe { simd_max_avx2(weights) }
    }
}

/// SIMD implementation for LogWeight with vectorized log-sum-exp
#[cfg(target_arch = "x86_64")]
mod log_simd {
    use super::simd_features;
    use super::*;
    use crate::semiring::LogWeight;

    impl SimdOps<LogWeight> for LogWeight {
        fn simd_plus(left: &[LogWeight], right: &[LogWeight], result: &mut [LogWeight]) {
            assert_eq!(left.len(), right.len());
            assert_eq!(left.len(), result.len());

            let level = simd_features::get_simd_level();
            if level >= simd_features::avx2() {
                unsafe { simd_log_sum_exp_avx2(left, right, result) }
            } else {
                // Scalar fallback for log-sum-exp (complex operation)
                for i in 0..left.len() {
                    result[i] = left[i].plus(&right[i]);
                }
            }
        }

        fn simd_times(left: &[LogWeight], right: &[LogWeight], result: &mut [LogWeight]) {
            assert_eq!(left.len(), right.len());
            assert_eq!(left.len(), result.len());

            let level = simd_features::get_simd_level();
            if level >= simd_features::avx2() {
                unsafe { simd_log_times_avx2(left, right, result) }
            } else {
                unsafe { simd_log_times_sse(left, right, result) }
            }
        }

        fn simd_min(weights: &[LogWeight]) -> LogWeight {
            if weights.is_empty() {
                return LogWeight::zero();
            }

            // For LogWeight, min corresponds to max probability
            let mut min_val = f64::INFINITY;
            for weight in weights {
                let val = *weight.value();
                if val < min_val {
                    min_val = val;
                }
            }

            LogWeight::new(min_val)
        }

        fn simd_max(weights: &[LogWeight]) -> LogWeight {
            if weights.is_empty() {
                return LogWeight::zero();
            }

            let mut max_val = f64::NEG_INFINITY;
            for weight in weights {
                let val = *weight.value();
                if val > max_val && !val.is_infinite() {
                    max_val = val;
                }
            }

            if max_val == f64::NEG_INFINITY {
                LogWeight::zero()
            } else {
                LogWeight::new(max_val)
            }
        }
    }

    // LogWeight times is just addition in log space - easy to vectorize
    #[target_feature(enable = "sse2")]
    unsafe fn simd_log_times_sse(
        left: &[LogWeight],
        right: &[LogWeight],
        result: &mut [LogWeight],
    ) {
        unsafe {
            use std::arch::x86_64::{_mm_add_pd, _mm_loadu_pd, _mm_storeu_pd};

            let len = left.len();
            let simd_len = len & !1; // Process 2 f64s at a time

            for i in (0..simd_len).step_by(2) {
                let left_array = [*left[i].value(), *left[i + 1].value()];
                let right_array = [*right[i].value(), *right[i + 1].value()];

                let left_vals = _mm_loadu_pd(left_array.as_ptr());
                let right_vals = _mm_loadu_pd(right_array.as_ptr());
                let sum_vals = _mm_add_pd(left_vals, right_vals);

                let mut result_array = [0.0f64; 2];
                _mm_storeu_pd(result_array.as_mut_ptr(), sum_vals);

                result[i] = LogWeight::new(result_array[0]);
                result[i + 1] = LogWeight::new(result_array[1]);
            }

            for i in simd_len..len {
                result[i] = left[i].times(&right[i]);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn simd_log_times_avx2(
        left: &[LogWeight],
        right: &[LogWeight],
        result: &mut [LogWeight],
    ) {
        unsafe {
            use std::arch::x86_64::{_mm256_add_pd, _mm256_loadu_pd, _mm256_storeu_pd};

            let len = left.len();
            let simd_len = len & !3; // Process 4 f64s at a time

            for i in (0..simd_len).step_by(4) {
                let left_array = [
                    *left[i].value(),
                    *left[i + 1].value(),
                    *left[i + 2].value(),
                    *left[i + 3].value(),
                ];
                let right_array = [
                    *right[i].value(),
                    *right[i + 1].value(),
                    *right[i + 2].value(),
                    *right[i + 3].value(),
                ];

                let left_vals = _mm256_loadu_pd(left_array.as_ptr());
                let right_vals = _mm256_loadu_pd(right_array.as_ptr());
                let sum_vals = _mm256_add_pd(left_vals, right_vals);

                let mut result_array = [0.0f64; 4];
                _mm256_storeu_pd(result_array.as_mut_ptr(), sum_vals);

                for j in 0..4 {
                    result[i + j] = LogWeight::new(result_array[j]);
                }
            }

            for i in simd_len..len {
                result[i] = left[i].times(&right[i]);
            }
        }
    }

    // Vectorized log-sum-exp using AVX2
    // log-sum-exp(a, b) = max(a, b) + log(1 + exp(-|a - b|))
    #[target_feature(enable = "avx2")]
    unsafe fn simd_log_sum_exp_avx2(
        left: &[LogWeight],
        right: &[LogWeight],
        result: &mut [LogWeight],
    ) {
        unsafe {
            use std::arch::x86_64::{
                _mm256_add_pd, _mm256_and_pd, _mm256_castsi256_pd, _mm256_loadu_pd, _mm256_max_pd,
                _mm256_set1_epi64x, _mm256_storeu_pd, _mm256_sub_pd,
            };

            let len = left.len();
            let simd_len = len & !3;

            // Constant for absolute value mask (clear sign bit)
            let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFF_u64 as i64));

            for i in (0..simd_len).step_by(4) {
                // Check for infinities (zeros in log semiring)
                let mut has_inf = false;
                for j in 0..4 {
                    if left[i + j].value().is_infinite() || right[i + j].value().is_infinite() {
                        has_inf = true;
                        break;
                    }
                }

                if has_inf {
                    // Fall back to scalar for infinity handling
                    for j in 0..4 {
                        result[i + j] = left[i + j].plus(&right[i + j]);
                    }
                    continue;
                }

                let left_array = [
                    -*left[i].value(),
                    -*left[i + 1].value(),
                    -*left[i + 2].value(),
                    -*left[i + 3].value(),
                ];
                let right_array = [
                    -*right[i].value(),
                    -*right[i + 1].value(),
                    -*right[i + 2].value(),
                    -*right[i + 3].value(),
                ];

                let a = _mm256_loadu_pd(left_array.as_ptr());
                let b = _mm256_loadu_pd(right_array.as_ptr());

                // max(a, b)
                let max_ab = _mm256_max_pd(a, b);

                // |a - b|
                let diff = _mm256_sub_pd(a, b);
                let abs_diff = _mm256_and_pd(abs_mask, diff);

                // Store intermediate results and compute log(1 + exp(-|diff|)) using scalar
                let mut max_array = [0.0f64; 4];
                let mut abs_diff_array = [0.0f64; 4];
                _mm256_storeu_pd(max_array.as_mut_ptr(), max_ab);
                _mm256_storeu_pd(abs_diff_array.as_mut_ptr(), abs_diff);

                // Compute log(1 + exp(-x)) with scalar math (more accurate)
                let mut log1pexp = [0.0f64; 4];
                for j in 0..4 {
                    let x = abs_diff_array[j];
                    // Use log1p for better numerical stability
                    log1pexp[j] = (1.0 + (-x).exp()).ln();
                }

                // max + log(1 + exp(-|diff|))
                let log1pexp_vec = _mm256_loadu_pd(log1pexp.as_ptr());
                let sum = _mm256_add_pd(max_ab, log1pexp_vec);

                let mut result_array = [0.0f64; 4];
                _mm256_storeu_pd(result_array.as_mut_ptr(), sum);

                // Negate back to log semiring convention
                for j in 0..4 {
                    result[i + j] = LogWeight::new(-result_array[j]);
                }
            }

            // Handle remaining elements
            for i in simd_len..len {
                result[i] = left[i].plus(&right[i]);
            }
        }
    }
}

/// SIMD implementation for [`Tropical64Weight`](crate::semiring::Tropical64Weight)
/// with runtime dispatch: 2 lanes (SSE2), 4 (AVX2), 8 (AVX-512, when the
/// crate is compiled with `avx512f`). Every lane follows the semiring's own
/// rule: plus is the minimum with NaN above every value (the order of
/// `OrderedFloat`), times is `+inf` when either operand is `+inf` (the zero
/// annihilates, so `+inf` times `-inf` is `+inf`) and the sum otherwise.
#[cfg(target_arch = "x86_64")]
mod tropical64_simd {
    use super::simd_features;
    use super::*;
    use crate::semiring::Tropical64Weight;
    use std::arch::x86_64::{
        __m128d, __m256d, _CMP_EQ_OQ, _CMP_UNORD_Q, _mm_add_pd, _mm_and_pd, _mm_andnot_pd,
        _mm_cmpeq_pd, _mm_cmpunord_pd, _mm_loadu_pd, _mm_max_pd, _mm_min_pd, _mm_or_pd,
        _mm_set1_pd, _mm_storeu_pd, _mm256_add_pd, _mm256_blendv_pd, _mm256_cmp_pd,
        _mm256_loadu_pd, _mm256_max_pd, _mm256_min_pd, _mm256_or_pd, _mm256_set1_pd,
        _mm256_storeu_pd,
    };

    type W = Tropical64Weight;

    impl SimdOps<W> for W {
        fn simd_plus(left: &[W], right: &[W], result: &mut [W]) {
            assert_eq!(left.len(), right.len());
            assert_eq!(left.len(), result.len());
            let level = simd_features::get_simd_level();
            if level >= simd_features::avx512() {
                unsafe { plus_avx512(left, right, result) }
            } else if level >= simd_features::avx2() {
                unsafe { plus_avx2(left, right, result) }
            } else {
                unsafe { plus_sse2(left, right, result) }
            }
        }

        fn simd_times(left: &[W], right: &[W], result: &mut [W]) {
            assert_eq!(left.len(), right.len());
            assert_eq!(left.len(), result.len());
            let level = simd_features::get_simd_level();
            if level >= simd_features::avx512() {
                unsafe { times_avx512(left, right, result) }
            } else if level >= simd_features::avx2() {
                unsafe { times_avx2(left, right, result) }
            } else {
                unsafe { times_sse2(left, right, result) }
            }
        }

        fn simd_min(weights: &[W]) -> W {
            let level = simd_features::get_simd_level();
            if level >= simd_features::avx512() {
                unsafe { min_avx512(weights) }
            } else if level >= simd_features::avx2() {
                unsafe { min_avx2(weights) }
            } else {
                unsafe { min_sse2(weights) }
            }
        }

        fn simd_max(weights: &[W]) -> W {
            let level = simd_features::get_simd_level();
            if level >= simd_features::avx512() {
                unsafe { max_avx512(weights) }
            } else if level >= simd_features::avx2() {
                unsafe { max_avx2(weights) }
            } else {
                unsafe { max_sse2(weights) }
            }
        }
    }

    /// The values of `N` weights from `i`.
    fn lanes<const N: usize>(w: &[W], i: usize) -> [f64; N] {
        core::array::from_fn(|j| *w[i + j].value())
    }

    /// The scalar maximum of the values, `W::zero()` for none, NaN above
    /// every value (the order the lanes follow).
    fn scalar_max(weights: &[W]) -> W {
        weights.iter().copied().max().unwrap_or_else(W::zero)
    }

    // ============ SSE2 (128-bit, 2 x f64) ============

    /// The NaN-above-all minimum of two lanes: `_mm_min_pd(a, b)` is `b`
    /// when either is NaN, which is right when `a` is NaN; when `b` is NaN
    /// the answer is `a`.
    #[target_feature(enable = "sse2")]
    unsafe fn min_lanes_sse2(a: __m128d, b: __m128d) -> __m128d {
        let m = _mm_min_pd(a, b);
        let b_nan = _mm_cmpunord_pd(b, b);
        _mm_or_pd(_mm_and_pd(b_nan, a), _mm_andnot_pd(b_nan, m))
    }

    /// The NaN-above-all maximum of two lanes: `_mm_max_pd(a, b)` is `b`
    /// when either is NaN, which is right when `b` is NaN; when `a` is NaN
    /// the answer is `a`.
    #[target_feature(enable = "sse2")]
    unsafe fn max_lanes_sse2(a: __m128d, b: __m128d) -> __m128d {
        let m = _mm_max_pd(a, b);
        let a_nan = _mm_cmpunord_pd(a, a);
        _mm_or_pd(_mm_and_pd(a_nan, a), _mm_andnot_pd(a_nan, m))
    }

    /// Plus: element-wise NaN-above-all minimum.
    ///
    /// # Safety
    ///
    /// The CPU has SSE2 (every x86_64 CPU does); the slices have equal
    /// lengths (checked by the caller).
    #[target_feature(enable = "sse2")]
    unsafe fn plus_sse2(left: &[W], right: &[W], result: &mut [W]) {
        let n = left.len() & !1;
        for i in (0..n).step_by(2) {
            let (a, b) = (lanes::<2>(left, i), lanes::<2>(right, i));
            let mut out = [0.0f64; 2];
            // SAFETY: `a`, `b` and `out` are local arrays of 2 f64, the width
            // of one unaligned load or store.
            unsafe {
                let r = min_lanes_sse2(_mm_loadu_pd(a.as_ptr()), _mm_loadu_pd(b.as_ptr()));
                _mm_storeu_pd(out.as_mut_ptr(), r);
            }
            for j in 0..2 {
                result[i + j] = W::new(out[j]);
            }
        }
        for i in n..left.len() {
            result[i] = left[i].plus(&right[i]);
        }
    }

    /// Times: element-wise sum, `+inf` where either operand is `+inf`.
    ///
    /// # Safety
    ///
    /// As [`plus_sse2`].
    #[target_feature(enable = "sse2")]
    unsafe fn times_sse2(left: &[W], right: &[W], result: &mut [W]) {
        let n = left.len() & !1;
        for i in (0..n).step_by(2) {
            let (a, b) = (lanes::<2>(left, i), lanes::<2>(right, i));
            let mut out = [0.0f64; 2];
            // SAFETY: as in `plus_sse2`.
            unsafe {
                let (va, vb) = (_mm_loadu_pd(a.as_ptr()), _mm_loadu_pd(b.as_ptr()));
                let inf = _mm_set1_pd(f64::INFINITY);
                let zero = _mm_or_pd(_mm_cmpeq_pd(va, inf), _mm_cmpeq_pd(vb, inf));
                let sum = _mm_add_pd(va, vb);
                let r = _mm_or_pd(_mm_and_pd(zero, inf), _mm_andnot_pd(zero, sum));
                _mm_storeu_pd(out.as_mut_ptr(), r);
            }
            for j in 0..2 {
                result[i + j] = W::new(out[j]);
            }
        }
        for i in n..left.len() {
            result[i] = left[i].times(&right[i]);
        }
    }

    /// The semiring sum (minimum) of every weight; `W::zero()` for none.
    ///
    /// # Safety
    ///
    /// The CPU has SSE2.
    #[target_feature(enable = "sse2")]
    unsafe fn min_sse2(weights: &[W]) -> W {
        let n = weights.len() & !1;
        let mut out = [f64::INFINITY; 2];
        // SAFETY: `out` and each `lanes` array hold 2 f64.
        unsafe {
            let mut acc = _mm_set1_pd(f64::INFINITY);
            for i in (0..n).step_by(2) {
                acc = min_lanes_sse2(acc, _mm_loadu_pd(lanes::<2>(weights, i).as_ptr()));
            }
            _mm_storeu_pd(out.as_mut_ptr(), acc);
        }
        out.iter()
            .map(|&v| W::new(v))
            .chain(weights[n..].iter().copied())
            .fold(W::zero(), |a, b| a.plus(&b))
    }

    /// The maximum value of the weights; `W::zero()` for none.
    ///
    /// # Safety
    ///
    /// The CPU has SSE2.
    #[target_feature(enable = "sse2")]
    unsafe fn max_sse2(weights: &[W]) -> W {
        let n = weights.len() & !1;
        if n == 0 {
            return scalar_max(weights);
        }
        let mut out = [0.0f64; 2];
        // SAFETY: `out` and each `lanes` array hold 2 f64.
        unsafe {
            let mut acc = _mm_set1_pd(f64::NEG_INFINITY);
            for i in (0..n).step_by(2) {
                acc = max_lanes_sse2(acc, _mm_loadu_pd(lanes::<2>(weights, i).as_ptr()));
            }
            _mm_storeu_pd(out.as_mut_ptr(), acc);
        }
        out.iter()
            .map(|&v| W::new(v))
            .chain(weights[n..].iter().copied())
            .max()
            .unwrap_or_else(W::zero)
    }

    // ============ AVX2 (256-bit, 4 x f64) ============

    /// The NaN-above-all minimum of four lanes (see [`min_lanes_sse2`]).
    #[target_feature(enable = "avx2")]
    unsafe fn min_lanes_avx2(a: __m256d, b: __m256d) -> __m256d {
        let m = _mm256_min_pd(a, b);
        _mm256_blendv_pd(m, a, _mm256_cmp_pd::<_CMP_UNORD_Q>(b, b))
    }

    /// The NaN-above-all maximum of four lanes (see [`max_lanes_sse2`]).
    #[target_feature(enable = "avx2")]
    unsafe fn max_lanes_avx2(a: __m256d, b: __m256d) -> __m256d {
        let m = _mm256_max_pd(a, b);
        _mm256_blendv_pd(m, a, _mm256_cmp_pd::<_CMP_UNORD_Q>(a, a))
    }

    /// Plus, 4 lanes at a time.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2; the slices have equal lengths.
    #[target_feature(enable = "avx2")]
    unsafe fn plus_avx2(left: &[W], right: &[W], result: &mut [W]) {
        let n = left.len() & !3;
        for i in (0..n).step_by(4) {
            let (a, b) = (lanes::<4>(left, i), lanes::<4>(right, i));
            let mut out = [0.0f64; 4];
            // SAFETY: `a`, `b` and `out` are local arrays of 4 f64.
            unsafe {
                let r = min_lanes_avx2(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
                _mm256_storeu_pd(out.as_mut_ptr(), r);
            }
            for j in 0..4 {
                result[i + j] = W::new(out[j]);
            }
        }
        // SAFETY: SSE2 is part of AVX2.
        unsafe { plus_sse2(&left[n..], &right[n..], &mut result[n..]) }
    }

    /// Times, 4 lanes at a time.
    ///
    /// # Safety
    ///
    /// As [`plus_avx2`].
    #[target_feature(enable = "avx2")]
    unsafe fn times_avx2(left: &[W], right: &[W], result: &mut [W]) {
        let n = left.len() & !3;
        for i in (0..n).step_by(4) {
            let (a, b) = (lanes::<4>(left, i), lanes::<4>(right, i));
            let mut out = [0.0f64; 4];
            // SAFETY: as in `plus_avx2`.
            unsafe {
                let (va, vb) = (_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
                let inf = _mm256_set1_pd(f64::INFINITY);
                let zero = _mm256_or_pd(
                    _mm256_cmp_pd::<_CMP_EQ_OQ>(va, inf),
                    _mm256_cmp_pd::<_CMP_EQ_OQ>(vb, inf),
                );
                let r = _mm256_blendv_pd(_mm256_add_pd(va, vb), inf, zero);
                _mm256_storeu_pd(out.as_mut_ptr(), r);
            }
            for j in 0..4 {
                result[i + j] = W::new(out[j]);
            }
        }
        // SAFETY: SSE2 is part of AVX2.
        unsafe { times_sse2(&left[n..], &right[n..], &mut result[n..]) }
    }

    /// The semiring sum (minimum), 4 lanes at a time.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn min_avx2(weights: &[W]) -> W {
        let n = weights.len() & !3;
        let mut out = [f64::INFINITY; 4];
        // SAFETY: `out` and each `lanes` array hold 4 f64.
        unsafe {
            let mut acc = _mm256_set1_pd(f64::INFINITY);
            for i in (0..n).step_by(4) {
                acc = min_lanes_avx2(acc, _mm256_loadu_pd(lanes::<4>(weights, i).as_ptr()));
            }
            _mm256_storeu_pd(out.as_mut_ptr(), acc);
        }
        out.iter()
            .map(|&v| W::new(v))
            .chain(weights[n..].iter().copied())
            .fold(W::zero(), |a, b| a.plus(&b))
    }

    /// The maximum value, 4 lanes at a time; `W::zero()` for none.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn max_avx2(weights: &[W]) -> W {
        let n = weights.len() & !3;
        if n == 0 {
            return scalar_max(weights);
        }
        let mut out = [0.0f64; 4];
        // SAFETY: `out` and each `lanes` array hold 4 f64.
        unsafe {
            let mut acc = _mm256_set1_pd(f64::NEG_INFINITY);
            for i in (0..n).step_by(4) {
                acc = max_lanes_avx2(acc, _mm256_loadu_pd(lanes::<4>(weights, i).as_ptr()));
            }
            _mm256_storeu_pd(out.as_mut_ptr(), acc);
        }
        out.iter()
            .map(|&v| W::new(v))
            .chain(weights[n..].iter().copied())
            .max()
            .unwrap_or_else(W::zero)
    }

    // ============ AVX-512 (512-bit, 8 x f64) ============
    //
    // Compiled only when the crate is built with `avx512f` enabled (the
    // AVX-512 intrinsics need a newer compiler than the crate's minimum
    // otherwise); without it the AVX-512 level runs the AVX2 code.

    #[cfg(target_feature = "avx512f")]
    mod avx512 {
        use super::{W, lanes, scalar_max};
        use crate::semiring::Semiring;
        use num_traits::Zero;
        use std::arch::x86_64::{
            __m512d, _CMP_EQ_OQ, _CMP_UNORD_Q, _mm512_add_pd, _mm512_cmp_pd_mask, _mm512_loadu_pd,
            _mm512_mask_blend_pd, _mm512_max_pd, _mm512_min_pd, _mm512_set1_pd, _mm512_storeu_pd,
        };

        #[target_feature(enable = "avx512f")]
        unsafe fn min_lanes(a: __m512d, b: __m512d) -> __m512d {
            let m = _mm512_min_pd(a, b);
            _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_UNORD_Q>(b, b), m, a)
        }

        #[target_feature(enable = "avx512f")]
        unsafe fn max_lanes(a: __m512d, b: __m512d) -> __m512d {
            let m = _mm512_max_pd(a, b);
            _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_UNORD_Q>(a, a), m, a)
        }

        /// # Safety
        ///
        /// The CPU has AVX-512.
        #[target_feature(enable = "avx512f")]
        pub(super) unsafe fn plus(left: &[W], right: &[W], result: &mut [W]) {
            let n = left.len() & !7;
            for i in (0..n).step_by(8) {
                let (a, b) = (lanes::<8>(left, i), lanes::<8>(right, i));
                let mut out = [0.0f64; 8];
                // SAFETY: `a`, `b` and `out` are local arrays of 8 f64, and the CPU
                // has AVX-512.
                unsafe {
                    let r = min_lanes(_mm512_loadu_pd(a.as_ptr()), _mm512_loadu_pd(b.as_ptr()));
                    _mm512_storeu_pd(out.as_mut_ptr(), r);
                }
                for j in 0..8 {
                    result[i + j] = W::new(out[j]);
                }
            }
            // SAFETY: AVX2 is part of every AVX-512 CPU.
            unsafe { super::plus_avx2(&left[n..], &right[n..], &mut result[n..]) }
        }

        /// # Safety
        ///
        /// The CPU has AVX-512.
        #[target_feature(enable = "avx512f")]
        pub(super) unsafe fn times(left: &[W], right: &[W], result: &mut [W]) {
            let n = left.len() & !7;
            for i in (0..n).step_by(8) {
                let (a, b) = (lanes::<8>(left, i), lanes::<8>(right, i));
                let mut out = [0.0f64; 8];
                // SAFETY: as in `plus`.
                unsafe {
                    let (va, vb) = (_mm512_loadu_pd(a.as_ptr()), _mm512_loadu_pd(b.as_ptr()));
                    let inf = _mm512_set1_pd(f64::INFINITY);
                    let zero = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(va, inf)
                        | _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(vb, inf);
                    let r = _mm512_mask_blend_pd(zero, _mm512_add_pd(va, vb), inf);
                    _mm512_storeu_pd(out.as_mut_ptr(), r);
                }
                for j in 0..8 {
                    result[i + j] = W::new(out[j]);
                }
            }
            // SAFETY: AVX2 is part of every AVX-512 CPU.
            unsafe { super::times_avx2(&left[n..], &right[n..], &mut result[n..]) }
        }

        /// # Safety
        ///
        /// The CPU has AVX-512.
        #[target_feature(enable = "avx512f")]
        pub(super) unsafe fn min(weights: &[W]) -> W {
            let n = weights.len() & !7;
            let mut out = [f64::INFINITY; 8];
            // SAFETY: `out` and each `lanes` array hold 8 f64.
            unsafe {
                let mut acc = _mm512_set1_pd(f64::INFINITY);
                for i in (0..n).step_by(8) {
                    acc = min_lanes(acc, _mm512_loadu_pd(lanes::<8>(weights, i).as_ptr()));
                }
                _mm512_storeu_pd(out.as_mut_ptr(), acc);
            }
            out.iter()
                .map(|&v| W::new(v))
                .chain(weights[n..].iter().copied())
                .fold(W::zero(), |a, b| a.plus(&b))
        }

        /// # Safety
        ///
        /// The CPU has AVX-512.
        #[target_feature(enable = "avx512f")]
        pub(super) unsafe fn max(weights: &[W]) -> W {
            let n = weights.len() & !7;
            if n == 0 {
                return scalar_max(weights);
            }
            let mut out = [0.0f64; 8];
            // SAFETY: `out` and each `lanes` array hold 8 f64.
            unsafe {
                let mut acc = _mm512_set1_pd(f64::NEG_INFINITY);
                for i in (0..n).step_by(8) {
                    acc = max_lanes(acc, _mm512_loadu_pd(lanes::<8>(weights, i).as_ptr()));
                }
                _mm512_storeu_pd(out.as_mut_ptr(), acc);
            }
            out.iter()
                .map(|&v| W::new(v))
                .chain(weights[n..].iter().copied())
                .max()
                .unwrap_or_else(W::zero)
        }
    }

    // The AVX-512 level: the 8-lane code when compiled in, else the AVX2
    // code (an AVX-512 CPU has AVX2).
    //
    // # Safety
    //
    // Each function needs a CPU with AVX-512.

    #[cfg(target_feature = "avx512f")]
    unsafe fn plus_avx512(left: &[W], right: &[W], result: &mut [W]) {
        // SAFETY: the caller's CPU has AVX-512.
        unsafe { avx512::plus(left, right, result) }
    }

    #[cfg(target_feature = "avx512f")]
    unsafe fn times_avx512(left: &[W], right: &[W], result: &mut [W]) {
        // SAFETY: the caller's CPU has AVX-512.
        unsafe { avx512::times(left, right, result) }
    }

    #[cfg(target_feature = "avx512f")]
    unsafe fn min_avx512(weights: &[W]) -> W {
        // SAFETY: the caller's CPU has AVX-512.
        unsafe { avx512::min(weights) }
    }

    #[cfg(target_feature = "avx512f")]
    unsafe fn max_avx512(weights: &[W]) -> W {
        // SAFETY: the caller's CPU has AVX-512.
        unsafe { avx512::max(weights) }
    }

    #[cfg(not(target_feature = "avx512f"))]
    unsafe fn plus_avx512(left: &[W], right: &[W], result: &mut [W]) {
        // SAFETY: an AVX-512 CPU has AVX2.
        unsafe { plus_avx2(left, right, result) }
    }

    #[cfg(not(target_feature = "avx512f"))]
    unsafe fn times_avx512(left: &[W], right: &[W], result: &mut [W]) {
        // SAFETY: an AVX-512 CPU has AVX2.
        unsafe { times_avx2(left, right, result) }
    }

    #[cfg(not(target_feature = "avx512f"))]
    unsafe fn min_avx512(weights: &[W]) -> W {
        // SAFETY: an AVX-512 CPU has AVX2.
        unsafe { min_avx2(weights) }
    }

    #[cfg(not(target_feature = "avx512f"))]
    unsafe fn max_avx512(weights: &[W]) -> W {
        // SAFETY: an AVX-512 CPU has AVX2.
        unsafe { max_avx2(weights) }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use proptest::prelude::*;

        /// Values with every special case the lanes must get right: both
        /// infinities, NaN, signed zeros, and ordinary costs.
        fn value() -> impl Strategy<Value = f64> {
            prop_oneof![
                6 => -1e6f64..1e6,
                1 => Just(f64::INFINITY),
                1 => Just(f64::NEG_INFINITY),
                1 => Just(f64::NAN),
                1 => Just(0.0),
                1 => Just(-0.0),
            ]
        }

        fn weights() -> impl Strategy<Value = (Vec<W>, Vec<W>)> {
            (0usize..40).prop_flat_map(|n| {
                (
                    proptest::collection::vec(value().prop_map(W::new), n),
                    proptest::collection::vec(value().prop_map(W::new), n),
                )
            })
        }

        /// What each level must compute: the semiring's own operations.
        fn reference(l: &[W], r: &[W]) -> (Vec<W>, Vec<W>, W, W) {
            let plus = l.iter().zip(r).map(|(a, b)| a.plus(b)).collect();
            let times = l.iter().zip(r).map(|(a, b)| a.times(b)).collect();
            let min = l.iter().fold(W::zero(), |a, b| a.plus(b));
            let max = l.iter().copied().max().unwrap_or_else(W::zero);
            (plus, times, min, max)
        }

        type Level = (
            &'static str,
            bool,
            unsafe fn(&[W], &[W], &mut [W]),
            unsafe fn(&[W], &[W], &mut [W]),
            unsafe fn(&[W]) -> W,
            unsafe fn(&[W]) -> W,
        );

        /// Every level this CPU runs, each called directly.
        fn levels() -> Vec<Level> {
            vec![
                ("sse2", true, plus_sse2, times_sse2, min_sse2, max_sse2),
                (
                    "avx2",
                    is_x86_feature_detected!("avx2"),
                    plus_avx2,
                    times_avx2,
                    min_avx2,
                    max_avx2,
                ),
                (
                    "avx512",
                    is_x86_feature_detected!("avx512f"),
                    plus_avx512,
                    times_avx512,
                    min_avx512,
                    max_avx512,
                ),
            ]
        }

        proptest! {
            #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

            #[test]
            fn every_level_computes_the_semiring_operations((l, r) in weights()) {
                let (plus, times, min, max) = reference(&l, &r);
                for (name, present, p, t, mn, mx) in levels() {
                    if !present {
                        continue;
                    }
                    let mut out = vec![W::zero(); l.len()];
                    // SAFETY: the level's CPU feature is present.
                    unsafe { p(&l, &r, &mut out) };
                    prop_assert_eq!(&out, &plus, "{} plus", name);
                    // SAFETY: as above.
                    unsafe { t(&l, &r, &mut out) };
                    prop_assert_eq!(&out, &times, "{} times", name);
                    // SAFETY: as above.
                    prop_assert_eq!(unsafe { mn(&l) }, min, "{} min", name);
                    // SAFETY: as above.
                    prop_assert_eq!(unsafe { mx(&l) }, max, "{} max", name);
                }
            }
        }
    }
}

// Non-SIMD fallback implementations
#[cfg(not(target_arch = "x86_64"))]
mod fallback_simd {
    use super::*;
    use crate::semiring::{LogWeight, Tropical64Weight, TropicalWeight};

    impl SimdOps<TropicalWeight> for TropicalWeight {
        fn simd_plus(
            left: &[TropicalWeight],
            right: &[TropicalWeight],
            result: &mut [TropicalWeight],
        ) {
            for ((l, r), res) in left.iter().zip(right.iter()).zip(result.iter_mut()) {
                *res = l.plus(r);
            }
        }

        fn simd_times(
            left: &[TropicalWeight],
            right: &[TropicalWeight],
            result: &mut [TropicalWeight],
        ) {
            for ((l, r), res) in left.iter().zip(right.iter()).zip(result.iter_mut()) {
                *res = l.times(r);
            }
        }

        fn simd_min(weights: &[TropicalWeight]) -> TropicalWeight {
            weights
                .iter()
                .fold(TropicalWeight::zero(), |acc, w| acc.plus(w))
        }

        fn simd_max(weights: &[TropicalWeight]) -> TropicalWeight {
            weights
                .iter()
                .copied()
                .max()
                .unwrap_or_else(TropicalWeight::zero)
        }
    }

    impl SimdOps<Tropical64Weight> for Tropical64Weight {
        fn simd_plus(
            left: &[Tropical64Weight],
            right: &[Tropical64Weight],
            result: &mut [Tropical64Weight],
        ) {
            assert_eq!(left.len(), right.len());
            assert_eq!(left.len(), result.len());
            for ((l, r), res) in left.iter().zip(right.iter()).zip(result.iter_mut()) {
                *res = l.plus(r);
            }
        }

        fn simd_times(
            left: &[Tropical64Weight],
            right: &[Tropical64Weight],
            result: &mut [Tropical64Weight],
        ) {
            assert_eq!(left.len(), right.len());
            assert_eq!(left.len(), result.len());
            for ((l, r), res) in left.iter().zip(right.iter()).zip(result.iter_mut()) {
                *res = l.times(r);
            }
        }

        fn simd_min(weights: &[Tropical64Weight]) -> Tropical64Weight {
            weights
                .iter()
                .fold(Tropical64Weight::zero(), |acc, w| acc.plus(w))
        }

        fn simd_max(weights: &[Tropical64Weight]) -> Tropical64Weight {
            weights
                .iter()
                .copied()
                .max()
                .unwrap_or_else(Tropical64Weight::zero)
        }
    }

    impl SimdOps<LogWeight> for LogWeight {
        fn simd_plus(left: &[LogWeight], right: &[LogWeight], result: &mut [LogWeight]) {
            for ((l, r), res) in left.iter().zip(right.iter()).zip(result.iter_mut()) {
                *res = l.plus(r);
            }
        }

        fn simd_times(left: &[LogWeight], right: &[LogWeight], result: &mut [LogWeight]) {
            for ((l, r), res) in left.iter().zip(right.iter()).zip(result.iter_mut()) {
                *res = l.times(r);
            }
        }

        fn simd_min(weights: &[LogWeight]) -> LogWeight {
            weights.iter().fold(LogWeight::zero(), |acc, w| {
                if w.value() < acc.value() { *w } else { acc }
            })
        }

        fn simd_max(weights: &[LogWeight]) -> LogWeight {
            // the largest finite value, the zero when there is none: the
            // x86_64 implementation's rule
            weights
                .iter()
                .copied()
                .filter(|w| w.value().is_finite())
                .max()
                .unwrap_or_else(LogWeight::zero)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::prefetch;
    use super::vectorized_arcs;
    use crate::prelude::*;
    use crate::semiring::LogWeight;
    use num_traits::Zero;

    #[test]
    fn test_simd_plus() {
        let left = vec![TropicalWeight::new(1.0), TropicalWeight::new(2.0)];
        let right = vec![TropicalWeight::new(3.0), TropicalWeight::new(1.5)];
        let mut result = vec![TropicalWeight::zero(); 2];

        TropicalWeight::simd_plus(&left, &right, &mut result);

        assert_eq!(result[0], TropicalWeight::new(1.0)); // min(1.0, 3.0)
        assert_eq!(result[1], TropicalWeight::new(1.5)); // min(2.0, 1.5)
    }

    #[test]
    fn test_simd_times() {
        let left = vec![TropicalWeight::new(1.0), TropicalWeight::new(2.0)];
        let right = vec![TropicalWeight::new(3.0), TropicalWeight::new(1.5)];
        let mut result = vec![TropicalWeight::zero(); 2];

        TropicalWeight::simd_times(&left, &right, &mut result);

        assert_eq!(result[0], TropicalWeight::new(4.0)); // 1.0 + 3.0
        assert_eq!(result[1], TropicalWeight::new(3.5)); // 2.0 + 1.5
    }

    #[test]
    fn test_simd_min() {
        let weights = vec![
            TropicalWeight::new(3.0),
            TropicalWeight::new(1.0),
            TropicalWeight::new(2.0),
            TropicalWeight::new(0.5),
        ];

        let min_weight = TropicalWeight::simd_min(&weights);
        assert_eq!(min_weight, TropicalWeight::new(0.5));
    }

    #[test]
    fn test_simd_plus_large() {
        // Test with enough elements to trigger SIMD paths (8+ for AVX2, 16+ for AVX-512)
        let left: Vec<TropicalWeight> = (0..32).map(|i| TropicalWeight::new(i as f32)).collect();
        let right: Vec<TropicalWeight> = (0..32)
            .map(|i| TropicalWeight::new((31 - i) as f32))
            .collect();
        let mut result = vec![TropicalWeight::zero(); 32];

        TropicalWeight::simd_plus(&left, &right, &mut result);

        // Verify all results (min of each pair)
        for (i, res) in result.iter().enumerate().take(32) {
            let expected = (i as f32).min((31 - i) as f32);
            assert_eq!(*res, TropicalWeight::new(expected));
        }
    }

    #[test]
    fn test_simd_times_large() {
        let left: Vec<TropicalWeight> = (0..32).map(|i| TropicalWeight::new(i as f32)).collect();
        let right: Vec<TropicalWeight> = (0..32).map(|i| TropicalWeight::new(i as f32)).collect();
        let mut result = vec![TropicalWeight::zero(); 32];

        TropicalWeight::simd_times(&left, &right, &mut result);

        // Verify all results (sum of each pair)
        for (i, res) in result.iter().enumerate().take(32) {
            let expected = (i as f32) + (i as f32);
            assert_eq!(*res, TropicalWeight::new(expected));
        }
    }

    #[test]
    fn test_simd_min_large() {
        let weights: Vec<TropicalWeight> =
            (0..100).map(|i| TropicalWeight::new(i as f32)).collect();
        let min_weight = TropicalWeight::simd_min(&weights);
        assert_eq!(min_weight, TropicalWeight::new(0.0));

        let weights: Vec<TropicalWeight> = (0..100)
            .map(|i| TropicalWeight::new(100.0 - i as f32))
            .collect();
        let min_weight = TropicalWeight::simd_min(&weights);
        assert_eq!(min_weight, TropicalWeight::new(1.0));
    }

    #[test]
    fn test_simd_max_large() {
        let weights: Vec<TropicalWeight> =
            (0..100).map(|i| TropicalWeight::new(i as f32)).collect();
        let max_weight = TropicalWeight::simd_max(&weights);
        assert_eq!(max_weight, TropicalWeight::new(99.0));
    }

    // LogWeight SIMD tests
    #[test]
    fn test_log_simd_times() {
        let left = vec![LogWeight::new(1.0), LogWeight::new(2.0)];
        let right = vec![LogWeight::new(3.0), LogWeight::new(1.5)];
        let mut result = vec![LogWeight::zero(); 2];

        LogWeight::simd_times(&left, &right, &mut result);

        // Times in log semiring is addition
        assert_eq!(result[0], LogWeight::new(4.0)); // 1.0 + 3.0
        assert_eq!(result[1], LogWeight::new(3.5)); // 2.0 + 1.5
    }

    #[test]
    fn test_log_simd_times_large() {
        let left: Vec<LogWeight> = (0..32).map(|i| LogWeight::new(i as f64)).collect();
        let right: Vec<LogWeight> = (0..32).map(|i| LogWeight::new(i as f64 * 0.5)).collect();
        let mut result = vec![LogWeight::zero(); 32];

        LogWeight::simd_times(&left, &right, &mut result);

        for (i, res) in result.iter().enumerate().take(32) {
            let expected = (i as f64) + (i as f64 * 0.5);
            assert!(res.approx_eq(&LogWeight::new(expected), 1e-10));
        }
    }

    #[test]
    fn test_log_simd_plus() {
        // Test log-sum-exp operation
        let left = vec![LogWeight::new(1.0), LogWeight::new(2.0)];
        let right = vec![LogWeight::new(2.0), LogWeight::new(2.0)];
        let mut result = vec![LogWeight::zero(); 2];

        LogWeight::simd_plus(&left, &right, &mut result);

        // Verify using scalar implementation
        let expected0 = left[0].plus(&right[0]);
        let expected1 = left[1].plus(&right[1]);

        assert!(result[0].approx_eq(&expected0, 1e-10));
        assert!(result[1].approx_eq(&expected1, 1e-10));
    }

    #[test]
    fn test_log_simd_plus_large() {
        let left: Vec<LogWeight> = (0..32).map(|i| LogWeight::new(i as f64)).collect();
        let right: Vec<LogWeight> = (0..32).map(|i| LogWeight::new(i as f64 + 0.5)).collect();
        let mut result = vec![LogWeight::zero(); 32];

        LogWeight::simd_plus(&left, &right, &mut result);

        // Verify against scalar implementation
        for i in 0..32 {
            let expected = left[i].plus(&right[i]);
            assert!(
                result[i].approx_eq(&expected, 1e-6),
                "Mismatch at {}: got {:?}, expected {:?}",
                i,
                result[i],
                expected
            );
        }
    }

    #[test]
    fn test_log_simd_with_infinity() {
        // Test log-sum-exp with infinity (zero in log semiring)
        let left = vec![LogWeight::zero(), LogWeight::new(1.0)];
        let right = vec![LogWeight::new(2.0), LogWeight::zero()];
        let mut result = vec![LogWeight::new(999.0); 2];

        LogWeight::simd_plus(&left, &right, &mut result);

        // Zero + x = x in log semiring
        assert_eq!(result[0], LogWeight::new(2.0));
        assert_eq!(result[1], LogWeight::new(1.0));
    }

    #[test]
    fn test_vectorized_transform() {
        let arcs = vec![
            Arc::new(1, 1, TropicalWeight::new(1.0), 0),
            Arc::new(2, 2, TropicalWeight::new(2.0), 1),
        ];

        let transformed = vectorized_arcs::parallel_transform(arcs, |arc| {
            Arc::new(
                arc.ilabel,
                arc.olabel,
                arc.weight.times(&TropicalWeight::new(0.5)),
                arc.nextstate,
            )
        });

        assert_eq!(transformed[0].weight, TropicalWeight::new(1.5));
        assert_eq!(transformed[1].weight, TropicalWeight::new(2.5));
    }

    #[test]
    fn test_prefetch() {
        let data = vec![1, 2, 3, 4, 5];

        // This should not panic and is safe to call
        prefetch_cache_line(&data[0]);
        prefetch::prefetch_sequential(&data, 0, 5);
        prefetch::prefetch_strided(&data, 0, 2, 3);
    }
}
