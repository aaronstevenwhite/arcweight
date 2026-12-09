//! Vector-based mutable FST implementation.
//!
//! This module provides [`VectorFst`], the primary mutable FST implementation optimized
//! for construction and modification operations. The design follows the OpenFst library's
//! `StdVectorFst` implementation while leveraging Rust's ownership and memory safety guarantees.
//!
//! # Architecture
//!
//! `VectorFst` uses a straightforward vector-of-vectors storage model:
//!
//! ```text
//! VectorFst<W>
//! +------------------+
//! | states: Vec      |     VectorState<W>
//! |   [0] ---------> | +------------------+
//! |   [1] ...        | | final_weight     |
//! |   [2] ...        | | arcs: SmallVec   |
//! +------------------+ +------------------+
//! | start: Option    |
//! | properties       |
//! +------------------+
//! ```
//!
//! Arc storage uses `SmallVec` with inline capacity of 8 arcs, avoiding heap allocation
//! for states with few outgoing transitions (approximately 90% of states in typical WFSTs).
//!
//! # References
//!
//! - Allauzen, C., Riley, M., Schalkwyk, J., Skut, W., & Mohri, M. (2007).
//!   OpenFst: A General and Efficient Weighted Finite-State Transducer Library.
//!   In *Proc. CIAA 2007*, LNCS 4783, pp. 11-23. Springer.

use super::traits::*;
use crate::arc::{Arc, ArcIterator};
use crate::properties::{FstProperties, compute_properties};
use crate::semiring::Semiring;
use core::slice;
use smallvec::SmallVec;

/// Inline capacity for arcs per state.
/// 8 arcs covers ~90% of states in typical WFSTs without heap allocation.
const ARC_INLINE_CAPACITY: usize = 8;

/// Type alias for arc storage using SmallVec for inline optimization
type ArcVec<W> = SmallVec<[Arc<W>; ARC_INLINE_CAPACITY]>;

/// State data in vector FST
#[derive(Debug, Clone)]
struct VectorState<W: Semiring> {
    /// Final weight (None if not final)
    final_weight: Option<W>,
    /// Outgoing arcs - uses SmallVec for inline storage of up to 8 arcs
    arcs: ArcVec<W>,
}

/// Rounds `n` up to a multiple of `align` (a power of two).
const fn round_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

/// Returns the bytes of an arc in the byte model of a [`VectorFst`]: three
/// 4-byte fields (input label, output label, next state) and the weight,
/// padded to the weight's alignment.
pub(crate) const fn vector_arc_model_bytes<W>() -> usize {
    let align = if align_of::<W>() > 4 {
        align_of::<W>()
    } else {
        4
    };
    round_up(12 + size_of::<W>(), align)
}

/// Returns the bytes of a state record in the byte model of a
/// [`VectorFst`]: the final weight with a presence flag, padded to a word;
/// one word for the arc count; and room for eight arcs inline (or, when
/// the arcs are on the heap, a pointer and a length, which fit in the same
/// room).
pub(crate) const fn vector_state_model_bytes<W>() -> usize {
    let word = size_of::<usize>();
    let final_weight = round_up(round_up(size_of::<W>() + 1, align_of::<W>()), word);
    let inline = ARC_INLINE_CAPACITY * vector_arc_model_bytes::<W>();
    let room = if inline > 2 * word { inline } else { 2 * word };
    round_up(final_weight + word + room, word)
}

/// Returns the bytes a [`VectorFst`] with the given arc counts per state
/// holds in its byte model: one state record per state
/// ([`vector_state_model_bytes`], with room for eight arcs inline) and, for
/// a state with more than eight arcs, all its arcs on the heap
/// ([`vector_arc_model_bytes`] each).
///
/// The model is computed from the size and alignment of `W` and the
/// pointer width alone, so it is the same on every target of one pointer
/// width and under every compiler, whatever layout the compiler gives the
/// state record. On 64-bit targets it equals the record's actual size for
/// the built-in weights (`tests` below), because the crate builds
/// `smallvec` with its `union` layout.
pub(crate) fn vector_fst_bytes<W: Semiring>(arcs_per_state: impl Iterator<Item = usize>) -> usize {
    let inline = ARC_INLINE_CAPACITY;
    arcs_per_state
        .map(|k| {
            vector_state_model_bytes::<W>()
                + if k > inline {
                    k * vector_arc_model_bytes::<W>()
                } else {
                    0
                }
        })
        .sum()
}

impl<W: Semiring> Default for VectorState<W> {
    fn default() -> Self {
        Self {
            final_weight: None,
            arcs: SmallVec::new(),
        }
    }
}

/// Vector-based mutable FST implementation optimized for construction and modification.
///
/// `VectorFst` is the primary mutable FST implementation in ArcWeight, storing states
/// and arcs in dynamically resizable vectors. This design closely follows the OpenFst
/// library's `StdVectorFst` while leveraging Rust's memory safety guarantees.
///
/// # Type Parameters
///
/// - `W`: The semiring type for arc and final state weights. Must implement [`Semiring`].
///
/// # Design Characteristics
///
/// - **Mutability**: Full support for adding/removing states and arcs
/// - **Memory Layout**: Contiguous vector storage for cache-friendly access
/// - **Random Access**: $`O(1)`$ access to any state or arc by index
/// - **Dynamic Growth**: Automatic resizing with exponential growth strategy
/// - **Small Arc Optimization**: Uses `SmallVec<[Arc<W>; 8]>` for inline storage
///
/// # Complexity
///
/// | Operation | Time Complexity | Notes |
/// |-----------|----------------|-------|
/// | `add_state()` | $`O(1)`$ amortized | Vector reallocation rare |
/// | `add_arc(s, arc)` | $`O(1)`$ amortized | SmallVec inline for ≤8 arcs |
/// | `arcs(s)` | $`O(1)`$ to create | Iterator over arc slice |
/// | `num_arcs(s)` | $`O(1)`$ | Direct length access |
/// | `num_states()` | $`O(1)`$ | Cached vector length |
/// | `compute_properties()` | $`O(V + E)`$ | Full graph traversal |
///
/// # Memory Characteristics
///
/// - **State Overhead**: ~24 bytes per state (excluding arc storage)
/// - **Arc Storage**: 8 arcs inline, heap allocation beyond that
/// - **Arc Size**: ~32 bytes per arc (labels + weight + nextstate)
/// - **Growth Factor**: 2x on reallocation (standard Rust Vec behavior)
///
/// # Use Cases
///
/// ## FST Construction
/// ```rust
/// use arcweight::prelude::*;
///
/// // Build a simple word acceptor for "hello"
/// fn build_word_acceptor(word: &str) -> VectorFst<BooleanWeight> {
///     let mut fst = VectorFst::new();
///     
///     // Create state chain
///     let mut states = Vec::new();
///     for _ in 0..=word.len() {
///         states.push(fst.add_state());
///     }
///     
///     fst.set_start(states[0]);
///     fst.set_final(states[word.len()], BooleanWeight::one());
///     
///     // Add character transitions
///     for (i, ch) in word.chars().enumerate() {
///         fst.add_arc(states[i], Arc::new(
///             ch as u32, ch as u32, BooleanWeight::one(), states[i + 1]
///         ));
///     }
///     
///     fst
/// }
///
/// let hello_fst = build_word_acceptor("hello");
/// assert_eq!(hello_fst.num_states(), 6);
/// ```
///
/// ## Weighted Transduction
/// ```rust
/// use arcweight::prelude::*;
///
/// // Build pronunciation dictionary: orthography -> phonemes
/// fn build_pronunciation_entry(
///     orthography: &str,
///     phonemes: &str,
///     frequency: f32
/// ) -> VectorFst<TropicalWeight> {
///     let mut fst = VectorFst::new();
///     
///     let mut current = fst.add_state();
///     fst.set_start(current);
///     
///     // Input: orthographic characters
///     for ch in orthography.chars() {
///         let next = fst.add_state();
///         fst.add_arc(current, Arc::new(
///             ch as u32, 0, // Input char, epsilon output
///             TropicalWeight::new(-frequency.ln()), // Negative log frequency
///             next
///         ));
///         current = next;
///     }
///     
///     // Output: phonemic sequence
///     for ph in phonemes.chars() {
///         let next = fst.add_state();
///         fst.add_arc(current, Arc::new(
///             0, ph as u32, // Epsilon input, phoneme output
///             TropicalWeight::one(),
///             next
///         ));
///         current = next;
///     }
///     
///     fst.set_final(current, TropicalWeight::one());
///     fst
/// }
/// ```
///
/// ## Dynamic FST Modification
/// ```rust
/// use arcweight::prelude::*;
///
/// // Incrementally build vocabulary FST
/// fn build_vocabulary_incrementally(words: &[&str]) -> VectorFst<BooleanWeight> {
///     let mut fst = VectorFst::new();
///     let root = fst.add_state();
///     fst.set_start(root);
///     
///     for word in words {
///         // Add word to existing trie structure
///         add_word_to_trie(&mut fst, root, word);
///     }
///     
///     fst
/// }
///
/// fn add_word_to_trie(fst: &mut VectorFst<BooleanWeight>, mut current: u32, word: &str) {
///     for ch in word.chars() {
///         // Find existing arc or create new path
///         let label = ch as u32;
///         
///         if let Some(next) = find_arc_target(fst, current, label) {
///             current = next;
///         } else {
///             let next = fst.add_state();
///             fst.add_arc(current, Arc::new(label, label, BooleanWeight::one(), next));
///             current = next;
///         }
///     }
///     fst.set_final(current, BooleanWeight::one());
/// }
///
/// fn find_arc_target(fst: &VectorFst<BooleanWeight>, state: u32, label: u32) -> Option<u32> {
///     fst.arcs(state).find(|arc| arc.ilabel == label).map(|arc| arc.nextstate)
/// }
/// ```
///
/// # Optimization Considerations
///
/// ## Memory Pre-allocation
/// ```rust
/// use arcweight::prelude::*;
///
/// // Pre-allocate for known size to avoid reallocations
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// fst.reserve_states(1000);  // Reserve space for 1000 states
///
/// let state = fst.add_state();
/// fst.reserve_arcs(state, 50);  // Reserve space for 50 arcs from this state
/// ```
///
/// ## Batch Operations
/// ```rust
/// use arcweight::prelude::*;
///
/// // Batch state creation for better performance
/// fn build_linear_chain(length: usize) -> VectorFst<BooleanWeight> {
///     let mut fst = VectorFst::new();
///     fst.reserve_states(length + 1);
///     
///     // Create all states at once
///     let states: Vec<_> = (0..=length).map(|_| fst.add_state()).collect();
///     
///     fst.set_start(states[0]);
///     fst.set_final(states[length], BooleanWeight::one());
///     
///     // Add transitions
///     for i in 0..length {
///         fst.add_arc(states[i], Arc::new(
///             (i + 1) as u32, (i + 1) as u32, BooleanWeight::one(), states[i + 1]
///         ));
///     }
///     
///     fst
/// }
/// ```
///
/// # Thread Safety
///
/// `VectorFst` is `Send + Sync` when the semiring type is `Send + Sync`, enabling:
/// - **Parallel Construction**: Build separate FSTs concurrently
/// - **Read-Only Sharing**: Share immutable references across threads
/// - **Algorithm Parallelization**: Use as input to parallel algorithms
///
/// Mutation requires exclusive access (`&mut self`), preventing data races.
/// For concurrent mutable access, use [`ConcurrentFst`] instead.
///
/// # References
///
/// - Allauzen, C., Riley, M., Schalkwyk, J., Skut, W., & Mohri, M. (2007).
///   OpenFst: A General and Efficient Weighted Finite-State Transducer Library.
///   In *Proc. CIAA 2007*, LNCS 4783, pp. 11-23. Springer.
///
/// - Mohri, M., Pereira, F., & Riley, M. (2000). The Design Principles of a
///   Weighted Finite-State Transducer Library. *Theoretical Computer Science*,
///   231(1), 17-32.
///
/// # See Also
///
/// - [`ConstFst`] for read-only memory-optimized FSTs
/// - [`CacheFst`] for caching wrapper
/// - [`ConcurrentFst`] for thread-safe mutable access
///
/// [`ConstFst`]: crate::fst::ConstFst
/// [`CacheFst`]: crate::fst::CacheFst
/// [`ConcurrentFst`]: crate::fst::ConcurrentFst
#[derive(Debug, Clone)]
pub struct VectorFst<W: Semiring> {
    states: Vec<VectorState<W>>,
    start: Option<StateId>,
    properties: FstProperties,
    symbols: [Option<std::sync::Arc<crate::utils::SymbolTable>>; 2],
}

impl<W: Semiring> VectorFst<W> {
    /// Create a new empty FST
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    ///
    /// let fst = VectorFst::<TropicalWeight>::new();
    /// assert_eq!(fst.num_states(), 0);
    /// assert!(fst.start().is_none());
    /// ```
    pub fn new() -> Self {
        Self {
            states: Vec::new(),
            start: None,
            properties: FstProperties::default(),
            symbols: [None, None],
        }
    }

    /// Create with capacity
    ///
    /// Pre-allocates space for the specified number of states to avoid
    /// reallocations during FST construction.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    ///
    /// let mut fst = VectorFst::<TropicalWeight>::with_capacity(100);
    ///
    /// // Add many states efficiently
    /// for _ in 0..100 {
    ///     fst.add_state();
    /// }
    ///
    /// assert_eq!(fst.num_states(), 100);
    /// ```
    pub fn with_capacity(states: usize) -> Self {
        Self {
            states: Vec::with_capacity(states),
            start: None,
            properties: FstProperties::default(),
            symbols: [None, None],
        }
    }

    /// Compute and cache properties
    pub fn compute_properties(&mut self) {
        self.properties = compute_properties(self);
    }
}

impl<W: Semiring> Default for VectorFst<W> {
    fn default() -> Self {
        Self::new()
    }
}

/// Arc iterator for VectorFst
#[derive(Debug)]
pub struct VectorArcIterator<'a, W: Semiring> {
    arcs: slice::Iter<'a, Arc<W>>,
}

impl<W: Semiring> Iterator for VectorArcIterator<'_, W> {
    type Item = Arc<W>;

    fn next(&mut self) -> Option<Self::Item> {
        self.arcs.next().cloned()
    }
}

impl<W: Semiring> ArcIterator<W> for VectorArcIterator<'_, W> {}

impl<W: Semiring> Fst<W> for VectorFst<W> {
    type ArcIter<'a>
        = VectorArcIterator<'a, W>
    where
        W: 'a;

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
        self.states
            .get(state as usize)
            .and_then(|s| s.final_weight.as_ref())
    }

    fn num_arcs(&self, state: StateId) -> usize {
        self.states
            .get(state as usize)
            .map(|s| s.arcs.len())
            .unwrap_or(0)
    }

    fn num_states(&self) -> usize {
        self.states.len()
    }

    fn properties(&self) -> FstProperties {
        // If properties are not computed, compute them
        if self.properties.known.is_empty() {
            compute_properties(self)
        } else {
            self.properties
        }
    }

    fn arcs(&self, state: StateId) -> Self::ArcIter<'_> {
        let arcs = self
            .states
            .get(state as usize)
            .map(|s| s.arcs.iter())
            .unwrap_or_else(|| [].iter());
        VectorArcIterator { arcs }
    }
}

impl<W: Semiring> MutableFst<W> for VectorFst<W> {
    fn set_input_symbols(&mut self, table: Option<std::sync::Arc<crate::utils::SymbolTable>>) {
        self.symbols[0] = table;
    }

    fn set_output_symbols(&mut self, table: Option<std::sync::Arc<crate::utils::SymbolTable>>) {
        self.symbols[1] = table;
    }

    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    ///
    /// let mut fst = VectorFst::<TropicalWeight>::new();
    ///
    /// let s0 = fst.add_state();
    /// let s1 = fst.add_state();
    ///
    /// assert_eq!(s0, 0);
    /// assert_eq!(s1, 1);
    /// assert_eq!(fst.num_states(), 2);
    /// ```
    fn add_state(&mut self) -> StateId {
        let id = self.states.len() as StateId;
        self.states.push(VectorState::default());
        self.properties.invalidate_all();
        id
    }

    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    ///
    /// let mut fst = VectorFst::<TropicalWeight>::new();
    /// let s0 = fst.add_state();
    /// let s1 = fst.add_state();
    ///
    /// // Add arc: input=1, output=1, weight=0.5, target=s1
    /// fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
    ///
    /// assert_eq!(fst.num_arcs(s0), 1);
    /// ```
    fn add_arc(&mut self, state: StateId, arc: Arc<W>) {
        if let Some(s) = self.states.get_mut(state as usize) {
            s.arcs.push(arc);
            self.properties.invalidate_all();
        }
    }

    fn set_start(&mut self, state: StateId) {
        self.start = Some(state);
        self.properties.invalidate_all();
    }

    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    ///
    /// let mut fst = VectorFst::<TropicalWeight>::new();
    /// let s0 = fst.add_state();
    /// let s1 = fst.add_state();
    ///
    /// // Make s1 a final state with weight 0.8
    /// fst.set_final(s1, TropicalWeight::new(0.8));
    ///
    /// assert!(fst.is_final(s1));
    /// assert_eq!(fst.final_weight(s1), Some(&TropicalWeight::new(0.8)));
    /// ```
    fn set_final(&mut self, state: StateId, weight: W) {
        if let Some(s) = self.states.get_mut(state as usize) {
            s.final_weight = if <W as num_traits::Zero>::is_zero(&weight) {
                None
            } else {
                Some(weight)
            };
            self.properties.invalidate_all();
        }
    }

    fn delete_arcs(&mut self, state: StateId) {
        if let Some(s) = self.states.get_mut(state as usize) {
            s.arcs.clear();
            self.properties.invalidate_all();
        }
    }

    fn delete_arc(&mut self, state: StateId, arc_idx: usize) {
        if let Some(s) = self.states.get_mut(state as usize) {
            if arc_idx < s.arcs.len() {
                s.arcs.remove(arc_idx);
                self.properties.invalidate_all();
            }
        }
    }

    fn reserve_states(&mut self, n: usize) {
        self.states.reserve(n);
    }

    fn reserve_arcs(&mut self, state: StateId, n: usize) {
        if let Some(s) = self.states.get_mut(state as usize) {
            s.arcs.reserve(n);
        }
    }

    fn clear(&mut self) {
        self.states.clear();
        self.start = None;
        self.properties = FstProperties::default();
    }
}

impl<W: Semiring> crate::utils::TapeSymbols for VectorFst<W> {
    fn num_tapes(&self) -> usize {
        2
    }

    fn tape_symbols(&self, tape: usize) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols.get(tape).and_then(Option::as_ref)
    }

    fn set_tape_symbols(
        &mut self,
        tape: usize,
        table: Option<std::sync::Arc<crate::utils::SymbolTable>>,
    ) -> crate::Result<()> {
        let slot = self.symbols.get_mut(tape).ok_or_else(|| {
            crate::Error::InvalidOperation(format!("a two-tape machine has no tape {tape}"))
        })?;
        *slot = table;
        Ok(())
    }
}

impl<W: Semiring> ExpandedFst<W> for VectorFst<W> {
    fn arcs_slice(&self, state: StateId) -> &[Arc<W>] {
        self.states
            .get(state as usize)
            .map(|s| s.arcs.as_slice())
            .unwrap_or(&[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semiring::TropicalWeight;
    use num_traits::One;

    #[test]
    fn test_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();

        assert_eq!(fst.num_states(), 0);
        assert!(fst.is_empty());
        assert_eq!(fst.start(), None);
        assert_eq!(fst.num_arcs_total(), 0);
    }

    #[test]
    fn test_add_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();

        let s0 = fst.add_state();
        let s1 = fst.add_state();

        assert_eq!(s0, 0);
        assert_eq!(s1, 1);
        assert_eq!(fst.num_states(), 2);

        // FST is considered empty until start state is set
        fst.set_start(s0);
        assert!(!fst.is_empty());
    }

    #[test]
    fn test_start_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();

        assert_eq!(fst.start(), None);

        fst.set_start(s0);
        assert_eq!(fst.start(), Some(s0));
    }

    #[test]
    fn test_final_states() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        assert!(!fst.is_final(s0));
        assert!(!fst.is_final(s1));

        fst.set_final(s1, TropicalWeight::new(2.5));
        assert!(!fst.is_final(s0));
        assert!(fst.is_final(s1));
        assert_eq!(*fst.final_weight(s1).unwrap().value(), 2.5);

        fst.remove_final(s1);
        assert!(!fst.is_final(s1));
    }

    #[test]
    fn test_add_arcs() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        assert_eq!(fst.num_arcs(s0), 0);
        assert_eq!(fst.num_arcs(s1), 0);

        fst.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(1.5), s1));
        fst.add_arc(s0, Arc::new(3, 4, TropicalWeight::new(2.0), s1));

        assert_eq!(fst.num_arcs(s0), 2);
        assert_eq!(fst.num_arcs(s1), 0);
        assert_eq!(fst.num_arcs_total(), 2);
    }

    #[test]
    fn test_arc_iteration() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(1.5), s1));
        fst.add_arc(s0, Arc::new(3, 4, TropicalWeight::new(2.0), s1));

        let arcs: Vec<_> = fst.arcs(s0).collect();
        assert_eq!(arcs.len(), 2);

        assert_eq!(arcs[0].ilabel, 1);
        assert_eq!(arcs[0].olabel, 2);
        assert_eq!(*arcs[0].weight.value(), 1.5);
        assert_eq!(arcs[0].nextstate, s1);

        assert_eq!(arcs[1].ilabel, 3);
        assert_eq!(arcs[1].olabel, 4);
        assert_eq!(*arcs[1].weight.value(), 2.0);
        assert_eq!(arcs[1].nextstate, s1);
    }

    /// The byte model of a `VectorFst` gives fixed numbers, derived by hand,
    /// and on 64-bit targets equals the actual sizes of the arc and the state
    /// record, so `CompactFst::compression_ratio` compares with the memory a
    /// `VectorFst` takes. Tropical (`f32`): arc 12 + 4 = 16; record: final
    /// weight 4 + 1 padded to 8, count word 8, eight arcs 128, so 144. Log
    /// (`f64`): arc 12 + 8 = 20 padded to 24; record 16 + 8 + 192 = 216.
    #[test]
    fn test_vector_fst_byte_model() {
        use crate::semiring::LogWeight;
        assert_eq!(vector_arc_model_bytes::<TropicalWeight>(), 16);
        assert_eq!(vector_arc_model_bytes::<LogWeight>(), 24);
        if size_of::<usize>() == 8 {
            assert_eq!(vector_state_model_bytes::<TropicalWeight>(), 144);
            assert_eq!(vector_state_model_bytes::<LogWeight>(), 216);
            assert_eq!(
                vector_fst_bytes::<TropicalWeight>([1, 8, 9].into_iter()),
                3 * 144 + 9 * 16
            );
        }
        // the model is the layout this build gives the types
        assert_eq!(
            vector_arc_model_bytes::<TropicalWeight>(),
            size_of::<Arc<TropicalWeight>>()
        );
        assert_eq!(
            vector_arc_model_bytes::<LogWeight>(),
            size_of::<Arc<LogWeight>>()
        );
        if size_of::<usize>() == 8 {
            assert_eq!(
                vector_state_model_bytes::<TropicalWeight>(),
                size_of::<VectorState<TropicalWeight>>()
            );
            assert_eq!(
                vector_state_model_bytes::<LogWeight>(),
                size_of::<VectorState<LogWeight>>()
            );
        }
    }

    #[test]
    fn test_reserve_states() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        fst.reserve_states(100);

        // Add states and verify they are added efficiently
        for i in 0..100 {
            let state = fst.add_state();
            assert_eq!(state, i);
        }

        assert_eq!(fst.num_states(), 100);
    }

    #[test]
    fn test_reserve_arcs() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.reserve_arcs(s0, 50);

        // Add arcs and verify they are added efficiently
        for i in 0..50 {
            fst.add_arc(s0, Arc::new(i, i, TropicalWeight::new(i as f32), s1));
        }

        assert_eq!(fst.num_arcs(s0), 50);
    }

    #[test]
    fn test_clear() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(1.5), s1));

        assert!(!fst.is_empty());
        assert_eq!(fst.num_states(), 2);

        fst.clear();

        assert!(fst.is_empty());
        assert_eq!(fst.num_states(), 0);
        assert_eq!(fst.start(), None);
    }

    #[test]
    fn test_state_iteration() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        let states: Vec<_> = fst.states().collect();
        assert_eq!(states, vec![s0, s1, s2]);
    }

    // Property-based tests
    mod proptests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn test_fst_state_consistency_property(num_states in 1..100usize) {
                let mut fst = VectorFst::<TropicalWeight>::new();

                for _ in 0..num_states {
                    fst.add_state();
                }

                assert_eq!(fst.num_states(), num_states);

                // all states should be valid
                for state in fst.states() {
                    assert!(state < num_states as StateId);
                }

                // Arc counts should be consistent
                let total_arcs = fst.num_arcs_total();
                let sum_arcs: usize = fst.states().map(|s| fst.num_arcs(s)).sum();
                assert_eq!(total_arcs, sum_arcs);
            }
        }
    }
}
