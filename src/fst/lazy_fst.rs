//! Machines whose states are computed on demand, and a cache over stored
//! machines.
//!
//! - [`LazyFstImpl`] computes each state with a function when it is first
//!   read.
//! - [`StreamingLazyFst`] generates states in batches with a
//!   [`StateGenerator`], and keeps a window of the states generated last.
//! - [`EvictingCacheFst`] caches the arcs and final weights read from another
//!   machine.
//!
//! The three share one cache, configured by a [`CacheConfig`]: its limits
//! (`max_cached_states`, `memory_limit`) and the policy that chooses the
//! states to evict down to them (`eviction_policy`: least recently used,
//! least frequently used, or at random, never the state just read), and
//! whether it computes the targets of a state's arcs along with it
//! (`enable_prefetching`) and stores arcs packed
//! (`enable_state_compression`). Each type can store the states that leave
//! the cache to a [`MemoryMappedProvider`] and load them back before
//! computing them. With the `serde` feature, `enable_checkpointing` opens
//! a file for writing and restoring cached states. A [`LazyStreamingConfig`] sets
//! the streaming of [`StreamingLazyFst`], and of [`LazyFstImpl`] while it
//! streams.
//!
//! # References
//!
//! - Mohri, M., Pereira, F., & Riley, M. (2000). The Design Principles of a
//!   Weighted Finite-State Transducer Library. *Theoretical Computer Science*,
//!   231(1), 17-32.
//!
//! - Allauzen, C., Riley, M., Schalkwyk, J., Skut, W., & Mohri, M. (2007).
//!   OpenFst: A General and Efficient Weighted Finite-State Transducer Library.
//!   In *Proc. CIAA 2007*, LNCS 4783, pp. 11-23. Springer.

use super::held::HeldWeights;
use super::state_store::{StateCache, Stored, StoredArcs};
use super::traits::*;
use crate::Result;
use crate::arc::{Arc, ArcIterator};
use crate::properties::FstProperties;
use crate::semiring::Semiring;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc as StdArc, RwLock};

/// A machine whose states are computed on demand by a function, and cached.
///
/// `compute_fn(q)` gives state `q`'s arcs and final weight as a
/// [`LazyState`], or `None` for a state that does not exist. A state is
/// computed when it is first read and then cached; the function must give a
/// state the same answer every time, since a state that left the cache is
/// computed again when read. [`Fst::num_states`] reports the
/// `estimated_states` the machine was made with, and the start state is 0
/// until [`set_start_state`](Self::set_start_state).
///
/// # The cache
///
/// The [`CacheConfig`] sets the cache:
///
/// - after each computation, states chosen by `eviction_policy` are evicted
///   until the cache holds at most `max_cached_states` states and
///   `memory_limit` bytes; the state just computed is never evicted, and
///   [`EvictionPolicy::None`] evicts nothing;
/// - `enable_prefetching` computes the targets of a computed state's arcs
///   along with it, the states a traversal along arcs reads next;
/// - `enable_state_compression` stores cached arcs packed: labels and
///   targets as variable-length integers, each target as its difference from
///   the previous arc's, and the weights as they are. Packed states take less
///   memory and are unpacked on each read.
///
/// [`cache_stats`](Self::cache_stats) and
/// [`performance_stats`](Self::performance_stats) report the cache's size
/// and memory, its hits, misses and hit rate, its prefetches and its
/// evictions.
///
/// # Memory provider
///
/// With a [`MemoryMappedProvider`]
/// ([`with_memory_provider`](Self::with_memory_provider)), each state that
/// leaves the cache is stored to it, and a state not in the cache is loaded
/// from it, when it holds the state, instead of being computed. A provider
/// that fails to store a state loses nothing (the state is computed again
/// when read); the failure is reported by the next
/// [`checkpoint`](Self::checkpoint) or [`flush`](Self::flush).
///
/// # Checkpoints
///
/// With the `serde` feature, `enable_checkpointing` names a checkpoint
/// file. [`checkpoint`](Self::checkpoint) appends every cached state to it,
/// stores them to the memory provider and flushes it, and empties the cache;
/// [`restore_checkpoint`](Self::restore_checkpoint) reads the file back into
/// the cache, in this machine or in another over the same computation, a
/// later record of a state superseding an earlier one. The file starts with
/// the 8 bytes `AWLAZYCK` and the format number 1 as a little-endian `u32`;
/// each record is a state (a little-endian `u32`), the length of its payload
/// (a little-endian `u64`), and the payload, the crate's binary layout of the
/// pair of the state's arcs and its final weight, as
/// `(Option<Vec<Arc<W>>>, Option<Option<W>>)`.
///
/// # Streaming
///
/// While streaming ([`enable_streaming`](Self::enable_streaming) with a
/// [`LazyStreamingConfig`]), the cache holds at most `stream_buffer_size`
/// states (or `max_cached_states`, if fewer), and every
/// `checkpoint_interval` computed states, and whenever the cache exceeds
/// `memory_checkpoint_threshold` bytes, the cache is written to the
/// checkpoint file when one is enabled, stored to the memory provider when
/// there is one, and emptied. A failure is reported by the next
/// [`checkpoint`](Self::checkpoint) or [`flush`](Self::flush).
///
/// # Concurrency
///
/// The cache sits behind locks, so the machine can be read from several
/// threads at once; two threads that read the same uncached state may both
/// compute it.
///
/// # Use Cases
///
/// ## Large Composition Chains
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{LazyFstImpl, LazyState};
///
/// // Create lazy FST for composition result
/// fn create_composition_lazy(
///     fst1: &VectorFst<TropicalWeight>,
///     fst2: &VectorFst<TropicalWeight>
/// ) -> LazyFstImpl<TropicalWeight, impl Fn(StateId) -> Option<LazyState<TropicalWeight>>> {
///     let fst1_clone = fst1.clone();
///     let fst2_clone = fst2.clone();
///     
///     let compute_fn = move |state: StateId| -> Option<LazyState<TropicalWeight>> {
///         // Decode state into component FST states
///         let (state1, state2) = decode_composed_state(state);
///         
///         // Compute composition on demand for this state pair
///         let mut arcs = Vec::new();
///         
///         // Generate arcs from FST1 × FST2 composition at this state
///         for arc1 in fst1_clone.arcs(state1) {
///             for arc2 in fst2_clone.arcs(state2) {
///                 if arc1.olabel == arc2.ilabel {
///                     let composed_arc = Arc::new(
///                         arc1.ilabel,
///                         arc2.olabel,
///                         arc1.weight.times(&arc2.weight),
///                         encode_composed_state(arc1.nextstate, arc2.nextstate)
///                     );
///                     arcs.push(composed_arc);
///                 }
///             }
///         }
///         
///         // Compute final weight if both states are final
///         let final_weight = match (fst1_clone.final_weight(state1), fst2_clone.final_weight(state2)) {
///             (Some(w1), Some(w2)) => Some(w1.times(w2)),
///             _ => None,
///         };
///         
///         Some(LazyState { arcs, final_weight })
///     };
///     
///     // Estimate number of states (state1_count * state2_count)
///     let num_states = fst1.num_states() * fst2.num_states();
///     LazyFstImpl::new(compute_fn, num_states)
/// }
///
/// fn decode_composed_state(state: StateId) -> (StateId, StateId) {
///     // Simplified decoding - in practice would be more complex
///     (state / 1000, state % 1000)
/// }
///
/// fn encode_composed_state(state1: StateId, state2: StateId) -> StateId {
///     // Simplified encoding - in practice would handle overflow
///     state1 * 1000 + state2
/// }
/// ```
///
/// ## Dynamic Dictionary Construction
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{LazyFstImpl, LazyState};
/// use std::collections::HashMap;
///
/// // Create lazy FST that generates pronunciation dictionary on demand
/// fn create_dynamic_dictionary(
///     word_pronunciations: HashMap<String, Vec<String>>
/// ) -> LazyFstImpl<TropicalWeight, impl Fn(StateId) -> Option<LazyState<TropicalWeight>>> {
///     let word_pronunciations_clone = word_pronunciations.clone();
///     let compute_fn = move |state: StateId| -> Option<LazyState<TropicalWeight>> {
///         // Decode state representation
///         let (prefix, position) = decode_dictionary_state(state);
///         
///         let mut arcs = Vec::new();
///         
///         // Generate arcs for all words that start with current prefix
///         for (word, pronunciations) in &word_pronunciations_clone {
///             if word.starts_with(&prefix) && position < word.len() {
///                 let next_char = word.chars().nth(position).unwrap();
///                 let next_state = encode_dictionary_state(
///                     format!("{}{}", prefix, next_char),
///                     position + 1
///                 );
///                 
///                 arcs.push(Arc::new(
///                     next_char as u32,
///                     next_char as u32,
///                     TropicalWeight::one(),
///                     next_state
///                 ));
///             }
///         }
///         
///         // Check if current prefix forms a complete word
///         let final_weight = if word_pronunciations_clone.contains_key(&prefix) {
///             Some(TropicalWeight::one())
///         } else {
///             None
///         };
///         
///         Some(LazyState { arcs, final_weight })
///     };
///     
///     // Estimate state space size
///     let max_word_length = word_pronunciations.keys()
///         .map(|w| w.len())
///         .max()
///         .unwrap_or(0);
///     let estimated_states = 26_usize.pow(max_word_length as u32);
///     
///     LazyFstImpl::new(compute_fn, estimated_states)
/// }
///
/// fn decode_dictionary_state(state: StateId) -> (String, usize) {
///     // Simplified state decoding - in practice would be more efficient
///     ("".to_string(), state as usize)
/// }
///
/// fn encode_dictionary_state(prefix: String, position: usize) -> StateId {
///     // Simplified state encoding - in practice would use hash or trie
///     (prefix.len() * 1000 + position) as StateId
/// }
/// ```
///
/// ## Search Space Exploration
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{LazyFstImpl, LazyState};
///
/// // Create lazy FST for exploring search graphs
/// fn create_search_space_fst(
///     initial_state: SearchState,
///     goal_predicate: fn(&SearchState) -> bool
/// ) -> LazyFstImpl<TropicalWeight, impl Fn(StateId) -> Option<LazyState<TropicalWeight>>> {
///     let compute_fn = move |state_id: StateId| -> Option<LazyState<TropicalWeight>> {
///         let search_state = decode_search_state(state_id);
///         
///         // Generate successor states using domain-specific logic
///         let successors = generate_successors(&search_state);
///         
///         let mut arcs = Vec::new();
///         for (action, next_state, cost) in successors {
///             let next_state_id = encode_search_state(next_state);
///             arcs.push(Arc::new(
///                 action,
///                 action,
///                 TropicalWeight::new(cost),
///                 next_state_id
///             ));
///         }
///         
///         // Check if this is a goal state
///         let final_weight = if goal_predicate(&search_state) {
///             Some(TropicalWeight::one())
///         } else {
///             None
///         };
///         
///         Some(LazyState { arcs, final_weight })
///     };
///     
///     // Large state space for search problems
///     LazyFstImpl::new(compute_fn, 1_000_000)
/// }
///
/// #[derive(Clone)]
/// struct SearchState {
///     position: (i32, i32),
///     inventory: Vec<u32>,
/// }
///
/// fn decode_search_state(state_id: StateId) -> SearchState {
///     // Decode state ID back to search state representation
///     SearchState {
///         position: ((state_id / 1000) as i32, (state_id % 1000) as i32),
///         inventory: vec![], // Simplified
///     }
/// }
///
/// fn encode_search_state(state: SearchState) -> StateId {
///     // Encode search state to unique state ID
///     (state.position.0 * 1000 + state.position.1) as StateId
/// }
///
/// fn generate_successors(state: &SearchState) -> Vec<(u32, SearchState, f32)> {
///     // Generate possible actions and resulting states with costs
///     vec![
///         (1, SearchState { position: (state.position.0 + 1, state.position.1), inventory: state.inventory.clone() }, 1.0),
///         (2, SearchState { position: (state.position.0, state.position.1 + 1), inventory: state.inventory.clone() }, 1.0),
///     ]
/// }
/// ```
///
/// ## External Data Integration
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{LazyFstImpl, LazyState};
/// use std::sync::Arc as StdArc;
///
/// // Create lazy FST that integrates with external databases
/// fn create_database_backed_fst(
///     db_connection: StdArc<DatabaseConnection>
/// ) -> LazyFstImpl<LogWeight, impl Fn(StateId) -> Option<LazyState<LogWeight>>> {
///     let compute_fn = move |state: StateId| -> Option<LazyState<LogWeight>> {
///         // Query database for state information
///         let state_data = db_connection.query_state(state)?;
///         
///         let mut arcs = Vec::new();
///         
///         // Convert database results to FST arcs
///         for transition in state_data.transitions {
///             arcs.push(Arc::new(
///                 transition.input_label,
///                 transition.output_label,
///                 LogWeight::new(transition.weight.into()),
///                 transition.target_state
///             ));
///         }
///         
///         let final_weight = state_data.is_final.then(|| LogWeight::one());
///         
///         Some(LazyState { arcs, final_weight })
///     };
///     
///     // Large potential state space
///     LazyFstImpl::new(compute_fn, 10_000_000)
/// }
///
/// struct DatabaseConnection;
/// struct StateData {
///     transitions: Vec<TransitionData>,
///     is_final: bool,
/// }
/// struct TransitionData {
///     input_label: u32,
///     output_label: u32,
///     weight: f32,
///     target_state: StateId,
/// }
///
/// impl DatabaseConnection {
///     fn query_state(&self, _state: StateId) -> Option<StateData> {
///         // Simulate database query
///         Some(StateData {
///             transitions: vec![],
///             is_final: false,
///         })
///     }
/// }
/// ```
///
/// # Computation Function Patterns
///
/// ## Stateless Computation
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{LazyFstImpl, LazyState};
///
/// // Pure function that computes states based only on state ID
/// fn create_mathematical_fst() -> LazyFstImpl<TropicalWeight, impl Fn(StateId) -> Option<LazyState<TropicalWeight>>> {
///     let compute_fn = |state: StateId| -> Option<LazyState<TropicalWeight>> {
///         // Generate arcs based on mathematical properties of state ID
///         let mut arcs = Vec::new();
///         
///         // Example: state transitions based on number theory
///         if state % 2 == 0 {
///             arcs.push(Arc::new(1, 1, TropicalWeight::one(), state / 2));
///         }
///         if state < 1000 {
///             arcs.push(Arc::new(2, 2, TropicalWeight::new(0.5), state * 3 + 1));
///         }
///         
///         let final_weight = if state == 1 {
///             Some(TropicalWeight::one())
///         } else {
///             None
///         };
///         
///         Some(LazyState { arcs, final_weight })
///     };
///     
///     LazyFstImpl::new(compute_fn, 10000)
/// }
/// ```
///
/// ## Stateful Computation with Closure
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{LazyFstImpl, LazyState};
/// use std::sync::{Arc as StdArc, RwLock};
///
/// // Computation function that maintains state across calls
/// fn create_stateful_fst() -> LazyFstImpl<BooleanWeight, impl Fn(StateId) -> Option<LazyState<BooleanWeight>>> {
///     let computation_history = StdArc::new(RwLock::new(std::collections::HashSet::new()));
///     
///     let compute_fn = move |state: StateId| -> Option<LazyState<BooleanWeight>> {
///         // Track which states have been computed
///         {
///             let mut history = computation_history.write().unwrap();
///             history.insert(state);
///         }
///         
///         let history_read = computation_history.read().unwrap();
///         let num_computed = history_read.len();
///         drop(history_read);
///         
///         // Computation depends on how many states have been computed so far
///         let mut arcs = Vec::new();
///         
///         if num_computed < 100 {
///             arcs.push(Arc::new(
///                 1, 1,
///                 BooleanWeight::one(),
///                 (state + 1) % 1000
///             ));
///         }
///         
///         Some(LazyState { arcs, final_weight: None })
///     };
///     
///     LazyFstImpl::new(compute_fn, 1000)
/// }
/// ```
///
/// # See Also
///
/// - [`StreamingLazyFst`] for states generated in batches
/// - [`EvictingCacheFst`] and [`CacheFst`] for caches over stored machines
/// - [`CompactFst`] for machines stored compressed
///
/// [`CacheFst`]: crate::fst::CacheFst
/// [`CompactFst`]: crate::fst::CompactFst
pub struct LazyFstImpl<W: Semiring, F> {
    /// User-provided computation function
    compute_fn: F,
    /// The computed states, with the cache configuration
    cache: StateCache<W>,
    /// The streaming configuration, while streaming
    streaming: Option<LazyStreamingConfig>,
    /// States computed since the last checkpoint, while streaming
    computed_since_checkpoint: AtomicUsize,
    /// Optional start state identifier
    start_state: Option<StateId>,
    /// FST properties
    properties: FstProperties,
    /// Estimated number of states for memory management
    estimated_states: usize,
    /// input and output symbol tables
    symbols: [Option<StdArc<crate::utils::SymbolTable>>; 2],
    /// Final weights lent through `Fst::final_weight`
    held: HeldWeights<W>,
}

impl<W: Semiring, F> std::fmt::Debug for LazyFstImpl<W, F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyFstImpl")
            .field("cache", &self.cache)
            .field("streaming", &self.streaming)
            .field("start_state", &self.start_state)
            .field("properties", &self.properties)
            .field("estimated_states", &self.estimated_states)
            .finish_non_exhaustive()
    }
}

/// The configuration of the cache of [`LazyFstImpl`], [`StreamingLazyFst`]
/// and [`EvictingCacheFst`].
///
/// The default holds up to 10000 states and 100 MB, evicts the least
/// recently used state, and neither prefetches nor packs.
#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// The most states the cache holds.
    pub max_cached_states: usize,
    /// The most bytes the cache holds, counted as each entry's own size and
    /// the size of its arcs; `None` for no limit.
    pub memory_limit: Option<usize>,
    /// The policy that chooses the states evicted down to the limits.
    pub eviction_policy: EvictionPolicy,
    /// Whether a state computed for a read also computes the targets of its
    /// arcs, the states a traversal along arcs reads next.
    pub enable_prefetching: bool,
    /// Whether cached arcs are stored packed: labels and targets as
    /// variable-length integers (each target as its difference from the
    /// previous arc's), weights as they are. Packed arcs take less memory
    /// and are unpacked on each read.
    pub enable_state_compression: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            max_cached_states: 10000,
            memory_limit: Some(100_000_000), // 100MB
            eviction_policy: EvictionPolicy::LRU,
            enable_prefetching: false,
            enable_state_compression: false,
        }
    }
}

/// The policy that chooses the states a cache evicts down to its limits.
/// The state just read is never evicted.
#[derive(Debug, Clone, PartialEq)]
pub enum EvictionPolicy {
    /// The state read least recently.
    LRU,
    /// The state read least often since it was cached.
    LFU,
    /// A state chosen by a pseudo-random sequence, the same in every run.
    Random,
    /// None: the cache grows without limit.
    None,
}

/// The streaming of [`StreamingLazyFst`], and of [`LazyFstImpl`] while it
/// streams ([`LazyFstImpl::enable_streaming`]).
///
/// The default batches 1000 states, with an interval of 10000 states and a
/// threshold of 100 MB.
#[derive(Debug, Clone)]
pub struct LazyStreamingConfig {
    /// [`StreamingLazyFst`]: the states generated in a batch. [`LazyFstImpl`]:
    /// the most states the cache holds while streaming (or
    /// `max_cached_states`, if fewer). The batch width is clamped to
    /// `1..=NO_STATE_ID` for [`StreamingLazyFst`].
    pub stream_buffer_size: usize,
    /// [`StreamingLazyFst`]: the states below the generation offset kept when
    /// the cache passes `memory_checkpoint_threshold`. [`LazyFstImpl`]: the
    /// computed states between two checkpoints.
    pub checkpoint_interval: usize,
    /// The bytes of cache above which [`StreamingLazyFst`] drops the states
    /// behind its window, and [`LazyFstImpl`] checkpoints its cache.
    pub memory_checkpoint_threshold: usize,
}

impl Default for LazyStreamingConfig {
    fn default() -> Self {
        Self {
            stream_buffer_size: 1000,
            checkpoint_interval: 10000,
            memory_checkpoint_threshold: 100_000_000, // 100MB
        }
    }
}

/// The states of a [`StreamingLazyFst`], generated in batches.
///
/// A generator must give a state the same arcs and final weight every time,
/// since a state that left the cache is generated again when read.
pub trait StateGenerator<W: Semiring>: Send + Sync + std::fmt::Debug {
    /// The states from `start_state` on, at most `batch_size` of them, each
    /// with its number.
    fn generate_batch(
        &self,
        start_state: StateId,
        batch_size: usize,
    ) -> Vec<(StateId, LazyState<W>)>;

    /// Whether `state` exists.
    fn has_more_states(&self, state: StateId) -> bool;

    /// The number of states, when known; [`Fst::num_states`] reports it
    /// (`usize::MAX` when unknown).
    fn estimated_size(&self) -> Option<usize>;

    /// Called by [`StreamingLazyFst::reset_streaming`].
    fn reset(&self);
}

/// Storage outside memory for the states that leave a cache, a memory-mapped
/// file for instance.
///
/// Given to [`LazyFstImpl::with_memory_provider`] (and the same method of
/// [`StreamingLazyFst`] and [`EvictingCacheFst`]), a provider receives each
/// whole state the cache evicts or checkpoints, and gives back the states it
/// holds before they are computed again.
pub trait MemoryMappedProvider<W: Semiring>: Send + Sync {
    /// The stored `state`, or `None`.
    fn load_state(&self, state: StateId) -> Option<LazyState<W>>;

    /// Stores `state`, replacing what was stored for it.
    fn store_state(
        &self,
        state: StateId,
        lazy_state: &LazyState<W>,
    ) -> std::result::Result<(), Box<dyn std::error::Error>>;

    /// Whether `state` is stored; a cache consults it before
    /// [`load_state`](Self::load_state).
    fn contains_state(&self, state: StateId) -> bool;

    /// The number of states stored, reported as `CacheStats::provider_states`.
    fn state_count(&self) -> usize;

    /// Completes the writes so far; called by a checkpoint and a flush of
    /// the cache.
    fn flush(&self) -> std::result::Result<(), Box<dyn std::error::Error>>;
}

/// A state as computed: its arcs and its final weight.
///
/// # Usage
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::LazyState;
///
/// // Create a state with outgoing arcs
/// let state = LazyState {
///     arcs: vec![
///         Arc::new(1, 1, TropicalWeight::one(), 2),
///         Arc::new(2, 2, TropicalWeight::new(0.5), 3),
///     ],
///     final_weight: Some(TropicalWeight::one()),
/// };
/// ```
#[derive(Debug, Clone)]
pub struct LazyState<W: Semiring> {
    /// Vector of outgoing arcs from this state
    pub arcs: Vec<Arc<W>>,
    /// Final weight if this state is accepting, None otherwise
    pub final_weight: Option<W>,
}

impl<W: Semiring, F> LazyFstImpl<W, F>
where
    F: Fn(StateId) -> Option<LazyState<W>> + Send + Sync,
{
    /// A machine over `compute_fn` with the cache configuration `cache_config`.
    ///
    /// # Parameters
    ///
    /// - `compute_fn`: Function that takes a `StateId` and returns an optional
    ///   `LazyState`. Should return `None` for invalid or non-existent states.
    /// - `estimated_states`: Estimated number of states for memory planning
    /// - `cache_config`: Configuration for cache behavior and eviction
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    /// use arcweight::fst::{LazyFstImpl, LazyState, CacheConfig, EvictionPolicy};
    ///
    /// // Create a lazy FST with custom cache configuration
    /// let compute_fn = |state: StateId| -> Option<LazyState<TropicalWeight>> {
    ///     if state > 100 {
    ///         return None; // Invalid state
    ///     }
    ///
    ///     let arcs = if state % 2 == 0 {
    ///         vec![Arc::new(1, 1, TropicalWeight::one(), state + 1)]
    ///     } else {
    ///         vec![Arc::new(2, 2, TropicalWeight::new(0.5), state + 2)]
    ///     };
    ///
    ///     let final_weight = if state == 100 { Some(TropicalWeight::one()) } else { None };
    ///     Some(LazyState { arcs, final_weight })
    /// };
    ///
    /// let config = CacheConfig {
    ///     max_cached_states: 5000,
    ///     memory_limit: Some(50_000_000), // 50MB
    ///     eviction_policy: EvictionPolicy::LRU,
    ///     ..Default::default()
    /// };
    ///
    /// let lazy_fst = LazyFstImpl::new_with_config(compute_fn, 100, config);
    /// ```
    pub fn new_with_config(
        compute_fn: F,
        estimated_states: usize,
        cache_config: CacheConfig,
    ) -> Self {
        Self {
            compute_fn,
            cache: StateCache::new(cache_config),
            streaming: None,
            computed_since_checkpoint: AtomicUsize::new(0),
            start_state: Some(0), // Default start state
            properties: FstProperties::default(),
            estimated_states,
            symbols: [None, None],
            held: HeldWeights::new(),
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

    /// A machine over `compute_fn` with the default cache configuration.
    ///
    /// # Parameters
    ///
    /// - `compute_fn`: Function that computes states on demand
    /// - `estimated_states`: Estimated number of states for memory planning
    pub fn new(compute_fn: F, estimated_states: usize) -> Self {
        Self::new_with_config(compute_fn, estimated_states, CacheConfig::default())
    }

    /// Returns the machine with `provider` as its memory provider: each
    /// whole state that leaves the cache is stored to it, and a state not in
    /// the cache is loaded from it, when it holds the state, before it is
    /// computed. Replaces a provider given before.
    pub fn with_memory_provider(mut self, provider: Box<dyn MemoryMappedProvider<W>>) -> Self {
        self.cache.set_provider(Some(provider));
        self
    }

    /// Returns the machine without a memory provider: states that leave the
    /// cache are dropped, and computed again when read.
    pub fn without_memory_provider(mut self) -> Self {
        self.cache.set_provider(None);
        self
    }

    /// The most states the cache holds: `max_cached_states`, and while
    /// streaming at most `stream_buffer_size`.
    fn max_states(&self) -> usize {
        let max = self.cache.config().max_cached_states;
        self.streaming
            .as_ref()
            .map_or(max, |s| max.min(s.stream_buffer_size))
    }

    /// The state from the memory provider or else from the computation,
    /// counted when computed.
    fn load_or_compute(&self, state: StateId) -> Option<LazyState<W>> {
        if let Some(entry) = self.cache.load(state) {
            return entry.state();
        }
        let computed = (self.compute_fn)(state)?;
        self.computed_since_checkpoint.fetch_add(1, Relaxed);
        Some(computed)
    }

    /// The state from the cache, or else loaded or computed, cached with
    /// its prefetched targets; then evicts, and checkpoints while streaming.
    fn get_or_compute_state(&self, state: StateId) -> Option<LazyState<W>> {
        if let Some(cached) = self.cache.get(state, Stored::state) {
            return Some(cached);
        }
        self.cache.record_miss();
        let computed = self.load_or_compute(state)?;
        let pack = self.cache.packs();
        self.cache.update(state, |slot| {
            *slot = Some(Stored::complete(computed.clone(), pack))
        });
        self.cache.record_access(state);
        if self.cache.prefetches() {
            // the targets of this state's arcs are the states read next by
            // any traversal that follows arcs
            for a in &computed.arcs {
                let t = a.nextstate;
                if self.cache.peek(t, |_| Some(())).is_some() {
                    continue;
                }
                if let Some(target) = self.load_or_compute(t) {
                    self.cache
                        .update(t, |slot| *slot = Some(Stored::complete(target, pack)));
                    self.cache.record_prefetch();
                }
            }
        }
        self.cache.evict(&[state], self.max_states());
        if let Some(streaming) = &self.streaming {
            let due = self.computed_since_checkpoint.load(Relaxed)
                >= streaming.checkpoint_interval.max(1)
                || self.cache.memory() > streaming.memory_checkpoint_threshold;
            if due {
                self.computed_since_checkpoint.store(0, Relaxed);
                self.cache.checkpoint_on_read();
            }
        }
        Some(computed)
    }

    /// The final weight of `state`, computing the state if it is not cached.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use arcweight::prelude::*;
    /// # use arcweight::fst::{LazyFstImpl, LazyState};
    /// # let compute_fn = |state: StateId| -> Option<LazyState<TropicalWeight>> {
    /// #     Some(LazyState { arcs: vec![], final_weight: Some(TropicalWeight::one()) })
    /// # };
    /// # let lazy_fst = LazyFstImpl::new(compute_fn, 10);
    /// if let Some(weight) = lazy_fst.final_weight_ref(0) {
    ///     println!("Final weight: {}", weight);
    /// }
    /// ```
    pub fn final_weight_ref(&self, state: StateId) -> Option<StdArc<W>> {
        // from the computed state itself: the eviction that follows its
        // insertion may already have removed it from the cache
        self.get_or_compute_state(state)?
            .final_weight
            .map(StdArc::new)
    }

    /// The final weight of `state`, computing the state if it is not cached.
    pub fn final_weight_owned(&self, state: StateId) -> Option<W> {
        self.get_or_compute_state(state)
            .and_then(|s| s.final_weight)
    }

    /// The cache configuration.
    pub fn cache_config(&self) -> &CacheConfig {
        self.cache.config()
    }

    /// Replaces the cache configuration, then evicts down to its limits.
    pub fn update_cache_config(&mut self, new_config: CacheConfig) {
        let max = self
            .streaming
            .as_ref()
            .map_or(new_config.max_cached_states, |s| {
                new_config.max_cached_states.min(s.stream_buffer_size)
            });
        self.cache.set_config(new_config, max);
    }

    /// The cache's size, memory and hit rate, and the states the memory
    /// provider holds.
    pub fn cache_stats(&self) -> CacheStats {
        cache_stats(&self.cache, self.estimated_states)
    }

    /// The counts of the cache's reads (hits, misses, loads from the memory
    /// provider), prefetches and evictions since the machine was made.
    pub fn performance_stats(&self) -> CachePerformanceStats {
        performance_stats(&self.cache)
    }

    /// Empties the cache; the counts of
    /// [`performance_stats`](Self::performance_stats) stay.
    pub fn clear_cache(&self) {
        self.cache.clear();
    }

    /// Sets the start state (0 by default).
    pub fn set_start_state(&mut self, state: StateId) {
        self.start_state = Some(state);
    }

    /// Streams with `streaming_config` from now on (see the type's docs),
    /// and evicts down to the streaming bound of the cache.
    pub fn enable_streaming(&mut self, streaming_config: LazyStreamingConfig) {
        self.streaming = Some(streaming_config);
        self.computed_since_checkpoint.store(0, Relaxed);
        self.cache.evict(&[], self.max_states());
    }

    /// Stops streaming: the cache is bounded by the cache configuration
    /// alone, and checkpoints only when asked.
    pub fn disable_streaming(&mut self) {
        self.streaming = None;
    }

    /// The streaming configuration, while streaming.
    pub fn streaming_config(&self) -> Option<&LazyStreamingConfig> {
        self.streaming.as_ref()
    }

    /// A [`StreamingLazyFst`] over `generator`, as
    /// [`StreamingLazyFst::new`].
    pub fn new_streaming<G>(
        generator: G,
        streaming_config: LazyStreamingConfig,
        cache_config: CacheConfig,
    ) -> StreamingLazyFst<W, G>
    where
        G: StateGenerator<W>,
    {
        StreamingLazyFst::new(generator, streaming_config, cache_config)
    }

    /// Writes checkpoints to the file at `path`, in the format the
    /// [`LazyFstImpl`] docs give, creating it when it does not exist; an
    /// existing checkpoint file is kept, so that
    /// [`restore_checkpoint`](Self::restore_checkpoint) can read it.
    ///
    /// # Errors
    ///
    /// [`Error::Io`](crate::Error::Io) when the file cannot be opened or
    /// created, and [`Error::Serialization`](crate::Error::Serialization)
    /// when it exists and is not a checkpoint file of this format.
    #[cfg(feature = "serde")]
    pub fn enable_checkpointing(&mut self, path: impl AsRef<std::path::Path>) -> Result<()>
    where
        W: serde::Serialize + serde::de::DeserializeOwned,
    {
        self.cache.enable_checkpointing(path.as_ref())
    }

    /// The checkpoint file, when checkpointing is enabled.
    pub fn checkpoint_path(&self) -> Option<&std::path::Path> {
        self.cache.checkpoint_path()
    }

    /// Appends every cached state to the checkpoint file, stores the whole
    /// ones to the memory provider and flushes it, then empties the cache;
    /// returns the number of states written.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when
    /// checkpointing is not enabled with `enable_checkpointing` (requires
    /// `serde`); an I/O or provider failure, including the first failure of work done during
    /// reads (storing an evicted state, an automatic checkpoint) since the
    /// last one reported. The cache is left as it was on a failure before
    /// the write.
    pub fn checkpoint(&self) -> Result<usize> {
        self.cache.checkpoint()
    }

    /// Reads the checkpoint file back into the cache, a later record of a
    /// state superseding an earlier one, then evicts down to the cache's
    /// limits; returns the number of states read. The states restored are
    /// read without being computed.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when
    /// checkpointing is not enabled, [`Error::Io`](crate::Error::Io) when
    /// the file cannot be read, and
    /// [`Error::Serialization`](crate::Error::Serialization) when a record
    /// is cut short or does not decode.
    pub fn restore_checkpoint(&self) -> Result<usize> {
        self.cache.restore(self.max_states())
    }

    /// Flushes the memory provider and the checkpoint file to storage.
    ///
    /// # Errors
    ///
    /// The first failure of work done during reads since the last one
    /// reported (storing an evicted state, writing the states a streaming
    /// window or an automatic checkpoint dropped), then a failure of the
    /// provider's flush or of the file's.
    pub fn flush(&self) -> Result<()> {
        self.cache.flush()
    }

    /// The bytes the cache holds, as counted against `memory_limit`.
    pub fn estimated_memory_usage(&self) -> usize {
        self.cache.memory()
    }

    /// Whether the machine streams and its cache holds more than
    /// `memory_checkpoint_threshold` bytes. A read checkpoints such a cache,
    /// so this holds only between a configuration change and the next read.
    pub fn needs_checkpoint(&self) -> bool {
        self.streaming
            .as_ref()
            .is_some_and(|s| self.cache.memory() > s.memory_checkpoint_threshold)
    }
}

/// The statistics of `cache`.
fn cache_stats<W: Semiring>(cache: &StateCache<W>, estimated_total_states: usize) -> CacheStats {
    CacheStats {
        cached_states: cache.len(),
        cached_final_weights: cache.count(|e| matches!(e.final_weight, Some(Some(_)))),
        memory_usage: cache.memory(),
        estimated_total_states,
        hit_rate: cache.hit_rate(),
        provider_states: cache.provider_states(),
    }
}

/// The counts of `cache`.
fn performance_stats<W: Semiring>(cache: &StateCache<W>) -> CachePerformanceStats {
    let c = cache.counts();
    CachePerformanceStats {
        total_accesses: c.hits + c.misses,
        cache_hits: c.hits,
        cache_misses: c.misses,
        evictions: c.evictions,
        prefetches: c.prefetches,
        provider_loads: c.provider_loads,
    }
}

/// The state of a lazy machine's cache.
#[derive(Debug, Clone)]
pub struct CacheStats {
    /// The states with an entry in the cache.
    pub cached_states: usize,
    /// The cached final weights of final states.
    pub cached_final_weights: usize,
    /// The bytes the cache holds, as counted against `memory_limit`.
    pub memory_usage: usize,
    /// The machine's number of states (estimated for [`LazyFstImpl`],
    /// `usize::MAX` when a [`StreamingLazyFst`]'s generator does not know).
    pub estimated_total_states: usize,
    /// The share of reads the cache answered, 0 before the first read.
    pub hit_rate: f64,
    /// The states the memory provider holds (0 without one).
    pub provider_states: usize,
}

/// Arc iterator for lazy FSTs with owned arc data
///
/// Provides iterator access to arcs from a computed lazy state. Unlike other
/// FST arc iterators that may reference shared data, `LazyArcIterator` owns
/// the arc data to avoid lifetime complications with the lazy computation cache.
///
/// # Performance Characteristics
///
/// - **Memory:** Owns a copy of all arcs from the state
/// - **Iteration:** O(1) per arc, sequential access
/// - **Reset:** O(1) position reset operation
/// - **Creation:** O(k) where k = number of arcs (due to cloning from cache)
///
/// # Usage
///
/// This iterator is created automatically by `LazyFstImpl::arcs()` and should
/// not be constructed directly. It provides standard Iterator semantics
/// with the ability to reset iteration position.
#[derive(Debug)]
pub struct LazyArcIterator<W: Semiring> {
    /// Owned vector of arcs for this state
    arcs: Vec<Arc<W>>,
    /// Current iteration position
    pos: usize,
}

impl<W: Semiring> Iterator for LazyArcIterator<W> {
    type Item = Arc<W>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos < self.arcs.len() {
            let arc = self.arcs[self.pos].clone();
            self.pos += 1;
            Some(arc)
        } else {
            None
        }
    }
}

impl<W: Semiring> ArcIterator<W> for LazyArcIterator<W> {
    fn reset(&mut self) {
        self.pos = 0;
    }
}

impl<W: Semiring, F> Fst<W> for LazyFstImpl<W, F>
where
    F: Fn(StateId) -> Option<LazyState<W>> + Send + Sync,
{
    type ArcIter<'a>
        = LazyArcIterator<W>
    where
        Self: 'a;

    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[0].as_ref()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[1].as_ref()
    }

    fn start(&self) -> Option<StateId> {
        self.start_state
    }

    /// Returns the final weight of `state`, computing the state if it is not
    /// cached. The weight is lent from a copy held for as long as the machine
    /// is borrowed (evicting the state from the cache does not free it), one
    /// copy per final state read; the computation must give each state the
    /// same final weight every time.
    fn final_weight(&self, state: StateId) -> Option<&W> {
        let weight = self.get_or_compute_state(state)?.final_weight?;
        Some(self.held.hold(state, 0, || weight))
    }

    fn num_arcs(&self, state: StateId) -> usize {
        self.get_or_compute_state(state)
            .map(|s| s.arcs.len())
            .unwrap_or(0)
    }

    fn num_states(&self) -> usize {
        // For lazy FSTs, we return the estimated number of states
        // since the actual number may be infinite or unknown
        self.estimated_states
    }

    fn properties(&self) -> FstProperties {
        self.properties
    }

    fn arcs(&self, state: StateId) -> Self::ArcIter<'_> {
        let arcs = self
            .get_or_compute_state(state)
            .map(|s| s.arcs)
            .unwrap_or_default();

        LazyArcIterator { arcs, pos: 0 }
    }
}

impl<W: Semiring, F> LazyFst<W> for LazyFstImpl<W, F>
where
    F: Fn(StateId) -> Option<LazyState<W>> + Send + Sync,
{
    fn expand(&self, state: StateId) -> Result<()> {
        self.get_or_compute_state(state);
        Ok(())
    }
}

/// A machine whose states a [`StateGenerator`] generates in batches, with a
/// window over the states generated last.
///
/// A read of a state not in the cache generates the batch that holds it.
/// The batch starts at the largest multiple of the batch width at or below
/// the state, and ends at or before the last valid state ID.
/// The batch enters the cache (states
/// already cached keep their entries) and becomes the generation buffer,
/// which holds the last batch only; the generation offset is one past the
/// highest state generated. States can be read in any order; a state the
/// generator says does not exist reads as absent.
///
/// After each read, once the cache holds more than
/// `memory_checkpoint_threshold` bytes, the states more than
/// `checkpoint_interval` below the generation offset leave the cache: they
/// are appended to the checkpoint file when checkpointing is enabled, and
/// stored to the memory provider when there is one. Then states chosen by the
/// [`CacheConfig`]'s eviction policy are evicted down to its limits. Neither
/// removes the state just read. A state that left the cache is read again
/// from the generation buffer, the memory provider or a new batch.
///
/// Prefetching, packed arcs, the memory provider and checkpoints work as for
/// [`LazyFstImpl`], whose docs give the checkpoint file's format.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::fst::{StreamingLazyFst, StateGenerator, LazyStreamingConfig, CacheConfig, LazyState};
///
/// // Example state generator for infinite counting automaton
/// #[derive(Debug)]
/// struct CountingGenerator;
///
/// impl StateGenerator<TropicalWeight> for CountingGenerator {
///     fn generate_batch(&self, start_state: StateId, batch_size: usize) -> Vec<(StateId, LazyState<TropicalWeight>)> {
///         (start_state..start_state + batch_size as u32)
///             .take_while(|&state| state <= 1000000)
///             .map(|state| {
///                 let arcs = if state < 1000000 {
///                     vec![Arc::new(1, 1, TropicalWeight::one(), state + 1)]
///                 } else {
///                     vec![]
///                 };
///                 let final_weight = if state == 1000000 { Some(TropicalWeight::one()) } else { None };
///                 (state, LazyState { arcs, final_weight })
///             })
///             .collect()
///     }
///
///     fn has_more_states(&self, state: StateId) -> bool {
///         state <= 1000000
///     }
///
///     fn estimated_size(&self) -> Option<usize> {
///         Some(1000001) // Finite but very large
///     }
///
///     fn reset(&self) {
///         // Reset generator state if needed
///     }
/// }
///
/// let generator = CountingGenerator;
/// let streaming_config = LazyStreamingConfig {
///     stream_buffer_size: 1000,
///     checkpoint_interval: 10000,
///     memory_checkpoint_threshold: 50_000_000, // 50MB
/// };
/// let cache_config = CacheConfig::default();
///
/// let streaming_fst = StreamingLazyFst::new(generator, streaming_config, cache_config);
/// ```
#[derive(Debug)]
pub struct StreamingLazyFst<W: Semiring, G: StateGenerator<W>> {
    /// State generator for producing states on demand
    generator: G,
    /// The generated states, with the cache configuration
    cache: StateCache<W>,
    /// Streaming configuration
    streaming_config: LazyStreamingConfig,
    /// One past the highest state generated so far
    generation_offset: RwLock<StateId>,
    /// The batch generated last
    generation_buffer: RwLock<Vec<(StateId, LazyState<W>)>>,
    /// Optional start state
    start_state: Option<StateId>,
    /// FST properties
    properties: FstProperties,
    /// input and output symbol tables
    symbols: [Option<StdArc<crate::utils::SymbolTable>>; 2],
    /// Final weights lent through `Fst::final_weight`
    held: HeldWeights<W>,
}

impl<W: Semiring, G: StateGenerator<W>> StreamingLazyFst<W, G> {
    /// A machine over `generator`, streaming with `streaming_config`, with
    /// the cache configuration `cache_config`.
    pub fn new(
        generator: G,
        streaming_config: LazyStreamingConfig,
        cache_config: CacheConfig,
    ) -> Self {
        Self {
            generator,
            cache: StateCache::new(cache_config),
            streaming_config,
            generation_offset: RwLock::new(0),
            generation_buffer: RwLock::new(Vec::new()),
            start_state: Some(0),
            properties: FstProperties::default(),
            symbols: [None, None],
            held: HeldWeights::new(),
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

    /// Returns the machine with `provider` as its memory provider: each
    /// whole state that leaves the cache is stored to it, and a state not in
    /// the cache is loaded from it, when it holds the state, before it is
    /// computed. Replaces a provider given before.
    pub fn with_memory_provider(mut self, provider: Box<dyn MemoryMappedProvider<W>>) -> Self {
        self.cache.set_provider(Some(provider));
        self
    }

    /// Returns the machine without a memory provider: states that leave the
    /// cache are dropped, and computed again when read.
    pub fn without_memory_provider(mut self) -> Self {
        self.cache.set_provider(None);
        self
    }

    /// Generates the batch that holds `target`: the states from the largest
    /// multiple of `stream_buffer_size` not above it, up to that many. The
    /// batch replaces the generation buffer and enters the cache (states
    /// already cached keep their entries).
    fn generate_batch_holding(&self, target: StateId) -> Option<LazyState<W>> {
        if target == NO_STATE_ID || !self.generator.has_more_states(target) {
            return None;
        }
        let width = self
            .streaming_config
            .stream_buffer_size
            .clamp(1, NO_STATE_ID as usize) as StateId;
        let batch_start = target - target % width;
        let batch_size = width.min(NO_STATE_ID - batch_start) as usize;
        let batch = self.generator.generate_batch(batch_start, batch_size);
        let found = batch
            .iter()
            .find(|(q, _)| *q == target)
            .map(|(_, lazy_state)| lazy_state.clone());
        if let Some(last) = batch.iter().map(|(q, _)| *q).max() {
            let mut offset = self.generation_offset.write().unwrap();
            *offset = (*offset).max(last.saturating_add(1));
        }
        let pack = self.cache.packs();
        for (q, lazy_state) in &batch {
            self.cache.update(*q, |slot| {
                if slot.is_none() {
                    *slot = Some(Stored::complete(lazy_state.clone(), pack));
                }
            });
        }
        *self.generation_buffer.write().unwrap() = batch;
        found
    }

    /// The state from the generation buffer, the memory provider or the
    /// generator, cached.
    fn load_or_generate(&self, state: StateId) -> Option<LazyState<W>> {
        let pack = self.cache.packs();
        let buffered = self
            .generation_buffer
            .read()
            .unwrap()
            .iter()
            .find(|(q, _)| *q == state)
            .map(|(_, lazy_state)| lazy_state.clone());
        if let Some(lazy_state) = buffered.or_else(|| self.cache.load(state)?.state()) {
            self.cache.update(state, |slot| {
                *slot = Some(Stored::complete(lazy_state.clone(), pack))
            });
            return Some(lazy_state);
        }
        self.generate_batch_holding(state)
    }

    /// The state from the cache, or else from the last batch, the memory
    /// provider or a new batch, with its prefetched targets; then applies
    /// the window and the cache limits.
    fn get_or_generate_state(&self, state: StateId) -> Option<LazyState<W>> {
        if let Some(cached) = self.cache.get(state, Stored::state) {
            return Some(cached);
        }
        self.cache.record_miss();
        let lazy_state = self.load_or_generate(state)?;
        self.cache.record_access(state);
        if self.cache.prefetches() {
            // the targets of this state's arcs are the states read next by
            // any traversal that follows arcs
            for a in &lazy_state.arcs {
                let t = a.nextstate;
                if self.cache.peek(t, |_| Some(())).is_none() && self.load_or_generate(t).is_some()
                {
                    self.cache.record_prefetch();
                }
            }
        }
        self.apply_streaming_memory_management(state);
        Some(lazy_state)
    }

    /// Applies the streaming window, then the cache limits. Once the cache
    /// exceeds `memory_checkpoint_threshold` bytes, the states more than
    /// `checkpoint_interval` below the generation offset leave it (written
    /// to the checkpoint file when checkpointing is enabled, and stored to
    /// the memory provider). Then states chosen by the eviction policy are
    /// evicted until the cache is within `max_cached_states` and
    /// `memory_limit`. Neither removes `keep`, the state read.
    fn apply_streaming_memory_management(&self, keep: StateId) {
        if self.cache.memory() > self.streaming_config.memory_checkpoint_threshold {
            let offset = *self.generation_offset.read().unwrap() as usize;
            let cutoff =
                offset.saturating_sub(self.streaming_config.checkpoint_interval) as StateId;
            self.cache.drop_where(|q| q < cutoff && q != keep);
        }
        self.cache
            .evict(&[keep], self.cache.config().max_cached_states);
    }

    /// The cache configuration.
    pub fn cache_config(&self) -> &CacheConfig {
        self.cache.config()
    }

    /// The streaming configuration.
    pub fn streaming_config(&self) -> &LazyStreamingConfig {
        &self.streaming_config
    }

    /// Replaces the cache configuration, then evicts down to its limits.
    pub fn update_cache_config(&mut self, new_config: CacheConfig) {
        let max = new_config.max_cached_states;
        self.cache.set_config(new_config, max);
    }

    /// The cache's size, memory and hit rate, and the states the memory
    /// provider holds.
    pub fn cache_stats(&self) -> CacheStats {
        cache_stats(
            &self.cache,
            self.generator.estimated_size().unwrap_or(usize::MAX),
        )
    }

    /// The counts of the cache's reads (hits, misses, loads from the memory
    /// provider), prefetches and evictions since the machine was made.
    pub fn performance_stats(&self) -> CachePerformanceStats {
        performance_stats(&self.cache)
    }

    /// Writes checkpoints to the file at `path`, in the format the
    /// [`LazyFstImpl`] docs give, creating it when it does not exist; an
    /// existing checkpoint file is kept, so that
    /// [`restore_checkpoint`](Self::restore_checkpoint) can read it.
    ///
    /// # Errors
    ///
    /// [`Error::Io`](crate::Error::Io) when the file cannot be opened or
    /// created, and [`Error::Serialization`](crate::Error::Serialization)
    /// when it exists and is not a checkpoint file of this format.
    #[cfg(feature = "serde")]
    pub fn enable_checkpointing(&mut self, path: impl AsRef<std::path::Path>) -> Result<()>
    where
        W: serde::Serialize + serde::de::DeserializeOwned,
    {
        self.cache.enable_checkpointing(path.as_ref())
    }

    /// The checkpoint file, when checkpointing is enabled.
    pub fn checkpoint_path(&self) -> Option<&std::path::Path> {
        self.cache.checkpoint_path()
    }

    /// Appends every cached state to the checkpoint file, stores the whole
    /// ones to the memory provider and flushes it, then empties the cache;
    /// returns the number of states written.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when
    /// checkpointing is not enabled with `enable_checkpointing` (requires
    /// `serde`); an I/O or provider failure, including the first failure of work done during
    /// reads (storing an evicted state, an automatic checkpoint) since the
    /// last one reported. The cache is left as it was on a failure before
    /// the write.
    pub fn checkpoint(&self) -> Result<usize> {
        self.cache.checkpoint()
    }

    /// Reads the checkpoint file back into the cache, a later record of a
    /// state superseding an earlier one, then evicts down to the cache's
    /// limits; returns the number of states read. The states restored are
    /// read without being computed.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when
    /// checkpointing is not enabled, [`Error::Io`](crate::Error::Io) when
    /// the file cannot be read, and
    /// [`Error::Serialization`](crate::Error::Serialization) when a record
    /// is cut short or does not decode.
    pub fn restore_checkpoint(&self) -> Result<usize> {
        self.cache.restore(self.cache.config().max_cached_states)
    }

    /// Flushes the memory provider and the checkpoint file to storage.
    ///
    /// # Errors
    ///
    /// The first failure of work done during reads since the last one
    /// reported (storing an evicted state, writing the states a streaming
    /// window or an automatic checkpoint dropped), then a failure of the
    /// provider's flush or of the file's.
    pub fn flush(&self) -> Result<()> {
        self.cache.flush()
    }

    /// Empties the cache and the generation buffer, sets the generation
    /// offset to 0, and resets the generator.
    pub fn reset_streaming(&self) {
        self.generator.reset();
        *self.generation_offset.write().unwrap() = 0;
        self.generation_buffer.write().unwrap().clear();
        self.cache.clear();
    }

    /// The cache's size and memory, the generation buffer's size, and the
    /// generation offset.
    pub fn streaming_stats(&self) -> StreamingStats {
        StreamingStats {
            cached_states: self.cache.len(),
            buffered_states: self.generation_buffer.read().unwrap().len(),
            generation_offset: *self.generation_offset.read().unwrap(),
            memory_usage: self.cache.memory(),
            estimated_total_states: self.generator.estimated_size(),
        }
    }
}

/// The state of a [`StreamingLazyFst`]'s cache and generation.
#[derive(Debug, Clone)]
pub struct StreamingStats {
    /// The states with an entry in the cache.
    pub cached_states: usize,
    /// The states of the last batch generated.
    pub buffered_states: usize,
    /// One past the highest state generated.
    pub generation_offset: StateId,
    /// The bytes the cache holds, as counted against `memory_limit`.
    pub memory_usage: usize,
    /// The generator's number of states, when known.
    pub estimated_total_states: Option<usize>,
}

impl<W: Semiring, G: StateGenerator<W>> Fst<W> for StreamingLazyFst<W, G> {
    type ArcIter<'a>
        = LazyArcIterator<W>
    where
        Self: 'a;

    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[0].as_ref()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[1].as_ref()
    }

    fn start(&self) -> Option<StateId> {
        self.start_state
    }

    /// Returns the final weight of `state`, generating the state if it is not
    /// cached. The weight is lent from a copy held for as long as the machine
    /// is borrowed, one copy per final state read; the generator must give
    /// each state the same final weight every time.
    fn final_weight(&self, state: StateId) -> Option<&W> {
        let weight = self.get_or_generate_state(state)?.final_weight?;
        Some(self.held.hold(state, 0, || weight))
    }

    fn num_arcs(&self, state: StateId) -> usize {
        self.get_or_generate_state(state)
            .map(|s| s.arcs.len())
            .unwrap_or(0)
    }

    fn num_states(&self) -> usize {
        self.generator.estimated_size().unwrap_or(usize::MAX)
    }

    fn properties(&self) -> FstProperties {
        self.properties
    }

    fn arcs(&self, state: StateId) -> Self::ArcIter<'_> {
        let arcs = self
            .get_or_generate_state(state)
            .map(|s| s.arcs)
            .unwrap_or_default();

        LazyArcIterator { arcs, pos: 0 }
    }
}

/// A cache of the arcs and final weights read from another machine, evicted
/// down to the limits of its [`CacheConfig`].
///
/// Each state's arcs and final weight are cached separately, once read; a
/// read the cache does not answer reads through to the inner machine. After
/// each read, states chosen by the eviction policy are evicted until the
/// cache holds at most `max_cached_states` states and `memory_limit` bytes,
/// never the state just read. With prefetching, reading the arcs of a state
/// through also reads the arcs of their targets. Packed arcs, the memory
/// provider (which receives only the states whose arcs and final weight are
/// both cached) and checkpoints (which hold the parts of each state that
/// were cached) work as for [`LazyFstImpl`], whose docs give the checkpoint
/// file's format.
///
/// Final weights are lent from copies held for as long as the machine is
/// borrowed, one per final state read, so evicting a state does not free
/// them.
///
/// # Examples
///
/// ## Basic Caching Wrapper
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{EvictingCacheFst, CacheConfig, EvictionPolicy};
///
/// // Create an expensive FST (e.g., lazy composition result)
/// let expensive_fst = VectorFst::<TropicalWeight>::new();
///
/// // Wrap with caching layer
/// let cache_config = CacheConfig {
///     max_cached_states: 1000,
///     memory_limit: Some(10_000_000), // 10MB
///     eviction_policy: EvictionPolicy::LRU,
///     ..Default::default()
/// };
///
/// let cached_fst = EvictingCacheFst::new(expensive_fst, cache_config);
///
/// // Use like any FST - caching happens transparently
/// for arc in cached_fst.arcs(0) {
///     println!("Arc: {:?}", arc);
/// }
/// ```
///
/// ## Memory-Bounded Cache
/// ```
/// use arcweight::prelude::*;
/// use arcweight::fst::{EvictingCacheFst, CacheConfig, EvictionPolicy};
///
/// let expensive_fst = VectorFst::<TropicalWeight>::new();
///
/// let config = CacheConfig {
///     max_cached_states: usize::MAX, // No count limit
///     memory_limit: Some(50_000_000), // 50MB limit
///     eviction_policy: EvictionPolicy::LRU,
///     enable_prefetching: true, // read the arcs of targets along
///     ..Default::default()
/// };
///
/// let cached_fst = EvictingCacheFst::new(expensive_fst, config);
/// ```
pub struct EvictingCacheFst<F: Fst<W>, W: Semiring> {
    /// Inner FST implementation being wrapped
    inner: F,
    /// The cached part of each state read: its arcs, its final weight, or both
    cache: StateCache<W>,
    /// Final weights lent through `Fst::final_weight`
    held: HeldWeights<W>,
}

impl<F: Fst<W>, W: Semiring> std::fmt::Debug for EvictingCacheFst<F, W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvictingCacheFst")
            .field("inner", &self.inner)
            .field("cache", &self.cache)
            .finish_non_exhaustive()
    }
}

/// The counts of a lazy machine's cache since the machine was made.
#[derive(Debug, Clone, Default)]
pub struct CachePerformanceStats {
    /// Reads: hits and misses.
    pub total_accesses: u64,
    /// Reads the cache answered.
    pub cache_hits: u64,
    /// Reads the cache did not answer (those the memory provider answered
    /// included).
    pub cache_misses: u64,
    /// States evicted down to the cache's limits.
    pub evictions: u64,
    /// States computed ahead of their read by prefetching.
    pub prefetches: u64,
    /// States loaded from the memory provider.
    pub provider_loads: u64,
}

impl<F: Fst<W>, W: Semiring> EvictingCacheFst<F, W> {
    /// A cache over `inner` with the cache configuration `cache_config`.
    pub fn new(inner: F, cache_config: CacheConfig) -> Self {
        Self {
            inner,
            cache: StateCache::new(cache_config),
            held: HeldWeights::new(),
        }
    }

    /// A cache over `inner` with the default cache configuration.
    pub fn with_default_config(inner: F) -> Self {
        Self::new(inner, CacheConfig::default())
    }

    /// Returns the machine with `provider` as its memory provider: each
    /// whole state that leaves the cache is stored to it, and a state not in
    /// the cache is loaded from it, when it holds the state, before it is
    /// computed. Replaces a provider given before.
    pub fn with_memory_provider(mut self, provider: Box<dyn MemoryMappedProvider<W>>) -> Self {
        self.cache.set_provider(Some(provider));
        self
    }

    /// Returns the machine without a memory provider: states that leave the
    /// cache are dropped, and computed again when read.
    pub fn without_memory_provider(mut self) -> Self {
        self.cache.set_provider(None);
        self
    }

    /// Caches the arcs of `state` read from the inner machine.
    fn store_arcs(&self, state: StateId, arcs: Vec<Arc<W>>) {
        let stored = StoredArcs::new(arcs, self.cache.packs());
        self.cache.update(state, |slot| {
            slot.get_or_insert(Stored {
                arcs: None,
                final_weight: None,
            })
            .arcs = Some(stored);
        });
    }

    /// Reads a part of `state` (`get`) from the cache, or else from the
    /// memory provider (the whole state), or else from the inner machine
    /// (`compute`, then `store`); then evicts down to the limits, never
    /// `state`.
    fn read<R: Clone>(
        &self,
        state: StateId,
        get: impl Fn(&Stored<W>) -> Option<R>,
        compute: impl FnOnce() -> R,
        store: impl FnOnce(&Self, R),
    ) -> R {
        if let Some(r) = self.cache.get(state, &get) {
            return r;
        }
        self.cache.record_miss();
        let r = match self.cache.load(state) {
            Some(entry) => {
                let r = get(&entry).expect("a loaded entry is complete");
                self.cache.update(state, |slot| *slot = Some(entry));
                r
            }
            None => {
                let r = compute();
                store(self, r.clone());
                r
            }
        };
        self.cache.record_access(state);
        r
    }

    /// The arcs of `state`, from the cache or else read through, with the
    /// targets' arcs when prefetching; then evicts, never `state`.
    fn get_cached_arcs(&self, state: StateId) -> Vec<Arc<W>> {
        let mut computed = false;
        let arcs = self.read(
            state,
            |e| e.arcs.as_ref().map(StoredArcs::arcs),
            || {
                computed = true;
                self.inner.arcs(state).collect()
            },
            |this, arcs: Vec<Arc<W>>| this.store_arcs(state, arcs),
        );
        if computed && self.cache.prefetches() {
            // the targets of this state's arcs are the states read next by
            // any traversal that follows arcs
            for a in &arcs {
                let t = a.nextstate;
                if self
                    .cache
                    .peek(t, |e| e.arcs.as_ref().map(|_| ()))
                    .is_none()
                {
                    self.store_arcs(t, self.inner.arcs(t).collect());
                    self.cache.record_prefetch();
                }
            }
        }
        self.cache
            .evict(&[state], self.cache.config().max_cached_states);
        arcs
    }

    /// The final weight of `state`, from the cache or else read through;
    /// then evicts, never `state`.
    fn get_cached_final_weight(&self, state: StateId) -> Option<W> {
        let weight = self.read(
            state,
            |e| e.final_weight.clone(),
            || self.inner.final_weight(state).cloned(),
            |this, w| {
                this.cache.update(state, |slot| {
                    slot.get_or_insert(Stored {
                        arcs: None,
                        final_weight: None,
                    })
                    .final_weight = Some(w);
                });
            },
        );
        self.cache
            .evict(&[state], self.cache.config().max_cached_states);
        weight
    }

    /// The cache's size, memory and hit rate, and the states the memory
    /// provider holds.
    pub fn cache_stats(&self) -> CacheStats {
        cache_stats(&self.cache, self.inner.num_states())
    }

    /// Empties the cache; the counts of
    /// [`performance_stats`](Self::performance_stats) stay.
    pub fn clear_cache(&self) {
        self.cache.clear();
    }

    /// The cache configuration.
    pub fn cache_config(&self) -> &CacheConfig {
        self.cache.config()
    }

    /// Replaces the cache configuration, then evicts down to its limits.
    pub fn update_cache_config(&mut self, new_config: CacheConfig) {
        let max = new_config.max_cached_states;
        self.cache.set_config(new_config, max);
    }

    /// Writes checkpoints to the file at `path`, in the format the
    /// [`LazyFstImpl`] docs give, creating it when it does not exist; an
    /// existing checkpoint file is kept, so that
    /// [`restore_checkpoint`](Self::restore_checkpoint) can read it.
    ///
    /// # Errors
    ///
    /// [`Error::Io`](crate::Error::Io) when the file cannot be opened or
    /// created, and [`Error::Serialization`](crate::Error::Serialization)
    /// when it exists and is not a checkpoint file of this format.
    #[cfg(feature = "serde")]
    pub fn enable_checkpointing(&mut self, path: impl AsRef<std::path::Path>) -> Result<()>
    where
        W: serde::Serialize + serde::de::DeserializeOwned,
    {
        self.cache.enable_checkpointing(path.as_ref())
    }

    /// The checkpoint file, when checkpointing is enabled.
    pub fn checkpoint_path(&self) -> Option<&std::path::Path> {
        self.cache.checkpoint_path()
    }

    /// Appends every cached state to the checkpoint file, stores the whole
    /// ones to the memory provider and flushes it, then empties the cache;
    /// returns the number of states written.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when
    /// checkpointing is not enabled with `enable_checkpointing` (requires
    /// `serde`); an I/O or provider failure, including the first failure of work done during
    /// reads (storing an evicted state, an automatic checkpoint) since the
    /// last one reported. The cache is left as it was on a failure before
    /// the write.
    pub fn checkpoint(&self) -> Result<usize> {
        self.cache.checkpoint()
    }

    /// Reads the checkpoint file back into the cache, a later record of a
    /// state superseding an earlier one, then evicts down to the cache's
    /// limits; returns the number of states read. The states restored are
    /// read without being computed.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`](crate::Error::InvalidOperation) when
    /// checkpointing is not enabled, [`Error::Io`](crate::Error::Io) when
    /// the file cannot be read, and
    /// [`Error::Serialization`](crate::Error::Serialization) when a record
    /// is cut short or does not decode.
    pub fn restore_checkpoint(&self) -> Result<usize> {
        self.cache.restore(self.cache.config().max_cached_states)
    }

    /// Flushes the memory provider and the checkpoint file to storage.
    ///
    /// # Errors
    ///
    /// The first failure of work done during reads since the last one
    /// reported (storing an evicted state, writing the states a streaming
    /// window or an automatic checkpoint dropped), then a failure of the
    /// provider's flush or of the file's.
    pub fn flush(&self) -> Result<()> {
        self.cache.flush()
    }

    /// The machine the cache reads through to.
    pub fn inner(&self) -> &F {
        &self.inner
    }

    /// The counts of the cache's reads (hits, misses, loads from the memory
    /// provider), prefetches and evictions since the machine was made.
    pub fn performance_stats(&self) -> CachePerformanceStats {
        performance_stats(&self.cache)
    }
}

/// Arc iterator for EvictingCacheFst with owned arc data and ArcIterator implementation
#[derive(Debug)]
pub struct EvictingCacheArcIterator<W: Semiring> {
    /// Owned vector of arcs for this state
    arcs: Vec<Arc<W>>,
    /// Current iteration position
    pos: usize,
}

impl<W: Semiring> Iterator for EvictingCacheArcIterator<W> {
    type Item = Arc<W>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos < self.arcs.len() {
            let arc = self.arcs[self.pos].clone();
            self.pos += 1;
            Some(arc)
        } else {
            None
        }
    }
}

impl<W: Semiring> ArcIterator<W> for EvictingCacheArcIterator<W> {
    fn reset(&mut self) {
        self.pos = 0;
    }
}

impl<F: Fst<W>, W: Semiring> Fst<W> for EvictingCacheFst<F, W> {
    type ArcIter<'a>
        = EvictingCacheArcIterator<W>
    where
        Self: 'a;

    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.inner.input_symbols()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.inner.output_symbols()
    }

    fn start(&self) -> Option<StateId> {
        self.inner.start()
    }

    /// Returns the final weight of `state` from the cache, reading it from
    /// the inner machine on a miss. The weight is lent from a copy held for
    /// as long as the machine is borrowed (evicting the state does not free
    /// it), one copy per final state read.
    fn final_weight(&self, state: StateId) -> Option<&W> {
        let weight = self.get_cached_final_weight(state)?;
        Some(self.held.hold(state, 0, || weight))
    }

    fn num_arcs(&self, state: StateId) -> usize {
        self.get_cached_arcs(state).len()
    }

    fn num_states(&self) -> usize {
        self.inner.num_states()
    }

    fn properties(&self) -> FstProperties {
        self.inner.properties()
    }

    fn arcs(&self, state: StateId) -> Self::ArcIter<'_> {
        let arcs = self.get_cached_arcs(state);
        EvictingCacheArcIterator { arcs, pos: 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;
    use num_traits::One;

    #[test]
    fn test_lazy_fst_creation() {
        // LazyFst is more of an abstract concept, but we can test
        // that types implementing Fst work correctly

        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(0.5), s1));

        // Verify basic FST operations work
        assert_eq!(fst.num_states(), 2);
        assert_eq!(fst.start(), Some(s0));
        assert!(fst.is_final(s1));
    }

    #[test]
    fn test_lazy_fst_impl_new() {
        let compute_fn = |state: StateId| -> Option<LazyState<TropicalWeight>> {
            if state > 100 {
                return None;
            }

            let arcs = if state == 0 {
                vec![Arc::new(1, 1, TropicalWeight::one(), 1)]
            } else {
                vec![]
            };

            let final_weight = if state == 1 {
                Some(TropicalWeight::one())
            } else {
                None
            };

            Some(LazyState { arcs, final_weight })
        };

        let lazy_fst = LazyFstImpl::new(compute_fn, 101);

        assert_eq!(lazy_fst.start(), Some(0));
        assert_eq!(lazy_fst.num_states(), 101);
        assert_eq!(lazy_fst.num_arcs(0), 1);
        assert_eq!(lazy_fst.num_arcs(1), 0);

        // Test that final_weight_ref works
        assert!(lazy_fst.final_weight_ref(1).is_some());
        assert!(lazy_fst.final_weight_ref(0).is_none());
    }

    #[test]
    fn test_evicting_cache_fst_wrapper() {
        // Create a simple FST to wrap
        let mut inner_fst = VectorFst::<TropicalWeight>::new();
        let s0 = inner_fst.add_state();
        let s1 = inner_fst.add_state();
        let s2 = inner_fst.add_state();

        inner_fst.set_start(s0);
        inner_fst.set_final(s2, TropicalWeight::one());
        inner_fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(0.5), s1));
        inner_fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s2));

        // Wrap with EvictingCacheFst
        let config = CacheConfig {
            max_cached_states: 10,
            memory_limit: Some(1024),
            eviction_policy: EvictionPolicy::LRU,
            ..Default::default()
        };

        let cached_fst = EvictingCacheFst::new(inner_fst, config);

        // Test basic operations
        assert_eq!(cached_fst.start(), Some(s0));
        assert_eq!(cached_fst.num_states(), 3);
        assert_eq!(cached_fst.num_arcs(s0), 1);
        assert_eq!(cached_fst.num_arcs(s1), 1);
        assert_eq!(cached_fst.num_arcs(s2), 0);

        // Test caching by accessing the same state multiple times
        let arcs1: Vec<_> = cached_fst.arcs(s0).collect();
        let arcs2: Vec<_> = cached_fst.arcs(s0).collect();
        assert_eq!(arcs1.len(), arcs2.len());
        assert_eq!(arcs1[0].ilabel, arcs2[0].ilabel);

        // Test cache statistics
        let stats = cached_fst.cache_stats();
        assert!(stats.cached_states > 0);
        assert!(stats.hit_rate >= 0.0 && stats.hit_rate <= 1.0);
    }

    #[test]
    fn test_cache_eviction_policies() {
        // Create a simple FST
        let mut inner_fst = VectorFst::<TropicalWeight>::new();
        for i in 0..10 {
            let state = inner_fst.add_state();
            if i == 0 {
                inner_fst.set_start(state);
            }
            if i < 9 {
                inner_fst.add_arc(state, Arc::new(1, 1, TropicalWeight::one(), state + 1));
            } else {
                inner_fst.set_final(state, TropicalWeight::one());
            }
        }

        // Test LRU eviction
        let config = CacheConfig {
            max_cached_states: 3, // Force eviction
            eviction_policy: EvictionPolicy::LRU,
            ..Default::default()
        };

        let cached_fst = EvictingCacheFst::new(inner_fst, config);

        // Access states to fill cache beyond limit
        for i in 0..5 {
            let _arcs: Vec<_> = cached_fst.arcs(i).collect();
        }

        let stats = cached_fst.cache_stats();
        assert!(stats.cached_states <= 3); // Should have evicted some states
        assert!(stats.hit_rate >= 0.0);
    }

    #[test]
    fn test_cache_config() {
        let config = CacheConfig::default();
        assert_eq!(config.max_cached_states, 10000);
        assert_eq!(config.eviction_policy, EvictionPolicy::LRU);
        assert!(!config.enable_prefetching);
        assert!(!config.enable_state_compression);

        let custom_config = CacheConfig {
            max_cached_states: 1000,
            memory_limit: Some(5_000_000),
            eviction_policy: EvictionPolicy::Random,
            enable_prefetching: true,
            enable_state_compression: true,
        };

        assert_eq!(custom_config.max_cached_states, 1000);
        assert_eq!(custom_config.memory_limit, Some(5_000_000));
        assert_eq!(custom_config.eviction_policy, EvictionPolicy::Random);
        assert!(custom_config.enable_prefetching);
        assert!(custom_config.enable_state_compression);
    }

    #[test]
    fn test_eviction_policy_enum() {
        assert_eq!(EvictionPolicy::LRU, EvictionPolicy::LRU);
        assert_ne!(EvictionPolicy::LRU, EvictionPolicy::LFU);
        assert_ne!(EvictionPolicy::Random, EvictionPolicy::None);
    }

    #[test]
    fn test_streaming_config() {
        let config = LazyStreamingConfig::default();
        assert_eq!(config.stream_buffer_size, 1000);
        assert_eq!(config.checkpoint_interval, 10000);
        assert_eq!(config.memory_checkpoint_threshold, 100_000_000);

        let custom_config = LazyStreamingConfig {
            stream_buffer_size: 500,
            checkpoint_interval: 5000,
            memory_checkpoint_threshold: 50_000_000,
        };

        assert_eq!(custom_config.stream_buffer_size, 500);
        assert_eq!(custom_config.checkpoint_interval, 5000);
        assert_eq!(custom_config.memory_checkpoint_threshold, 50_000_000);
    }

    // Simple test generator for streaming tests
    #[derive(Debug)]
    struct TestGenerator {
        max_state: StateId,
    }

    impl TestGenerator {
        fn new(max_state: StateId) -> Self {
            Self { max_state }
        }
    }

    impl StateGenerator<TropicalWeight> for TestGenerator {
        fn generate_batch(
            &self,
            start_state: StateId,
            batch_size: usize,
        ) -> Vec<(StateId, LazyState<TropicalWeight>)> {
            (start_state..std::cmp::min(start_state + batch_size as StateId, self.max_state + 1))
                .map(|state| {
                    let arcs = if state < self.max_state {
                        vec![Arc::new(1, 1, TropicalWeight::one(), state + 1)]
                    } else {
                        vec![]
                    };
                    let final_weight = if state == self.max_state {
                        Some(TropicalWeight::one())
                    } else {
                        None
                    };
                    (state, LazyState { arcs, final_weight })
                })
                .collect()
        }

        fn has_more_states(&self, state: StateId) -> bool {
            state <= self.max_state
        }

        fn estimated_size(&self) -> Option<usize> {
            Some((self.max_state + 1) as usize)
        }

        fn reset(&self) {
            // Nothing to reset for this simple generator
        }
    }

    #[test]
    fn test_streaming_lazy_fst() {
        let generator = TestGenerator::new(10);
        let streaming_config = LazyStreamingConfig {
            stream_buffer_size: 5,
            checkpoint_interval: 8,
            memory_checkpoint_threshold: 1000,
        };
        let cache_config = CacheConfig {
            enable_state_compression: true,
            ..CacheConfig::default()
        };

        let streaming_fst = StreamingLazyFst::new(generator, streaming_config, cache_config);

        // Test basic operations
        assert_eq!(streaming_fst.start(), Some(0));
        assert_eq!(streaming_fst.num_states(), 11);
        assert_eq!(streaming_fst.num_arcs(0), 1);
        assert_eq!(streaming_fst.num_arcs(10), 0);

        // Test arc iteration
        let arcs: Vec<_> = streaming_fst.arcs(0).collect();
        assert_eq!(arcs.len(), 1);
        assert_eq!(arcs[0].ilabel, 1);
        assert_eq!(arcs[0].nextstate, 1);

        // Test streaming stats
        let stats = streaming_fst.streaming_stats();
        assert!(stats.cached_states > 0);
        assert_eq!(stats.estimated_total_states, Some(11));
    }

    #[test]
    fn test_state_generator_trait() {
        let generator = TestGenerator::new(5);

        assert!(generator.has_more_states(3));
        assert!(generator.has_more_states(5));
        assert!(!generator.has_more_states(6));

        assert_eq!(generator.estimated_size(), Some(6));

        let batch = generator.generate_batch(0, 3);
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0].0, 0);
        assert_eq!(batch[1].0, 1);
        assert_eq!(batch[2].0, 2);

        // Test final state
        let final_batch = generator.generate_batch(5, 2);
        assert_eq!(final_batch.len(), 1);
        assert_eq!(final_batch[0].0, 5);
        assert!(final_batch[0].1.final_weight.is_some());
    }

    #[test]
    fn test_lazy_fst_streaming_methods() {
        let compute_fn = |state: StateId| -> Option<LazyState<TropicalWeight>> {
            if state > 100 {
                return None;
            }

            let arcs = if state == 0 {
                vec![Arc::new(1, 1, TropicalWeight::one(), 1)]
            } else {
                vec![]
            };

            let final_weight = if state == 1 {
                Some(TropicalWeight::one())
            } else {
                None
            };

            Some(LazyState { arcs, final_weight })
        };

        let mut lazy_fst = LazyFstImpl::new(compute_fn, 101);

        // Test streaming configuration
        let streaming_config = LazyStreamingConfig {
            stream_buffer_size: 50,
            checkpoint_interval: 100,
            memory_checkpoint_threshold: 1_000_000,
        };

        lazy_fst.enable_streaming(streaming_config);
        assert_eq!(
            lazy_fst.streaming_config().map(|s| s.stream_buffer_size),
            Some(50)
        );

        // Test memory usage estimation
        let _memory_usage = lazy_fst.estimated_memory_usage();

        // a checkpoint needs a checkpoint file
        assert!(!lazy_fst.needs_checkpoint()); // Should not need checkpoint initially
        assert!(matches!(
            lazy_fst.checkpoint(),
            Err(crate::Error::InvalidOperation(_))
        ));
        lazy_fst.disable_streaming();
        assert!(lazy_fst.streaming_config().is_none());
    }

    /// Computation counts, one per state.
    type Counts = StdArc<Vec<std::sync::atomic::AtomicUsize>>;

    /// Counts the computations of each state, to see which states a
    /// two-state cache kept.
    fn counted(
        policy: EvictionPolicy,
    ) -> (
        LazyFstImpl<
            TropicalWeight,
            impl Fn(StateId) -> Option<LazyState<TropicalWeight>> + Send + Sync,
        >,
        Counts,
    ) {
        let counts = StdArc::new(
            (0..4)
                .map(|_| std::sync::atomic::AtomicUsize::new(0))
                .collect::<Vec<_>>(),
        );
        let c = StdArc::clone(&counts);
        let config = CacheConfig {
            max_cached_states: 2,
            memory_limit: None,
            eviction_policy: policy,
            ..CacheConfig::default()
        };
        let f = LazyFstImpl::new_with_config(
            move |q: StateId| {
                c[q as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some(LazyState {
                    arcs: vec![],
                    final_weight: None,
                })
            },
            4,
            config,
        );
        (f, counts)
    }

    fn computed(counts: &[std::sync::atomic::AtomicUsize], q: usize) -> usize {
        counts[q].load(std::sync::atomic::Ordering::Relaxed)
    }

    #[test]
    fn lru_evicts_the_least_recently_used_state() {
        let (f, counts) = counted(EvictionPolicy::LRU);
        for q in [0, 1, 0, 2] {
            f.num_arcs(q);
        }
        // 1 was used least recently, so 2 replaced it; 0 and 2 stay cached
        f.num_arcs(0);
        f.num_arcs(2);
        assert_eq!((computed(&counts, 0), computed(&counts, 2)), (1, 1));
        f.num_arcs(1);
        assert_eq!(computed(&counts, 1), 2);
    }

    #[test]
    fn lfu_evicts_the_least_frequently_used_state() {
        let (f, counts) = counted(EvictionPolicy::LFU);
        for q in [1, 0, 0, 0, 2] {
            f.num_arcs(q);
        }
        // 1 was used once and 0 three times, so 2 replaced 1, although 0
        // was used before 1 last
        f.num_arcs(0);
        assert_eq!(computed(&counts, 0), 1);
        f.num_arcs(1);
        assert_eq!(computed(&counts, 1), 2);
    }

    #[test]
    fn eviction_keeps_the_cache_within_its_limit() {
        for policy in [
            EvictionPolicy::LRU,
            EvictionPolicy::LFU,
            EvictionPolicy::Random,
        ] {
            let (f, counts) = counted(policy.clone());
            for q in 0..4 {
                f.num_arcs(q);
                assert!(f.cache_stats().cached_states <= 2, "{policy:?}");
                // the state just computed is never the one evicted
                let before = computed(&counts, q as usize);
                f.num_arcs(q);
                assert_eq!(computed(&counts, q as usize), before, "{policy:?}");
            }
        }
        let (f, counts) = counted(EvictionPolicy::None);
        for q in 0..4 {
            f.num_arcs(q);
        }
        assert_eq!(f.cache_stats().cached_states, 4);
        f.num_arcs(0);
        assert_eq!(computed(&counts, 0), 1);
    }

    fn evicting(
        n: usize,
        max_cached_states: usize,
        policy: EvictionPolicy,
    ) -> EvictingCacheFst<crate::fst::counted::Counted<TropicalWeight>, TropicalWeight> {
        use crate::fst::counted::{Counted, chain};
        let config = CacheConfig {
            max_cached_states,
            memory_limit: None,
            eviction_policy: policy,
            ..CacheConfig::default()
        };
        EvictingCacheFst::new(Counted::new(chain(n)), config)
    }

    /// The evicting cache keeps final weights as it keeps arcs: a state's
    /// final weight is read from the inner machine once while the state
    /// stays cached, and the reads count as hits and misses.
    #[test]
    fn evicting_cache_keeps_final_weights() {
        let f = evicting(3, 10, EvictionPolicy::LRU);
        for _ in 0..3 {
            for q in 0..3 {
                assert_eq!(f.final_weight(q), Some(&TropicalWeight::new(q as f32)));
            }
        }
        for q in 0..3 {
            assert_eq!(f.inner().final_reads(q), 1, "state {q}");
        }
        let stats = f.performance_stats();
        assert_eq!((stats.cache_hits, stats.cache_misses), (6, 3));
        assert_eq!(f.cache_stats().cached_final_weights, 3);
        // a state cached for its final weight and then for its arcs is one
        // entry
        f.arcs(0).count();
        assert_eq!(f.cache_stats().cached_states, 3);
        f.clear_cache();
        f.final_weight(0);
        assert_eq!(f.inner().final_reads(0), 2);
    }

    /// Lowering the limits evicts down to them, and a read evicts as many
    /// states as it takes to get within the memory limit.
    #[test]
    fn evicting_cache_evicts_down_to_its_limits() {
        for policy in [
            EvictionPolicy::LRU,
            EvictionPolicy::LFU,
            EvictionPolicy::Random,
        ] {
            let mut f = evicting(12, 10, policy.clone());
            for q in 0..10 {
                f.arcs(q).count();
            }
            assert_eq!(f.cache_stats().cached_states, 10, "{policy:?}");
            f.update_cache_config(CacheConfig {
                max_cached_states: 3,
                memory_limit: None,
                eviction_policy: policy.clone(),
                ..CacheConfig::default()
            });
            assert_eq!(f.cache_stats().cached_states, 3, "{policy:?}");
            assert_eq!(f.performance_stats().evictions, 7, "{policy:?}");
            // a memory limit of one entry: every read leaves one state
            let one = f.cache_stats().memory_usage / 3;
            f.update_cache_config(CacheConfig {
                max_cached_states: usize::MAX,
                memory_limit: Some(one),
                eviction_policy: policy.clone(),
                ..CacheConfig::default()
            });
            assert_eq!(f.cache_stats().cached_states, 1, "{policy:?}");
            f.arcs(11).count();
            assert_eq!(f.cache_stats().cached_states, 1, "{policy:?}");
        }
    }

    /// The state just read stays cached whatever the policy: with one cached
    /// state, the least frequently used state is the one just read, yet a
    /// second read of it is a hit.
    #[test]
    fn evicting_cache_keeps_the_state_just_read() {
        for policy in [
            EvictionPolicy::LRU,
            EvictionPolicy::LFU,
            EvictionPolicy::Random,
        ] {
            let f = evicting(3, 1, policy.clone());
            for _ in 0..3 {
                f.arcs(0).count();
            }
            f.arcs(1).count();
            f.arcs(1).count();
            assert_eq!(f.inner().arc_reads(1), 1, "{policy:?}");
            assert_eq!(f.inner().arc_reads(0), 1, "{policy:?}");
        }
    }

    use std::collections::HashMap;

    /// A chain of `n` states as a generator, counting the batches it
    /// generates: state `q` has an arc to `q + 1` and final weight `q`.
    #[derive(Debug)]
    struct ChainBatches {
        n: StateId,
        batches: std::sync::atomic::AtomicUsize,
    }

    impl ChainBatches {
        fn new(n: StateId) -> Self {
            Self {
                n,
                batches: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn batches(&self) -> usize {
            self.batches.load(Relaxed)
        }
    }

    /// State `q` of a chain of `n` states.
    fn chain_state(n: StateId, q: StateId) -> LazyState<TropicalWeight> {
        let arcs = if q + 1 < n {
            vec![Arc::new(1, 1, TropicalWeight::one(), q + 1)]
        } else {
            vec![]
        };
        LazyState {
            arcs,
            final_weight: Some(TropicalWeight::new(q as f32)),
        }
    }

    impl StateGenerator<TropicalWeight> for ChainBatches {
        fn generate_batch(
            &self,
            start_state: StateId,
            batch_size: usize,
        ) -> Vec<(StateId, LazyState<TropicalWeight>)> {
            self.batches.fetch_add(1, Relaxed);
            (start_state..self.n.min(start_state + batch_size as StateId))
                .map(|q| (q, chain_state(self.n, q)))
                .collect()
        }

        fn has_more_states(&self, state: StateId) -> bool {
            state < self.n
        }

        fn estimated_size(&self) -> Option<usize> {
            Some(self.n as usize)
        }

        fn reset(&self) {}
    }

    fn streaming(
        n: StateId,
        buffer: usize,
        threshold: usize,
        cache: CacheConfig,
    ) -> StreamingLazyFst<TropicalWeight, ChainBatches> {
        let config = LazyStreamingConfig {
            stream_buffer_size: buffer,
            checkpoint_interval: 4,
            memory_checkpoint_threshold: threshold,
        };
        StreamingLazyFst::new(ChainBatches::new(n), config, cache)
    }

    fn unlimited() -> CacheConfig {
        CacheConfig {
            max_cached_states: usize::MAX,
            memory_limit: None,
            eviction_policy: EvictionPolicy::LRU,
            ..CacheConfig::default()
        }
    }

    /// Every state reads as generated, in any order, also beyond the next
    /// batch, and a state past the end is absent.
    #[test]
    fn streaming_reads_every_state_in_any_order() {
        let f = streaming(20, 4, usize::MAX, unlimited());
        for q in [13, 2, 19, 7, 0, 18] {
            assert_eq!(
                f.final_weight(q),
                Some(&TropicalWeight::new(q as f32)),
                "{q}"
            );
            let arcs: Vec<_> = f.arcs(q).collect();
            assert_eq!(arcs.len(), usize::from(q < 19), "{q}");
        }
        assert_eq!(f.final_weight(20), None);
        assert_eq!(f.num_arcs(25), 0);
    }

    /// The generation buffer holds the last batch only.
    #[test]
    fn streaming_buffers_one_batch() {
        let f = streaming(20, 4, usize::MAX, unlimited());
        for q in 0..20 {
            f.num_arcs(q);
            assert!(f.streaming_stats().buffered_states <= 4, "{q}");
        }
        assert_eq!(f.streaming_stats().generation_offset, 20);
        assert_eq!(f.generator.batches(), 5);
    }

    /// The offset counts states the generator returned, including a short last batch.
    #[test]
    fn streaming_offset_uses_the_last_generated_state() {
        let f = streaming(19, 8, usize::MAX, unlimited());
        assert_eq!(f.final_weight(18), Some(&TropicalWeight::new(18.0)));
        assert_eq!(f.streaming_stats().buffered_states, 3);
        assert_eq!(f.streaming_stats().generation_offset, 19);
    }

    /// A batch can end at the sentinel without wrapping its end.
    #[test]
    fn streaming_reads_the_highest_valid_state_id() {
        let f = streaming(NO_STATE_ID, 8, usize::MAX, unlimited());
        let last = NO_STATE_ID - 1;
        assert_eq!(
            f.final_weight(last),
            Some(&TropicalWeight::new(last as f32))
        );
        assert_eq!(f.streaming_stats().generation_offset, NO_STATE_ID);
        assert_eq!(f.streaming_stats().buffered_states, 7);
        assert_eq!(f.final_weight(NO_STATE_ID), None);
    }

    /// A width or window above the range of state IDs spans all valid states.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn streaming_uses_the_full_width_of_its_configuration() {
        let wide = usize::try_from(u64::from(NO_STATE_ID) + 1).unwrap();
        let f = StreamingLazyFst::new(
            ChainBatches::new(3),
            LazyStreamingConfig {
                stream_buffer_size: wide,
                checkpoint_interval: wide,
                memory_checkpoint_threshold: 0,
            },
            unlimited(),
        );
        assert_eq!(f.final_weight(2), Some(&TropicalWeight::new(2.0)));
        assert_eq!(f.streaming_stats().cached_states, 3);
        assert_eq!(f.streaming_stats().generation_offset, 3);
        assert_eq!(f.generator.batches(), 1);
    }

    /// The cache keeps within `max_cached_states`, and the state just read
    /// stays cached: reading it again generates nothing.
    #[test]
    fn streaming_cache_keeps_within_its_limit() {
        for policy in [
            EvictionPolicy::LRU,
            EvictionPolicy::LFU,
            EvictionPolicy::Random,
        ] {
            let cache = CacheConfig {
                max_cached_states: 3,
                memory_limit: None,
                eviction_policy: policy.clone(),
                ..CacheConfig::default()
            };
            let f = streaming(40, 8, usize::MAX, cache);
            for q in (0..40).rev() {
                assert_eq!(f.final_weight(q), Some(&TropicalWeight::new(q as f32)));
                assert!(f.streaming_stats().cached_states <= 3, "{policy:?} {q}");
                let before = f.generator.batches();
                f.num_arcs(q);
                assert_eq!(before, f.generator.batches(), "{policy:?} {q}");
            }
        }
    }

    /// Once the memory threshold is passed, the states more than
    /// `checkpoint_interval` below the generation offset leave the cache (and
    /// are generated again when read); below the threshold they stay.
    #[test]
    fn streaming_window_drops_states_behind_the_offset() {
        let f = streaming(40, 8, 0, unlimited());
        for q in 0..24 {
            f.num_arcs(q);
        }
        assert_eq!(f.streaming_stats().generation_offset, 24);
        // at most the state read last lies below the window
        let behind = (0..20)
            .filter(|&q| f.cache.peek(q, |_| Some(())).is_some())
            .count();
        assert!(behind <= 1, "{behind}");
        assert_eq!(f.final_weight(1), Some(&TropicalWeight::new(1.0)));
        let g = streaming(40, 8, usize::MAX, unlimited());
        for q in 0..24 {
            g.num_arcs(q);
        }
        assert_eq!(g.streaming_stats().cached_states, 24);
    }

    /// With prefetching, generating a state also generates the batch of a
    /// target outside its own batch, and reading that target is a hit.
    #[test]
    fn streaming_prefetching_generates_the_targets_batch() {
        let cache = CacheConfig {
            enable_prefetching: true,
            ..unlimited()
        };
        let f = streaming(20, 4, usize::MAX, cache);
        f.num_arcs(3);
        assert_eq!(f.generator.batches(), 2);
        assert_eq!(f.performance_stats().prefetches, 1);
        f.num_arcs(4);
        assert_eq!(f.generator.batches(), 2);
        assert_eq!(f.performance_stats().cache_hits, 1);
        let g = streaming(20, 4, usize::MAX, unlimited());
        g.num_arcs(3);
        assert_eq!(g.generator.batches(), 1);
        assert_eq!(g.performance_stats().prefetches, 0);
    }

    /// A chain of `n` states as a computation, counting the computations
    /// of each state.
    #[allow(clippy::type_complexity)]
    fn chain_lazy(
        n: StateId,
        config: CacheConfig,
    ) -> (
        LazyFstImpl<
            TropicalWeight,
            impl Fn(StateId) -> Option<LazyState<TropicalWeight>> + Send + Sync,
        >,
        StdArc<Vec<std::sync::atomic::AtomicUsize>>,
    ) {
        let counts = StdArc::new(
            (0..n)
                .map(|_| std::sync::atomic::AtomicUsize::new(0))
                .collect::<Vec<_>>(),
        );
        let c = counts.clone();
        let f = LazyFstImpl::new_with_config(
            move |q: StateId| {
                let count = c.get(q as usize)?;
                count.fetch_add(1, Relaxed);
                Some(chain_state(n, q))
            },
            n as usize,
            config,
        );
        (f, counts)
    }

    /// The hit rate is the share of reads the cache answered.
    #[test]
    fn lazy_hit_rate_is_tracked() {
        let (f, _) = chain_lazy(5, unlimited());
        assert_eq!(f.cache_stats().hit_rate, 0.0);
        f.num_arcs(0);
        f.num_arcs(1);
        f.num_arcs(0);
        f.final_weight(0);
        let stats = f.performance_stats();
        assert_eq!((stats.cache_hits, stats.cache_misses), (2, 2));
        assert_eq!(f.cache_stats().hit_rate, 0.5);
    }

    /// With prefetching, computing a state also computes the targets of its
    /// arcs, once, and reading a target is a hit.
    #[test]
    fn lazy_prefetching_computes_arc_targets() {
        let config = CacheConfig {
            enable_prefetching: true,
            ..unlimited()
        };
        let (f, counts) = chain_lazy(5, config);
        f.num_arcs(0);
        assert_eq!(computed(&counts, 1), 1);
        assert_eq!(f.performance_stats().prefetches, 1);
        f.num_arcs(1);
        assert_eq!(computed(&counts, 1), 1);
        assert_eq!(f.performance_stats().cache_hits, 1);
        // a hit prefetches nothing
        assert_eq!(computed(&counts, 2), 0);
        let (g, counts) = chain_lazy(5, unlimited());
        g.num_arcs(0);
        assert_eq!(computed(&counts, 1), 0);
    }

    /// A memory provider in memory, counting its loads and stores.
    #[derive(Debug, Default)]
    struct MapProvider {
        states: std::sync::Mutex<HashMap<StateId, LazyState<TropicalWeight>>>,
        loads: std::sync::atomic::AtomicUsize,
        stores: std::sync::atomic::AtomicUsize,
        flushes: std::sync::atomic::AtomicUsize,
    }

    impl MemoryMappedProvider<TropicalWeight> for StdArc<MapProvider> {
        fn load_state(&self, state: StateId) -> Option<LazyState<TropicalWeight>> {
            self.loads.fetch_add(1, Relaxed);
            self.states.lock().unwrap().get(&state).cloned()
        }

        fn store_state(
            &self,
            state: StateId,
            lazy_state: &LazyState<TropicalWeight>,
        ) -> std::result::Result<(), Box<dyn std::error::Error>> {
            self.stores.fetch_add(1, Relaxed);
            self.states
                .lock()
                .unwrap()
                .insert(state, lazy_state.clone());
            Ok(())
        }

        fn contains_state(&self, state: StateId) -> bool {
            self.states.lock().unwrap().contains_key(&state)
        }

        fn state_count(&self) -> usize {
            self.states.lock().unwrap().len()
        }

        fn flush(&self) -> std::result::Result<(), Box<dyn std::error::Error>> {
            self.flushes.fetch_add(1, Relaxed);
            Ok(())
        }
    }

    fn one_state() -> CacheConfig {
        CacheConfig {
            max_cached_states: 1,
            ..unlimited()
        }
    }

    /// With a memory provider, an evicted state is stored to it and read
    /// back from it, not computed again.
    #[test]
    fn lazy_memory_provider_keeps_evicted_states() {
        let provider = StdArc::new(MapProvider::default());
        let (f, counts) = chain_lazy(5, one_state());
        let f = f.with_memory_provider(Box::new(provider.clone()));
        f.num_arcs(0);
        f.num_arcs(1);
        assert_eq!(provider.stores.load(Relaxed), 1);
        assert_eq!(f.cache_stats().provider_states, 1);
        assert_eq!(f.final_weight(0), Some(&TropicalWeight::new(0.0)));
        assert_eq!(computed(&counts, 0), 1);
        assert_eq!(f.performance_stats().provider_loads, 1);
        // without one, the evicted state is computed again
        let f = f.without_memory_provider();
        f.num_arcs(3);
        f.num_arcs(4);
        f.num_arcs(3);
        assert_eq!(computed(&counts, 3), 2);
    }

    /// A state with many arcs takes less memory packed, and reads the same.
    #[test]
    fn compression_packs_cached_arcs() {
        let many = |q: StateId| {
            Some(LazyState {
                arcs: (0..64)
                    .map(|i| Arc::new(i, i + 1, TropicalWeight::new(i as f32), q + i))
                    .collect(),
                final_weight: None,
            })
        };
        let plain = LazyFstImpl::new_with_config(many, 4, unlimited());
        let packed = LazyFstImpl::new_with_config(
            many,
            4,
            CacheConfig {
                enable_state_compression: true,
                ..unlimited()
            },
        );
        for q in 0..4 {
            let a: Vec<_> = plain.arcs(q).collect();
            assert_eq!(a, packed.arcs(q).collect::<Vec<_>>());
            assert_eq!(a, packed.arcs(q).collect::<Vec<_>>(), "cached {q}");
        }
        let (p, k) = (
            plain.cache_stats().memory_usage,
            packed.cache_stats().memory_usage,
        );
        assert!(k * 3 < p * 2, "{k} {p}");
    }

    #[allow(clippy::type_complexity)]
    fn streaming_lazy(
        n: StateId,
        buffer: usize,
        interval: usize,
        threshold: usize,
    ) -> (
        LazyFstImpl<
            TropicalWeight,
            impl Fn(StateId) -> Option<LazyState<TropicalWeight>> + Send + Sync,
        >,
        StdArc<Vec<std::sync::atomic::AtomicUsize>>,
    ) {
        let (mut f, counts) = chain_lazy(n, unlimited());
        f.enable_streaming(LazyStreamingConfig {
            stream_buffer_size: buffer,
            checkpoint_interval: interval,
            memory_checkpoint_threshold: threshold,
        });
        (f, counts)
    }

    /// While streaming, the cache is emptied every `checkpoint_interval`
    /// computed states.
    #[test]
    fn lazy_streaming_checkpoints_every_interval() {
        let (f, _) = streaming_lazy(10, usize::MAX, 3, usize::MAX);
        for (q, cached) in [(0, 1), (1, 2), (2, 0), (3, 1), (4, 2), (5, 0)] {
            f.num_arcs(q);
            assert_eq!(f.cache_stats().cached_states, cached, "{q}");
        }
        // a hit computes nothing
        f.num_arcs(6);
        f.num_arcs(6);
        assert_eq!(f.cache_stats().cached_states, 1);
    }

    /// While streaming, the cache is emptied once it passes
    /// `memory_checkpoint_threshold` bytes.
    #[test]
    fn lazy_streaming_checkpoints_past_the_memory_threshold() {
        let (f, _) = chain_lazy(10, unlimited());
        f.num_arcs(0);
        let one = f.cache_stats().memory_usage;
        let (f, _) = streaming_lazy(10, usize::MAX, usize::MAX, 2 * one);
        f.num_arcs(0);
        f.num_arcs(1);
        assert_eq!(f.cache_stats().cached_states, 2);
        f.num_arcs(2);
        assert_eq!(f.cache_stats().cached_states, 0);
        assert!(!f.needs_checkpoint());
    }

    /// While streaming, the cache holds at most `stream_buffer_size` states;
    /// the cache configuration is unchanged.
    #[test]
    fn lazy_stream_buffer_bounds_the_cache() {
        let (f, _) = streaming_lazy(10, 2, usize::MAX, usize::MAX);
        for q in 0..10 {
            f.num_arcs(q);
            assert!(f.cache_stats().cached_states <= 2, "{q}");
        }
        assert_eq!(f.cache_config().max_cached_states, usize::MAX);
        let (mut f, _) = streaming_lazy(10, 2, usize::MAX, usize::MAX);
        f.disable_streaming();
        for q in 0..10 {
            f.num_arcs(q);
        }
        assert_eq!(f.cache_stats().cached_states, 10);
    }

    #[cfg(feature = "serde")]
    fn checkpoint_path(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "arcweight-checkpoint-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        path
    }

    /// A checkpoint writes the cache to its file and empties the cache; a
    /// restore, also by another machine, reads it back, and the states
    /// restored are not computed again.
    #[cfg(feature = "serde")]
    #[test]
    fn lazy_checkpoint_round_trips() {
        let path = checkpoint_path("lazy");
        let (mut f, _) = chain_lazy(6, unlimited());
        assert!(f.checkpoint().is_err());
        f.enable_checkpointing(&path).unwrap();
        assert_eq!(f.checkpoint_path(), Some(path.as_path()));
        for q in [0, 2, 5] {
            f.num_arcs(q);
        }
        assert_eq!(f.checkpoint().unwrap(), 3);
        assert_eq!(f.cache_stats().cached_states, 0);
        let (mut g, counts) = chain_lazy(6, unlimited());
        g.enable_checkpointing(&path).unwrap();
        assert_eq!(g.restore_checkpoint().unwrap(), 3);
        for q in [0, 2, 5] {
            assert_eq!(g.arcs(q).collect::<Vec<_>>(), chain_state(6, q).arcs, "{q}");
            assert_eq!(g.final_weight(q), Some(&TropicalWeight::new(q as f32)));
            assert_eq!(computed(&counts, q as usize), 0, "{q}");
        }
        // a later checkpoint of a state supersedes the earlier
        g.num_arcs(1);
        assert_eq!(g.checkpoint().unwrap(), 4);
        let (mut h, _) = chain_lazy(6, unlimited());
        h.enable_checkpointing(&path).unwrap();
        assert_eq!(h.restore_checkpoint().unwrap(), 4);
        std::fs::remove_file(&path).unwrap();
    }

    /// A later checkpoint record of a state supersedes an earlier one.
    #[cfg(feature = "serde")]
    #[test]
    fn later_checkpoint_records_supersede() {
        let path = checkpoint_path("supersede");
        for shift in [0.0, 100.0] {
            let mut f = LazyFstImpl::new_with_config(
                move |q: StateId| {
                    Some(LazyState {
                        arcs: vec![],
                        final_weight: Some(TropicalWeight::new(q as f32 + shift)),
                    })
                },
                2,
                unlimited(),
            );
            f.enable_checkpointing(&path).unwrap();
            f.num_arcs(1);
            assert_eq!(f.checkpoint().unwrap(), 1);
        }
        let (mut g, counts) = chain_lazy(2, unlimited());
        g.enable_checkpointing(&path).unwrap();
        assert_eq!(g.restore_checkpoint().unwrap(), 1);
        assert_eq!(g.final_weight(1), Some(&TropicalWeight::new(101.0)));
        assert_eq!(computed(&counts, 1), 0);
        std::fs::remove_file(&path).unwrap();
    }

    /// The parts of states an evicting cache read, and a streaming machine's
    /// states, round-trip through a checkpoint; a file that is not a
    /// checkpoint is refused.
    #[cfg(feature = "serde")]
    #[test]
    fn evicting_and_streaming_checkpoints_round_trip() {
        let path = checkpoint_path("evicting");
        let mut f = EvictingCacheFst::new(
            crate::fst::counted::Counted::new(crate::fst::counted::chain(4)),
            unlimited(),
        );
        f.enable_checkpointing(&path).unwrap();
        f.num_arcs(0);
        f.final_weight(1);
        assert_eq!(f.checkpoint().unwrap(), 2);
        let mut g = EvictingCacheFst::new(
            crate::fst::counted::Counted::new(crate::fst::counted::chain(4)),
            unlimited(),
        );
        g.enable_checkpointing(&path).unwrap();
        assert_eq!(g.restore_checkpoint().unwrap(), 2);
        assert_eq!(g.num_arcs(0), 1);
        assert_eq!(g.final_weight(1), Some(&TropicalWeight::new(1.0)));
        assert_eq!((g.inner().arc_reads(0), g.inner().final_reads(1)), (0, 0));
        // the parts not read before are read from the inner machine
        assert_eq!(g.final_weight(0), Some(&TropicalWeight::new(0.0)));
        assert_eq!(g.inner().final_reads(0), 1);
        std::fs::remove_file(&path).unwrap();

        let path = checkpoint_path("streaming");
        let mut s = streaming(20, 4, usize::MAX, unlimited());
        s.enable_checkpointing(&path).unwrap();
        s.num_arcs(9);
        assert_eq!(s.checkpoint().unwrap(), 4);
        let mut t = streaming(20, 4, usize::MAX, unlimited());
        t.enable_checkpointing(&path).unwrap();
        assert_eq!(t.restore_checkpoint().unwrap(), 4);
        assert_eq!(t.final_weight(10), Some(&TropicalWeight::new(10.0)));
        assert_eq!(t.generator.batches(), 0);
        std::fs::remove_file(&path).unwrap();

        let path = checkpoint_path("not");
        std::fs::write(&path, b"not a checkpoint").unwrap();
        let (mut h, _) = chain_lazy(2, unlimited());
        assert!(matches!(
            h.enable_checkpointing(&path),
            Err(crate::Error::Serialization(_))
        ));
        std::fs::remove_file(&path).unwrap();
    }

    /// An oversized checkpoint record length is reported as a truncation.
    #[cfg(feature = "serde")]
    #[test]
    fn checkpoint_refuses_oversized_record() {
        use std::io::Write;

        let path = checkpoint_path("oversized-record");
        let (mut f, _) = chain_lazy(2, unlimited());
        f.enable_checkpointing(&path).unwrap();
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        file.write_all(&0_u32.to_le_bytes()).unwrap();
        file.write_all(&u64::MAX.to_le_bytes()).unwrap();
        drop(file);

        assert!(matches!(
            f.restore_checkpoint(),
            Err(crate::Error::Serialization(_))
        ));
        std::fs::remove_file(&path).unwrap();
    }

    /// The streaming window writes the states it drops to the checkpoint
    /// file.
    #[cfg(feature = "serde")]
    #[test]
    fn streaming_window_writes_to_the_checkpoint() {
        let path = checkpoint_path("window");
        let mut f = streaming(40, 8, 0, unlimited());
        f.enable_checkpointing(&path).unwrap();
        for q in 0..24 {
            f.num_arcs(q);
        }
        f.flush().unwrap();
        let mut g = streaming(40, 8, usize::MAX, unlimited());
        g.enable_checkpointing(&path).unwrap();
        let restored = g.restore_checkpoint().unwrap();
        assert!(restored >= 19, "{restored}");
        assert_eq!(g.final_weight(3), Some(&TropicalWeight::new(3.0)));
        assert_eq!(g.generator.batches(), 0);
        std::fs::remove_file(&path).unwrap();
    }

    /// With prefetching, reading the arcs of a state from the inner machine
    /// also reads the arcs of its targets, and reading those is a hit.
    #[test]
    fn evicting_prefetching_reads_target_arcs() {
        let config = CacheConfig {
            enable_prefetching: true,
            ..unlimited()
        };
        let f = EvictingCacheFst::new(
            crate::fst::counted::Counted::new(crate::fst::counted::chain(4)),
            config,
        );
        f.num_arcs(0);
        assert_eq!(f.inner().arc_reads(1), 1);
        f.num_arcs(1);
        assert_eq!(f.inner().arc_reads(1), 1);
        assert_eq!(f.performance_stats().prefetches, 1);
    }

    /// With a memory provider, an evicting cache stores whole evicted states
    /// and reads them back instead of the inner machine.
    #[test]
    fn evicting_memory_provider_keeps_evicted_states() {
        let provider = StdArc::new(MapProvider::default());
        let f = EvictingCacheFst::new(
            crate::fst::counted::Counted::new(crate::fst::counted::chain(4)),
            one_state(),
        )
        .with_memory_provider(Box::new(provider.clone()));
        f.num_arcs(0);
        f.final_weight(0);
        f.num_arcs(1);
        assert_eq!(provider.stores.load(Relaxed), 1);
        assert_eq!(f.num_arcs(0), 1);
        assert_eq!(f.inner().arc_reads(0), 1);
        assert_eq!(f.performance_stats().provider_loads, 1);
        // an eviction cannot make a missing cache part look like a
        // computed empty arc list or a computed non-final weight
        f.final_weight(2);
        f.num_arcs(3);
        assert!(!provider.contains_state(2));
        assert_eq!(f.num_arcs(2), 1);
        f.num_arcs(3);
        assert!(!provider.contains_state(2));
        assert_eq!(f.final_weight(2), Some(&TropicalWeight::new(2.0)));
        f.flush().unwrap();
        assert_eq!(provider.flushes.load(Relaxed), 1);
    }
}
