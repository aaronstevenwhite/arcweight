//! The cache of computed states shared by [`LazyFstImpl`](super::LazyFstImpl),
//! [`StreamingLazyFst`](super::StreamingLazyFst) and
//! [`EvictingCacheFst`](super::EvictingCacheFst).
//!
//! A [`StateCache`] holds an entry per state (its arcs and its final weight,
//! each once known), evicts entries chosen by the eviction policy down to the
//! limits of its [`CacheConfig`], counts hits, misses, prefetches and
//! evictions, stores evicted entries to a [`MemoryMappedProvider`] and loads
//! them back, and writes its entries to a checkpoint file and reads them
//! back.
//!
//! # The checkpoint file
//!
//! The file starts with the 8 bytes `AWLAZYCK` and the format number 1 as a
//! little-endian `u32`. Records follow, appended by each checkpoint: a state
//! as a little-endian `u32`, the length of its payload as a little-endian
//! `u64`, and the payload, the crate's binary layout of the pair
//! `(Option<Vec<Arc<W>>>, Option<Option<W>>)` (the state's arcs and its final
//! weight, each `None` when the entry did not hold it). A later record of a
//! state supersedes an earlier one.

use super::lazy_fst::{CacheConfig, EvictionPolicy, LazyState, MemoryMappedProvider};
use crate::arc::Arc;
use crate::fst::StateId;
use crate::semiring::Semiring;
use crate::{Error, Result};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError, RwLock};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The arcs of a state as stored: as they are, or packed, with the labels
/// and targets as variable-length integers (each target as its difference
/// from the previous arc's, zigzag encoded) and the weights in a slice of
/// their own.
#[derive(Debug, Clone)]
pub(crate) enum StoredArcs<W: Semiring> {
    /// The arcs as they are.
    Plain(Vec<Arc<W>>),
    /// The arcs packed.
    Packed { bytes: Box<[u8]>, weights: Box<[W]> },
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn get_varint(bytes: &[u8], at: &mut usize) -> u64 {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let b = bytes[*at];
        *at += 1;
        v |= u64::from(b & 0x7f) << shift;
        if b < 0x80 {
            return v;
        }
        shift += 7;
    }
}

impl<W: Semiring> StoredArcs<W> {
    /// Stores `arcs`, packed when `pack`.
    pub(crate) fn new(arcs: Vec<Arc<W>>, pack: bool) -> Self {
        if !pack {
            return StoredArcs::Plain(arcs);
        }
        let mut bytes = Vec::with_capacity(arcs.len() * 4);
        let mut weights = Vec::with_capacity(arcs.len());
        let mut previous = 0i64;
        for a in arcs {
            put_varint(&mut bytes, u64::from(a.ilabel));
            put_varint(&mut bytes, u64::from(a.olabel));
            let d = i64::from(a.nextstate) - previous;
            put_varint(&mut bytes, ((d << 1) ^ (d >> 63)) as u64);
            previous = i64::from(a.nextstate);
            weights.push(a.weight);
        }
        StoredArcs::Packed {
            bytes: bytes.into_boxed_slice(),
            weights: weights.into_boxed_slice(),
        }
    }

    /// The arcs, unpacked.
    pub(crate) fn arcs(&self) -> Vec<Arc<W>> {
        match self {
            StoredArcs::Plain(arcs) => arcs.clone(),
            StoredArcs::Packed { bytes, weights } => {
                let mut at = 0;
                let mut previous = 0i64;
                weights
                    .iter()
                    .map(|w| {
                        let ilabel = get_varint(bytes, &mut at) as u32;
                        let olabel = get_varint(bytes, &mut at) as u32;
                        let z = get_varint(bytes, &mut at);
                        previous += ((z >> 1) as i64) ^ -((z & 1) as i64);
                        Arc::new(ilabel, olabel, w.clone(), previous as StateId)
                    })
                    .collect()
            }
        }
    }

    /// The bytes the arcs take outside the entry.
    fn heap_size(&self) -> usize {
        match self {
            StoredArcs::Plain(arcs) => arcs.len() * std::mem::size_of::<Arc<W>>(),
            StoredArcs::Packed { bytes, weights } => {
                bytes.len() + weights.len() * std::mem::size_of::<W>()
            }
        }
    }
}

/// The entry of a state: its arcs and its final weight (`Some(None)` for a
/// state known not to be final), each present once known.
#[derive(Debug, Clone)]
pub(crate) struct Stored<W: Semiring> {
    pub(crate) arcs: Option<StoredArcs<W>>,
    pub(crate) final_weight: Option<Option<W>>,
}

impl<W: Semiring> Stored<W> {
    /// The entry of a computed state.
    pub(crate) fn complete(state: LazyState<W>, pack: bool) -> Self {
        Stored {
            arcs: Some(StoredArcs::new(state.arcs, pack)),
            final_weight: Some(state.final_weight),
        }
    }

    /// The state, when the entry holds both its arcs and its final weight.
    pub(crate) fn state(&self) -> Option<LazyState<W>> {
        Some(LazyState {
            arcs: self.arcs.as_ref()?.arcs(),
            final_weight: self.final_weight.clone()?,
        })
    }

    /// The bytes the entry is counted as: the entry itself and its arcs.
    pub(crate) fn memory_size(&self) -> usize {
        std::mem::size_of::<Self>() + self.arcs.as_ref().map_or(0, StoredArcs::heap_size)
    }

    fn record(&self) -> Record<W> {
        (
            self.arcs.as_ref().map(StoredArcs::arcs),
            self.final_weight.clone(),
        )
    }

    fn from_record((arcs, final_weight): Record<W>, pack: bool) -> Self {
        Stored {
            arcs: arcs.map(|a| StoredArcs::new(a, pack)),
            final_weight,
        }
    }
}

/// Access times and counts for the eviction policies.
#[derive(Debug)]
struct AccessTracker {
    /// the last access of each state, for LRU
    lru_timestamps: HashMap<StateId, u64>,
    /// the number of accesses of each state, for LFU
    lfu_counts: HashMap<StateId, u64>,
    access_counter: u64,
    /// the state of the generator of random evictions
    rng_state: u64,
}

impl AccessTracker {
    fn new() -> Self {
        Self {
            lru_timestamps: HashMap::new(),
            lfu_counts: HashMap::new(),
            access_counter: 0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn record_access(&mut self, state: StateId) {
        self.access_counter += 1;
        self.lru_timestamps.insert(state, self.access_counter);
        *self.lfu_counts.entry(state).or_insert(0) += 1;
    }

    fn choose_eviction_candidate(
        &mut self,
        policy: &EvictionPolicy,
        states: &[StateId],
    ) -> Option<StateId> {
        if states.is_empty() {
            return None;
        }
        match policy {
            EvictionPolicy::LRU => states
                .iter()
                .min_by_key(|&&state| self.lru_timestamps.get(&state).unwrap_or(&0))
                .copied(),
            EvictionPolicy::LFU => states
                .iter()
                .min_by_key(|&&state| self.lfu_counts.get(&state).unwrap_or(&0))
                .copied(),
            EvictionPolicy::Random => {
                self.rng_state = self.rng_state.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let index = (self.rng_state as usize) % states.len();
                Some(states[index])
            }
            EvictionPolicy::None => None,
        }
    }

    fn remove_state(&mut self, state: StateId) {
        self.lru_timestamps.remove(&state);
        self.lfu_counts.remove(&state);
    }
}

/// The counts of a [`StateCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// reads answered from memory
    pub(crate) hits: u64,
    /// reads not answered from memory (some answered by the provider)
    pub(crate) misses: u64,
    /// entries read back from the provider
    pub(crate) provider_loads: u64,
    /// entries computed ahead of a read
    pub(crate) prefetches: u64,
    /// entries evicted
    pub(crate) evictions: u64,
}

/// A checkpoint record: a state's arcs and final weight, each when held.
type Record<W> = (Option<Vec<Arc<W>>>, Option<Option<W>>);

#[cfg_attr(not(feature = "serde"), allow(dead_code))]
const MAGIC: &[u8; 8] = b"AWLAZYCK";
#[cfg_attr(not(feature = "serde"), allow(dead_code))]
const FORMAT: u32 = 1;

/// The checkpoint file of a [`StateCache`]; see the module docs.
#[cfg_attr(not(feature = "serde"), allow(dead_code))]
struct CheckpointFile<W: Semiring> {
    path: std::path::PathBuf,
    file: Mutex<std::fs::File>,
    encode: fn(&Record<W>) -> std::result::Result<Vec<u8>, String>,
    decode: fn(&[u8]) -> std::result::Result<Record<W>, String>,
}

impl<W: Semiring> std::fmt::Debug for CheckpointFile<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CheckpointFile")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl<W: Semiring> CheckpointFile<W> {
    /// Opens the checkpoint file at `path`, creating it (with its header)
    /// when it does not exist.
    #[cfg(feature = "serde")]
    fn open(path: &std::path::Path) -> Result<Self>
    where
        W: serde::Serialize + serde::de::DeserializeOwned,
    {
        fn encode<W: Semiring + serde::Serialize>(
            record: &Record<W>,
        ) -> std::result::Result<Vec<u8>, String> {
            crate::io::legacy_bincode::encode(record).map_err(|e| e.to_string())
        }
        fn decode<W: Semiring + serde::de::DeserializeOwned>(
            bytes: &[u8],
        ) -> std::result::Result<Record<W>, String> {
            crate::io::legacy_bincode::decode::<Record<W>>(bytes)
                .map(|(r, _)| r)
                .map_err(|e| e.to_string())
        }
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        if file.metadata()?.len() == 0 {
            file.write_all(MAGIC)?;
            file.write_all(&FORMAT.to_le_bytes())?;
            file.sync_data()?;
        } else {
            let mut header = [0u8; 12];
            file.read_exact(&mut header)
                .map_err(|_| not_checkpoint(path))?;
            if &header[..8] != MAGIC {
                return Err(not_checkpoint(path));
            }
            let format = u32::from_le_bytes(header[8..].try_into().expect("4 bytes"));
            if format != FORMAT {
                return Err(Error::Serialization(format!(
                    "{} is a checkpoint file of format {format}; this build reads format {FORMAT}",
                    path.display()
                )));
            }
        }
        Ok(CheckpointFile {
            path: path.to_path_buf(),
            file: Mutex::new(file),
            encode: encode::<W>,
            decode: decode::<W>,
        })
    }

    /// Appends a record per entry.
    fn append(&self, entries: &[(StateId, Stored<W>)]) -> Result<()> {
        let mut out = Vec::new();
        for (state, entry) in entries {
            let payload = (self.encode)(&entry.record()).map_err(Error::Serialization)?;
            out.extend_from_slice(&state.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            out.extend_from_slice(&payload);
        }
        let mut file = lock(&self.file);
        file.seek(SeekFrom::End(0))?;
        file.write_all(&out)?;
        Ok(())
    }

    /// Every record, in file order.
    fn read(&self) -> Result<Vec<(StateId, Record<W>)>> {
        let mut bytes = Vec::new();
        {
            let mut file = lock(&self.file);
            file.seek(SeekFrom::Start(12))?;
            file.read_to_end(&mut bytes)?;
        }
        let truncated = || {
            Error::Serialization(format!(
                "{} ends inside a checkpoint record",
                self.path.display()
            ))
        };
        let mut records = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            let head = bytes.get(at..at + 12).ok_or_else(truncated)?;
            let state = StateId::from_le_bytes(head[..4].try_into().expect("4 bytes"));
            let len = u64::from_le_bytes(head[4..].try_into().expect("8 bytes"));
            let len = usize::try_from(len).map_err(|_| truncated())?;
            at += 12;
            let payload = bytes[at..].get(..len).ok_or_else(truncated)?;
            records.push((state, (self.decode)(payload).map_err(Error::Serialization)?));
            at += len;
        }
        Ok(records)
    }

    fn sync(&self) -> Result<()> {
        lock(&self.file).sync_data()?;
        Ok(())
    }
}

#[cfg(feature = "serde")]
fn not_checkpoint(path: &std::path::Path) -> Error {
    Error::Serialization(format!(
        "{} is not a checkpoint file (it does not start with AWLAZYCK)",
        path.display()
    ))
}

/// The cache of computed states; see the module docs.
pub(crate) struct StateCache<W: Semiring> {
    config: CacheConfig,
    entries: RwLock<HashMap<StateId, Stored<W>>>,
    tracker: Box<Mutex<AccessTracker>>,
    hits: AtomicU64,
    misses: AtomicU64,
    provider_loads: AtomicU64,
    prefetches: AtomicU64,
    evictions: AtomicU64,
    /// the memory provider, the checkpoint file and deferred failures,
    /// boxed to keep the machines small
    storage: Box<Storage<W>>,
}

/// Where a [`StateCache`] keeps states outside memory.
struct Storage<W: Semiring> {
    provider: Option<Box<dyn MemoryMappedProvider<W>>>,
    checkpoint: Option<CheckpointFile<W>>,
    /// the first failure of work done on a read, which cannot report it
    deferred: Mutex<Option<Error>>,
}

impl<W: Semiring> std::fmt::Debug for StateCache<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StateCache")
            .field("config", &self.config)
            .field("cached_states", &self.len())
            .field("counts", &self.counts())
            .field("memory_provider", &self.storage.provider.is_some())
            .field("checkpoint", &self.storage.checkpoint)
            .finish_non_exhaustive()
    }
}

impl<W: Semiring> StateCache<W> {
    pub(crate) fn new(config: CacheConfig) -> Self {
        Self {
            config,
            entries: RwLock::new(HashMap::new()),
            tracker: Box::new(Mutex::new(AccessTracker::new())),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            provider_loads: AtomicU64::new(0),
            prefetches: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            storage: Box::new(Storage {
                provider: None,
                checkpoint: None,
                deferred: Mutex::new(None),
            }),
        }
    }

    pub(crate) fn config(&self) -> &CacheConfig {
        &self.config
    }

    /// Replaces the configuration, then evicts down to `max_states` and the
    /// memory limit.
    pub(crate) fn set_config(&mut self, config: CacheConfig, max_states: usize) {
        self.config = config;
        self.evict(&[], max_states);
    }

    /// Whether entries are stored packed.
    pub(crate) fn packs(&self) -> bool {
        self.config.enable_state_compression
    }

    /// Whether reads compute the targets of a computed state's arcs.
    pub(crate) fn prefetches(&self) -> bool {
        self.config.enable_prefetching
    }

    pub(crate) fn set_provider(&mut self, provider: Option<Box<dyn MemoryMappedProvider<W>>>) {
        self.storage.provider = provider;
    }

    /// Writes checkpoints to the file at `path` from now on, creating it
    /// when it does not exist.
    #[cfg(feature = "serde")]
    pub(crate) fn enable_checkpointing(&mut self, path: &std::path::Path) -> Result<()>
    where
        W: serde::Serialize + serde::de::DeserializeOwned,
    {
        self.storage.checkpoint = Some(CheckpointFile::open(path)?);
        Ok(())
    }

    pub(crate) fn checkpoint_path(&self) -> Option<&std::path::Path> {
        self.storage.checkpoint.as_ref().map(|c| c.path.as_path())
    }

    fn checkpoint_file(&self) -> Result<&CheckpointFile<W>> {
        self.storage.checkpoint.as_ref().ok_or_else(|| {
            Error::InvalidOperation(
                "checkpointing is not enabled; call enable_checkpointing first".into(),
            )
        })
    }

    fn defer(&self, e: Error) {
        lock(&self.storage.deferred).get_or_insert(e);
    }

    /// `read` of the entry of `state`, recorded as an access and a hit when
    /// it gives a value; `None`, and nothing recorded, otherwise.
    pub(crate) fn get<R>(
        &self,
        state: StateId,
        read: impl FnOnce(&Stored<W>) -> Option<R>,
    ) -> Option<R> {
        let entries = self.entries.read().unwrap();
        let r = entries.get(&state).and_then(read)?;
        lock(&self.tracker).record_access(state);
        self.hits.fetch_add(1, Relaxed);
        Some(r)
    }

    /// `read` of the entry of `state`, nothing recorded.
    pub(crate) fn peek<R>(
        &self,
        state: StateId,
        read: impl FnOnce(&Stored<W>) -> Option<R>,
    ) -> Option<R> {
        self.entries.read().unwrap().get(&state).and_then(read)
    }

    /// Records an access of `state` while it remains cached.
    pub(crate) fn record_access(&self, state: StateId) {
        let entries = self.entries.read().unwrap();
        if entries.contains_key(&state) {
            lock(&self.tracker).record_access(state);
        }
    }

    /// Records an entry computed ahead of its read.
    pub(crate) fn record_prefetch(&self) {
        self.prefetches.fetch_add(1, Relaxed);
    }

    /// Records a read not answered from memory.
    pub(crate) fn record_miss(&self) {
        self.misses.fetch_add(1, Relaxed);
    }

    /// The entry of `state` from the memory provider, when there is one and
    /// it holds the state; the entry is not cached.
    pub(crate) fn load(&self, state: StateId) -> Option<Stored<W>> {
        let provider = self.storage.provider.as_ref()?;
        if !provider.contains_state(state) {
            return None;
        }
        let loaded = provider.load_state(state)?;
        self.provider_loads.fetch_add(1, Relaxed);
        Some(Stored::complete(loaded, self.packs()))
    }

    /// Changes the entry of `state` (`None` when it has none) with `update`;
    /// nothing is recorded.
    pub(crate) fn update(&self, state: StateId, update: impl FnOnce(&mut Option<Stored<W>>)) {
        let mut entries = self.entries.write().unwrap();
        let mut slot = entries.remove(&state);
        update(&mut slot);
        if let Some(v) = slot {
            entries.insert(state, v);
        }
    }

    /// Evicts entries chosen by the policy until there are at most
    /// `max_states` and the memory limit holds, never one of `keep`; the
    /// evicted entries go to the memory provider.
    pub(crate) fn evict(&self, keep: &[StateId], max_states: usize) {
        if self.config.eviction_policy == EvictionPolicy::None {
            return;
        }
        let mut evicted = Vec::new();
        {
            let mut entries = self.entries.write().unwrap();
            let mut tracker = lock(&self.tracker);
            let mut memory: usize = entries.values().map(Stored::memory_size).sum();
            loop {
                let over = entries.len() > max_states
                    || self.config.memory_limit.is_some_and(|limit| memory > limit);
                if !over {
                    break;
                }
                let candidates: Vec<StateId> = entries
                    .keys()
                    .copied()
                    .filter(|q| !keep.contains(q))
                    .collect();
                let Some(victim) =
                    tracker.choose_eviction_candidate(&self.config.eviction_policy, &candidates)
                else {
                    break;
                };
                let v = entries.remove(&victim).expect("a candidate has an entry");
                memory -= v.memory_size();
                tracker.remove_state(victim);
                self.evictions.fetch_add(1, Relaxed);
                evicted.push((victim, v));
            }
        }
        self.spill(&evicted);
    }

    /// Stores the complete entries to the memory provider.
    fn spill(&self, entries: &[(StateId, Stored<W>)]) {
        let Some(provider) = &self.storage.provider else {
            return;
        };
        for (state, entry) in entries {
            let Some(lazy_state) = entry.state() else {
                continue;
            };
            if let Err(e) = provider.store_state(*state, &lazy_state) {
                self.defer(Error::InvalidOperation(format!(
                    "the memory provider did not store state {state}: {e}"
                )));
            }
        }
    }

    /// Removes the entries of the states `select` accepts, appending them to
    /// the checkpoint file when checkpointing is enabled and storing them to
    /// the memory provider; returns how many.
    pub(crate) fn drop_where(&self, select: impl Fn(StateId) -> bool) -> usize {
        let mut dropped: Vec<(StateId, Stored<W>)> = {
            let mut entries = self.entries.write().unwrap();
            let mut tracker = lock(&self.tracker);
            let states: Vec<StateId> = entries.keys().copied().filter(|&q| select(q)).collect();
            states
                .into_iter()
                .map(|q| {
                    tracker.remove_state(q);
                    (
                        q,
                        entries.remove(&q).expect("a selected state has an entry"),
                    )
                })
                .collect()
        };
        dropped.sort_unstable_by_key(|(q, _)| *q);
        if let Some(file) = &self.storage.checkpoint {
            if let Err(e) = file.append(&dropped) {
                self.defer(e);
            }
        }
        self.spill(&dropped);
        dropped.len()
    }

    /// Every entry, in state order.
    fn snapshot(&self) -> Vec<(StateId, Stored<W>)> {
        let mut all: Vec<_> = self
            .entries
            .read()
            .unwrap()
            .iter()
            .map(|(&q, v)| (q, v.clone()))
            .collect();
        all.sort_unstable_by_key(|(q, _)| *q);
        all
    }

    /// Appends every entry to the checkpoint file, stores the entries to the
    /// memory provider and flushes it, then empties the cache; returns the
    /// number of entries written. Reports the first failure deferred since
    /// the last report.
    pub(crate) fn checkpoint(&self) -> Result<usize> {
        let file = self.checkpoint_file()?;
        self.take_deferred()?;
        let all = self.snapshot();
        file.append(&all)?;
        file.sync()?;
        self.spill(&all);
        self.flush_provider()?;
        self.clear();
        self.take_deferred()?;
        Ok(all.len())
    }

    /// Empties the cache on a read, writing it first as
    /// [`checkpoint`](Self::checkpoint) does when checkpointing is enabled;
    /// a failure is deferred.
    pub(crate) fn checkpoint_on_read(&self) {
        if self.drop_where(|_| true) == 0 {
            return;
        }

        if let Some(file) = &self.storage.checkpoint {
            if let Err(e) = file.sync() {
                self.defer(e);
            }
        }
    }

    /// Reads the checkpoint file back into the cache (a later record of a
    /// state superseding an earlier one), then evicts down to `max_states`
    /// and the memory limit; returns the number of states read.
    pub(crate) fn restore(&self, max_states: usize) -> Result<usize> {
        let records = self.checkpoint_file()?.read()?;
        let mut latest: HashMap<StateId, Record<W>> = HashMap::new();
        for (state, record) in records {
            latest.insert(state, record);
        }
        let n = latest.len();
        let pack = self.packs();
        let mut states: Vec<_> = latest.into_iter().collect();
        states.sort_unstable_by_key(|(q, _)| *q);
        {
            let mut entries = self.entries.write().unwrap();
            let mut tracker = lock(&self.tracker);
            for (state, record) in states {
                entries.insert(state, Stored::from_record(record, pack));
                tracker.record_access(state);
            }
        }
        self.evict(&[], max_states);
        Ok(n)
    }

    fn flush_provider(&self) -> Result<()> {
        if let Some(provider) = &self.storage.provider {
            provider.flush().map_err(|e| {
                Error::InvalidOperation(format!("the memory provider did not flush: {e}"))
            })?;
        }
        Ok(())
    }

    fn take_deferred(&self) -> Result<()> {
        match lock(&self.storage.deferred).take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Flushes the memory provider and the checkpoint file, and reports the
    /// first failure deferred since the last report.
    pub(crate) fn flush(&self) -> Result<()> {
        self.take_deferred()?;
        self.flush_provider()?;
        if let Some(file) = &self.storage.checkpoint {
            file.sync()?;
        }
        Ok(())
    }

    /// The number of entries.
    pub(crate) fn len(&self) -> usize {
        self.entries.read().unwrap().len()
    }

    /// The number of entries `select` accepts.
    pub(crate) fn count(&self, select: impl Fn(&Stored<W>) -> bool) -> usize {
        self.entries
            .read()
            .unwrap()
            .values()
            .filter(|v| select(v))
            .count()
    }

    /// The bytes the entries are counted as.
    pub(crate) fn memory(&self) -> usize {
        self.entries
            .read()
            .unwrap()
            .values()
            .map(Stored::memory_size)
            .sum()
    }

    /// The number of states the memory provider holds.
    pub(crate) fn provider_states(&self) -> usize {
        self.storage
            .provider
            .as_ref()
            .map_or(0, |p| p.state_count())
    }

    /// Removes every entry and the access record; the counts stay.
    pub(crate) fn clear(&self) {
        let mut entries = self.entries.write().unwrap();
        entries.clear();
        *lock(&self.tracker) = AccessTracker::new();
    }

    pub(crate) fn counts(&self) -> Counts {
        Counts {
            hits: self.hits.load(Relaxed),
            misses: self.misses.load(Relaxed),
            provider_loads: self.provider_loads.load(Relaxed),
            prefetches: self.prefetches.load(Relaxed),
            evictions: self.evictions.load(Relaxed),
        }
    }

    /// Hits over reads (hits and misses); 0 before the first read.
    pub(crate) fn hit_rate(&self) -> f64 {
        let c = self.counts();
        let reads = c.hits + c.misses;
        if reads == 0 {
            0.0
        } else {
            c.hits as f64 / reads as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semiring::TropicalWeight;

    /// A read that finishes after eviction cannot reinsert tracking metadata.
    #[test]
    fn eviction_keeps_only_cached_states_in_the_access_tracker() {
        let cache = StateCache::<TropicalWeight>::new(CacheConfig::default());
        for state in 0..3 {
            cache.update(state, |entry| {
                *entry = Some(Stored {
                    arcs: None,
                    final_weight: Some(None),
                });
            });
            cache.record_access(state);
        }

        cache.evict(&[], 1);
        cache.record_access(0);
        let tracker = lock(&cache.tracker);
        assert_eq!(
            tracker.lru_timestamps.keys().copied().collect::<Vec<_>>(),
            [2]
        );
        assert_eq!(tracker.lfu_counts.keys().copied().collect::<Vec<_>>(), [2]);
    }

    /// Packing keeps every label, target (also below the previous one, and
    /// at the extremes) and weight.
    #[test]
    fn packed_arcs_round_trip() {
        let arcs = vec![
            Arc::new(0, 7, TropicalWeight::new(1.5), 9),
            Arc::new(300, 0, TropicalWeight::new(-2.0), 3),
            Arc::new(u32::MAX, 1 << 20, TropicalWeight::new(0.0), StateId::MAX),
            Arc::new(5, 5, TropicalWeight::new(4.0), 0),
        ];
        let packed = StoredArcs::new(arcs.clone(), true);
        assert!(matches!(packed, StoredArcs::Packed { .. }));
        assert_eq!(packed.arcs(), arcs);
        assert_eq!(StoredArcs::new(arcs.clone(), false).arcs(), arcs);
    }
}
