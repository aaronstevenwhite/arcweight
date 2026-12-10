//! The state directory published by a concurrent machine.
//!
//! Appends populate unused slots before releasing the new length. Growth
//! doubles the directory capacity and publishes a new directory whose prefix
//! refers to the same states. Compaction publishes a replacement. A reader
//! pins an epoch for the duration of a lookup, so an old directory and its
//! states stay live until the last such lookup has finished.

use crate::fst::NO_STATE_ID;
use sdd::{AtomicOwned, Guard, Owned, PrivateCollector, Tag};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Slots in one generation of the state directory.
pub(super) struct Directory<S> {
    slots: Box<[OnceLock<Arc<S>>]>,
    len: AtomicUsize,
}

impl<S> Directory<S> {
    fn new(capacity: usize) -> Self {
        Self {
            slots: std::iter::repeat_with(OnceLock::new)
                .take(capacity)
                .collect(),
            len: AtomicUsize::new(0),
        }
    }

    fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub(super) fn len(&self) -> usize {
        self.len.load(Ordering::Acquire)
    }

    pub(super) fn get(&self, state: usize) -> Option<&S> {
        if state >= self.len() {
            return None;
        }

        self.slots[state].get().map(Arc::as_ref)
    }

    /// Returns the initialized prefix at the time this method is called.
    fn handles(&self) -> impl ExactSizeIterator<Item = &Arc<S>> {
        self.slots[..self.len()]
            .iter()
            .map(|slot| slot.get().expect("a published slot contains a state"))
    }

    pub(super) fn iter(&self) -> impl ExactSizeIterator<Item = &S> {
        self.handles().map(Arc::as_ref)
    }

    /// Initializes the next slots. The caller serializes appends to this
    /// directory or owns it before publication.
    fn extend(&self, states: impl ExactSizeIterator<Item = Arc<S>>) {
        let len = self.len();
        let end = len + states.len();
        for (slot, state) in self.slots[len..end].iter().zip(states) {
            assert!(slot.set(state).is_ok(), "a state slot can only be set once");
        }

        self.len.store(end, Ordering::Release);
    }
}

/// Directories are replaced atomically and appenders serialize publication.
pub(super) struct StateTable<S: Send + Sync + 'static> {
    current: AtomicOwned<Directory<S>>,
    retired: PrivateCollector,
    append: Mutex<()>,
}

impl<S: Send + Sync + 'static> StateTable<S> {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            current: AtomicOwned::new(Directory::new(capacity)),
            retired: PrivateCollector::new(),
            append: Mutex::new(()),
        }
    }

    pub(super) fn with_states(states: impl ExactSizeIterator<Item = S>) -> Self {
        let directory = Directory::new(states.len());
        directory.extend(states.map(Arc::new));
        Self {
            current: AtomicOwned::new(directory),
            retired: PrivateCollector::new(),
            append: Mutex::new(()),
        }
    }

    // `R` is independent of the callback's borrowed directory.
    pub(super) fn with<R>(&self, read: impl FnOnce(&Directory<S>) -> R) -> R {
        read(self.load(&Guard::new()))
    }

    fn load<'guard>(&'guard self, guard: &'guard Guard) -> &'guard Directory<S> {
        self.current
            .load(Ordering::Acquire, guard)
            .as_ref()
            .expect("a live table has a directory")
    }

    pub(super) fn push(&self, states: impl ExactSizeIterator<Item = S>) -> Range<usize> {
        let _append = self.append.lock().unwrap();
        let guard = Guard::new();
        let directory = self.load(&guard);
        let start = directory.len();
        let end = required_capacity(start, states.len());
        if end > directory.capacity() {
            let replacement = grown_directory(directory, end);
            replacement.extend(states.map(Arc::new));
            self.publish(Some(replacement), &guard);
        } else {
            directory.extend(states.map(Arc::new));
        }

        start..end
    }

    pub(super) fn reserve(&mut self, additional: usize) {
        let guard = Guard::new();
        let directory = self.load(&guard);
        let end = required_capacity(directory.len(), additional);
        if end > directory.capacity() {
            self.publish(Some(grown_directory(directory, end)), &guard);
        }
    }

    pub(super) fn replace(&self, states: impl ExactSizeIterator<Item = S>) {
        let _append = self.append.lock().unwrap();
        let directory = Directory::new(states.len());
        directory.extend(states.map(Arc::new));
        self.publish(Some(directory), &Guard::new());
    }

    pub(super) fn take(&mut self) -> Self {
        let capacity = self.with(Directory::capacity);
        std::mem::replace(self, Self::new(capacity))
    }

    fn publish(&self, directory: Option<Directory<S>>, guard: &Guard) {
        let (old, _) = self
            .current
            .swap((directory.map(Owned::new), Tag::None), Ordering::AcqRel);
        let old = old.expect("a live table has a directory");
        // SAFETY: directories contain Send states. All borrowed directories
        // are used through `with` or internally while borrowing this table,
        // so no pointer can outlive the table and its private collector.
        unsafe { self.retired.collect_owned(old, guard) };
    }
}

impl<S: Send + Sync + 'static> Drop for StateTable<S> {
    fn drop(&mut self) {
        // Exclusive access excludes lookups. Drop of the private collector
        // reclaims the current directory along with any outstanding retirees.
        self.publish(None, &Guard::new());
    }
}

fn required_capacity(current: usize, additional: usize) -> usize {
    current
        .checked_add(additional)
        .filter(|&needed| needed <= NO_STATE_ID as usize)
        .expect("the directory cannot hold more than NO_STATE_ID states")
}

fn grown_directory<S>(current: &Directory<S>, needed: usize) -> Directory<S> {
    let new_capacity = current
        .capacity()
        .saturating_mul(2)
        .min(NO_STATE_ID as usize)
        .max(needed);
    let replacement = Directory::new(new_capacity);
    replacement.extend(current.handles().cloned());
    replacement
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::thread;

    #[test]
    fn growing_preserves_shared_states_and_reserves_capacity() {
        let table = StateTable::new(1);
        assert_eq!(table.push([17].into_iter()), 0..1);
        let first = table.with(|directory| directory.handles().next().unwrap().clone());
        assert_eq!(table.push([23, 47, 53].into_iter()), 1..4);
        table.with(|directory| {
            assert!(Arc::ptr_eq(&first, directory.handles().next().unwrap()));
            assert_eq!(
                directory.iter().copied().collect::<Vec<_>>(),
                [17, 23, 47, 53]
            );
        });

        let mut table = table;
        table.reserve(5);
        table.with(|directory| {
            assert!(directory.capacity() >= 9);
            assert_eq!(directory.len(), 4);
        });
    }

    #[test]
    fn growth_publishes_a_new_directory_while_a_reader_holds_the_old_one() {
        let table = StateTable::with_states([11].into_iter());
        let pinned = Barrier::new(2);
        let grown = Barrier::new(2);
        thread::scope(|scope| {
            scope.spawn(|| {
                table.with(|old| {
                    pinned.wait();
                    grown.wait();
                    assert_eq!(old.len(), 1);
                    assert_eq!(old.get(0), Some(&11));
                    assert_eq!(old.get(1), None);
                });
            });

            pinned.wait();
            let added = table.push([22, 33].into_iter());
            grown.wait();
            assert_eq!(added, 1..3);
            table.with(|current| {
                assert_eq!(current.len(), 3);
                assert_eq!(current.get(2), Some(&33));
            });
        });
    }

    #[test]
    fn a_retired_directory_lives_until_its_reader_unpins() {
        struct Drops(Arc<AtomicUsize>);

        impl Drop for Drops {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let table = StateTable::with_states([Drops(drops.clone())].into_iter());
        let pinned = Barrier::new(2);
        let replaced = Barrier::new(2);
        thread::scope(|scope| {
            scope.spawn(|| {
                table.with(|old| {
                    pinned.wait();
                    replaced.wait();
                    assert_eq!(drops.load(Ordering::Relaxed), 0);
                    assert_eq!(old.len(), 1);
                });
            });

            pinned.wait();
            table.replace(std::iter::empty());
            replaced.wait();
        });
        drop(table);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }
}
