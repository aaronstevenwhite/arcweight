//! Final weights held at fixed addresses, so that a machine whose states
//! live behind locks or in an evicting cache can lend `&W` through
//! [`Fst::final_weight`](crate::fst::Fst::final_weight).
//!
//! A [`HeldWeights`] keeps, for each state whose final weight has been read,
//! the weight in its own heap allocation together with a version number. A
//! read at the same version lends the same allocation; a read at a new
//! version stores the new weight and keeps the old allocation alive, since a
//! reference to it may still be in use. Every allocation lives until the
//! owner releases them through `&mut self` or drops them, so a lent
//! reference is valid for as long as the borrow of the owner it came from.

use crate::fst::StateId;
use crate::semiring::Semiring;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::RwLock;

/// The allocations of a [`HeldWeights`]: the current one of each state with
/// its version, and the superseded ones.
struct Held<W> {
    current: HashMap<StateId, (u64, NonNull<W>)>,
    superseded: Vec<NonNull<W>>,
}

impl<W> Held<W> {
    fn free(&mut self) {
        for (_, (_, p)) in self.current.drain() {
            // SAFETY: `p` came from `Box::into_raw` in `HeldWeights::hold` and
            // is freed once, here, after leaving the map.
            drop(unsafe { Box::from_raw(p.as_ptr()) });
        }
        for p in self.superseded.drain(..) {
            // SAFETY: as above; each superseded pointer is in this list once.
            drop(unsafe { Box::from_raw(p.as_ptr()) });
        }
    }
}

impl<W> Drop for Held<W> {
    fn drop(&mut self) {
        self.free();
    }
}

/// Final weights lent by reference from a machine that computes or locks
/// them; see the module docs.
pub(crate) struct HeldWeights<W> {
    held: RwLock<Held<W>>,
}

// SAFETY: the pointers are owned allocations of `W` reached only through the
// lock; sending or sharing a `HeldWeights` sends or shares `W` values, and
// lent references are `&W`, so `W: Send + Sync` is what both need.
unsafe impl<W: Send + Sync> Send for HeldWeights<W> {}
// SAFETY: as for `Send`.
unsafe impl<W: Send + Sync> Sync for HeldWeights<W> {}

impl<W: Semiring> HeldWeights<W> {
    /// Returns an empty store.
    pub(crate) fn new() -> Self {
        Self {
            held: RwLock::new(Held {
                current: HashMap::new(),
                superseded: Vec::new(),
            }),
        }
    }

    /// Returns a reference to the final weight of `state` at `version`,
    /// storing `weight()` if this store holds no weight for `state` at that
    /// version.
    ///
    /// The caller gives a new version whenever the state's final weight may
    /// have changed; a machine whose final weights never change after they
    /// are first computed gives one version for all reads.
    pub(crate) fn hold(&self, state: StateId, version: u64, weight: impl FnOnce() -> W) -> &W {
        let held = self.held.read().unwrap_or_else(|e| e.into_inner());
        let ptr = match held.current.get(&state) {
            Some(&(v, p)) if v == version => p,
            _ => {
                drop(held);
                let mut held = self.held.write().unwrap_or_else(|e| e.into_inner());
                match held.current.get(&state) {
                    Some(&(v, p)) if v == version => p,
                    _ => {
                        let p = NonNull::from(Box::leak(Box::new(weight())));
                        if let Some((_, old)) = held.current.insert(state, (version, p)) {
                            held.superseded.push(old);
                        }
                        p
                    }
                }
            }
        };
        // SAFETY: `ptr` points to a live allocation: allocations are freed
        // only by `release` (which takes `&mut self`) and by drop, so none is
        // freed while this `&self` borrow lasts, and nothing writes through
        // them after they are stored.
        unsafe { ptr.as_ref() }
    }

    /// Frees every held weight. Taking `&mut self` guarantees no lent
    /// reference is alive.
    pub(crate) fn release(&mut self) {
        self.held
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .free();
    }

    /// Returns the number of weights held, current and superseded.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        let held = self.held.read().unwrap_or_else(|e| e.into_inner());
        held.current.len() + held.superseded.len()
    }
}

impl<W: Semiring> Default for HeldWeights<W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<W> std::fmt::Debug for HeldWeights<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let held = self.held.read().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("HeldWeights")
            .field("current", &held.current.len())
            .field("superseded", &held.superseded.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semiring::TropicalWeight;

    #[test]
    fn lends_one_allocation_per_version() {
        let h = HeldWeights::<TropicalWeight>::new();
        let a = h.hold(3, 0, || TropicalWeight::new(1.0));
        let b = h.hold(3, 0, || TropicalWeight::new(9.0));
        assert!(std::ptr::eq(a, b));
        assert_eq!(*b, TropicalWeight::new(1.0));
        // a new version stores the new weight and keeps the old one alive
        let c = h.hold(3, 1, || TropicalWeight::new(2.0));
        assert_eq!(*a, TropicalWeight::new(1.0));
        assert_eq!(*c, TropicalWeight::new(2.0));
        assert_eq!(h.len(), 2);
        let d = h.hold(4, 1, || TropicalWeight::new(5.0));
        assert_eq!(*d, TropicalWeight::new(5.0));
        assert_eq!(h.len(), 3);
    }

    #[test]
    fn release_frees_every_weight() {
        let mut h = HeldWeights::<TropicalWeight>::new();
        for v in 0..10 {
            h.hold(0, v, || TropicalWeight::new(v as f32));
        }
        assert_eq!(h.len(), 10);
        h.release();
        assert_eq!(h.len(), 0);
        assert_eq!(
            *h.hold(0, 0, || TropicalWeight::new(7.0)),
            TropicalWeight::new(7.0)
        );
    }

    #[test]
    fn lends_across_threads() {
        let h = HeldWeights::<TropicalWeight>::new();
        std::thread::scope(|s| {
            for t in 0..4u32 {
                let h = &h;
                s.spawn(move || {
                    for q in 0..100u32 {
                        let w = h.hold(q, 0, || TropicalWeight::new(q as f32));
                        assert_eq!(*w, TropicalWeight::new(q as f32), "thread {t}");
                    }
                });
            }
        });
        assert_eq!(h.len(), 100);
    }
}
