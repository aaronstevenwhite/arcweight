//! Seeded input generators for the benchmark suite and the comparison harness.
//!
//! Every input is a function of its shape parameters and a seed, through [`SplitMix64`],
//! a 64-bit generator defined here so that inputs do not change when a dependency's random
//! number generator changes. The same parameters give the same machine on every platform.
//!
//! | family | shape | what it exercises |
//! |---|---|---|
//! | [`random`] | `n` states, `d` arcs per state to uniform targets, cyclic | general graph traversal, queues, hashing of state tuples |
//! | [`lattice`] | `len` layers of `width` states, full bipartite arcs between layers, acyclic | non-determinism with label collisions (determinization), path sums on DAGs |
//! | [`string`] | linear acceptor of `len` labels | composition of a short input with a large machine |
//! | [`lexicon`] | union of `words` random words of length `1..=max_len` with a single start and final state, sharing prefixes but not merged | minimization, determinization of tries |
//!
//! Weights are multiples of 1/16 in `[0, 4)`, exact in `f32`, so different
//! implementations can be compared on equal results. Labels are `1..=labels`; label 0
//! (epsilon) appears only where a generator's `epsilon_per_mille` parameter asks for it.

#![allow(dead_code)]

use arcweight::prelude::*;

/// SplitMix64 (Steele, Lea, and Flood 2014): a 64-bit generator with a fixed output
/// sequence for each seed.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Returns a generator seeded with `seed`.
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    /// Returns the next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a value in `0..bound` (`bound > 0`), by rejection (no modulo bias).
    pub fn below(&mut self, bound: u64) -> u64 {
        let zone = u64::MAX - u64::MAX % bound;
        loop {
            let x = self.next_u64();
            if x < zone {
                return x % bound;
            }
        }
    }

    /// Returns a weight that is a multiple of 1/16 in `[0, 4)`.
    pub fn weight(&mut self) -> f32 {
        self.below(64) as f32 / 16.0
    }

    /// Returns a label in `1..=labels`, or 0 with probability `epsilon_per_mille / 1000`.
    pub fn label(&mut self, labels: u32, epsilon_per_mille: u32) -> u32 {
        if epsilon_per_mille > 0 && self.below(1000) < u64::from(epsilon_per_mille) {
            0
        } else {
            1 + self.below(u64::from(labels)) as u32
        }
    }
}

/// A cyclic machine with `n` states and `d` arcs per state to uniformly drawn targets.
///
/// Start state 0; state `n - 1` and each other state with probability 1/10 are final with
/// a drawn weight. Each arc has independently drawn input and output labels (a
/// transducer) unless `acceptor` is set.
pub fn random<W: Semiring>(
    n: usize,
    d: usize,
    labels: u32,
    epsilon_per_mille: u32,
    acceptor: bool,
    seed: u64,
    weight: impl Fn(f32) -> W,
) -> VectorFst<W> {
    let mut rng = SplitMix64::new(seed);
    let mut fst = VectorFst::new();
    for _ in 0..n {
        fst.add_state();
    }
    fst.set_start(0);
    for s in 0..n as u32 {
        for _ in 0..d {
            let i = rng.label(labels, epsilon_per_mille);
            let o = if acceptor {
                i
            } else {
                rng.label(labels, epsilon_per_mille)
            };
            let t = rng.below(n as u64) as u32;
            let w = rng.weight();
            fst.add_arc(s, Arc::new(i, o, weight(w), t));
        }
        if s as usize == n - 1 || rng.below(10) == 0 {
            let w = rng.weight();
            fst.set_final(s, weight(w));
        }
    }
    fst
}

/// An acyclic acceptor of `len + 1` layers: layer 0 is the start state, layers
/// `1..=len` have `width` states each, every state of a layer has an arc to every state of
/// the next layer, and the last layer is final.
pub fn lattice<W: Semiring>(
    len: usize,
    width: usize,
    labels: u32,
    seed: u64,
    weight: impl Fn(f32) -> W,
) -> VectorFst<W> {
    let mut rng = SplitMix64::new(seed);
    let mut fst = VectorFst::new();
    let start = fst.add_state();
    fst.set_start(start);
    let mut prev = vec![start];
    for _ in 0..len {
        let layer: Vec<u32> = (0..width).map(|_| fst.add_state()).collect();
        for &p in &prev {
            for &q in &layer {
                let l = rng.label(labels, 0);
                let w = rng.weight();
                fst.add_arc(p, Arc::new(l, l, weight(w), q));
            }
        }
        prev = layer;
    }
    for &q in &prev {
        fst.set_final(q, W::one());
    }
    fst
}

/// A linear acceptor of `len` drawn labels with weight one.
pub fn string<W: Semiring>(len: usize, labels: u32, seed: u64) -> VectorFst<W> {
    let mut rng = SplitMix64::new(seed);
    let mut fst = VectorFst::new();
    let mut q = fst.add_state();
    fst.set_start(q);
    for _ in 0..len {
        let next = fst.add_state();
        let l = rng.label(labels, 0);
        fst.add_arc(q, Arc::new(l, l, W::one(), next));
        q = next;
    }
    fst.set_final(q, W::one());
    fst
}

/// The union of `words` drawn words, each a path of its own from one start state to one
/// final state (a trie that has not been determinized or minimized).
pub fn lexicon<W: Semiring>(
    words: usize,
    max_len: usize,
    labels: u32,
    seed: u64,
    weight: impl Fn(f32) -> W,
) -> VectorFst<W> {
    let mut rng = SplitMix64::new(seed);
    let mut fst = VectorFst::new();
    let start = fst.add_state();
    let fin = fst.add_state();
    fst.set_start(start);
    fst.set_final(fin, W::one());
    for _ in 0..words {
        let len = 1 + rng.below(max_len as u64) as usize;
        let mut q = start;
        for k in 0..len {
            let l = rng.label(labels, 0);
            let w = rng.weight();
            let next = if k + 1 == len { fin } else { fst.add_state() };
            fst.add_arc(q, Arc::new(l, l, weight(w), next));
            q = next;
        }
    }
    fst
}

/// Panics unless the generator reproduces the reference outputs for seed 0 (checked once
/// at the start of every benchmark run, so a changed generator cannot go unnoticed).
pub fn check_generator() {
    let mut g = SplitMix64::new(0);
    assert_eq!(g.next_u64(), 0xE220_A839_7B1D_CDAF);
    assert_eq!(g.next_u64(), 0x6E78_9E6A_A1B9_65F4);
}
