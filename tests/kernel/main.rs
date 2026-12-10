#![allow(dead_code)]
// The oracle indexes reachability matrices by state on purpose.
#![allow(clippy::needless_range_loop, clippy::type_complexity)]
//! Kernel correctness suite: the enumeration oracle, random machine
//! generators, and the tests that hold the library to them.

mod machines;
mod oracle;
mod provenance;

mod acyclic;
mod chain;
mod compose;
mod defects;
mod distance;
mod division;
mod evaluate;
mod expectations;
mod formats;
mod golden;
#[cfg(feature = "gpu")]
mod gpu;
mod interchange;
mod lookahead;
mod multitape;
mod nbest;
mod observed;
mod openfst_algorithms;
mod parallel;
mod plan;
mod search;
mod semiring_laws;
mod simd;
mod special;
mod structure;
mod symbols;
mod three;
mod twins;
