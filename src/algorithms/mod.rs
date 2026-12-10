//! Algorithms for weighted finite-state transducers.
//!
//! This module provides a comprehensive suite of algorithms for manipulating and
//! analyzing weighted finite-state transducers (WFSTs). The implementations follow
//! the theoretical framework established by Mohri et al. and are optimized for
//! practical speech recognition, natural language processing, and pattern matching
//! applications.
//!
//! # Overview
//!
//! Algorithms are organized into functional categories:
//!
//! | Category | Algorithms | Typical Use Case |
//! |----------|-----------|------------------|
//! | Composition | [`compose()`], [`intersect()`], [`difference()`] | Combining transducers |
//! | Optimization | [`determinize()`], [`minimize()`], [`remove_epsilons`] | Reducing FST size |
//! | Path Finding | [`shortest_path()`], [`shortest_distance()`] | Decoding, scoring |
//! | Best strings | [`n_best_strings`] | N-best lists of words by best path or total mass |
//! | Transformation | [`reverse()`], [`project()`], [`invert()`] | FST manipulation |
//! | Construction | [`union()`], [`concat()`], [`closure()`], [`minimal_acyclic_acceptor`] | Building FSTs |
//!
//! # Complexity Summary
//!
//! | Algorithm | Time | Space | Requirements |
//! |-----------|------|-------|--------------|
//! | [`compose`](crate::algorithms::compose()) | $`O(V_1 V_2 E_1 E_2)`$ | $`O(V_1 V_2)`$ | — |
//! | [`determinize`](crate::algorithms::determinize()) | $`O(2^V)`$ worst | $`O(2^V)`$ | [`DivisibleSemiring`] |
//! | [`minimize`](crate::algorithms::minimize()) | $`O(2^V)`$ worst | $`O(2^V)`$ | [`DivisibleSemiring`] |
//! | [`minimize_hopcroft`](crate::algorithms::minimize_hopcroft()) | $`O(V \log V)`$ | $`O(V + E)`$ | Deterministic input, [`DivisibleSemiring`] (pushes weights) |
//! | [`merge_equivalent_states`](crate::algorithms::merge_equivalent_states()) | $`O(V \log V)`$ | $`O(V + E)`$ | Any `Eq + Hash` semiring; minimal on pushed deterministic input |
//! | [`shortest_path`](crate::algorithms::shortest_path()) | $`O(k E \log (k E))`$ all paths, $`O(k V (E + V \log V))`$ simple paths | $`O(k E)`$ all, $`O(k V)`$ simple | [`NaturallyOrderedSemiring`] |
//! | [`shortest_distance`](crate::algorithms::shortest_distance()) | $`O(V + E)`$ acyclic | $`O(V)`$ | — |
//! | [`n_best_strings`] | output-sensitive (see its docs) | subsets reached | [`RankedSemiring`], [`DivisibleSemiring`] |
//! | [`remove_epsilons`](crate::algorithms::remove_epsilons()) | $`O(V^2 + V E)`$ | $`O(V^2)`$ | [`StarSemiring`] |
//!
//! [`DivisibleSemiring`]: crate::semiring::DivisibleSemiring
//! [`NaturallyOrderedSemiring`]: crate::semiring::NaturallyOrderedSemiring
//! [`RankedSemiring`]: crate::semiring::RankedSemiring
//! [`StarSemiring`]: crate::semiring::StarSemiring
//!
//! # Core Operations
//!
//! ## Composition
//!
//! - [`compose()`] returns the composition $`T_1 \circ T_2`$ under the
//!   epsilon-sequencing filter; [`compose_with()`] takes a filter and
//!   [`ComposeOptions`]; [`compose_with_provenance()`] also returns the
//!   [`Provenance`](compose::Provenance); the [`compose`](mod@compose)
//!   module holds the filters, matchers, and on-demand composition.
//! - [`intersect()`] returns the intersection of two acceptors.
//! - [`difference()`] - Language difference $`L(A_1) - L(A_2)`$
//!
//! ## Optimization
//!
//! - [`determinize()`] - Convert NFST to DFST via weighted subset construction
//! - [`minimize()`] - State minimization using Brzozowski's algorithm; [`minimize_with`]
//!   runs its determinizations in parallel
//! - [`minimize_hopcroft()`] - $`O(n \log n)`$ minimization via partition refinement
//! - [`merge_equivalent_states()`] - partition refinement with the weights as they stand
//! - [`remove_epsilons()`] - Eliminate epsilon transitions
//! - [`connect()`] - Remove non-accessible and non-coaccessible states
//! - [`prune()`] - Weight-based arc and state pruning
//!
//! ## Path Algorithms
//!
//! - [`shortest_path()`] - Find k-shortest paths using Yen's algorithm
//! - [`n_best_strings`] - The n best distinct strings, by best path or by total mass
//! - [`shortest_distance()`] - Compute sum of path weights to each state
//! - [`shortest_distance_acyclic()`] - $`O(V+E)`$ algorithm for DAGs
//! - [`randgen()`] - Stochastic path generation
//!
//! ## Rational Operations
//!
//! - [`concat()`] - Concatenation: $`L_1 \cdot L_2`$
//! - [`union()`] - Union: $`L_1 \cup L_2`$
//! - [`closure()`] - Kleene star: $`L^*`$
//! - [`closure_plus()`] - Kleene plus: $`L^+`$
//!
//! ## Transformation
//!
//! - [`reverse()`] - Reverse arc directions and swap initial/final states
//! - [`project(, ProjectTape::Input)`], [`project(, ProjectTape::Output)`] - Project transducer to acceptor
//! - [`synchronize()`] - Synchronize input/output label timing
//! - [`push_weights()`], [`push_labels()`] - Push toward initial/final states
//! - [`reweight()`] - Reweight using potential function
//!
//! ## Utility
//!
//! - [`topsort()`] - Topological sort of states
//! - [`state_sort()`] - Sort states by BFS/DFS/topological order
//! - [`replace()`] - Replace labels with sub-FSTs
//! - [`structure::components()`] - Strongly connected components and condensation
//! - [`partition()`] - Partition states into equivalence classes
//! - [`weight_convert()`] - Convert between semiring types
//! - [`isomorphic()`], [`isomorphic_with()`] - Test FST structural equivalence
//!
//! # Symbol tables
//!
//! A machine may carry an input and an output
//! [`SymbolTable`](crate::utils::SymbolTable)
//! ([`Fst::input_symbols`](crate::fst::Fst::input_symbols),
//! [`Fst::output_symbols`](crate::fst::Fst::output_symbols)). Every
//! operation gives its result the tables the following rules name (OpenFst's
//! conventions). Two tables are *compatible* when either is absent or both
//! map the same keys to the same symbols
//! ([`symbols_compatible`](crate::utils::symbols_compatible)); an operation
//! that identifies two tapes refuses incompatible tables with
//! [`Error::IncompatibleSymbols`](crate::Error::IncompatibleSymbols).
//!
//! | Operation | Result's input table | Result's output table | Refuses |
//! |-----------|----------------------|-----------------------|---------|
//! | [`compose()`], [`compose_with()`], [`compose_with_provenance()`], [`compose::compose_parallel`], [`compose_bounded()`], [`compose::LazyCompose`], [`compose::compose_chain`] | left's input | right's output | left's output incompatible with right's input, unless [`ComposeOptions::check_symbols`] is `false` |
//! | [`intersect()`], [`difference()`] | left's input | right's output (as composition) | as composition |
//! | [`union()`], [`concat()`] | first operand's input, else second's | first operand's output, else second's | incompatible tables on either tape |
//! | [`invert()`] | the operand's output | the operand's input | |
//! | [`project()`] | the projected tape's | the projected tape's | |
//! | [`encode()`] | none (labels are codes) | none | |
//! | [`decode()`] | the encoded machine's input | the encoded machine's output | |
//! | [`replace()`], [`replace_bounded()`], [`LazyReplace`] | the root rule's input | the root rule's output | a rule's tables incompatible with the root rule's |
//! | every other operation that returns a machine (closure, reversal, trimming, sorting, condensation, determinization, minimization, epsilon removal, pushing, reweighting, pruning, synchronization, shortest paths, random generation, weight conversion, and their parallel forms) | the operand's input | the operand's output | |
//!
//! Multi-tape machines keep a table per tape: [`join`](crate::multitape::join)
//! gives the left operand's tables, then the right operand's but the shared
//! tape's, and refuses incompatible shared tapes;
//! [`auto_intersect`](crate::multitape::auto_intersect) refuses incompatible
//! intersected tapes. Reading an OpenFst file gives the machine the file's
//! tables, and writing one writes the machine's.
//!
//! # Usage Examples
//!
//! ## Basic Pipeline
//!
//! ```
//! use arcweight::prelude::*;
//!
//! // Create a simple FST
//! let mut fst = VectorFst::<TropicalWeight>::new();
//! let s0 = fst.add_state();
//! let s1 = fst.add_state();
//! fst.set_start(s0);
//! fst.set_final(s1, TropicalWeight::one());
//! fst.add_arc(s0, Arc::new(1, 2, TropicalWeight::new(0.5), s1));
//!
//! // Typical optimization pipeline
//! let connected: VectorFst<TropicalWeight> = connect(&fst)?;
//! let deterministic: VectorFst<TropicalWeight> = determinize(&connected)?;
//! let minimal: VectorFst<TropicalWeight> = minimize(&deterministic)?;
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! ## Speech Recognition Pipeline
//!
//! ```
//! use arcweight::prelude::*;
//!
//! // Compose grammar with lexicon (typical ASR pipeline)
//! fn build_decoder(
//!     grammar: &VectorFst<TropicalWeight>,
//!     lexicon: &VectorFst<TropicalWeight>,
//! ) -> Result<VectorFst<TropicalWeight>> {
//!     // G ∘ L composition
//!     let gl: VectorFst<TropicalWeight> = compose(grammar, lexicon)?;
//!
//!     // Optimize for runtime
//!     let det: VectorFst<TropicalWeight> = determinize(&gl)?;
//!     let min: VectorFst<TropicalWeight> = minimize(&det)?;
//!
//!     Ok(min)
//! }
//! # let mut g = VectorFst::<TropicalWeight>::new();
//! # let s = g.add_state(); g.set_start(s); g.set_final(s, TropicalWeight::one());
//! # let mut l = VectorFst::<TropicalWeight>::new();
//! # let s = l.add_state(); l.set_start(s); l.set_final(s, TropicalWeight::one());
//! # build_decoder(&g, &l)?;
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! # References
//!
//! The algorithms in this module are based on the following foundational works:
//!
//! \[1\] Mohri, M., Pereira, F., and Riley, M. 2002. Weighted finite-state transducers
//!     in speech recognition. *Computer Speech & Language* 16, 1 (January 2002), 69-88.
//!     DOI: <https://doi.org/10.1006/csla.2001.0184>
//!
//! \[2\] Mohri, M. 2009. Weighted automata algorithms. In *Handbook of Weighted Automata*,
//!     M. Droste, W. Kuich, and H. Vogler, Eds. Springer, 213-254.
//!     DOI: <https://doi.org/10.1007/978-3-642-01492-5_6>
//!
//! \[3\] Allauzen, C., Riley, M., Schalkwyk, J., Skut, W., and Mohri, M. 2007.
//!     OpenFst: A general and efficient weighted finite-state transducer library.
//!     In *Proceedings of the 12th International Conference on Implementation and
//!     Application of Automata (CIAA 2007)*, 11-23.
//!     DOI: <https://doi.org/10.1007/978-3-540-76336-9_3>

mod acyclic_builder;
mod arc_sort;
mod arc_sum;
mod arc_unique;
pub mod compose;
mod decode;
mod determinize;
mod difference;
pub mod distance;
mod encode;
pub mod expectation;
mod isomorphic;
mod minimize;
mod minimize_hopcroft;
mod nbest;
mod partition;
mod prune;
mod push;
mod randgen;
pub mod rational;
mod replace;
mod reweight;
mod rmepsilon;
mod shortest_path;
mod state_sort;
mod streaming;
pub mod structure;
mod synchronize;
mod weight_convert;

pub use acyclic_builder::{MinimalAcyclicBuilder, minimal_acyclic_acceptor};
pub use arc_sort::{ArcSortType, arc_sort};
pub use arc_sum::arc_sum;
pub use arc_unique::arc_unique;
pub use compose::{
    ComposeOptions, compose, compose_bounded, compose_bounded_with, compose_parallel, compose_with,
    compose_with_provenance, intersect,
};
pub use decode::{decode_linear_fst, decode_linear_fst_input, decode_linear_fst_output};
pub use determinize::determinize;
pub use difference::difference;
pub use encode::{EncodeTable, decode, encode};
pub use isomorphic::{IsomorphicOptions, isomorphic, isomorphic_with};
pub use minimize::{MinimizeOptions, minimize, minimize_with};
pub use minimize_hopcroft::{merge_equivalent_states, minimize_hopcroft};
pub use nbest::{NBestOptions, n_best_strings};
pub use rational::{ProjectTape, closure, closure_plus, concat, invert, project, reverse, union};
pub use structure::{condense, connect, topological_order, topsort};
pub mod parallel;
pub use distance::{
    DistanceQueue, ShortestDistanceOptions, is_acyclic, shortest_distance,
    shortest_distance_acyclic, shortest_distance_acyclic_reverse, shortest_distance_auto,
    shortest_distance_with, shortest_distance_with_queue,
};
pub use partition::partition;
pub use prune::{PRUNE_DELTA, PruneConfig, PruneMeasure, PruneReference, PruneStateOrder, prune};
pub use push::{PushConfig, push, push_labels, push_labels_to_final, push_weights};
pub use randgen::{RandGenConfig, randgen};
pub use replace::{
    LazyReplace, ReplaceConfig, ReplaceFst, ReturnArcType, from_string_rules, replace,
    replace_bounded, validate_grammar,
};
pub use reweight::{ReweightType, reweight};
pub use rmepsilon::{
    EpsilonProvenance, remove_epsilons, remove_epsilons_with, remove_epsilons_with_provenance,
};
pub use shortest_path::{
    PathSet, ShortestPathConfig, lexicographic_shortest_path, most_probable_path, shortest_path,
    shortest_path_single,
};
pub use state_sort::{StateSortType, state_sort};
pub use streaming::StreamingShortestPath;
pub use synchronize::synchronize;
pub use weight_convert::{ConvertWeight, convert_semiring, try_weight_convert, weight_convert};
