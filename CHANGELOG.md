# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Entries for the Python package, the build, and the release process. Entries for the
library's algorithms are added by the kernel workstream. **Breaking** marks a change that
requires code using 0.3.0 to change; `docs/capability-map/` maps every 0.3.0
Rust item, example, Python entry point, feature and benchmark to its 0.4.0 form, and `docs/migration-0.4.md`
lists every renamed or replaced Rust and Python item.

### Added

- The lazy machines (`LazyFstImpl`, `StreamingLazyFst`, `EvictingCacheFst`) store the
  states that leave their cache to a `MemoryMappedProvider` given by
  `with_memory_provider`, and load them back before computing them; write their cache to
  a checkpoint file (`enable_checkpointing`, `checkpoint`, format in the `LazyFstImpl`
  docs) and read it back (`restore_checkpoint`), also in another machine; prefetch the
  targets of a computed state's arcs (`CacheConfig::enable_prefetching`); store cached
  arcs packed (`CacheConfig::enable_state_compression`); and report hits, misses, hit
  rate, prefetches, provider loads and evictions (`cache_stats`, `performance_stats`).
  `flush` reports a failure of work done during reads.
- `SetGallic`, OpenFst's union Gallic weight (`GALLIC`): a set of (string, weight) pairs
  whose sum keeps every string; `UnionGallicWeight<W>` is `GallicWeight<W, SetGallic>`,
  built with `singleton` / `from_pairs` and read with `pairs()` / `num_pairs()`;
  `into_union()` lifts a pair into a set. Sets serialize with a `set_tag` of `u64::MAX`;
  reading one layout as the other is an error.
- GPU (`gpu` feature): shortest distance for single machines and batches in the tropical,
  log and probability semirings (`GpuContext::shortest_distance`,
  `shortest_distance_batch`), relaxation and path sums over a `GpuGraph`, the CPU or GPU
  choice through `algorithms::distance::{Backend, shortest_distance_on}`, `GpuOptions` and
  `GpuLimits`, `batch_reduce_sum` and `batch_log_sum_exp`, `Error::GpuUnsupported`, and
  the `gpu_report` example, which runs the GPU tests and times every GPU path against the
  CPU on the machine it runs on. CI tests the GPU feature on Metal and software Vulkan.
  Browser WebGPU requires asynchronous device polling, while ArcWeight uses blocking
  `pollster` and `poll(wait)` calls.
- `Tropical64Weight`, `Min64Weight` and `Max64Weight`: the tropical, min and max semirings
  over `f64`, with the laws, star, division and order of their 32-bit forms, for costs `f32`
  cannot hold. `Tropical64Weight` is read and written as OpenFst's `tropical64` arc type
  (`TropicalWeightTpl<double>`; `standard` files read widened exactly), serialized with
  rkyv (`serialize_tropical64_fst`, `deserialize_tropical64_fst`,
  `access_archived_tropical64_fst`, `write_tropical64_rkyv`, `read_tropical64_rkyv`, in the
  `f64` layout shared with log), and has SIMD operations at the SSE2, AVX2 and AVX-512
  levels. All three have array encodings, and conversions to and from the 32-bit, log and
  Boolean weights; the lossless compactors and `CsrFst` keep their values.
- `CsrFst`, `ConcurrentFst`, `OptimizedFst`, `LazyFstImpl` and `StreamingLazyFst` carry
  input and output symbol tables (`with_symbols` on `CsrFst` and the lazy types).
- Python: every semiring is selectable for a machine: `Fst("tropical" | "log" |
  "probability" | "real" | "boolean" | "integer" | "min" | "max" | "unit")`, with each
  semiring's value convention documented on `arcweight.Semiring`.
- Python: NumPy interchange in the core crate's versioned schema (`MachineArrays`,
  `Fst.to_arrays`, `Fst.from_arrays`, `MultiTapeFst.to_arrays`/`from_arrays`), one
  `SymbolTable` per tape carried by machines and arrays. `MachineArrays.from_numpy` takes
  the `schema_version` the arrays were written in and refuses any version but
  `ARRAY_SCHEMA_VERSION` (2), naming it.
- Python: sigma, rho and phi (failure) matching in composition: `SpecialMatcher`
  (`sigma`, `rho`, `phi(label, self_loops=)`, `on("left" | "right")`,
  `with_rewrite("auto" | "always" | "never")`) as the `special=` keyword of `compose`,
  `compose_with_provenance`, `compose_with_provenance_stats`, `compose_chain` and
  `LazyComposition`. `ProvenanceArrays.final_arc_offsets` and `final_arc_indices` list
  the failure arcs whose weights multiply into an output final weight.
- Python: every composition filter of the core crate as a `method=` of `compose` and
  `compose_with_provenance` (`"alt_sequence"`, `"match"`, `"trivial"`, `"null"`,
  `"push_weights"`, `"push_labels"`, beside `"default"` and `"lookahead"`), and
  `matcher="auto" | "sorted"` (`ComposeOptions::matcher`) on every function that takes
  `special=`.
- Python: `compose_three(a, b, c, method=, outer_method=, max_states=, max_work=,
  check_symbols=, matcher=)`, three-way composition (`ThreeWayCompose`) under any pair of
  the exact epsilon filters, returning the machine and provenance over the three leaves;
  under the default filters they are those of `compose_chain`.
- Python: `isomorphic(a, b, *, max_work=)` compares the parts reached from the start states
  and raises `WorkBudgetExceededError` when the search exceeds its budget.
- Python: `n_best_strings(fst, n, tape=, max_work=, closure=, ...)`: the n best distinct
  strings of one tape with their weights, best first, for tropical, log and probability
  machines; checked against enumeration of every path.
- Python: `minimize(fst, parallel=True)` runs both determinizations of Brzozowski's
  construction in parallel (`minimize_with`) and returns the machine `minimize(fst)`
  returns.
- Python: `with_rewrite("auto")` decides from what the operand with the special arcs
  knows without expansion, so a `LazyReplace` operand of `LazyComposition` stays on
  demand; when a grammar's acceptance is unknown, expansion raises `InvalidMachineError`
  at a matched special arc with the special label on both tapes.
- Python: provenance and index maps as NumPy arrays: `compose_with_provenance`,
  `compose_chain` (n-way composition), `LazyComposition` with `expand_with_provenance`,
  `union_with_provenance`, `concat_with_provenance`, `closure_with_provenance`,
  `project_with_provenance`, `invert_with_provenance`, `reverse_with_provenance`,
  `topsort_with_provenance`, `connect_with_provenance` (with `StateMap`), `components`,
  `epsilon_components`, `topological_order`.
- Python: `MultiTapeFst`, `join`, `auto_intersect`, `join_on`, `invert`.
- Python: structural plans (`compile_plan`, `Recipe`, `Plan`), work budgets (`max_work=`
  on compositions, `WorkBudgetExceededError`), composition statistics
  (`compose_with_provenance_stats`, `ComposeStats`).
- Python: `ObservedEvaluator`: evaluation of a recipe with every tape observed, without
  building the plan, one shared expansion per batch, equal to `compile_plan` followed by
  `Plan.evaluator()`.
- Python: plan evaluation: `Plan.evaluator()` returns a `PlanEvaluator` (kept on the Rust
  side, reusable) whose `evaluate(weights)` gives the total, its logarithm, a residual, the
  gradient of the log total with respect to every leaf weight and expected counts, in the
  log or real semiring; `evaluate_many` (one plan, many weight vectors) and
  `evaluate_batch` (many plans) run in parallel with the GIL released once;
  `compile_plan_batch`; `DivergenceError` for a divergent or non-converging closure.
- Python: `most_probable_path` (the route for real, probability and log weights, where
  `shortest_path` is undefined); `replace(..., max_depth=)` bounds recursive grammars;
  `compose_bounded(a, b, max_states)` truncates and returns `(Fst, complete, ComposeStats)`.
- Python: `read_openfst`/`write_openfst` handle log machines (`log` and `log64` arcs) and
  carry symbol tables; files are OpenFst's own format, checked against files OpenFst
  wrote.
- Python: shortest distances with the component-wise algorithm's options (`closure`,
  `queue`, `delta`, `max_relaxations`, `exact_threshold`, `reverse`),
  `shortest_distance_f64`, and `total_weight`, `arc_posteriors`, `entropy`,
  `expectation`, `variance`.
- Python: exception hierarchy `arcweight.errors` (`StateError`, `SemiringError`,
  `InvalidMachineError`, `AlgorithmError`, `BudgetExceededError`, `FormatError`,
  `SymbolTableError`), each also a subclass of the matching built-in exception.
- Python: type stubs and `py.typed`; docstrings with examples that run as tests.
- Python: `weight_convert` takes any Python callable and a target semiring; a callable
  that raises stops the conversion with its exception.
- Python: `convert_semiring(fst, semiring)` converts every weight to the weight of the same
  value in another semiring (log, probability, real, integer, tropical, Boolean) and raises
  `InvalidMachineError` naming a weight the target cannot hold, `SemiringError` for a pair
  without such a conversion.
- Python: weights per input machine for plan evaluation: `Plan.input_weights()`,
  `PlanEvaluator.evaluate_inputs` and `evaluate_inputs_many`,
  `ObservedEvaluator.input_weights()`, `evaluate_inputs` and `evaluate_inputs_many`, and
  `InputEvaluation`: one `(arcs, finals)` float64 pair per input in, gradients and counts
  in the same layout out, equal to the flat-vector forms.
- Python: `ObservedEvaluator.new_pushed` (compiles each observation into the recipe) and
  `ObservedEvaluator.shares_expansion`; `Recipe.condition(..., drop_tape=True)` omits the
  conditioned tape from the result.
- Python: `LazyReplace(root, rules, max_states=)`, a grammar expanded on demand, which
  `LazyComposition` accepts as an operand (grammars with recursion that is not
  right-linear compose with a machine that restricts them to a finite part).
- Python: `read_openfst` reads OpenFst `const` files and files written with OpenFst's
  `--fst_align` (aligned `vector` and `const`); `read_openfst_far` and
  `write_openfst_far(..., far_type="sttable" | "stlist")` read and write OpenFst FAR
  archives, checked against archives OpenFst wrote and read by OpenFst.
- Python: `read_far`, `write_far` (whole archives), `Fst.paths`, `FstProperties.true_properties`.
- Wheels for Linux aarch64 and musllinux, macOS x86_64 and arm64, and Windows, each an
  abi3 wheel for CPython 3.11 and later, smoke-tested before upload.
- `arcweight::FastAlloc` (with `fast-alloc`): mimalloc for binaries that opt in.
- The capability maps (`docs/capability-map/rust.tsv`, `python.tsv`): every public item,
  example, Python entry point, Cargo feature and benchmark of 0.3.0 with its status, 0.4.0
  form and migration note; `docs/migration-0.4.md` is generated from them and CI checks
  that it is current and that every form exists in the documentation or the stubs.
- A benchmark suite with seeded inputs (`benches/suite`), CodSpeed instruction-count
  benchmarks on pull requests, and a comparison with rustfst and OpenFst on Linux, Windows
  and macOS runners (the libraries interleaved, results checked for weights as well as
  structure), a before/after mode for two commits, and the crossover of each parallel
  entry point run in parallel against the same entry point run on one thread, with the
  library's sequential form for reference (`bench-compare/`, `bench.yml`).
- `parallel::ParallelFunction`: a size threshold for each parallel entry point
  (`compose_parallel` and the functions of `algorithms::parallel`), below which the entry
  point runs its algorithm on the calling thread, with the same result. The defaults are
  the crossovers measured on the Linux, Windows and macOS runners (the largest of the three,
  or never in parallel where a runner measured none; `docs/benchmarks.md`), and
  `set_threshold` sets them for the process.
- `SemiringProperties::zero_sum_free`, declared by every semiring and checked against a
  search over sample weights, and `DivideType`.
- `PushLabelsFilter`: a composition filter that reads the right machine's arc for a label
  the left machine must output next as early as the left epsilon move before it
  (OpenFst's label pushing), with the composed relation unchanged under every inner filter.
- Sigma, rho and phi (failure) matching in composition, on either operand:
  `ComposeOptions::special` takes a `SpecialMatcher` (`sigma`, `rho`, `phi`, `on`,
  `with_rewrite`) with `SpecialKind` (`Sigma`, `Rho`, `Phi { self_loops }`), `MatchSide`
  and `RewriteMode` (`Auto`, `Always`, `Never`), following OpenFst's `SigmaMatcher`,
  `RhoMatcher` and `PhiMatcher`. It works in eager, on-demand, parallel and chained
  composition, and its provenance lists the failure arcs a composed arc or final weight
  followed. A phi label of 0 makes epsilon arcs failure arcs. Unlike OpenFst's sequence
  filter, which can lose paths there, composition keeps every path. Refused with
  `Error::Precondition`: a cycle of failure arcs, two failure arcs at one state, the other
  operand writing the special label, sigma or rho on label 0, a filter that cannot follow
  special matching (`ComposeFilter::admits_special_matching`, false for the lookahead,
  push-weights and push-labels filters), and an unsorted state under the sorted matcher.
- `Provenance::final_arc_sources` and `ArcSource::final_arc_leaves`: the leaf arcs whose
  weights multiply into an output final weight. Composition follows these arcs when a phi
  chain leads to a final state. `ArcSource::leaf_arc_weight` and
  `ArcSource::leaf_final_weight` return the weight of a leaf factor.
- `ArcSource::known_acceptor`: whether a source is an acceptor, when that is known without
  expanding on-demand states. A `Leaf` answers from its machine's properties, a
  `LazyCompose` when both operands are acceptors, and a `LazyReplace` when every rule is.
  `RewriteMode::Auto` decides from it, as OpenFst's matchers decide from
  `Properties(kAcceptor)`. It reads nothing of an on-demand operand, so an infinite one
  stays on demand. Where acceptance is unknown, composition refuses with
  `Error::Precondition` at the first matched special arc whose other label is also the
  special label (an acceptor reads such an arc as x:x, a transducer as x:special) and
  composes everywhere else. `RewriteMode::Always` or `Never` states the choice.
- `MinimizeOptions` and `minimize_with`. With `parallel`, the two determinizations of
  Brzozowski's minimization run as `determinize_parallel`. The result is the machine
  `minimize` returns for any number of threads.
- `ThreeWayCompose` and `compose_three`: the 3-way composition of Allauzen and Mohri
  (CIAA 2008). It matches the outer machines' arcs together against the middle one, so it
  forms no arc or state of the left pair's composition that the right machine cannot read.
  The result is the nested composition under the same two filters, with the same states,
  arcs, weights to the last bit, and provenance. Operands may be compositions, and any
  epsilon filter can serve at either node. Sigma, rho, and phi labels are matched at either
  node and on either side (`ComposeOptions::special` for both nodes,
  `ThreeWayCompose::with_specials` for each), with the nested composition's results and
  refusals. A special label on the middle machine's output is matched laterally: the composed
  arcs of the left and middle machines are formed by the labels the right machine reads, and
  a right machine state whose special and failure arcs read finitely many labels is matched
  on those alone.
- `EpsilonFilter`, `EpsilonSummary` and `MoveKind`: the decisions of `SequenceFilter`,
  `AltSequenceFilter` and `MatchFilter`, read from whether each operand state offers
  shared epsilons. Their `ComposeFilter` implementations call these, with unchanged results.
- `n_best_strings` and `NBestOptions`: the n best distinct strings of either tape, cyclic
  machines and epsilons included, each with the ⊕ of its paths, so by best path in the
  tropical semiring and by total mass in the log and probability semirings. The machine is
  determinized on demand under a best-first search bounded by distances to the final
  states (Mohri and Riley, ICSLP 2002); `max_work` bounds the search.
- `RankedSemiring`: a total order in which a sum is at least as good as its summands,
  implemented by the tropical, log and probability weights.
- `push_labels_to_final` (Python `push_labels_to_final`): output label pushing toward the
  final states, OpenFst's `Push` with `kPushLabels` and `REWEIGHT_TO_FINAL`. Each final
  state emits, after its paths end, the longest common suffix of the output strings into
  it; strings longer than one label are emitted on chains of new states.
- `MinimalAcyclicBuilder` and `minimal_acyclic_acceptor`: the minimal acyclic acceptor of
  words given in lexicographic order, built incrementally (Daciuk, Mihov, Watson and Watson,
  Computational Linguistics 2000) without holding more than the minimal acceptor and the
  last word's path. A word out of order, or containing epsilon, is refused with
  `Error::Precondition` and leaves the builder unchanged. The result is the machine
  `determinize` then `minimize` give for the union of the words, up to state numbering.
- Differential tests against OpenFst (`tests/golden/openfst_algorithms.txt`, written
  through pynini) for `determinize`, `minimize`, `minimize_hopcroft` (unweighted), `push`
  (weights, and labels in both directions), `isomorphic`, `remove_epsilons`, `prune`, `connect`, `topsort`, the rational
  operations, arc sorting, `arc_sum`, `arc_unique`, shortest distances, `synchronize`,
  `intersect`, `difference`, `reweight`, `encode`, `shortest_path` over all paths (the n
  best paths, and on acceptors without epsilons the n best strings) and `prune`'s `npath`,
  in the tropical and log semirings. Each compares at the strongest level that holds: the
  same machine; the same machine up to state numbering or arc order, where OpenFst numbers
  or orders differently; or the same relation, where the constructions differ. Tropical
  weights compare exactly; log weights within `1e-9` relative, or within OpenFst's
  quantization of subset weights for `determinize`.
- `merge_equivalent_states` and `parallel::merge_equivalent_states_parallel`: the
  coarsest partition refinement of a machine with its weights as they stand, for every
  semiring with `Eq + Hash`. The result is minimal on deterministic machines whose weights
  are already pushed.
- `Semiring::quantize`, rounding real-valued weights to a grid as OpenFst's `Quantize`
  does (tropical, log, probability, real and product weights; the default returns the
  weight unchanged).
- `BooleanWeight` implements `DivisibleSemiring`: `a / true = a`, and division by `false`
  is undefined.
- `isomorphic_with` and `IsomorphicOptions`: isomorphism with a work budget
  (`max_work`), exceeded with `Error::WorkBudgetExceeded`.

### Changed

- **Breaking**: the lazy machines' configuration holds only what each type reads.
  `CacheConfig` (read by `LazyFstImpl`, `StreamingLazyFst` and `EvictingCacheFst`) keeps
  `max_cached_states`, `memory_limit`, `eviction_policy` and `enable_prefetching`, and
  gains `enable_state_compression`, moved from `LazyStreamingConfig` (default `false`).
  `CacheConfig::streaming_config` moves to the argument of `LazyFstImpl::enable_streaming`
  and `StreamingLazyFst::new`, which already took one; `CacheConfig::enable_memory_mapping`
  becomes `with_memory_provider(provider)` on each type, so mapping without a provider
  cannot be expressed. `LazyStreamingConfig` keeps `stream_buffer_size`,
  `checkpoint_interval` and `memory_checkpoint_threshold`;
  `LazyStreamingConfig::enable_streaming` becomes `LazyFstImpl::enable_streaming` and
  `disable_streaming` (a `StreamingLazyFst` always streams). To migrate: move
  `enable_state_compression` into the `CacheConfig`, drop `streaming_config`,
  `enable_memory_mapping` and `enable_streaming`, call `with_memory_provider` where
  mapping was enabled, and `enable_streaming` on a `LazyFstImpl` that streamed.
  `CacheStats` gains `provider_states`, and `CachePerformanceStats` gains `prefetches`
  and `provider_loads`.
- **Breaking**: `LazyFstImpl::checkpoint` returns `Result<usize>`, the states written,
  and refuses with `Error::InvalidOperation` unless `enable_checkpointing` named a file
  (it emptied the cache of a streaming machine and did nothing otherwise).
- **Behaviour**: `LazyFstImpl::enable_streaming` leaves the cache configuration as it is
  (it set `max_cached_states` to `stream_buffer_size` and turned memory mapping on); while
  streaming, the cache holds at most the smaller of the two, and is checkpointed every
  `checkpoint_interval` computed states and past `memory_checkpoint_threshold` bytes.
- **Behaviour**: the parallel entry points run on the calling thread on inputs below their
  size threshold (`ParallelFunction`), and `parallel_relax_arcs`,
  `shortest_distance_parallel` and `merge_equivalent_states_parallel` at every size unless
  their threshold is set, since a reference runner measured no size at which their
  parallel run was faster. Results are unchanged. To run an entry point in parallel at every
  size, as before, call `ParallelFunction::set_threshold(0)` on it.
- **Breaking**: the minimum supported Rust version is 1.87 (0.3.0: 1.85), the oldest Rust
  that builds wgpu 31, which the `gpu` feature uses.
- **Behaviour**, library (`gpu` feature): wgpu 31.0.1 and pollster 1.0.3;
  `batch_reduce_min` is one dispatch; `+inf` absorbs `reduce_sum` and
  `elementwise_{add,mul}` (IEEE arithmetic gave NaN for `inf * 0`); `create_weight_buffer`
  refuses NaN, `-inf` and magnitudes above 2^100; an operation whose result could overflow
  `f32` is refused; the device is requested with the adapter's limits instead of WebGPU's
  defaults; a kernel the backend rejects is an error (`Error::GpuUnsupported`), not a
  panic; `GpuContext` is `Send + Sync`.
- **Behaviour**, library: the varint, delta, Huffman and context compactors store their
  arcs packed (3 to 7 bytes and a weight per arc), and `DeltaCompactor` stores differences
  from the previous arc; the measured sizes are in the `CompactFst` documentation, and
  `storage_bytes` and `compression_ratio` report the smaller sizes. `VectorFst` memory in
  compression ratios is a byte model of its layout, the same on every target and feature
  set. **Breaking**: `CompactFst::state_elements` returns `Cow<'_, [C::Element]>`;
  `ContextData::VarInt` fields are `u32`; `DeltaElement::Delta::weight` is `Option<W>` and
  `DeltaCompactor::apply_delta` returns `Option<Arc<W>>`; `Compactor` has the defaulted
  methods `packs`, `pack` and `unpack`, and `CompactFst::compactor()` returns the compactor.
- **Behaviour**, library: `synchronize` refuses a transducer of unbounded delay in linear
  time before the construction (it could exhaust memory first).
- **Behaviour**, library and Python: shortest distance gives zero, in place of an error,
  to states whose divergent cycles lie on no path from the start state (forward) or to a
  final state (reverse).
- **Behaviour**, library and Python: a tropical or log weight of minus infinity (an
  infinite mass) is a weight, not the semiring's zero: a state whose final weight is `-inf`
  is final, and an arc of weight `-inf` is kept. Only `+inf` is zero, as in OpenFst.
  Migration: code that used `-inf` to mean "no path" uses `+inf`, the semiring's zero.
- **Behaviour**, library and Python: a plan with no accepting path is its start state alone
  (one state, not final, no arcs, every provenance leaf state `-1`, one acyclic component)
  instead of a machine with no states. Migration: test for an empty relation by the
  absence of final states or by the evaluated total (`Evaluation.log_total == -inf`), not
  by `num_states == 0`.
- **Behaviour**, library and Python: `compile_plan` pushes an observation into the recipe
  (conditions the operands that read the observed tapes before combining them) when the
  unobserved expansion costs more than `plan::PROBE_WORK_PER_CELL` (64) moves and states
  per observation cell, and `Plan.stats` counts the form actually built, so the same
  request reports smaller numbers when pushing applies. The plan's relation, provenance
  layout, totals and gradients are unchanged. Migration: none; budgets sized from old
  statistics stay sufficient.
- **Behaviour**, library and Python: `ObservedEvaluator` compiles an observation whose
  dense product of states and positions exceeds the state budget instead of refusing it,
  and falls back to compiling each observation when the unobserved expansion exceeds a
  budget or a delay bound; it refuses an observation exactly when `compile_plan` with that
  observation refuses it. Migration: code that relied on `BudgetExceededError` for a large
  observation passes a smaller `max_states` to the plan path's limit, or checks
  `shares_expansion`.
- **Behaviour**, library: machines carry their symbol tables through every operation by
  OpenFst's rules (`Fst::input_symbols`, `MutableFst::set_input_symbols`, ...), and
  composition, intersection, difference, union, concatenation, join, auto-intersection,
  replacement and the plan's union and concatenation refuse incompatible tables with
  `Error::IncompatibleSymbols` (Python `SymbolTableError`). `read_openfst` and
  `from_arrays` attach tables; `write_openfst` writes them. Migration: give operands
  compatible tables, or compose with `ComposeOptions { check_symbols: false, .. }`.
- **Behaviour**, Python: an `Fst`, `MultiTapeFst`, `ConstFst` or `MachineArrays` keeps a
  `SymbolTable` as it was when attached, as OpenFst's `SetInputSymbols` does: a symbol added
  to the table afterwards (or `clear`) changes the table, not the machines it was attached
  to; assigning it again gives a machine the change. Reading a machine's table returns the
  attached object while that object is unchanged (`fst.input_symbols is table`) and an equal
  new object once it has changed. The tables are the core crate's, so every operation checks
  and carries them by the library's rules above, with `IncompatibleSymbolsError` (a
  `SymbolTableError`) and `check_symbols=False` on `compose`, `compose_with_provenance`,
  `compose_with_provenance_stats`, `compose_chain`, `compose_bounded` and
  `LazyComposition` (which checks when it is constructed). Union and concatenation check
  both tapes and take the first operand's table per tape or else the second's;
  composition, intersection and difference check the first operand's output table against
  the second's input table and take the first operand's input table and the second's
  output table; `join`, `join_on` and `auto_intersect` check the identified tapes;
  `replace`, `LazyReplace` and a `LazyReplace` operand of `LazyComposition` carry the
  rules' tables; `decode` restores the encoded machine's tables (or keeps the decoded
  machine's own where the encoder kept none); `read_openfst_far` keeps each entry's
  tables. Migration: attach a table to a machine after its last change, or attach it again
  after changing it.
- **Behaviour**, library and Python: the tropical star of a negative cost is minus infinity
  (it returned the cost), the star of `+inf` is `0`, and the probability star of a negative
  value is `+inf`; `StarSemiring::star` is the total form of `closure`. Migration: none for
  well-defined closures; a divergent closure is now visible as an infinite mass.
- **Behaviour**, library: the default variant of `GallicWeight<W, V>` is `LeftGallic`,
  the default of OpenFst's `GallicWeight` template (`GALLIC_LEFT`) and the variant 0.3.0's
  default `UnionGallic` already computed: `GallicWeight<W>` and `StandardGallicWeight<W>`
  keep their 0.3.0 values and layout, and 0.3.0 files of the default read back as the
  default. `UnionGallic` is deprecated: an alias of `LeftGallic`, its sum is the longest
  common prefix, not a union. Products with zero, the operators and zero of every variant,
  the order of `MinGallic` and the distributivity and commutativity flags of every variant
  follow their definitions. Gallic weights are not exposed in Python.
- **Behaviour**, library and Python: the iterative shortest distance keeps contributions
  smaller than `delta` instead of dropping them, so its results agree with the exact
  solution within the stated tolerance. Migration: none.
- **Behaviour**, library: `HuffmanCompactor` builds prefix-free codes for every input
  (some inputs decoded wrongly); `CompactFst` streaming construction, external storage,
  the LZ4 and context compactors do what their documentation says, and the compression
  figures in the documentation are measured. `CompactFst::stream_construct` returns
  `Result<usize>`. Eleven compact element types that had no public path are re-exported
  from `fst`. Migration: handle the `Result` of `stream_construct`.
- **Breaking**, library: `plan::Recipe::Condition` has a field `drop_tape`; struct literals
  add `drop_tape: false` for the previous behaviour.
- **Breaking**, library: composition is exact in every semiring (the epsilon-sequencing
  filter is the default), so results over non-idempotent semirings with epsilons on both
  tapes change to the defined relation, and machines are smaller. Bounded composition of
  empty operands gives the empty machine (0.3.0: an error).
- **Breaking**, library: `io::read_openfst::<M, R>` is `read_openfst::<W, M, R>` (the weight
  type first) and `write_openfst` writes OpenFst's real `vector` layout (0.3.0 files were
  not readable by OpenFst). Migration: add the weight type to turbofish calls; rewrite
  stored 0.3.0 "OpenFst" files with `read_openfst` of 0.3.0 and `write_openfst` of 0.4.0.
- **Breaking**, library: `StringWeight` stores an explicit zero (`None` in its serde form);
  0.3.0 binary files holding string weights encoded zero as `[255]`. Migration: re-save
  such files; read them with 0.3.0 first.
- **Breaking**, library and Python: `ShortestPathConfig` has a third field, `paths:
  PathSet`. `PathSet::All`, the default, ranks every accepting path, cycles included, as
  OpenFst's `ShortestPath` does, so that on a machine with a cycle on an accepting path
  the n best may go round it; `PathSet::Simple` ranks the paths that visit no state twice
  (Yen's algorithm), which `shortest_path` with `n > 1` ranked before. Migration: add
  `..Default::default()` to struct literals, and `paths: PathSet::Simple` (Python
  `paths="simple"`) to keep the loopless paths.
- **Breaking**, library: `push` with `push_labels` pushes labels in the direction of
  `push_to_initial`, as OpenFst's `Push` does. With `push_to_initial: false` it pushed
  weights toward the final states and labels toward the start state, silently; now both
  go toward the final states (`push_labels_to_final`). Migration: for both toward the
  start state, set `push_to_initial: true`; for weights toward the final states and labels
  toward the start state, run `push` without `push_labels` and call `push_labels` on its
  result.
- **Behaviour**, library and Python: `shortest_path` with `n > 1` returns exactly the
  paths found, as a tree; parallel arcs are distinct paths; `unique` compares strings
  (epsilon dropped, where OpenFst's `unique` reads it as a symbol). Single-best `shortest_path` is correct on cyclic machines with
  negative costs and refuses an improving cycle on an accepting path
  (`Error::Precondition`, Python `InvalidMachineError`). Shortest path over real and
  product weights is refused; use `most_probable_path` or `lexicographic_shortest_path`.
- **Behaviour**, library and Python: `most_probable_path` refuses a negative real weight
  with `Error::Precondition` (Python `InvalidMachineError`), not `SemiringRequirement`.
- **Behaviour**, library and Python: `replace` expands right-linear recursive grammars and
  refuses other recursion with an error naming the cycle; `replace_bounded` (Python
  `max_depth=`) or `LazyReplace` read such grammars.
- **Behaviour**, library: `CompactFst` works with every algorithm that reads its arcs
  (`arcs_slice` returned an empty slice); `RunLengthCompactor` forms runs;
  `QuantizedCompactor` keeps infinities and NaN. Migration: none.
- **Breaking**, library: `CompactFst::clear_arc_cache` takes `&mut self`;
  `RunLengthElement::Run` has three new fields; `RunLengthCompactor::default()` has
  threshold 0.0 (0.1 had no effect); `QuantizedCompactor::new` needs `levels >= 4` and a
  valid range (`try_new` returns the error).
- **Breaking**, Python: plan budgets (`compile_plan`, `compile_plan_batch`,
  `ObservedEvaluator`) of `None` are the library's defaults, not unlimited. Single-best
  `shortest_path` is correct on cyclic machines with negative weights and refuses an
  improving cycle on an accepting path (`InvalidMachineError`); parallel determinization
  keeps output labels; property flags are corrected and `FUNCTIONAL` may be unknown;
  `replace` expands right-linear recursive grammars without `max_depth`.
- **Breaking**, Python: `compose_bounded` returns `(Fst, complete, ComposeStats)` instead
  of the machine alone. `shortest_path` with `n > 1` returns exactly the paths found, as a
  tree, and `unique=True` means distinct strings; it refuses the real semiring (use
  `most_probable_path`). `most_probable_path` refuses a weight without probability mass
  with `InvalidMachineError`. `read_binary` refuses a weight record with unread bytes.
  `MachineArrays` import reads the NumPy buffers in place (no copy) when the machine is
  built, so writes made to them after `from_numpy` are seen then.
- **Breaking**, Python: `minimize(method="hopcroft")` pushes weights before the
  refinement and returns minimal machines; it takes the tropical, log, probability, real
  and boolean semirings. `minimize(method="merge")` refines the weights as they stand
  (`merge_equivalent_states`, or `merge_equivalent_states_parallel` with `parallel=True`)
  in every semiring with hashable weights. Migration: integer machines minimized with
  `method="hopcroft"` use `method="merge"`.
- **Breaking**, Python: the minimum Python version is 3.11 (3.8, 3.9 and 3.10 have reached
  their end of life). The package is built with PyO3 0.30 and maturin 1.16.
- **Breaking**, Python: `VectorFst` is `Fst`; `set_start(s)` is `fst.start = s`;
  `num_states()`, `num_arcs_total()` are the properties `num_states`, `num_arcs`;
  `num_arcs(s)` is `num_arcs_of(s)`; weights are plain Python scalars (the weight classes
  remain for semiring arithmetic and are accepted as weights).
- **Breaking**, Python: algorithm variants are options of one function:
  `compose(method=..., max_states=...)` (was `compose_with_lookahead`, `compose_parallel`,
  `compose_bounded`), `determinize(parallel=...)`, `minimize(method="hopcroft",
  parallel=...)`, `shortest_distance(method="acyclic" | "auto" | "parallel", reverse=...)`,
  `shortest_path(method="single")`, `project(fst, "input" | "output")`,
  `closure(plus=...)`. The `_py` function names are the plain names (`read_text`, ...).
- **Breaking**, Python: errors are specific exception types instead of `RuntimeError`;
  `FstProperties.has_property` raises `ValueError` for an unknown name instead of
  returning `False`.
- **Breaking**: the `fast-alloc` feature no longer installs a global allocator in every
  program that depends on ArcWeight; a program opts in with `arcweight::FastAlloc`.
- Optional dependencies are private to their features: the implicit features `rayon`,
  `bincode`, `rkyv`, `memmap2`, `wgpu`, `pollster`, `bytemuck`, `mimalloc` are gone; use
  `parallel`, `serde`, `zero-copy`, `gpu`, `fast-alloc`.
- The library no longer depends on `anyhow` (an example's development dependency) or
  `indexmap` (unused).
- The release profile unwinds on panic, so a panic in the Python extension raises
  `pyo3_runtime.PanicException` instead of aborting the interpreter.
- Artifacts built in the repository (wheels, benchmarks) no longer require AVX2 or the
  build machine's CPU: `.cargo/config.toml` sets no `target-cpu`.
- The workspace has one version, in `[workspace.package]`; `Cargo.lock` is committed.
- Releases are tag-driven and publish to crates.io and PyPI by trusted publishing
  (`PUBLISHING.md`); a failed upload fails the release.
- **Breaking** `DivisibleSemiring::divide` takes the side of the product it undoes,
  `DivideType::Left`, `Right` or `Any`, as OpenFst's `DivideType`, and returns
  `Result<Option<W>>`: `Ok(None)` when no quotient exists, and
  `Error::SemiringRequirement` naming the side when the semiring does not divide on it.
  `GallicWeight` divides on the left (its divisor's string removed from the front) and on
  the right (from the end), and refuses `Any`. To migrate, `a.divide(&b)` becomes
  `a.divide(&b, DivideType::Right)?` where a caller relied on the previous meaning, which
  was right division for Gallic weights and either side for commutative semirings.
- Weighted determinization normalizes each subset by the sum of its weights in a
  zero-sum-free semiring, as Mohri's construction does, and by its least non-zero weight
  otherwise, dividing on the left. Determinized log and probability weights now carry the
  subset's sum where they carried its least weight; the relation is unchanged. Tropical
  and Boolean results are unchanged.
- **Breaking** `minimize_hopcroft` and `parallel::minimize_parallel` require a
  `DivisibleSemiring` (with `Eq + Hash`). They trim the machine and push its weights toward
  the start state before the refinement, then compare weights quantized to a grid of step `1e-6`
  (OpenFst's `kShortestDelta`, as its `Minimize` uses it). On deterministic weighted
  acceptors they return as many states as `minimize`. For semirings without division
  (integer, min-max and string weights), use `merge_equivalent_states`, the refinement
  without pushing.
- **Breaking** The interchange schema is version 2 (`SCHEMA_VERSION`).
  `ProvenanceArrays` gains `final_arc_offsets` (CSR rows by state and leaf) and
  `final_arc_indices`. An output final weight is the product, leaf by leaf, of the leaf's
  listed final arcs and then its listed final weights. Arrays of version 1 are refused.
- **Breaking** `ArcSource` gains the required method `final_arc_leaves`. An implementation
  outside the crate adds it (a source with no failure-arc compositions inside visits
  nothing).
- `determinize_parallel` numbers its states as `determinize` does, so the two return the
  same machine state for state, for any number of threads. Before, the two machines were
  equal only up to renumbering.
- `shortest_distance` with `DistanceMethod::Auto` closes a large component where
  shortest-first order applies (nonnegative tropical costs, for instance) by first-in
  first-out relaxation for up to four passes over its arcs, then continues in
  shortest-first order from the states still queued. The distances are unchanged, bit for
  bit. The strongly connected components and the propagation graph are built in flat
  arrays, with no allocation per state.

- **Breaking** `PruneConfig` is generic over the weight (`PruneConfig<W>`), and its
  defaults are OpenFst's `PruneOptions`: `weight_threshold: Option<W>` is a weight
  multiplied by the best path weight (`None` prunes nothing by weight), and `delta`
  defaults to `PRUNE_DELTA` (OpenFst's `kDelta`). The boolean `use_forward_backward` is
  replaced by three options, each a definition of its own: `measure: PruneMeasure`
  (`Paths`, the best complete path through an arc, or `Prefixes`, the best prefix ending
  with it, which keeps dead ends and final weights and needs no final state), `reference:
  PruneReference` (`BestPath`, a beam, or `Absolute`, a ceiling), and `state_order:
  PruneStateOrder` (`Reached`, the first states reached best first, or `Best`, the states
  of best measure). Without the flag, pruning was the prefix ceiling (`Prefixes`,
  `Absolute`); with it, the path ceiling intersected with the beam of the same threshold,
  which pruning twice (`Absolute`, then `BestPath`) gives; its state threshold kept the
  states of best path (`Best`). `npath` keeps the arcs of the n best paths, cycles
  included (the paths of `shortest_path` with `PathSet::All`, as OpenFst's
  `ShortestPath(nshortest)` counts them), the states they visit and the final weights at
  which they end, and the thresholds then prune what it keeps; it kept every accessible
  state. Python:
  `prune(fst, threshold=None, *, nstate=None, delta=1/1024, measure="paths",
  reference="best_path", state_order="reached")`.

### Removed

- `Cargo-workspace.toml`, the root `pyproject.toml`, the `py/` directory and
  `scripts/ci-check.sh`: replaced by the workspace manifest, `python/pyproject.toml`,
  `python/arcweight/` and `justfile` respectively (every step of the script is a recipe).

### Fixed

- `MmapTropicalFst::open` and `MmapLogFst::open` read and validate an
  owned archive snapshot. Use `open_mapped` to map a file directly when
  you can keep it immutable for the archive's lifetime. Both routes
  validate the archive once before lending references into it.
- `ConcurrentFst` keeps its arc counts consistent through concurrent edits.
  Snapshots and clones capture the graph while shared mutations wait. State
  lookups pin a directory that epoch reclamation keeps live through the lookup.
  Growing the directory preserves the state IDs and their contents.
- `FailureFst::arcs_matching` yields every matching arc at the first fallback
  state with a match. Full arc traversal visits each state in a failure cycle once.
- `StreamingShortestPath` settles each reachable state once and keeps its
  queue when a caller raises the state limit. The search tracks state IDs
  sparsely, supporting on-demand machines with no known state count.
- The tropical and log cost minus infinity (the star of a negative cost) is written `-∞`
  (it was written `∞`, the zero, so a text round trip turned a divergent weight into no
  path).
- The tropical SIMD product on x86_64 (SSE, AVX2, AVX-512) gives `+inf` for `+inf` times
  `-inf`, as the semiring does (it gave NaN); without x86_64 SIMD, the SIMD maximum of an
  empty slice of tropical or log weights is the zero, as on x86_64 (it was `-inf`).
- `ConcurrentFst`, `LazyFstImpl` and `StreamingLazyFst` report their final weights through
  `Fst::final_weight` (they reported none, so algorithms saw no final states).
- `LazyFstImpl` evicts by its configured policy, never the state just computed.
- `StreamingLazyFst` reads every state in any order (a state beyond the batch after the
  last one generated read as absent), its generation buffer holds the last batch (it
  grew without bound), and its cache keeps to the `CacheConfig`'s limits and eviction
  policy (they were not read).
- `CacheFst` caches final weights (it read them through every time).
- `EvictingCacheFst` keeps the final weights it read within its limits (they were kept
  outside them, without bound, for states read only for their final weight), evicts
  until its cache is within its limits (it evicted one state per read), and never the
  state just read.
- `LazyFstImpl::cache_stats` reports the hit rate (it reported 0).
- `deserialize_tropical_fst`, `deserialize_log_fst` and the `read_*_rkyv` functions accept
  bytes at any address; zero-copy access documents the alignment it needs.
- The documentation builds without broken links under every feature set, so `cargo doc`
  of a dependent with default or no features does not warn.
- `src/.DS_Store` is no longer shipped in the crate and the Python source distribution.
- Python: `FarReader.list` returns keys in sorted order (was hash-map order).
- Python: `weight_convert` refuses an unknown conversion instead of returning the input.
- Python: state numbers are checked; a missing state raises `StateError` instead of
  panicking.
- Dependency advisories RUSTSEC-2026-0097, -0122, -0186, -0190, -0204, -0233, -0234,
  -0235 (lock file updates).
- Composition multiplies every composed weight in the canonical order of its provenance:
  leaf by leaf from left to right, within a leaf its arcs in path order, then its final
  arcs, then its final weight, each factor times the product of those before it. This
  order holds through failure chains and through an operand that is itself a composition.
  The provenance law now holds exactly in floating point. Composed weights change in their
  last bits where an operand on the right is a composition, or a phi chain is followed on
  the right.
- `prune` follows OpenFst's `Prune` by default: the threshold applies to the best path
  through each arc and final weight, relative to the best path of the machine; states are explored best
  first in OpenFst's heap order, a state threshold counts states when they are first
  reached, and weights compare in the semiring's natural order (they compared as
  numbers, which reverses the order of the max semiring). Every mode computes its
  distances to convergence (forward distances stopped after as many queue pops as
  states, short of the distance on a cycle), and the states kept by `state_order: Best`
  keep their order (they were numbered in hash order).
- Weighted determinization (`determinize`, `minimize`, `n_best_strings`) no longer drops
  a transition when a subset's residual does not divide one of its weights; it refuses
  with `Error::Precondition` naming `determinize`. Subsets of Gallic weights, divided on
  the right before, are divided on the left, so a min-Gallic machine whose arcs were dropped
  keeps them and its relation.
  `RestrictGallic` weights are not zero-sum-free (summands with different strings sum to
  zero) and are normalized by their least weight.
- `compile_plan` and the other plan compilers form every arc and final weight of a join,
  composition or intersection from the leaf weights its provenance lists,
  in the canonical order of `Provenance` (`((w1 ⊗ w2) ⊗ w3) ⊗ ...`). A composition whose
  right operand is itself a composition, such as `compose([a, compose([b, c])])`, multiplied
  `a ⊗ (b ⊗ c)`, which differs from the provenance law in the last bits in the log,
  probability and real semirings.
- `minimize` and `minimize_with` determinize each reversed machine from the weighted
  subset of its initial states, as Brzozowski's construction requires, rather than from a
  new start state with epsilon arcs to them. A minimal machine that re-enters its start
  state is now found (the machine of `a*` has one state, where two were returned).
  Subsets are identified after rounding their weights to a grid of step `1e-6`
  (`Semiring::quantize`), the tolerance `minimize_hopcroft` uses, so log-semiring states
  whose weights differ only by rounding are merged. The initial weight of the minimal
  machine goes on the arcs and final weight of its start state, or, when an arc enters the
  start state, on every final weight (commutative semirings), which needs no new start
  state; `minimize_hopcroft` and `minimize_parallel` place the total weight of their pushed
  start state the same way. Both minimizations return as many states.
- `isomorphic` compares the parts of the two machines reached from their start states, as
  OpenFst's `Isomorphic` does, so a machine with unreached states is isomorphic to itself.
  Arcs that share labels and weight are paired by a search over their targets' images, and
  the state map is a bijection, so isomorphic machines with such arcs are recognized under
  any numbering and a map that merges two states is not accepted. A machine whose arcs
  leaving each state differ in labels or weight is decided without backtracking.

## [0.3.0] - 2026-01-31

Performance optimization release focused on speed improvements across the library.

### Added

- Build configuration optimizations (LTO, codegen-units=1, target-cpu=native)
- Custom allocator support with mimalloc (`fast-alloc` feature)
- `FxHashMap` for faster hash operations in composition and determinization
- `SmallVec` for inline arc storage (reduces heap allocations)
- Hopcroft's O(n log n) minimization algorithm (`minimize_hopcroft`)
- Acyclic shortest distance algorithm O(V+E) for DAGs
- Lazy composition FST (`LazyComposeFst`) for on-demand arc computation
- CSR (Compressed Sparse Row) FST format for cache-optimized traversal
- AVX2/AVX-512 SIMD operations for weight computations
- Delta-stepping parallel shortest path algorithm
- Comprehensive benchmark suite for optimization validation

### Changed

- Consolidated Python tests to `pyo3-bindings/tests/` (industry standard location)
- Improved parallel composition with work-stealing

### Fixed

- Documentation link escaping for rustdoc compatibility
- Ambiguous intra-doc links disambiguated with `()` suffix for functions
- Redundant explicit link targets simplified for automatic resolution
- All doc tests now pass (528 tests, 0 ignored)
- Unused variable warnings in Python bindings
- Dead code warnings for AVX2 utility functions
- Various clippy lints (needless_range_loop, type_complexity, etc.)

### Documentation

- Homogenized all Rust documentation to industry standards
- Added comprehensive `# See Also` sections with cross-references
- Mathematical complexity notation using KaTeX ($`O(n \log n)`$)
- ACM bibliography-style citations for all algorithm references
- Consistent section ordering: Brief → Arguments → Returns → Errors → Examples → References

## [0.2.0] - 2026-01-26

Major update expanding ArcWeight's capabilities with new algorithms, FST types, Python bindings, and improved infrastructure.

### Added

#### Core FST Types

- `FailureFst` - Failure transition automata for memory-efficient representation of large automata, supporting failure transitions similar to Aho-Corasick automata

#### Core Algorithms

**Composition Algorithms**
- `compose_with_lookahead()` - Composition with label and matcher lookahead filters for more efficient composition operations, reducing unnecessary arc exploration

**Path Extraction Algorithms**
- `decode_linear_fst()` - Extract complete paths from linear FSTs (single path automata)
- `decode_linear_fst_input()` - Extract input label sequences from linear FSTs
- `decode_linear_fst_output()` - Extract output label sequences from linear FSTs

**Streaming Algorithms**
- `StreamingShortestPath` - Iterator for memory-efficient streaming of shortest paths from FSTs
- `compose_bounded()` - Bounded composition for memory-efficient processing of large FSTs with configurable memory limits

#### I/O and Serialization

- `FarReader` - Reader for FST Archive (FAR) format, enabling efficient batch reading of multiple FSTs from a single archive file
- `FarWriter` - Writer for FST Archive (FAR) format, enabling efficient batch writing of multiple FSTs to a single archive file
- FAR format support for OpenFST-compatible archive files

#### Utilities

**Visualization**
- `draw_fst()` - Generate Graphviz DOT format output for FST visualization with customizable options
- `draw_fst_default()` - Generate Graphviz DOT format output with default styling

**Path Iteration**
- `FstPath` - Iterator type for convenient traversal of paths through FSTs, providing access to states, arcs, and weights along paths

**Macros**
- `fst!()` - Macro for convenient FST construction from arc definitions, reducing boilerplate code
- `symt![]` - Macro for creating symbol tables from symbol lists
- `fst_path!()` - Macro for creating FstPath instances from path definitions

#### Python Bindings

**PyO3 Integration**
- Complete Python bindings in `pyo3-bindings/` crate using PyO3 0.27
- Full-featured Python API with comprehensive bindings for:
  - All FST types (`VectorFst`, `ConstFst`, `CompactFst`, `LazyFst`, `CacheFst`, `FailureFst`)
  - All core algorithms (composition, determinization, minimization, etc.)
  - All semiring types (`TropicalWeight`, `LogWeight`, `ProbabilityWeight`, etc.)
  - I/O operations (binary format, text format, FAR archives)
  - Utility functions (drawing, path iteration, symbol tables)

**Python Package**
- Maturin-based build configuration in `py/` directory
- Python package structure with `__init__.py` and comprehensive README
- Installable via `pip install arcweight` (after release)

**Python Testing**
- Comprehensive Python test suite in `pyo3-bindings/tests/` covering:
  - Basic FST operations (`test_basic.py`)
  - All algorithms (`test_algorithms.py`, `test_all_algorithms.py`)
  - Decode operations (`test_decode.py`)
  - Drawing utilities (`test_drawing.py`)
  - Edge cases (`test_edge_cases.py`)
  - Failure FST (`test_failure_fst.py`)
  - FAR archive I/O (`test_far.py`)
  - FST types (`test_fst.py`)
  - Path iteration (`test_path_iter.py`)
  - Streaming operations (`test_streaming.py`)
  - Utility functions (`test_utils.py`)

#### Development

**Test Organization**
- Reorganized integration tests from monolithic files into focused per-module test files:
  - `algorithms_tests.rs` - Core algorithm tests
  - `compose_lookahead_tests.rs` - Compose lookahead algorithm tests
  - `decode_tests.rs` - Decode operation tests
  - `distance_and_arc_ops_tests.rs` - Distance and arc operation tests
  - `drawing_tests.rs` - Drawing utility tests
  - `encode_decode_tests.rs` - Encode/decode tests
  - `failure_fst_tests.rs` - Failure FST tests
  - `fst_tests.rs` - FST type tests
  - `integer_semiring_tests.rs` - Integer semiring tests
  - `io_tests.rs` - I/O operation tests
  - `isomorphic_tests.rs` - Isomorphism tests
  - `macros_tests.rs` - Macro tests
  - `path_iter_tests.rs` - Path iteration tests
  - `semiring_tests.rs` - Semiring tests
  - `state_sort_tests.rs` - State sorting tests
  - `streaming_tests.rs` - Streaming algorithm tests

**Benchmark Organization**
- Reorganized benchmarks from single file into modular structure:
  - `benches/core/` - Core algorithm benchmarks (composition, determinization, minimization, etc.)
  - `benches/optimization/` - Optimization algorithm benchmarks (connect, prune, etc.)
  - `benches/parallel/` - Parallel processing benchmarks
  - `benches/memory/` - Memory usage and management benchmarks
  - `benches/io/` - I/O operation benchmarks
  - `benches/semirings/` - Semiring operation benchmarks
  - `benches/fst_types/` - FST type comparison benchmarks

**Workspace Configuration**
- Added `Cargo-workspace.toml` for better multi-crate management
- Configured workspace for `pyo3-bindings` crate

**CI/CD**
- Enhanced CI workflow with improved matrix configuration
- Added automated publish workflow for releases
- Updated test scripts for better coverage

#### Documentation

- Updated README with Python bindings quick start guide and examples
- Added comprehensive Python bindings README (`py/arcweight/README.md`) with full API documentation
- Updated CHANGELOG with detailed version 0.2.0 changes

### Changed

**Algorithm Improvements**
- `compose()` - Enhanced filter selection and arc matching logic for better performance
- `remove_epsilons()` - Improved state and arc handling with better cycle detection

**Semiring Enhancements**
- `TropicalWeight` - Enhanced operations and trait implementations for better performance and correctness

**Infrastructure**
- Benchmarks split from single file into modular structure (`benches/core/`, `benches/optimization/`, etc.)
- Integration tests split from monolithic files into focused per-module test files
- CI matrix configuration updated with better test coverage
- Test scripts enhanced with additional checks

### Fixed

**Critical Bug Fixes**
- Epsilon closure computation in `remove_epsilons()` now correctly handles cycles using strongly connected component (SCC) detection with Tarjan's algorithm and star semiring operations, preventing infinite loops and incorrect weight calculations
- Epsilon closure in `compose()` now includes cycle detection with iteration limits to prevent infinite loops for non-idempotent semirings
- Determinize normalization now explicitly handles infinity weights (zero element) and returns `None` when all weights are infinity, preventing incorrect normalization results

**Code Quality**
- Removed unnecessary `clone()` calls on `Copy` types in test code (clippy compliance)
- Fixed PyO3 0.27 compatibility by replacing `RefCell` with `RwLock` in `PyFarWriter` to satisfy `Sync` requirement for `PyClass` types

## [0.1.0] - 2025-10-16

Initial release of ArcWeight, a high-performance Rust library for weighted finite-state transducers.

### Added

#### Core FST Types

- `VectorFst` - Mutable FST with dynamic vector-based storage
- `ConstFst` - Immutable FST optimized for read-only operations
- `CompactFst` - Memory-efficient compressed FST representation
- `LazyFst` - On-demand computation wrapper for deferred evaluation
- `CacheFst` - Caching layer for expensive FST operations

#### Semiring Implementations

- `TropicalWeight` - Tropical semiring (min, +) for shortest path problems
- `LogWeight` - Log semiring for probabilistic computations
- `ProbabilityWeight` - Direct probability representation with standard operations
- `BooleanWeight` - Boolean semiring for unweighted automata
- `IntegerWeight` - Integer semiring for counting problems
- `RealWeight` - Real-valued semiring for general numeric computations
- `StringWeight` - String concatenation semiring for label sequences
- `MinMaxWeight` - Min/max semiring for optimization problems
- `ProductWeight<W1, W2>` - Cartesian product of two semirings
- `GallicWeight<W, V>` - Label-weighted semiring with five variants:
  - `LeftGallic` - Left-canonical composition
  - `RightGallic` - Right-canonical composition
  - `MinGallic` - Minimum-weight path selection
  - `RestrictGallic` - Restricted functional composition
  - `UnionGallic` - General union composition

#### Core Algorithms

**Rational Operations**
- `compose()` - Composition of two FSTs with configurable filters
- `concat()` - Sequential concatenation of FSTs
- `union()` - Union of multiple FSTs
- `closure()`, `closure_plus()` - Kleene star and plus closure operations
- `reverse()` - Reverse FST direction (swap initial/final states)

**Optimization Algorithms**
- `determinize()` - Convert non-deterministic FST to deterministic form
- `minimize()` - State minimization using Brzozowski's algorithm
- `remove_epsilons()` - Epsilon transition removal
- `connect()` - Remove non-accessible and non-coaccessible states
- `prune()` - Prune paths above weight threshold

**Path Algorithms**
- `shortest_path()` - Extract k-shortest paths
- `shortest_distance()` - Compute shortest distances from start state
- `randgen()` - Random path generation with configurable sampling

**Transformation Algorithms**
- `project_input()`, `project_output()` - Project to input/output labels
- `encode()`, `decode()` - Encode labels/weights for optimization
- `push_weights()` - Push weights toward initial or final states
- `push_labels()` - Push labels through epsilon transitions
- `reweight()` - Reweight FST using potential function
- `synchronize()` - Synchronize transducer for simultaneous label output
- `weight_convert()` - Convert between compatible semiring types

**Graph Algorithms**
- `state_sort()` - Sort states by BFS, DFS, or topological order
- `topsort()` - Topological sorting of acyclic FSTs
- `condense()` - Condense strongly connected components using Tarjan's algorithm
- `partition()` - Partition states into bisimulation equivalence classes

**Utility Algorithms**
- `arc_sort()` - Sort arcs by input or output label
- `arc_sum()` - Sum arc weights between duplicate transitions
- `arc_unique()` - Remove duplicate arcs
- `isomorphic()` - Test structural isomorphism between FSTs
- `intersect()` - Intersection for acceptor FSTs
- `difference()` - Set difference for acceptor FSTs
- `replace()` - Replace labels with sub-FSTs

#### I/O and Serialization

- OpenFST binary format reading and writing
- Text format for human-readable FSTs
- Serde-based serialization (feature-gated with `serde`)
- Binary format with bincode (feature-gated with `serde`)

#### Properties System

- Comprehensive FST property detection (acceptor, deterministic, acyclic, etc.)
- Automatic property computation and caching
- Property preservation tracking through operations
- Properties used for algorithm selection and optimization

#### Examples

- `edit_distance` - Levenshtein distance with configurable operation costs
- `spell_checking` - Spell checker with correction suggestions
- `morphological_analyzer` - Two-level morphology for word analysis
- `phonological_rules` - Phonological rule application
- `pronunciation_lexicon` - Grapheme-to-phoneme conversion
- `number_date_normalizer` - Text normalization for numbers and dates
- `transliteration` - Cross-script transliteration
- `string_alignment` - Sequence alignment with FSTs

#### Features

- `parallel` (default) - Rayon-based parallel processing for large FSTs
- `serde` (default) - Serialization support via serde and bincode

#### Performance

- Zero-copy arc iteration for minimal allocations
- Cache-friendly data structures optimized for modern CPUs
- Optional parallelization for compute-intensive algorithms
- Multiple FST representations for different use cases
- Automatic algorithm selection based on FST properties

#### Development

- Comprehensive benchmark suite covering all major operations
- Property-based testing with proptest
- Strict clippy configuration for code quality
- Minimum Supported Rust Version (MSRV): 1.85.0
- Cross-platform CI testing (Linux, macOS, Windows)
- Multi-version Rust testing (stable, beta, nightly)

#### Documentation

- Complete API documentation with rustdoc
- Complexity analysis for all algorithms
- Mathematical foundations and algorithm descriptions
- Runnable examples in all public API documentation
- Contributing guidelines and development workflow
- Citation format for academic use

### Notes

- State and label IDs are 32-bit unsigned integers
- Pure Rust implementation with no unsafe code in public APIs
- OpenFST file format compatibility for easy migration
- Apache 2.0 license

[0.3.0]: https://github.com/aaronstevenwhite/arcweight/releases/tag/v0.3.0
[0.2.0]: https://github.com/aaronstevenwhite/arcweight/releases/tag/v0.2.0
[0.1.0]: https://github.com/aaronstevenwhite/arcweight/releases/tag/v0.1.0
