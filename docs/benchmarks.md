# Benchmarks

ArcWeight has three benchmark programs: the Criterion suite, the comparison harness
(`bench-compare/`), which also measures the parallel crossover, and the `gpu_report`
example, which times the GPU against the CPU on a machine with a GPU. No number below is a
promise about another machine; each table names the machine it was measured on and how to
reproduce it. The reference machines are GitHub-hosted runners (Linux, Windows and macOS),
and a runner table is comparable within a row (the same runner in the same run), not
across runners or runs. CodSpeed's instruction counts gate pull requests; no wall-clock
number does.

## The benchmark suite

`benches/suite/` is one Criterion binary, grouped by algorithm and input family
(`compose`, `determinize`, `minimize`, `remove_epsilons`, `shortest_distance`,
`shortest_path`, `rational`, `structure`, `io`, and the groups in `coverage.rs` that
cover every case of the 0.3.0 benchmarks). Benchmark ids read
`<algorithm>/<family>/<size>`; inputs come from `benches/suite/inputs.rs` with fixed
seeds (SplitMix64), so every run measures the same machines.

```sh
just bench                  # every benchmark, wall clock
just bench compose/         # one group
```

In CI the suite runs in two ways (`.github/workflows/bench.yml`):

- under CodSpeed on every pull request, where instruction counts (not wall clock) are
  compared with the base branch and a regression fails the check;
- on a schedule, wall clock, with the Criterion report uploaded as an artifact.

### Local wall-clock numbers

The development machine is shared with other builds, so each table states the load
average it was measured at. A table measured at a load average of 1.5 or more on its 2
cores is a set of upper bounds, comparable only within the table; no suite table has been
measured on a quiet machine (load average under 1.5) yet. CodSpeed's instruction counts in
CI do not depend on load and are the gating figures.

#### Loaded machine: groups at `089621c` (load average 5 to 6)

Measured 2026-12-09 at `089621c` on the 2-core machine above with

```sh
cargo bench --bench suite --all-features -- "compose/|determinize|shortest_distance/|plan_evaluation/"
```

(the groups that match the filter; Criterion's estimate with its 95% interval, 20
samples). Another build was running on the machine (load average about 5 to 6), so these
times are upper bounds; CodSpeed's instruction counts in CI are the gating figures.

| Benchmark | Median | Low | High |
|---|---:|---:|---:|
| `compose/random-no-eps/200` | 8.7102 µs | 8.6261 µs | 8.8463 µs |
| `compose/random-no-eps/1000` | 2.2003 µs | 2.0641 µs | 2.3254 µs |
| `compose/string-x-random/5000` | 272.21 ns | 253.11 ns | 294.45 ns |
| `determinize/lattice/10x4` | 660.08 µs | 596.31 µs | 720.12 µs |
| `determinize/lattice/20x4` | 7.5994 ms | 7.3087 ms | 7.8695 ms |
| `determinize/lexicon/2000` | 1.5814 ms | 1.4652 ms | 1.6859 ms |
| `shortest_distance/random-tropical/5000` | 2.1670 ms | 2.1463 ms | 2.1910 ms |
| `shortest_distance/lattice-log/50x20` | 1.1769 ms | 1.0327 ms | 1.2827 ms |
| `optimization/determinize-minimize/lexicon-2000` | 2.1922 s | 2.1714 s | 2.2120 s |
| `parallel/compose/random-no-eps/1000` | 38.963 µs | 37.958 µs | 40.188 µs |
| `parallel/determinize/lexicon/2000` | 3.2314 ms | 3.0175 ms | 3.5243 ms |
| `parallel/shortest_distance/random-tropical/5000` | 3.7569 ms | 3.6813 ms | 3.8160 ms |
| `semiring-shortest_distance/tropical/lattice-30x10` | 109.60 µs | 107.09 µs | 113.52 µs |
| `semiring-shortest_distance/log/lattice-30x10` | 175.09 µs | 172.03 µs | 178.53 µs |
| `semiring-shortest_distance/probability/lattice-30x10` | 111.85 µs | 108.45 µs | 115.98 µs |
| `semiring-shortest_distance/real/lattice-30x10` | 107.99 µs | 106.42 µs | 109.77 µs |
| `semiring-shortest_distance/boolean/lattice-30x10` | 101.12 µs | 100.27 µs | 102.24 µs |
| `semiring-shortest_distance/min/lattice-30x10` | 112.86 µs | 109.73 µs | 117.19 µs |
| `semiring-shortest_distance/max/lattice-30x10` | 111.80 µs | 110.42 µs | 113.79 µs |
| `plan_evaluation/compile/50` | 1.2671 ms | 1.2040 ms | 1.3541 ms |
| `plan_evaluation/evaluate/50` | 617.06 µs | 505.28 µs | 670.69 µs |
| `plan_evaluation/compile/100` | 8.9276 ms | 8.7932 ms | 9.1394 ms |
| `plan_evaluation/evaluate/100` | 2.7509 ms | 2.7129 ms | 2.8046 ms |
| `plan_evaluation/compile/1000` | 1.8319 s | 1.6881 s | 1.9772 s |
| `plan_evaluation/evaluate/1000` | 178.73 ms | 171.93 ms | 186.25 ms |
| `plan_evaluation/batch256/n50/compile` | 481.56 ms | 423.44 ms | 511.90 ms |
| `plan_evaluation/batch256/n50` | 118.17 ms | 97.614 ms | 162.24 ms |

`optimization/determinize-minimize/lexicon-2000` (determinize then minimize) took 2.2 s in
this run, three orders of magnitude above `determinize/lexicon/2000` alone. After the
kernel's fix (kernel `d658b43`), measured 2026-12-09 on the same machine at load average
about 2.5, the same groups give:

| Benchmark | Median | Low | High |
|---|---:|---:|---:|
| `determinize/lexicon/2000` | 1.31 ms | 1.19 ms | 1.41 ms |
| `optimization/minimize_hopcroft/lexicon-2000` | 1.57 ms | 1.52 ms | 1.61 ms |
| `optimization/determinize-minimize/lexicon-2000` | 6.73 ms | 6.44 ms | 7.04 ms |
| `optimization/push_weights/lexicon-2000` | 0.67 ms | 0.65 ms | 0.70 ms |
| `parallel/determinize/lexicon/2000` | 6.42 ms | 6.03 ms | 6.80 ms |

so determinize then minimize now costs 6.7 ms instead of 2.2 s (loaded machine, load
average about 2.5; the two tables are both upper bounds).

#### Loaded machine: plan evaluation from Python (load average 2.2 to 2.7)

Measured 2026-12-09 from CPython 3.14.6 on a `maturin build --release` wheel, on the
edit-transducer plan of `plan_evaluation/evaluate/n` (one input of 961 weights); minimum
and median of 7 runs, weights passed as one flat vector or as one `(arcs, finals)` pair per
input machine (`evaluate_inputs`):

| Call | Flat (min / median) | Per input machine (min / median) |
|---|---:|---:|
| `PlanEvaluator.evaluate`, n = 50 | 0.338 / 0.479 ms | 0.342 / 0.422 ms |
| `PlanEvaluator.evaluate`, n = 100 | 1.354 / 1.833 ms | 1.351 / 1.942 ms |
| `ObservedEvaluator.evaluate`, n = 50 | 0.262 / 0.264 ms | 0.263 / 0.328 ms |
| `ObservedEvaluator.evaluate`, n = 100 | 1.020 / 1.069 ms | 1.012 / 1.505 ms |
| `ObservedEvaluator`, 256 pairs, n = 50 | 135.8 / 140.5 ms | 137.6 / 140.7 ms |
| `PlanEvaluator`, 256 weight rows, n = 50 | 128.2 / 135.3 ms | 131.7 / 137.8 ms |

The two layouts cost the same within noise: the per-input form gathers into the flat
layout and scatters back, O(parameters) copies.

## GPU

`gpu_report` (`cargo run --release --features gpu --example gpu_report`) runs the GPU tests
and then times each GPU path against its CPU counterpart on one CPU thread, from input in
host memory to result in host memory, so the GPU times include the transfers. The rows
below were measured on an Apple M1 Max through Metal (integrated GPU), macOS 15.7.4,
ArcWeight `65c9567`, with the median of 10 timed runs after one warm-up run and the load
average at 15 at the start; the 24 GPU tests passed. The ratio is the CPU median over the
GPU median, so above 1 means the GPU is faster. Every sample, the adapter and the limits
are in [`results/gpu-report-65c9567.json`](results/gpu-report-65c9567.json).

On this machine and against one CPU thread, the rows show:

- reductions, elementwise operations and batched reductions are slower on the GPU at every
  size measured (ratios 0.01 to 0.77);
- shortest distance is faster on the GPU at scale: acyclic 1.15 to 1.62 at 102,400 to
  1,024,000 states, cyclic tropical 3.83 and cyclic log 16.1 at 100,000 states, and batched
  log 1.37 at 128 and 1,024 machines;
- below about 10,000 states the CPU is faster.

No row compares the GPU with more than one CPU thread, and other GPUs and drivers may
order the paths differently; `gpu_report` measures them on the machine it runs on.

### Shortest distance

| Path | Size | CPU, one thread (ms) | GPU with transfer (ms) | CPU / GPU |
|---|---|---:|---:|---:|
| `shortest_distance_acyclic_tropical` | 10,240 states, 36,864 arcs, 10 layers | 0.96 | 1.72 | 0.56 |
| `shortest_distance_acyclic_log` | 10,240 states, 36,864 arcs, 10 layers | 1.38 | 2.04 | 0.68 |
| `shortest_distance_acyclic_tropical` | 102,400 states, 405,504 arcs, 100 layers | 14.9 | 13.0 | 1.15 |
| `shortest_distance_acyclic_log` | 102,400 states, 405,504 arcs, 100 layers | 20.1 | 13.2 | 1.52 |
| `shortest_distance_acyclic_tropical` | 1,024,000 states, 4,091,904 arcs, 1,000 layers | 159.7 | 127.5 | 1.25 |
| `shortest_distance_acyclic_log` | 1,024,000 states, 4,091,904 arcs, 1,000 layers | 238.7 | 147.1 | 1.62 |
| `shortest_distance_cyclic_tropical` | 1,000 states, 4,000 arcs | 0.235 | 1.44 | 0.16 |
| `shortest_distance_cyclic_log` | 1,000 states, 4,000 arcs | 0.736 | 1.54 | 0.48 |
| `shortest_distance_cyclic_tropical` | 10,000 states, 40,000 arcs | 4.26 | 4.13 | 1.03 |
| `shortest_distance_cyclic_log` | 10,000 states, 40,000 arcs | 10.3 | 4.45 | 2.31 |
| `shortest_distance_cyclic_tropical` | 100,000 states, 400,000 arcs | 70.9 | 18.5 | 3.83 |
| `shortest_distance_cyclic_log` | 100,000 states, 400,000 arcs | 263.0 | 16.3 | 16.11 |
| `shortest_distance_batch_log` | 16 machines, 32,000 states, 124,800 arcs, 40 layers per machine | 4.65 | 4.87 | 0.96 |
| `shortest_distance_batch_log` | 128 machines, 256,000 states, 998,400 arcs, 40 layers per machine | 39.2 | 28.7 | 1.37 |
| `shortest_distance_batch_log` | 1,024 machines, 2,048,000 states, 7,987,200 arcs, 40 layers per machine | 332.1 | 242.2 | 1.37 |

### Reductions and elementwise operations

| Path | Size | CPU, one thread (ms) | GPU with transfer (ms) | CPU / GPU |
|---|---|---:|---:|---:|
| `reduce_min` | 65,536 values | 0.012 | 1.42 | 0.01 |
| `reduce_sum` | 65,536 values | 0.0648 | 1.45 | 0.04 |
| `log_sum_exp` | 65,536 values | 0.119 | 1.54 | 0.08 |
| `reduce_min` | 1,048,576 values | 0.0926 | 4.52 | 0.02 |
| `reduce_sum` | 1,048,576 values | 1.18 | 3.63 | 0.33 |
| `log_sum_exp` | 1,048,576 values | 1.87 | 4.92 | 0.38 |
| `reduce_min` | 16,777,216 values | 1.51 | 49.7 | 0.03 |
| `reduce_sum` | 16,777,216 values | 19.4 | 52.2 | 0.37 |
| `log_sum_exp` | 16,777,216 values | 29.9 | 39.1 | 0.77 |
| `elementwise_min` | 65,536 values | 0.0653 | 0.962 | 0.07 |
| `elementwise_add` | 65,536 values | 0.0665 | 0.82 | 0.08 |
| `elementwise_mul` | 65,536 values | 0.0668 | 0.851 | 0.08 |
| `elementwise_min` | 1,048,576 values | 1.34 | 6.9 | 0.19 |
| `elementwise_add` | 1,048,576 values | 1.3 | 7.08 | 0.18 |
| `elementwise_mul` | 1,048,576 values | 1.29 | 7.14 | 0.18 |
| `elementwise_min` | 16,777,216 values | 16.9 | 92.4 | 0.18 |
| `elementwise_add` | 16,777,216 values | 31.8 | 121.2 | 0.26 |
| `elementwise_mul` | 16,777,216 values | 33.1 | 114.4 | 0.29 |
| `batch_reduce_min` | 64 arrays, 4,096 values per array | 0.0614 | 3.24 | 0.02 |
| `batch_reduce_sum` | 64 arrays, 4,096 values per array | 0.382 | 3.4 | 0.11 |
| `batch_log_sum_exp` | 64 arrays, 4,096 values per array | 0.469 | 1.29 | 0.36 |
| `batch_reduce_min` | 1,024 arrays, 4,096 values per array | 0.46 | 15.2 | 0.03 |
| `batch_reduce_sum` | 1,024 arrays, 4,096 values per array | 4.17 | 22.4 | 0.19 |
| `batch_log_sum_exp` | 1,024 arrays, 4,096 values per array | 7.95 | 18.1 | 0.44 |
| `batch_reduce_min` | 4,096 arrays, 4,096 values per array | 1.63 | 57.1 | 0.03 |
| `batch_reduce_sum` | 4,096 arrays, 4,096 values per array | 16.1 | 78.0 | 0.21 |
| `batch_log_sum_exp` | 4,096 arrays, 4,096 values per array | 30.0 | 50.6 | 0.59 |

## Comparison with rustfst and OpenFst

`bench-compare/` builds the same seeded inputs (the suite's generators) in ArcWeight,
rustfst 1.3.1 and OpenFst 1.8.4 (through pywrapfst from pynini 2.1.7, conda-forge). Each
library runs in a worker process of its own, and `bench-compare/compare.py` drives them:

1. Every worker runs each task once and writes its result, and the results are checked
   against each other: the same number of states and arcs where the algorithm fixes the
   result's shape, and the same weighted relation, through the 25 cheapest
   (input, output) string pairs with their costs, so weights are checked as well as
   structure; shortest distance compares every state's distance, shortest path the best
   cost. A failed check is printed in the table and fails the run: a faster wrong answer
   is not a result.
2. Each worker's number of calls per sample is set so that a sample lasts at least
   10 ms.
3. In each of at least 7 rounds every task is timed once per library, the libraries
   taking turns (ArcWeight, rustfst, OpenFst, ArcWeight, ...), so that a change in the
   machine's load during the run falls on all three alike.

A row reports each library's median time per call, its fastest and slowest round and the
median absolute deviation as a share of the median, and each library's median over
ArcWeight's. Only the call is timed: preparing inputs and copying an input that a library
changes in place (rustfst's and OpenFst's minimization and epsilon removal) are not. The
OpenFst column includes the cost of one call from Python, which matters only for the
sub-millisecond rows.

| Task | Input | Check |
|---|---|---|
| `compose/random-no-eps/{200,1000}` | two random transducers without epsilons, arc-sorted | size and relation |
| `compose/random-20pct-eps/300` | two random transducers with 20% epsilons on both tapes | size and relation |
| `determinize/lexicon/{2000,50000}` | a lexicon trie of 2,000 or 50,000 words | size and relation |
| `minimize/lexicon/{2000,50000}` | the same lexicons, determinized by each library (not timed) | relation |
| `remove_epsilons/random-20pct-eps/2000` | a random acceptor with 20% epsilons | relation |
| `shortest_distance/random/5000` | a random cyclic tropical acceptor | every distance |
| `shortest_path/random/5000` | the same acceptor | best cost |

All three compositions return the untrimmed machine (rustfst with `connect: false`,
OpenFst with `connect=False`). The libraries may minimize or remove epsilons into machines
of different sizes; those rows check the relation only.

```sh
cd bench-compare && cargo build --release
python compare.py compare --out results \
  --worker "arcweight=target/release/arcweight-bench-compare --worker arcweight" \
  --worker "rustfst=target/release/arcweight-bench-compare --worker rustfst" \
  --worker "openfst=python -I openfst_bench.py --worker"
```

with an interpreter that has pynini (`CONTRIBUTING.md`, "OpenFst checks"). Each command
writes `results.md` (the table and the machine) and `results.json` (every sample).

### On GitHub runners

`bench.yml` runs the comparison weekly and on demand (`workflow_dispatch`) on
`ubuntu-24.04`, `windows-2025` and `macos-15`, one job per runner with the three libraries
interleaved in it. Each job records the machine (CPU model, logical and physical cores,
memory, OS and runner image, rustc), writes its table to the job summary and uploads its
raw samples as an artifact. Tables from these runs are added here with the runner and the
run they come from.

On a pull request, the label `benchmark` runs the comparison and the crossover once when
the label is added and again on each push while the label stays, and on each such push
the before/after comparison of the branch's head before and after the push.

### Before and after a change

For two commits, `bench.yml` builds the harness of the run's commit against each, on each
runner, and interleaves the two builds of ArcWeight as above (`compare.py build`, then
`compare.py compare` with workers `before` and `after`), with the same result checks
between them. The two commits are the head before and after a push to a pull request
labelled `benchmark` or to `main`, or the `before` and `after` given to
`workflow_dispatch` (for instance a pull request's base and head). When the harness does
not compile against the before commit, because the public API it calls differs there, the
job fails and lists the compiler's errors. Locally:

```sh
python bench-compare/compare.py build --arcweight-src <checkout of a commit> \
  --work <build directory> --out <binary>
```

### Parallel crossover

Each parallel entry point (`compose_parallel` and the functions of
`arcweight::algorithms::parallel`) runs its algorithm on the rayon pool from a size
threshold on, and the same algorithm on the calling thread below it; the result is the
same either way. `ParallelFunction` names the entry points, gives each one's size measure
(the input's number of states; the sum of the operands' for composition; the entries of
`arcs_by_state` for `parallel_relax_arcs`) and sets a threshold for the whole process
(`set_threshold`: `0` always runs in parallel, `usize::MAX` never).

The binary `arcweight-bench-crossover` (`bench-compare/src/bin/arcweight-bench-crossover.rs`),
run by `compare.py crossover` and by the `crossover` job of `bench.yml` on the three runners,
times on inputs of doubling size, over at least 7 rounds with the order rotating: each
entry point with its threshold at 0 (parallel), the same entry point with its threshold at
`usize::MAX` (one thread), and the library's sequential form of the operation, for
reference. It reports the three medians, the ratios, whether the parallel and one-thread
results are identical and whether the sequential form's agrees, and the crossover: the
smallest size from which the parallel run is faster than the one-thread run at every
larger size measured on that runner. A ladder stops once the one-thread run takes 250 ms
per call, or at the first size the library refuses (reported in the table, and the run
fails). Different results fail the run as well.

The default thresholds come from run 48538871038 (commit `3e87081`, 9 rounds). Each default
is the largest of the three runners' crossovers, so that from it on the parallel run was
faster on every runner; where a runner measured no crossover the default is `usize::MAX`
and the entry point runs on one thread unless its threshold is set:

| Entry point | `ubuntu-24.04` | `windows-2025` | `macos-15` | Default |
|---|---:|---:|---:|---:|
| `compose_parallel` | 512 | 1,024 | 2,048 | 2,048 |
| `map_weights_parallel` | 4,096 | 8,192 | 262,144 | 262,144 |
| `parallel_state_map` | 4,096 | 16,384 | 262,144 | 262,144 |
| `collect_arcs_parallel` | 1,048,576 | 8,192 | 65,536 | 1,048,576 |
| `parallel_relax_arcs` | 262,144 | 262,144 | none up to 1,048,576 | `usize::MAX` |
| `shortest_distance_parallel` | 131,072 | none up to 262,144 | none up to 262,144 | `usize::MAX` |
| `delta_stepping_shortest_distance` | 65,536 | 131,072 | 262,144 | 262,144 |
| `determinize_parallel` | 7,019 | 14,174 | 28,651 | 28,651 |
| `minimize_parallel` | 4,315 | 8,069 | 97,537 | 97,537 |
| `merge_equivalent_states_parallel` | none up to 177,093 | 8,069 | 177,093 | `usize::MAX` |

The Linux and Windows runners are AMD EPYC machines (9V74 and 7763) with 4 logical cores on
2 physical ones; the macOS runner is a virtual Apple M1 with 3 cores. On the Linux runner,
for instance, the parallel run of `parallel_state_map` took 0.44 of the one-thread time at
262,144 states and `determinize_parallel` 0.63 at 459,061, while `shortest_distance_parallel`
stayed within 1% of its one-thread run from 16,384 states on, and
`parallel_relax_arcs` (one lock per target state) took 12 to 44 times its one-thread time
at every size on the macOS runner. A machine
with more cores, or an input with more work per state, may cross over sooner; the
crossover binary measures it, and `set_threshold` applies it.

### Earlier measurements

The two tables below were measured on a shared development machine with the harness of
their commits, which timed each library's runs back to back (not interleaved) and checked
only the number of states and arcs.

#### Load average not recorded: 2026-12-08

Measured 2026-12-08 on a 2-core Intel Xeon virtual machine at 2.30 GHz, Linux x86_64,
Rust 1.100.1 (release profile without LTO), CPython 3.13 (the load average was not
recorded; other builds shared the machine that day):

| Task | Result (states, arcs) | ArcWeight | rustfst | OpenFst |
|---|---|---:|---:|---:|
| `compose/random-no-eps/200` | (33, 32) | 0.008 ms | 0.017 ms | 0.011 ms |
| `compose/random-no-eps/1000` | (11, 10) | 0.002 ms | 0.006 ms | 0.005 ms |
| `compose/random-20pct-eps/300` | (49 875, 77 683) | 10.7 ms | 52.3 ms | 61.0 ms |
| `determinize/lexicon/2000` | (4 224, 5 701) | 2.1 ms | 8.1 ms | 4.5 ms |
| `shortest_distance/random/5000` (cyclic, tropical) | 5 000 distances | 16.9 ms | 2.3 ms | 14.0 ms |

#### Loaded machine: 2026-12-09 (load average about 4)

Measured again 2026-12-09 at kernel `5b6ff36` (after the shortest-distance change for
idempotent semirings), same machine and commands, but with another build running (load
average about 4 on the 2 cores), so the absolute times are inflated for all three
libraries and only the ratios within a row are comparable with the table above. Second of
two runs; the first agreed within 30%:

| Task | Result (states, arcs) | ArcWeight | rustfst | OpenFst |
|---|---|---:|---:|---:|
| `compose/random-no-eps/200` | (33, 32) | 0.008 ms | 0.017 ms | 0.021 ms |
| `compose/random-no-eps/1000` | (11, 10) | 0.002 ms | 0.006 ms | 0.006 ms |
| `compose/random-20pct-eps/300` | (49 875, 77 683) | 25.5 ms | 82.4 ms | 49.2 ms |
| `determinize/lexicon/2000` | (4 224, 5 701) | 5.8 ms | 16.0 ms | 6.5 ms |
| `shortest_distance/random/5000` (cyclic, tropical) | 5 000 distances | 6.6 ms | 6.4 ms | 15.0 ms |

#### What the rows show

- The two `random-no-eps` compositions accept no string (the random machines share few
  label sequences), so they measure the fixed cost of a composition, not its search.
- On the composition with epsilons on both tapes, the three libraries build the same
  machine; ArcWeight's run is about 5 times shorter than rustfst's and OpenFst's on this
  input.
- On the cyclic shortest distance ArcWeight was about 7 times slower than rustfst at the
  first measurement: the component-wise computation (exact inside each strongly connected
  component, with residual checks) cost more than the single-queue relaxation rustfst
  runs on a tropical machine. After the kernel change of 2026-12-09 it runs within a few
  percent of rustfst and in under half OpenFst's time on this input.

The comparison is not part of the gating CI; it runs weekly and on demand
(`bench.yml`, jobs `compare`, `before-after` and `crossover`) and writes its tables to the
job summaries.
