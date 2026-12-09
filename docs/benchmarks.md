# Benchmarks

ArcWeight has two benchmark programs. Neither number below is a promise about another
machine; each table says where it was measured and how to reproduce it.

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

## Comparison with rustfst and OpenFst

`bench-compare/` builds the same seeded inputs in ArcWeight, rustfst 1.3.1 and OpenFst
(through pywrapfst from pynini 2.1.7), runs each task, checks that the three results
have the same number of states and arcs, and reports the median of 7 runs. A task whose
results differ prints `DIFFER`; it is a bug report, not a timing.

```sh
cd bench-compare && cargo run --release            # ArcWeight and rustfst
python -I bench-compare/openfst_bench.py           # OpenFst, with an interpreter that has pynini
```

pynini 2.1.7 installs from PyPI on Linux x86_64 and from conda-forge elsewhere, macOS
included; `CONTRIBUTING.md`, "OpenFst checks", gives both commands.

All three compositions return the untrimmed machine (rustfst with `connect: false`,
OpenFst with `connect=False`). The OpenFst column includes the cost of one call from
Python, which matters only for the sub-millisecond rows.

Each table states the load average it was measured at; as for the suite, a table measured
at a load average of 1.5 or more is comparable only within its rows. No comparison has
been measured on a quiet machine (load average under 1.5) yet.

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
(`bench.yml`, job `compare`) and writes its tables to the job summary.
