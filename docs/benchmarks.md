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

## Comparison with rustfst and OpenFst

`bench-compare/` builds the same seeded inputs in ArcWeight, rustfst 1.3.1 and OpenFst
(through pywrapfst from pynini 2.1.7), runs each task, checks that the three results
have the same number of states and arcs, and reports the median of 7 runs. A task whose
results differ prints `DIFFER`; it is a bug report, not a timing.

```sh
cd bench-compare && cargo run --release            # ArcWeight and rustfst
python -I bench-compare/openfst_bench.py           # OpenFst, needs `pip install pynini==2.1.7`
```

All three compositions return the untrimmed machine (rustfst with `connect: false`,
OpenFst with `connect=False`). The OpenFst column includes the cost of one call from
Python, which matters only for the sub-millisecond rows.

Measured 2026-12-08 on a 2-core Intel Xeon virtual machine at 2.30 GHz, Linux x86_64,
Rust 1.100.1 (release profile without LTO), CPython 3.13:

| Task | Result (states, arcs) | ArcWeight | rustfst | OpenFst |
|---|---|---:|---:|---:|
| `compose/random-no-eps/200` | (33, 32) | 0.008 ms | 0.017 ms | 0.011 ms |
| `compose/random-no-eps/1000` | (11, 10) | 0.002 ms | 0.006 ms | 0.005 ms |
| `compose/random-20pct-eps/300` | (49 875, 77 683) | 10.7 ms | 52.3 ms | 61.0 ms |
| `determinize/lexicon/2000` | (4 224, 5 701) | 2.1 ms | 8.1 ms | 4.5 ms |
| `shortest_distance/random/5000` (cyclic, tropical) | 5 000 distances | 16.9 ms | 2.3 ms | 14.0 ms |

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

What the rows show:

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
