//! Measures the `gpu` feature against the CPU on this machine.
//!
//! The command first runs the GPU tests (`cargo test --no-default-features
//! --features gpu`, the kernel suite's `gpu` tests and the library's `gpu`
//! unit tests) with `ARCWEIGHT_REQUIRE_GPU=1`, and stops if any fails. It
//! then times every GPU path against its CPU counterpart at three sizes and
//! writes one JSON file holding the adapter, backend, driver, operating
//! system, CPU, load averages, sizes, repeats, and, for each measurement,
//! the CPU time and the GPU time with and without transfer.
//!
//! ```text
//! cargo run --release --features gpu --example gpu_report -- [--out PATH] [--repeats N] [--quick]
//! ```
//!
//! - `--out PATH`: the results file (default `gpu-report-<unix seconds>.json`
//!   in the current directory).
//! - `--repeats N`: timed runs per measurement after one untimed warm-up run
//!   (default 10). The file records the median, minimum and maximum.
//! - `--quick`: small sizes and one repeat, to check that the command works;
//!   the file is marked `"quick": true` and its times mean nothing.
//!
//! A timed run refuses a build without optimizations.
//!
//! # Definitions
//!
//! - **CPU time**: the CPU counterpart on one thread, from input in memory
//!   to result in memory.
//! - **GPU time with transfer**: from input in host memory to result in host
//!   memory: validation and upload, the kernels, and the readback (for
//!   shortest distance also the conversion of the machine to arrays, the
//!   layering of acyclic graphs, and the conversion of the result to
//!   weights).
//! - **GPU time without transfer**: input already on the device; the kernels
//!   and the wait for them to finish, plus a 4-byte readback for scalar
//!   results. `null` where the API has no device-resident form (the batched
//!   reductions take host slices).
//! - **max_abs_difference**: the largest difference between the GPU and CPU
//!   results over the values both give, in the kernel's encoding (costs for
//!   tropical, negated logarithms for log); `reach_mismatches` counts states
//!   one side reaches and the other does not.

use arcweight::algorithms::distance::{ShortestDistanceOptions, shortest_distance_with};
use arcweight::gpu::{GpuContext, GpuGraph, GpuSemiring, GpuWeightBuffer, PathSumOptions};
use arcweight::interchange::ArrayWeight;
use arcweight::prelude::*;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::{Command, ExitCode};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// A deterministic generator (SplitMix64), so every run times the same
/// inputs.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value uniform in [lo, hi).
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// An index uniform in [0, n).
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    fn values(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f32> {
        (0..n).map(|_| self.uniform(lo, hi) as f32).collect()
    }
}

/// Times of one function: an untimed warm-up run, then `repeats` runs.
struct Timing {
    median: f64,
    min: f64,
    max: f64,
}

fn time<T>(repeats: usize, mut f: impl FnMut() -> T) -> (Timing, T) {
    let mut last = f();
    let mut ms = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        last = f();
        ms.push(start.elapsed().as_secs_f64() * 1e3);
    }
    ms.sort_by(f64::total_cmp);
    let timing = Timing {
        median: ms[ms.len() / 2],
        min: ms[0],
        max: ms[ms.len() - 1],
    };
    (timing, last)
}

/// One measurement: a path at one size.
struct Row {
    path: &'static str,
    cpu_counterpart: &'static str,
    size: Vec<(&'static str, usize)>,
    cpu: Timing,
    gpu_with_transfer: Timing,
    gpu_without_transfer: Option<Timing>,
    max_abs_difference: f64,
    reach_mismatches: usize,
    load_average_before: String,
}

/// Compares GPU and CPU values: the largest difference where both are
/// finite, and the number of positions where only one is.
fn compare(gpu: &[f64], cpu: &[f64]) -> (f64, usize) {
    assert_eq!(
        gpu.len(),
        cpu.len(),
        "the GPU and CPU results differ in length"
    );
    let mut diff = 0.0f64;
    let mut mismatches = 0;
    for (g, c) in gpu.iter().zip(cpu) {
        match (g.is_finite(), c.is_finite()) {
            (true, true) => diff = diff.max((g - c).abs()),
            (false, false) => {}
            _ => mismatches += 1,
        }
    }
    (diff, mismatches)
}

fn widen(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&v| v as f64).collect()
}

/// Runs a shell command and returns its trimmed output, or an empty string.
fn output(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

fn load_average() -> String {
    if cfg!(target_os = "linux") {
        std::fs::read_to_string("/proc/loadavg")
            .map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
            .unwrap_or_default()
    } else {
        output("sysctl", &["-n", "vm.loadavg"])
            .trim_matches(|c| c == '{' || c == '}' || c == ' ')
            .to_string()
    }
}

fn operating_system() -> String {
    let kernel = output("uname", &["-srm"]);
    if cfg!(target_os = "macos") {
        format!(
            "macOS {} ({}); {kernel}",
            output("sw_vers", &["-productVersion"]),
            output("sw_vers", &["-buildVersion"])
        )
    } else if cfg!(target_os = "linux") {
        let name = std::fs::read_to_string("/etc/os-release")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    l.strip_prefix("PRETTY_NAME=")
                        .map(|v| v.trim_matches('"').to_string())
                })
            })
            .unwrap_or_default();
        format!("{name}; {kernel}")
    } else {
        format!("{}; {kernel}", std::env::consts::OS)
    }
}

fn cpu_name() -> String {
    if cfg!(target_os = "macos") {
        output("sysctl", &["-n", "machdep.cpu.brand_string"])
    } else {
        std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    l.strip_prefix("model name")
                        .map(|v| v.trim_start_matches([' ', '\t', ':']).to_string())
                })
            })
            .unwrap_or_default()
    }
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_timing(t: &Timing) -> String {
    format!(
        "{{\"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4}}}",
        t.median, t.min, t.max
    )
}

/// A test command's outcome.
struct TestRun {
    command: String,
    passed: bool,
    summary: String,
}

/// Runs the GPU tests in a child `cargo test` with `ARCWEIGHT_REQUIRE_GPU=1`.
fn run_tests() -> Vec<TestRun> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let targets: [&[&str]; 2] = [&["--test", "kernel", "gpu"], &["--lib", "gpu"]];
    targets
        .iter()
        .map(|target| {
            let mut args = vec!["test", "--no-default-features", "--features", "gpu"];
            args.extend_from_slice(target);
            let command = format!("ARCWEIGHT_REQUIRE_GPU=1 cargo {}", args.join(" "));
            eprintln!("running {command}");
            let result = Command::new(&cargo)
                .args(&args)
                .env("ARCWEIGHT_REQUIRE_GPU", "1")
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .output();
            match result {
                Ok(o) => {
                    let stdout = String::from_utf8_lossy(&o.stdout);
                    let summary = stdout
                        .lines()
                        .filter(|l| l.starts_with("test result:"))
                        .collect::<Vec<_>>()
                        .join("; ");
                    if !o.status.success() {
                        eprintln!("{stdout}{}", String::from_utf8_lossy(&o.stderr));
                    }
                    TestRun {
                        command,
                        passed: o.status.success(),
                        summary,
                    }
                }
                Err(e) => TestRun {
                    command,
                    passed: false,
                    summary: format!("could not run cargo: {e}"),
                },
            }
        })
        .collect()
}

/// The arcs of a lattice: `layers` layers of `width` states, each state
/// with `degree` arcs to random states of the next layer.
fn lattice(rng: &mut Rng, layers: usize, width: usize, degree: usize) -> (usize, Vec<(u32, u32)>) {
    let mut arcs = Vec::with_capacity(layers * width * degree);
    for l in 0..layers.saturating_sub(1) {
        for i in 0..width {
            let s = (l * width + i) as u32;
            for _ in 0..degree {
                arcs.push((s, ((l + 1) * width + rng.below(width)) as u32));
            }
        }
    }
    (layers * width, arcs)
}

/// The arcs of a random graph with `degree` arcs out of each state to
/// uniformly random states: cyclic, with one large strongly connected
/// component.
fn random_graph(rng: &mut Rng, n: usize, degree: usize) -> Vec<(u32, u32)> {
    (0..n)
        .flat_map(|s| (0..degree).map(move |k| (s, k)))
        .map(|(s, _)| (s as u32, rng.below(n) as u32))
        .collect()
}

/// Weights for a graph: tropical costs in [1, 10), or negated logarithms
/// of probabilities at most 1 / (2 max(outdegree, indegree)), so every
/// cycle's total probability is below one and the path sums converge.
fn weights(rng: &mut Rng, n: usize, arcs: &[(u32, u32)], semiring: GpuSemiring) -> Vec<f32> {
    match semiring {
        GpuSemiring::Tropical => (0..arcs.len())
            .map(|_| rng.uniform(1.0, 10.0) as f32)
            .collect(),
        GpuSemiring::Log => {
            let mut outdeg = vec![0usize; n];
            let mut indeg = vec![0usize; n];
            for &(s, t) in arcs {
                outdeg[s as usize] += 1;
                indeg[t as usize] += 1;
            }
            arcs.iter()
                .map(|&(s, t)| {
                    let cap = 0.5 / outdeg[s as usize].max(indeg[t as usize]) as f64;
                    -(cap * rng.uniform(0.05, 1.0)).ln() as f32
                })
                .collect()
        }
    }
}

/// A machine with the given arcs (label 1), start state 0, every state
/// final with weight one.
fn machine<W: Semiring>(
    n: usize,
    arcs: &[(u32, u32)],
    ws: &[f32],
    make: impl Fn(f32) -> W,
) -> VectorFst<W> {
    let mut f = VectorFst::<W>::new();
    for _ in 0..n {
        f.add_state();
    }
    if n > 0 {
        f.set_start(0);
    }
    for q in 0..n {
        f.set_final(q as StateId, W::one());
    }
    for (&(s, t), &w) in arcs.iter().zip(ws) {
        f.add_arc(s as StateId, Arc::new(1, 1, make(w), t as StateId));
    }
    f
}

fn encoded<W: ArrayWeight>(d: &[W]) -> Vec<f64> {
    d.iter().map(|w| w.to_f64()).collect()
}

/// The device-resident problem of a graph: its upload and an initial
/// buffer with 0 at the start state.
fn resident(
    ctx: &GpuContext,
    semiring: GpuSemiring,
    n: usize,
    arcs: &[(u32, u32)],
    ws: &[f32],
    starts: &[usize],
) -> (GpuGraph, GpuWeightBuffer) {
    let sources: Vec<u32> = arcs.iter().map(|a| a.0).collect();
    let targets: Vec<u32> = arcs.iter().map(|a| a.1).collect();
    let graph = ctx
        .upload_graph(semiring, n, &sources, &targets, ws)
        .expect("upload the graph");
    let mut init = vec![f32::INFINITY; n];
    for &s in starts {
        init[s] = 0.0;
    }
    (
        graph,
        ctx.create_weight_buffer(&init)
            .expect("upload the initial values"),
    )
}

/// A path to time: its name, a description of its CPU counterpart, the GPU
/// function, and the CPU function.
type Path<G, C> = (&'static str, &'static str, G, C);

/// A CPU function of one array.
type CpuScalar = fn(&[f32]) -> f32;

/// A CPU function of two values.
type CpuPair = fn(f32, f32) -> f32;

struct Config {
    repeats: usize,
    quick: bool,
}

fn reductions(ctx: &GpuContext, rng: &mut Rng, cfg: &Config, rows: &mut Vec<Row>) {
    let sizes: [usize; 3] = if cfg.quick {
        [1 << 10, 1 << 12, 1 << 14]
    } else {
        [1 << 16, 1 << 20, 1 << 24]
    };
    for &n in &sizes {
        let values = rng.values(n, 0.0, 100.0);
        let buffer = ctx.create_weight_buffer(&values).unwrap();
        type Gpu = fn(&GpuContext, &GpuWeightBuffer) -> arcweight::Result<f32>;
        let paths: [Path<Gpu, CpuScalar>; 3] = [
            (
                "reduce_min",
                "f32 fold with f32::min",
                GpuContext::reduce_min_gpu,
                |v| v.iter().copied().fold(f32::INFINITY, f32::min),
            ),
            (
                "reduce_sum",
                "f32 sequential sum",
                GpuContext::reduce_sum_gpu,
                |v| v.iter().sum(),
            ),
            (
                "log_sum_exp",
                "f32 min, then m - ln(sum exp(m - v))",
                GpuContext::log_sum_exp_gpu,
                |v| {
                    let m = v.iter().copied().fold(f32::INFINITY, f32::min);
                    m - v.iter().map(|&x| (m - x).exp()).sum::<f32>().ln()
                },
            ),
        ];
        for (path, counterpart, gpu, cpu) in paths {
            let load = load_average();
            let (cpu_t, c) = time(cfg.repeats, || cpu(&values));
            let (with_t, g) = time(cfg.repeats, || {
                gpu(ctx, &ctx.create_weight_buffer(&values).unwrap()).unwrap()
            });
            let (without_t, _) = time(cfg.repeats, || gpu(ctx, &buffer).unwrap());
            let (diff, mismatches) = compare(&[g as f64], &[c as f64]);
            rows.push(Row {
                path,
                cpu_counterpart: counterpart,
                size: vec![("values", n)],
                cpu: cpu_t,
                gpu_with_transfer: with_t,
                gpu_without_transfer: Some(without_t),
                max_abs_difference: diff,
                reach_mismatches: mismatches,
                load_average_before: load,
            });
        }
    }
}

fn elementwise(ctx: &GpuContext, rng: &mut Rng, cfg: &Config, rows: &mut Vec<Row>) {
    let sizes: [usize; 3] = if cfg.quick {
        [1 << 10, 1 << 12, 1 << 14]
    } else {
        [1 << 16, 1 << 20, 1 << 24]
    };
    for &n in &sizes {
        let (a, b) = (rng.values(n, 0.0, 10.0), rng.values(n, 0.0, 10.0));
        let (ga, gb) = (
            ctx.create_weight_buffer(&a).unwrap(),
            ctx.create_weight_buffer(&b).unwrap(),
        );
        type Gpu = fn(
            &GpuContext,
            &GpuWeightBuffer,
            &GpuWeightBuffer,
        ) -> arcweight::Result<GpuWeightBuffer>;
        let paths: [Path<Gpu, CpuPair>; 3] = [
            (
                "elementwise_min",
                "f32 zip and collect",
                GpuContext::elementwise_min_gpu,
                f32::min,
            ),
            (
                "elementwise_add",
                "f32 zip and collect",
                GpuContext::elementwise_add_gpu,
                |x, y| x + y,
            ),
            (
                "elementwise_mul",
                "f32 zip and collect",
                GpuContext::elementwise_mul_gpu,
                |x, y| x * y,
            ),
        ];
        for (path, counterpart, gpu, op) in paths {
            let load = load_average();
            let (cpu_t, c) = time(cfg.repeats, || {
                a.iter()
                    .zip(&b)
                    .map(|(&x, &y)| op(x, y))
                    .collect::<Vec<f32>>()
            });
            let (with_t, g) = time(cfg.repeats, || {
                let (x, y) = (
                    ctx.create_weight_buffer(&a).unwrap(),
                    ctx.create_weight_buffer(&b).unwrap(),
                );
                ctx.read_buffer(&gpu(ctx, &x, &y).unwrap()).unwrap()
            });
            let (without_t, _) = time(cfg.repeats, || {
                let r = gpu(ctx, &ga, &gb).unwrap();
                ctx.wait_idle().unwrap();
                r
            });
            let (diff, mismatches) = compare(&widen(&g), &widen(&c));
            rows.push(Row {
                path,
                cpu_counterpart: counterpart,
                size: vec![("values", n)],
                cpu: cpu_t,
                gpu_with_transfer: with_t,
                gpu_without_transfer: Some(without_t),
                max_abs_difference: diff,
                reach_mismatches: mismatches,
                load_average_before: load,
            });
        }
    }
}

fn batch_reductions(ctx: &GpuContext, rng: &mut Rng, cfg: &Config, rows: &mut Vec<Row>) {
    let sizes: [(usize, usize); 3] = if cfg.quick {
        [(4, 256), (16, 256), (64, 256)]
    } else {
        [(64, 4096), (1024, 4096), (4096, 4096)]
    };
    for &(count, len) in &sizes {
        let arrays: Vec<Vec<f32>> = (0..count).map(|_| rng.values(len, 0.0, 100.0)).collect();
        let slices: Vec<&[f32]> = arrays.iter().map(Vec::as_slice).collect();
        type Gpu = fn(&GpuContext, &[&[f32]]) -> arcweight::Result<Vec<f32>>;
        let paths: [Path<Gpu, CpuScalar>; 3] = [
            (
                "batch_reduce_min",
                "f32 fold per array",
                GpuContext::batch_reduce_min,
                |v| v.iter().copied().fold(f32::INFINITY, f32::min),
            ),
            (
                "batch_reduce_sum",
                "f32 sequential sum per array",
                GpuContext::batch_reduce_sum,
                |v| v.iter().sum(),
            ),
            (
                "batch_log_sum_exp",
                "f32 log-sum-exp per array",
                GpuContext::batch_log_sum_exp,
                |v| {
                    let m = v.iter().copied().fold(f32::INFINITY, f32::min);
                    m - v.iter().map(|&x| (m - x).exp()).sum::<f32>().ln()
                },
            ),
        ];
        for (path, counterpart, gpu, cpu) in paths {
            let load = load_average();
            let (cpu_t, c) = time(cfg.repeats, || {
                slices.iter().map(|s| cpu(s)).collect::<Vec<f32>>()
            });
            let (with_t, g) = time(cfg.repeats, || gpu(ctx, &slices).unwrap());
            let (diff, mismatches) = compare(&widen(&g), &widen(&c));
            rows.push(Row {
                path,
                cpu_counterpart: counterpart,
                size: vec![("arrays", count), ("values_per_array", len)],
                cpu: cpu_t,
                gpu_with_transfer: with_t,
                gpu_without_transfer: None,
                max_abs_difference: diff,
                reach_mismatches: mismatches,
                load_average_before: load,
            });
        }
    }
}

/// Times shortest distance on one graph in one semiring.
#[allow(clippy::too_many_arguments)]
fn distance_row(
    ctx: &GpuContext,
    cfg: &Config,
    path: &'static str,
    semiring: GpuSemiring,
    n: usize,
    arcs: &[(u32, u32)],
    ws: &[f32],
    size: Vec<(&'static str, usize)>,
) -> Row {
    let options = ShortestDistanceOptions {
        max_relaxations: Some(usize::MAX / 2),
        ..Default::default()
    };
    let load = load_average();
    let (graph, init) = resident(ctx, semiring, n, arcs, ws, &[0]);
    let sweeps = PathSumOptions {
        delta: options.delta,
        max_sweeps: if semiring == GpuSemiring::Tropical {
            n + 1
        } else {
            1_000_000
        },
    };
    let (without_t, _) = time(cfg.repeats, || {
        let d = ctx.path_sums(&graph, &init, &sweeps).unwrap();
        ctx.wait_idle().unwrap();
        d
    });
    let (cpu_t, with_t, diff, mismatches) = match semiring {
        GpuSemiring::Tropical => {
            let f = machine(n, arcs, ws, TropicalWeight::new);
            let (cpu_t, c) = time(cfg.repeats, || {
                shortest_distance_with(&f, &options).unwrap()
            });
            let (with_t, g) = time(cfg.repeats, || ctx.shortest_distance(&f, &options).unwrap());
            let (d, m) = compare(&encoded(&g), &encoded(&c));
            (cpu_t, with_t, d, m)
        }
        GpuSemiring::Log => {
            let f = machine(n, arcs, ws, |w| LogWeight::new(w as f64));
            let (cpu_t, c) = time(cfg.repeats, || {
                shortest_distance_with(&f, &options).unwrap()
            });
            let (with_t, g) = time(cfg.repeats, || ctx.shortest_distance(&f, &options).unwrap());
            let (d, m) = compare(&encoded(&g), &encoded(&c));
            (cpu_t, with_t, d, m)
        }
    };
    Row {
        path,
        cpu_counterpart: "algorithms::distance::shortest_distance_with, default options but max_relaxations",
        size,
        cpu: cpu_t,
        gpu_with_transfer: with_t,
        gpu_without_transfer: Some(without_t),
        max_abs_difference: diff,
        reach_mismatches: mismatches,
        load_average_before: load,
    }
}

fn distances(ctx: &GpuContext, rng: &mut Rng, cfg: &Config, rows: &mut Vec<Row>) {
    // lattices 1,024 states wide, four arcs out of each state
    let layers: [usize; 3] = if cfg.quick {
        [4, 8, 16]
    } else {
        [10, 100, 1000]
    };
    for &l in &layers {
        let (n, arcs) = lattice(rng, l, 1024, 4);
        for (path, semiring) in [
            ("shortest_distance_acyclic_tropical", GpuSemiring::Tropical),
            ("shortest_distance_acyclic_log", GpuSemiring::Log),
        ] {
            let ws = weights(rng, n, &arcs, semiring);
            let size = vec![("states", n), ("arcs", arcs.len()), ("layers", l)];
            rows.push(distance_row(ctx, cfg, path, semiring, n, &arcs, &ws, size));
        }
    }
    // random graphs, four arcs out of each state
    let states: [usize; 3] = if cfg.quick {
        [100, 300, 1000]
    } else {
        [1_000, 10_000, 100_000]
    };
    for &n in &states {
        let arcs = random_graph(rng, n, 4);
        for (path, semiring) in [
            ("shortest_distance_cyclic_tropical", GpuSemiring::Tropical),
            ("shortest_distance_cyclic_log", GpuSemiring::Log),
        ] {
            let ws = weights(rng, n, &arcs, semiring);
            let size = vec![("states", n), ("arcs", arcs.len())];
            rows.push(distance_row(ctx, cfg, path, semiring, n, &arcs, &ws, size));
        }
    }
}

/// Batches of lattices of 40 layers 50 states wide, log semiring: the GPU
/// runs one batch as the disjoint union of its machines; the CPU runs them
/// one after another.
fn distance_batches(ctx: &GpuContext, rng: &mut Rng, cfg: &Config, rows: &mut Vec<Row>) {
    let counts: [usize; 3] = if cfg.quick {
        [2, 4, 8]
    } else {
        [16, 128, 1024]
    };
    let options = ShortestDistanceOptions::default();
    for &count in &counts {
        let mut union_arcs = Vec::new();
        let mut union_weights = Vec::new();
        let mut starts = Vec::new();
        let mut machines = Vec::new();
        let mut offset = 0u32;
        for _ in 0..count {
            let (n, arcs) = lattice(rng, 40, 50, 4);
            let ws = weights(rng, n, &arcs, GpuSemiring::Log);
            machines.push(machine(n, &arcs, &ws, |w| LogWeight::new(w as f64)));
            union_arcs.extend(arcs.iter().map(|&(s, t)| (s + offset, t + offset)));
            union_weights.extend_from_slice(&ws);
            starts.push(offset as usize);
            offset += n as u32;
        }
        let total = offset as usize;
        let load = load_average();
        let (graph, init) = resident(
            ctx,
            GpuSemiring::Log,
            total,
            &union_arcs,
            &union_weights,
            &starts,
        );
        let sweeps = PathSumOptions::default();
        let (without_t, _) = time(cfg.repeats, || {
            let d = ctx.path_sums(&graph, &init, &sweeps).unwrap();
            ctx.wait_idle().unwrap();
            d
        });
        let refs: Vec<&VectorFst<LogWeight>> = machines.iter().collect();
        let (cpu_t, c) = time(cfg.repeats, || {
            refs.iter()
                .map(|f| shortest_distance_with(*f, &options).unwrap())
                .collect::<Vec<_>>()
        });
        let (with_t, g) = time(cfg.repeats, || {
            ctx.shortest_distance_batch(&refs, &options).unwrap()
        });
        let flat = |v: &[Vec<LogWeight>]| v.iter().flat_map(|d| encoded(d)).collect::<Vec<f64>>();
        let (diff, mismatches) = compare(&flat(&g), &flat(&c));
        rows.push(Row {
            path: "shortest_distance_batch_log",
            cpu_counterpart: "algorithms::distance::shortest_distance_with on each machine in turn",
            size: vec![
                ("machines", count),
                ("states", total),
                ("arcs", union_arcs.len()),
                ("layers_per_machine", 40),
            ],
            cpu: cpu_t,
            gpu_with_transfer: with_t,
            gpu_without_transfer: Some(without_t),
            max_abs_difference: diff,
            reach_mismatches: mismatches,
            load_average_before: load,
        });
    }
}

fn main() -> ExitCode {
    let mut out: Option<PathBuf> = None;
    let mut cfg = Config {
        repeats: 10,
        quick: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = args.next().map(PathBuf::from),
            "--repeats" => match args.next().and_then(|v| v.parse().ok()) {
                Some(r) if r > 0 => cfg.repeats = r,
                _ => {
                    eprintln!("--repeats needs a positive integer");
                    return ExitCode::FAILURE;
                }
            },
            "--quick" => cfg.quick = true,
            other => {
                eprintln!("unknown argument {other}; expected --out PATH, --repeats N, or --quick");
                return ExitCode::FAILURE;
            }
        }
    }
    if cfg.quick {
        cfg.repeats = 1;
    } else if cfg!(debug_assertions) {
        eprintln!(
            "a timed run needs an optimized build: cargo run --release --features gpu --example gpu_report"
        );
        return ExitCode::FAILURE;
    }
    let started = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let out = out.unwrap_or_else(|| PathBuf::from(format!("gpu-report-{started}.json")));

    let tests = run_tests();
    for t in &tests {
        eprintln!(
            "{}: {}",
            t.command,
            if t.passed { "passed" } else { "FAILED" }
        );
    }
    if tests.iter().any(|t| !t.passed) {
        eprintln!("the GPU tests failed; no measurements taken");
        return ExitCode::FAILURE;
    }

    let ctx = match GpuContext::new_blocking() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("no GPU context: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_start = load_average();
    let mut rng = Rng(0x5eed);
    let mut rows = Vec::new();
    eprintln!("timing reductions");
    reductions(&ctx, &mut rng, &cfg, &mut rows);
    eprintln!("timing elementwise operations");
    elementwise(&ctx, &mut rng, &cfg, &mut rows);
    eprintln!("timing batched reductions");
    batch_reductions(&ctx, &mut rng, &cfg, &mut rows);
    eprintln!("timing shortest distance");
    distances(&ctx, &mut rng, &cfg, &mut rows);
    distance_batches(&ctx, &mut rng, &cfg, &mut rows);
    let load_end = load_average();

    let info = ctx.adapter_info();
    let limits = ctx.limits();
    let mut j = String::from("{\n");
    let _ = writeln!(j, "  \"quick\": {},", cfg.quick);
    let _ = writeln!(j, "  \"unix_time\": {started},");
    let _ = writeln!(
        j,
        "  \"arcweight_commit\": {},",
        json_string(&output(
            "git",
            &["-C", env!("CARGO_MANIFEST_DIR"), "rev-parse", "HEAD"]
        ))
    );
    let _ = writeln!(
        j,
        "  \"adapter\": {{\"name\": {}, \"vendor\": {}, \"device\": {}, \"device_type\": {}, \"backend\": {}, \"driver\": {}, \"driver_info\": {}}},",
        json_string(&info.name),
        info.vendor,
        info.device,
        json_string(&format!("{:?}", info.device_type)),
        json_string(&info.backend.to_string()),
        json_string(&info.driver),
        json_string(&info.driver_info)
    );
    let _ = writeln!(
        j,
        "  \"limits\": {{\"max_buffer_size\": {}, \"max_storage_buffer_binding_size\": {}, \"max_compute_workgroups_per_dimension\": {}, \"min_uniform_buffer_offset_alignment\": {}}},",
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size,
        limits.max_compute_workgroups_per_dimension,
        limits.min_uniform_buffer_offset_alignment
    );
    let _ = writeln!(j, "  \"os\": {},", json_string(&operating_system()));
    let _ = writeln!(j, "  \"cpu\": {},", json_string(&cpu_name()));
    let _ = writeln!(
        j,
        "  \"logical_cpus\": {},",
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0)
    );
    let _ = writeln!(j, "  \"cpu_threads_used\": 1,");
    let _ = writeln!(
        j,
        "  \"rustc\": {},",
        json_string(&output("rustc", &["--version"]))
    );
    let _ = writeln!(j, "  \"load_average_start\": {},", json_string(&load_start));
    let _ = writeln!(j, "  \"load_average_end\": {},", json_string(&load_end));
    let _ = writeln!(j, "  \"repeats\": {}, \"warmup_runs\": 1,", cfg.repeats);
    j.push_str("  \"tests\": [\n");
    for (i, t) in tests.iter().enumerate() {
        let _ = write!(
            j,
            "    {{\"command\": {}, \"passed\": {}, \"summary\": {}}}",
            json_string(&t.command),
            t.passed,
            json_string(&t.summary)
        );
        j.push_str(if i + 1 < tests.len() { ",\n" } else { "\n" });
    }
    j.push_str("  ],\n  \"measurements\": [\n");
    for (i, r) in rows.iter().enumerate() {
        let size = r
            .size
            .iter()
            .map(|(k, v)| format!("{}: {v}", json_string(k)))
            .collect::<Vec<_>>()
            .join(", ");
        let without = r
            .gpu_without_transfer
            .as_ref()
            .map_or("null".to_string(), json_timing);
        let _ = write!(
            j,
            "    {{\"path\": {}, \"cpu_counterpart\": {}, \"size\": {{{size}}}, \"cpu\": {}, \"gpu_with_transfer\": {}, \"gpu_without_transfer\": {without}, \"max_abs_difference\": {:e}, \"reach_mismatches\": {}, \"load_average_before\": {}}}",
            json_string(r.path),
            json_string(r.cpu_counterpart),
            json_timing(&r.cpu),
            json_timing(&r.gpu_with_transfer),
            r.max_abs_difference,
            r.reach_mismatches,
            json_string(&r.load_average_before)
        );
        j.push_str(if i + 1 < rows.len() { ",\n" } else { "\n" });
    }
    j.push_str("  ]\n}\n");
    if let Err(e) = std::fs::write(&out, j) {
        eprintln!("could not write {}: {e}", out.display());
        return ExitCode::FAILURE;
    }
    println!("{}", out.display());
    ExitCode::SUCCESS
}
