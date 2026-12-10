//! GPU kernels against CPU references.
//!
//! Every kernel is compared with a plain CPU computation of the same
//! semiring operation on random inputs. The tests need a wgpu adapter;
//! a software adapter (Mesa lavapipe on Vulkan) is enough. When no adapter
//! of any kind can be created they print the reason and pass, unless the
//! environment variable `ARCWEIGHT_REQUIRE_GPU` is set, in which case they
//! fail; CI sets it on runners with lavapipe installed.

use arcweight::gpu::{GpuContext, is_gpu_available};
use proptest::prelude::*;
use std::sync::OnceLock;

fn context() -> Option<&'static GpuContext> {
    static CTX: OnceLock<Option<GpuContext>> = OnceLock::new();
    CTX.get_or_init(|| {
        if !is_gpu_available() {
            assert!(
                std::env::var_os("ARCWEIGHT_REQUIRE_GPU").is_none(),
                "ARCWEIGHT_REQUIRE_GPU is set but no wgpu adapter can be created"
            );
            eprintln!("GPU tests skipped: no wgpu adapter (hardware or fallback) can be created");
            return None;
        }
        Some(GpuContext::new_blocking().expect("an adapter exists, so a context can be created"))
    })
    .as_ref()
}

/// The unit roundoff of f32.
const U: f64 = 1.0 / 16_777_216.0;

/// The largest error flushing one subnormal f32 to zero can make.
const FTZ: f64 = 1.1754943508222875e-38;

/// gamma_k = k u / (1 - k u), the bound on k rounded operations.
fn gamma(k: usize) -> f64 {
    let ku = k as f64 * U;
    ku / (1.0 - ku)
}

/// The WGSL bound on the error of log(s) for s >= 1 at most `terms`:
/// absolute 2^-21 on [0.5, 2], 3 ulp elsewhere, and an ulp of a value y is
/// at most 2u |y|.
fn log_error(terms: usize) -> f64 {
    let top = (terms.max(1) as f64).ln();
    (2f64).powi(-21).max(6.0 * U * top)
}

/// The error of one log-semiring sum of `m` terms computed as
/// `min - log(sum exp(min - v_i))`, summed sequentially in depth `depth`,
/// for exact inputs, relative to an output of magnitude `out`; `arg` bounds
/// |min| + |v_i| over the terms (for the rounding of the exponent's
/// argument under any association of the subtraction).
///
/// derivation: an exponent a_i = v_i - min >= 0. the argument's rounding
/// is at most 2u * arg, and exp has derivative e^-a_i <= 1 there; exp is
/// within (3 + 2 a_i) ulp, an ulp of e^-a_i is at most 2u e^-a_i, so term i
/// is off by at most ((6 + 4 a_i) u + 2u arg) e^-a_i. relative to the sum
/// s = sum e^-a_i >= 1 that is at most (6 + 4 E[a]) u + 2u arg with E[a]
/// the softmax mean of a, and E[a] = H - ln s <= ln m. summation adds
/// gamma_depth; flushed subnormal terms add m 2^-126. log(s) then adds the
/// relative error of s (to first order; 1.01 covers the second) and its
/// own error, and the final subtraction rounds by u |out|.
fn lse_step(m: usize, depth: usize, arg: f64, out: f64) -> f64 {
    let rel = (6.0 + 4.0 * (m.max(1) as f64).ln()) * U + 2.0 * U * arg + gamma(depth);
    1.01 * rel + m as f64 * FTZ + log_error(m) + U * out.abs()
}

/// The bound on `log_sum_exp_gpu` over n values: passes of chunks of up to
/// 2048 values (8 per lane, then a tree of 8 levels), each adding its
/// lse_step to the error carried in from the last (log-sum-exp is
/// 1-lipschitz in each argument).
fn lse_reduction_bound(n: usize, exact: f64) -> f64 {
    let out = exact.abs() + (n as f64).ln() + 1.0;
    let mut total = 0.0;
    let mut len = n;
    loop {
        let k = len.min(2048);
        let depth = k.div_ceil(256).saturating_sub(1) + 8;
        total += lse_step(k, depth, 2.0 * out, out);
        len = len.div_ceil(2048);
        if len <= 1 {
            return total;
        }
    }
}

fn close(a: f32, b: f64, rel: f64) -> bool {
    if b.is_infinite() || a.is_infinite() {
        return a as f64 == b;
    }
    ((a as f64) - b).abs() <= rel * b.abs().max(1.0)
}

/// The log-semiring sum of negated log weights, in f64.
fn log_plus_ref(w: &[f32]) -> f64 {
    let m = w
        .iter()
        .map(|&x| -(x as f64))
        .fold(f64::NEG_INFINITY, f64::max);
    if m == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    -(m + w.iter().map(|&x| (-(x as f64) - m).exp()).sum::<f64>().ln())
}

fn weights() -> impl Strategy<Value = Vec<f32>> {
    prop::collection::vec(-50.0f32..50.0, 1..3000)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 48, ..ProptestConfig::default() })]

    #[test]
    fn reductions_match_cpu(w in weights()) {
        let Some(ctx) = context() else { return Ok(()) };
        let buf = ctx.create_weight_buffer(&w).unwrap();
        let min = w.iter().copied().fold(f32::INFINITY, f32::min);
        prop_assert_eq!(ctx.reduce_min_gpu(&buf).unwrap(), min);
        prop_assert_eq!(ctx.reduce_min(&buf).unwrap(), min);
        let sum: f64 = w.iter().map(|&x| x as f64).sum();
        let abs: f64 = w.iter().map(|&x| (x as f64).abs()).sum();
        let got = ctx.reduce_sum_gpu(&buf).unwrap() as f64;
        // any order of n - 1 correctly rounded f32 additions is within
        // gamma_{n-1} sum |x| of the exact sum (higham 2002, eq. 4.6), plus
        // 2^-126 per value for subnormals the device may flush to zero.
        let bound = gamma(w.len() - 1) * abs + w.len() as f64 * FTZ;
        prop_assert!((got - sum).abs() <= bound, "{got} vs {sum}, bound {bound}");
        prop_assert_eq!(ctx.reduce_sum(&buf).unwrap() as f64, got);
        let lse = ctx.log_sum_exp_gpu(&buf).unwrap() as f64;
        let exact = log_plus_ref(&w);
        let bound = lse_reduction_bound(w.len(), exact);
        prop_assert!((lse - exact).abs() <= bound, "{lse} vs {exact}, bound {bound}");
        prop_assert_eq!(ctx.read_buffer(&buf).unwrap(), w.clone());
    }

    #[test]
    fn elementwise_match_cpu(pairs in prop::collection::vec((-50.0f32..50.0, -50.0f32..50.0), 1..3000)) {
        let Some(ctx) = context() else { return Ok(()) };
        let (a, b): (Vec<f32>, Vec<f32>) = pairs.into_iter().unzip();
        let (ba, bb) = (ctx.create_weight_buffer(&a).unwrap(), ctx.create_weight_buffer(&b).unwrap());
        let min: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x.min(*y)).collect();
        let add: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let mul: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
        prop_assert_eq!(ctx.read_buffer(&ctx.elementwise_min(&ba, &bb).unwrap()).unwrap(), min);
        prop_assert_eq!(ctx.read_buffer(&ctx.elementwise_add(&ba, &bb).unwrap()).unwrap(), add);
        prop_assert_eq!(ctx.read_buffer(&ctx.elementwise_mul(&ba, &bb).unwrap()).unwrap(), mul);
    }

    #[test]
    fn batch_reduce_matches_cpu(ws in prop::collection::vec(weights(), 1..6)) {
        let Some(ctx) = context() else { return Ok(()) };
        let refs: Vec<&[f32]> = ws.iter().map(Vec::as_slice).collect();
        let got = ctx.batch_reduce_min(&refs).unwrap();
        let exp: Vec<f32> = ws.iter().map(|w| w.iter().copied().fold(f32::INFINITY, f32::min)).collect();
        prop_assert_eq!(got, exp);
    }
}

#[test]
fn semiring_zeros_and_edge_cases() {
    let Some(ctx) = context() else { return };
    // Log-semiring zero is +inf; a sum of zeros is zero.
    let inf = ctx.create_weight_buffer(&[f32::INFINITY; 300]).unwrap();
    assert_eq!(ctx.log_sum_exp_gpu(&inf).unwrap(), f32::INFINITY);
    assert_eq!(ctx.reduce_min_gpu(&inf).unwrap(), f32::INFINITY);
    // A zero mixed with ordinary weights does not change the sum.
    let mut w = vec![f32::INFINITY; 300];
    w[123] = 2.0;
    let b = ctx.create_weight_buffer(&w).unwrap();
    assert!(close(ctx.log_sum_exp_gpu(&b).unwrap(), 2.0, 1e-6));
    // Empty buffers: the semiring zeros.
    let e = ctx.create_weight_buffer(&[]).unwrap();
    assert_eq!(ctx.reduce_min_gpu(&e).unwrap(), f32::INFINITY);
    assert_eq!(ctx.reduce_sum_gpu(&e).unwrap(), 0.0);
    assert_eq!(ctx.log_sum_exp_gpu(&e).unwrap(), f32::INFINITY);
    // Length mismatch is refused.
    let a = ctx.create_weight_buffer(&[1.0, 2.0]).unwrap();
    let c = ctx.create_weight_buffer(&[1.0]).unwrap();
    assert!(ctx.elementwise_add(&a, &c).is_err());
}

// ---------------------------------------------------------------------------
// the adapter against the accuracy rules the tolerances rest on
// ---------------------------------------------------------------------------

/// Runs `y = f(x)` for f = exp or log on the adapter, with plain f32
/// buffers (every value finite), and returns y.
fn probe(ctx: &GpuContext, function: &str, xs: &[f32]) -> Vec<f32> {
    use wgpu::util::DeviceExt;
    let device = ctx.device();
    let source = format!(
        "@group(0) @binding(0) var<storage, read> xs: array<f32>;\n\
         @group(0) @binding(1) var<storage, read_write> ys: array<f32>;\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n\
             if (g.x < arrayLength(&xs)) {{ ys[g.x] = {function}(xs[g.x]); }}\n\
         }}\n"
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("probe"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("probe"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes = 4 * xs.len() as u64;
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(xs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups((xs.len() as u32).div_ceil(256), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, bytes);
    ctx.queue().submit(Some(encoder.finish()));
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    ctx.wait_idle().unwrap();
    let data = staging.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice(&data).to_vec()
}

/// One unit in the last place of the f32 nearest a normal value y.
fn ulp(y: f64) -> f64 {
    2f64.powi(y.abs().log2().floor() as i32 - 23)
}

/// The kernels' tolerances assume the WGSL accuracy of exp (3 + 2|x| ulp)
/// and log (2^-21 absolute on [0.5, 2], 3 ulp elsewhere) over the ranges
/// they use: exponents in [-87, 0] and logarithms of sums in [0.5, 2^24].
/// WGSL requires these bounds; this checks that the adapter meets them.
#[test]
fn adapter_meets_wgsl_exp_and_log_accuracy() {
    let Some(ctx) = context() else { return };
    let n = 1 << 16;
    let xs: Vec<f32> = (0..n).map(|i| -87.0 * i as f32 / (n - 1) as f32).collect();
    for (&x, &y) in xs.iter().zip(&probe(ctx, "exp", &xs)) {
        let exact = (x as f64).exp();
        let err = (y as f64 - exact).abs() / ulp(exact);
        assert!(
            err <= 3.0 + 2.0 * (x as f64).abs(),
            "exp({x}) = {y}, {err} ulp from {exact}"
        );
    }
    let ys: Vec<f32> = (0..n)
        .map(|i| (0.5f64 * 2f64.powf(25.0 * i as f64 / (n - 1) as f64)) as f32)
        .collect();
    for (&y, &l) in ys.iter().zip(&probe(ctx, "log", &ys)) {
        let exact = (y as f64).ln();
        let err = (l as f64 - exact).abs();
        if (0.5..=2.0).contains(&y) {
            assert!(err <= 2f64.powi(-21), "log({y}) = {l}, off by {err}");
        } else {
            assert!(
                err <= 3.0 * ulp(exact),
                "log({y}) = {l}, {} ulp",
                err / ulp(exact)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// shortest distance against an f64 oracle and the CPU path
// ---------------------------------------------------------------------------

use crate::machines::{GenParams, Spec, acyclic_spec, cyclic_spec};
use arcweight::Error;
use arcweight::algorithms::distance::{
    Backend, Direction, DistanceMethod, ShortestDistanceOptions, shortest_distance_on,
    shortest_distance_with,
};
use arcweight::gpu::{GpuOptions, GpuSemiring, PathSumOptions};
use arcweight::interchange::ArrayWeight;
use arcweight::prelude::*;

/// The kernel semiring of a test weight type, and how its values are
/// encoded for the kernel: tropical costs, or negated logarithms for log
/// and probability weights.
trait Kernel: ArrayWeight + Clone {
    const LOG: bool;
    /// Whether the f64 value is rounded to f32 on upload.
    const ROUNDED: bool;
    fn encode(v: f64) -> f64;
}

impl Kernel for TropicalWeight {
    const LOG: bool = false;
    const ROUNDED: bool = false;
    fn encode(v: f64) -> f64 {
        v
    }
}

impl Kernel for LogWeight {
    const LOG: bool = true;
    const ROUNDED: bool = true;
    fn encode(v: f64) -> f64 {
        v
    }
}

impl Kernel for ProbabilityWeight {
    const LOG: bool = true;
    const ROUNDED: bool = true;
    fn encode(p: f64) -> f64 {
        if p == 0.0 { f64::INFINITY } else { -p.ln() }
    }
}

/// The propagation graph of a machine in the kernel encoding, in f64, with
/// the values as the GPU receives them (rounded to f32 where the upload
/// rounds) and as they are.
struct Problem {
    n: usize,
    /// (source, target, weight as uploaded, exact weight)
    arcs: Vec<(usize, usize, f64, f64)>,
    init: Vec<f64>,
    init_exact: Vec<f64>,
}

fn problem<W: Kernel>(f: &VectorFst<W>, direction: Direction) -> Problem {
    let n = f.num_states();
    let up = |v: f64| if W::ROUNDED { v as f32 as f64 } else { v };
    let mut arcs = Vec::new();
    let mut init_exact = vec![f64::INFINITY; n];
    for q in f.states() {
        for a in f.arcs(q) {
            let w = W::encode(a.weight.to_f64());
            let (s, t) = match direction {
                Direction::Forward => (q as usize, a.nextstate as usize),
                Direction::Reverse => (a.nextstate as usize, q as usize),
            };
            arcs.push((s, t, up(w), w));
        }
        if direction == Direction::Reverse {
            if let Some(fw) = f.final_weight(q) {
                init_exact[q as usize] = W::encode(fw.to_f64());
            }
        }
    }
    if direction == Direction::Forward {
        if let Some(s) = f.start() {
            init_exact[s as usize] = 0.0;
        }
    }
    let init = init_exact.iter().map(|&v| up(v)).collect();
    Problem {
        n,
        arcs,
        init,
        init_exact,
    }
}

/// Exact f64 forward path sums of an acyclic problem in topological order
/// (an independent reference), with the per-state bound on the GPU's f32
/// error derived alongside.
///
/// tropical: a value is min over terms v_i = d[s_i] + w_i, each one
/// correctly rounded addition, and min is exact, so the error is the
/// largest error of a term: e[s_i] + u |v_i|.
/// log: the error of a term is e[s_i] + u |w_i| (the weight's rounding to
/// f32) + u |v_i| (the addition); the sum adds lse_step over its m terms,
/// summed sequentially (depth m - 1).
fn acyclic_reference(p: &Problem, log: bool) -> (Vec<f64>, Vec<f64>) {
    let mut incoming: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); p.n];
    let mut indegree = vec![0usize; p.n];
    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); p.n];
    for &(s, t, w_up, w) in &p.arcs {
        incoming[t].push((s, w_up, w));
        indegree[t] += 1;
        outgoing[s].push(t);
    }
    let mut order: Vec<usize> = (0..p.n).filter(|&q| indegree[q] == 0).collect();
    let mut head = 0;
    while head < order.len() {
        let s = order[head];
        head += 1;
        for &t in &outgoing[s] {
            indegree[t] -= 1;
            if indegree[t] == 0 {
                order.push(t);
            }
        }
    }
    assert_eq!(order.len(), p.n, "the problem is acyclic");
    let mut d = vec![f64::INFINITY; p.n];
    let mut e = vec![0.0f64; p.n];
    for &t in &order {
        // terms: (exact value, carried error, |pieces| for the argument)
        let mut terms: Vec<(f64, f64, f64)> = Vec::new();
        if p.init_exact[t].is_finite() {
            let rounding = (p.init[t] - p.init_exact[t]).abs();
            terms.push((p.init_exact[t], rounding, p.init_exact[t].abs()));
        }
        for &(s, w_up, w) in &incoming[t] {
            if d[s].is_finite() && w.is_finite() {
                let v = d[s] + w;
                let carried = e[s] + (w_up - w).abs() + U * v.abs() * 1.001;
                terms.push((v, carried, d[s].abs() + w.abs()));
            }
        }
        if terms.is_empty() {
            continue;
        }
        let min = terms.iter().map(|t| t.0).fold(f64::INFINITY, f64::min);
        let carried = terms.iter().map(|t| t.1).fold(0.0, f64::max);
        if log {
            let sum: f64 = terms.iter().map(|t| (min - t.0).exp()).sum();
            d[t] = min - sum.ln();
            let arg = terms.iter().map(|t| min.abs() + t.2).fold(0.0, f64::max);
            e[t] = carried + lse_step(terms.len(), terms.len() - 1, arg, d[t]);
        } else {
            d[t] = min;
            e[t] = carried;
        }
    }
    (d, e)
}

fn gpu_values<W: Kernel>(d: &[W]) -> Vec<f64> {
    d.iter().map(|w| W::encode(w.to_f64())).collect()
}

/// Asserts that every GPU value is within its bound of the reference, and
/// that zeros (unreached states) agree exactly.
fn assert_within(what: &str, gpu: &[f64], reference: &[f64], bound: &[f64]) {
    assert_eq!(gpu.len(), reference.len(), "{what}: lengths");
    for q in 0..gpu.len() {
        let (g, r) = (gpu[q], reference[q]);
        if r.is_infinite() || g.is_infinite() {
            assert_eq!(g, r, "{what}: state {q} reached on one side only");
        } else {
            assert!(
                (g - r).abs() <= bound[q],
                "{what}: state {q}: {g} vs {r}, bound {}",
                bound[q]
            );
        }
    }
}

/// Builds a machine from a spec's structure with real-valued weights drawn
/// from `weights` (cycled), so the kernels' rounding is exercised.
fn realize<W: Semiring>(spec: &Spec, weights: &[f64], make: impl Fn(f64) -> W) -> VectorFst<W> {
    let mut f = VectorFst::<W>::new();
    for _ in 0..spec.num_states {
        f.add_state();
    }
    f.set_start(spec.start as StateId);
    let mut next = weights.iter().cycle();
    for (s, c) in spec.finals.iter().enumerate() {
        if c.is_some() {
            f.set_final(s as StateId, make(*next.next().unwrap()));
        }
    }
    for &(s, i, o, _, d) in &spec.arcs {
        f.add_arc(
            s as StateId,
            Arc::new(i, o, make(*next.next().unwrap()), d as StateId),
        );
    }
    f
}

fn wide() -> GenParams {
    GenParams {
        max_states: 700,
        max_arcs: 3000,
        max_label: 3,
        epsilon_percent: 20,
    }
}

/// Checks one acyclic machine in one direction against the f64 reference
/// and the CPU path.
fn check_acyclic<W: Kernel>(f: &VectorFst<W>, direction: Direction) {
    let ctx = context().unwrap();
    let options = ShortestDistanceOptions {
        direction,
        ..Default::default()
    };
    let gpu = gpu_values(&ctx.shortest_distance(f, &options).unwrap());
    let (reference, bound) = acyclic_reference(&problem(f, direction), W::LOG);
    assert_within("gpu vs f64 reference", &gpu, &reference, &bound);
    // the cpu path: tropical in f32 (the same path-sum rounding again),
    // log and probability in f64 (rounding far below the gpu's)
    let cpu = gpu_values(&shortest_distance_with(f, &options).unwrap());
    let cpu_bound: Vec<f64> = bound
        .iter()
        .zip(&reference)
        .map(|(b, r)| {
            if W::LOG {
                b + 1e-9 * r.abs().max(1.0)
            } else {
                2.0 * b
            }
        })
        .collect();
    assert_within("gpu vs cpu", &gpu, &cpu, &cpu_bound);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, ..ProptestConfig::default() })]

    #[test]
    fn tropical_distances_of_acyclic_machines(
        spec in acyclic_spec(wide()),
        weights in prop::collection::vec(-20.0f64..20.0, 1..64),
    ) {
        if context().is_none() { return Ok(()); }
        let f = realize(&spec, &weights, |v| TropicalWeight::new(v as f32));
        check_acyclic(&f, Direction::Forward);
        check_acyclic(&f, Direction::Reverse);
    }

    #[test]
    fn log_distances_of_acyclic_machines(
        spec in acyclic_spec(wide()),
        weights in prop::collection::vec(-3.0f64..12.0, 1..64),
    ) {
        if context().is_none() { return Ok(()); }
        let f = realize(&spec, &weights, LogWeight::new);
        check_acyclic(&f, Direction::Forward);
        check_acyclic(&f, Direction::Reverse);
    }

    #[test]
    fn probability_distances_of_acyclic_machines(
        spec in acyclic_spec(wide()),
        weights in prop::collection::vec(0.0f64..1.5, 1..64),
    ) {
        if context().is_none() { return Ok(()); }
        let f = realize(&spec, &weights, ProbabilityWeight::new);
        check_acyclic(&f, Direction::Forward);
        check_acyclic(&f, Direction::Reverse);
    }
}

/// Forward and path-length sums X and Y of a cyclic problem in the
/// probability domain, by f64 jacobi iteration to a change below 1e-15
/// relative: X_t = b_t + sum_{s->t} X_s p, Y_t = sum_{s->t} (Y_s + X_s) p,
/// so Y_t / X_t is the expected number of arcs on a path into t.
fn cyclic_log_reference(p: &Problem) -> (Vec<f64>, Vec<f64>) {
    let b: Vec<f64> = p.init_exact.iter().map(|&v| (-v).exp()).collect();
    let mut x = b.clone();
    let mut y = vec![0.0; p.n];
    for _ in 0..100_000 {
        let mut nx = b.clone();
        let mut ny = vec![0.0; p.n];
        for &(s, t, _, w) in &p.arcs {
            let pr = (-w).exp();
            nx[t] += x[s] * pr;
            ny[t] += (y[s] + x[s]) * pr;
        }
        let moved = (0..p.n)
            .any(|q| (nx[q] - x[q]).abs() > 1e-15 * nx[q] || (ny[q] - y[q]).abs() > 1e-15 * ny[q]);
        x = nx;
        y = ny;
        if !moved {
            let d = x
                .iter()
                .map(|&v| if v == 0.0 { f64::INFINITY } else { -v.ln() })
                .collect();
            let len = (0..p.n)
                .map(|q| if x[q] > 0.0 { y[q] / x[q] } else { 0.0 })
                .collect();
            return (d, len);
        }
    }
    panic!("the reference iteration did not converge");
}

/// A cyclic spec realized in the log semiring with every arc's probability
/// at most 1 / (2 max(outdegree of its source, indegree of its target)), so
/// every row and column of the arc matrix sums to at most 1/2 and the
/// iteration contracts by 1/2 in either direction.
fn contracting_log_machine(spec: &Spec, fractions: &[f64]) -> VectorFst<LogWeight> {
    let mut outdeg = vec![0usize; spec.num_states];
    let mut indeg = vec![0usize; spec.num_states];
    for a in &spec.arcs {
        outdeg[a.0] += 1;
        indeg[a.4] += 1;
    }
    let mut f = VectorFst::<LogWeight>::new();
    for _ in 0..spec.num_states {
        f.add_state();
    }
    f.set_start(spec.start as StateId);
    let mut next = fractions.iter().cycle();
    for (s, c) in spec.finals.iter().enumerate() {
        if c.is_some() {
            f.set_final(s as StateId, LogWeight::new(-next.next().unwrap().ln()));
        }
    }
    for &(s, i, o, _, d) in &spec.arcs {
        let cap = 0.5 / outdeg[s].max(indeg[d]) as f64;
        let p = cap * next.next().unwrap();
        f.add_arc(
            s as StateId,
            Arc::new(i, o, LogWeight::new(-p.ln()), d as StateId),
        );
    }
    f
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, ..ProptestConfig::default() })]

    /// tropical on cyclic machines with positive weights: bellman-ford
    /// sweeps reach the exact f32 fixed point, the f32 sum along some path
    /// of at most V - 1 arcs whose partial sums are at most its total
    /// (weights are positive), so the error is at most (V - 1) u d.
    #[test]
    fn tropical_distances_of_cyclic_machines(
        spec in cyclic_spec(GenParams { max_states: 300, max_arcs: 1200, ..wide() }),
        weights in prop::collection::vec(0.1f64..10.0, 1..64),
    ) {
        let Some(ctx) = context() else { return Ok(()) };
        let f = realize(&spec, &weights, |v| TropicalWeight::new(v as f32));
        for direction in [Direction::Forward, Direction::Reverse] {
            let options = ShortestDistanceOptions { direction, ..Default::default() };
            let gpu = gpu_values(&ctx.shortest_distance(&f, &options).unwrap());
            let cpu = gpu_values(&shortest_distance_with(&f, &options).unwrap());
            // both sides carry the path-sum rounding, so twice the bound
            let n = f.num_states() as f64;
            let bound: Vec<f64> = cpu.iter().map(|d| 2.0 * (n - 1.0).max(0.0) * U * d.abs() * 1.001).collect();
            assert_within("gpu vs cpu (tropical, cyclic)", &gpu, &cpu, &bound);
        }
    }

    /// log on contracting cyclic machines. at the fixed point every sweep
    /// makes each value's mass off by a factor within e^(±e_max), where
    /// e_max is the largest one-step error (weight rounding, the addition,
    /// lse_step); a path of k arcs carries k + 1 such factors, so the
    /// mass-weighted error at t is at most (E_t + 1) e_max to first order,
    /// E_t the expected number of arcs on a path into t; the factor 2
    /// covers the higher orders while (E_t + 1) e_max <= 0.01, checked. the
    /// stopping rule leaves at most the last change, max(delta, 2^-21 |d|),
    /// times rho / (1 - rho) = 1 for the contraction rho = 1/2.
    #[test]
    fn log_distances_of_cyclic_machines(
        spec in cyclic_spec(GenParams { max_states: 200, max_arcs: 800, ..wide() }),
        fractions in prop::collection::vec(0.05f64..1.0, 1..64),
    ) {
        let Some(ctx) = context() else { return Ok(()) };
        let f = contracting_log_machine(&spec, &fractions);
        for direction in [Direction::Forward, Direction::Reverse] {
            let options = ShortestDistanceOptions { direction, ..Default::default() };
            let gpu = gpu_values(&ctx.shortest_distance(&f, &options).unwrap());
            let p = problem(&f, direction);
            let (reference, lengths) = cyclic_log_reference(&p);
            let max_in = (0..p.n).map(|t| p.arcs.iter().filter(|a| a.1 == t).count()).max().unwrap_or(0) + 1;
            let top = reference.iter().chain(&p.init_exact).chain(p.arcs.iter().map(|a| &a.3))
                .filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()));
            let e_max = 2.0 * U * top + 1.001 * U * 2.0 * top
                + lse_step(max_in, max_in - 1, 3.0 * top, top);
            let bound: Vec<f64> = (0..p.n).map(|q| {
                assert!((lengths[q] + 1.0) * e_max <= 0.01, "first-order regime");
                2.0 * (lengths[q] + 1.0) * e_max + 1e-6f64.max(2f64.powi(-21) * reference[q].abs())
            }).collect();
            assert_within("gpu vs f64 reference (log, cyclic)", &gpu, &reference, &bound);
            // the cpu path closes these components exactly in f64
            let exact = ShortestDistanceOptions { method: DistanceMethod::Exact, ..options };
            let cpu = gpu_values(&shortest_distance_with(&f, &exact).unwrap());
            let cpu_bound: Vec<f64> = bound.iter().map(|b| b + 1e-9).collect();
            assert_within("gpu vs cpu (log, cyclic)", &gpu, &cpu, &cpu_bound);
        }
    }

    /// a batch is the disjoint union of its machines: each state is
    /// relaxed by the same operations in the same order as alone, so
    /// acyclic and tropical results are identical bit for bit.
    #[test]
    fn batches_equal_single_machines(
        specs in prop::collection::vec(acyclic_spec(GenParams { max_states: 120, max_arcs: 400, ..wide() }), 1..6),
        cyclic in cyclic_spec(GenParams { max_states: 60, max_arcs: 200, ..wide() }),
        weights in prop::collection::vec(0.1f64..9.0, 1..32),
    ) {
        let Some(ctx) = context() else { return Ok(()) };
        let options = ShortestDistanceOptions::default();
        let logs: Vec<_> = specs.iter().map(|s| realize(s, &weights, LogWeight::new)).collect();
        let refs: Vec<&VectorFst<LogWeight>> = logs.iter().collect();
        let batch = ctx.shortest_distance_batch(&refs, &options).unwrap();
        for (f, d) in logs.iter().zip(&batch) {
            prop_assert_eq!(d, &ctx.shortest_distance(f, &options).unwrap());
        }
        let mut trops: Vec<_> = specs.iter().map(|s| realize(s, &weights, |v| TropicalWeight::new(v as f32))).collect();
        trops.push(realize(&cyclic, &weights, |v| TropicalWeight::new(v as f32)));
        let refs: Vec<&VectorFst<TropicalWeight>> = trops.iter().collect();
        let batch = ctx.shortest_distance_batch(&refs, &options).unwrap();
        for (f, d) in trops.iter().zip(&batch) {
            prop_assert_eq!(d, &ctx.shortest_distance(f, &options).unwrap());
        }
    }
}

/// A chain of `n` states with arc weights from `w`.
fn chain<W: Semiring>(n: usize, w: impl Fn(usize) -> W) -> VectorFst<W> {
    let mut f = VectorFst::<W>::new();
    for _ in 0..n {
        f.add_state();
    }
    if n > 0 {
        f.set_start(0);
        f.set_final((n - 1) as StateId, W::one());
    }
    for i in 1..n {
        f.add_arc((i - 1) as StateId, Arc::new(1, 1, w(i), i as StateId));
    }
    f
}

/// A start state with `width` arcs to distinct states, all of which have
/// an arc to one sink: a layer of `width` states, and a state with
/// `width` incoming arcs.
fn fan<W: Semiring>(width: usize, w: impl Fn(usize) -> W) -> VectorFst<W> {
    let mut f = VectorFst::<W>::new();
    let s = f.add_state();
    f.set_start(s);
    let sink = f.add_state();
    f.set_final(sink, W::one());
    for i in 0..width {
        let q = f.add_state();
        f.add_arc(s, Arc::new(1, 1, w(i), q));
        f.add_arc(q, Arc::new(1, 1, w(i + 1), sink));
    }
    f
}

#[test]
fn edge_cases_of_shortest_distance() {
    let Some(ctx) = context() else { return };
    let options = ShortestDistanceOptions::default();
    let reverse = ShortestDistanceOptions {
        direction: Direction::Reverse,
        ..options
    };
    // the empty machine
    let empty = VectorFst::<LogWeight>::new();
    assert!(ctx.shortest_distance(&empty, &options).unwrap().is_empty());
    // no start state: every forward distance is zero
    let mut f = VectorFst::<TropicalWeight>::new();
    let (a, b) = (f.add_state(), f.add_state());
    f.set_final(b, TropicalWeight::one());
    f.add_arc(a, Arc::new(1, 1, TropicalWeight::new(1.0), b));
    assert!(
        ctx.shortest_distance(&f, &options)
            .unwrap()
            .iter()
            .all(Semiring::is_zero)
    );
    // unreachable states and semiring-zero arcs stay zero; the zero
    // annihilates; derivation by hand: 0 -1-> 1 -2-> 2 (final), 0 -zero-> 3,
    // state 4 has no incoming arc.
    let mut g = VectorFst::<TropicalWeight>::new();
    for _ in 0..5 {
        g.add_state();
    }
    g.set_start(0);
    g.set_final(2, TropicalWeight::new(0.5));
    g.add_arc(0, Arc::new(1, 1, TropicalWeight::new(1.0), 1));
    g.add_arc(1, Arc::new(1, 1, TropicalWeight::new(2.0), 2));
    g.add_arc(0, Arc::new(1, 1, TropicalWeight::zero(), 3));
    g.add_arc(4, Arc::new(1, 1, TropicalWeight::new(1.0), 2));
    let d = ctx.shortest_distance(&g, &options).unwrap();
    let zero = TropicalWeight::zero();
    assert_eq!(
        d,
        vec![
            TropicalWeight::new(0.0),
            TropicalWeight::new(1.0),
            TropicalWeight::new(3.0),
            zero,
            zero
        ]
    );
    let r = ctx.shortest_distance(&g, &reverse).unwrap();
    assert_eq!(
        r,
        vec![
            TropicalWeight::new(3.5),
            TropicalWeight::new(2.5),
            TropicalWeight::new(0.5),
            zero,
            TropicalWeight::new(1.5)
        ]
    );
    // probability zero arcs: p = 0 is +inf in the log kernel
    let mut p = VectorFst::<ProbabilityWeight>::new();
    let (a, b) = (p.add_state(), p.add_state());
    p.set_start(a);
    p.set_final(b, ProbabilityWeight::one());
    p.add_arc(a, Arc::new(1, 1, ProbabilityWeight::new(0.0), b));
    p.add_arc(a, Arc::new(1, 1, ProbabilityWeight::new(0.25), b));
    let d = ctx.shortest_distance(&p, &options).unwrap();
    assert_eq!(d[0], ProbabilityWeight::one());
    // 0.25 as -ln 0.25 in f32 and back: within one f32 rounding of the
    // logarithm plus the log-sum-exp of one term
    assert!((d[1].value() - 0.25).abs() <= 0.25 * (lse_step(1, 0, 2.0, 1.4) + U * 1.4));
    // a self-loop: the tropical closure of a positive loop is one
    let mut l = VectorFst::<TropicalWeight>::new();
    let s = l.add_state();
    l.set_start(s);
    l.add_arc(s, Arc::new(1, 1, TropicalWeight::new(2.0), s));
    assert_eq!(
        ctx.shortest_distance(&l, &options).unwrap(),
        vec![TropicalWeight::one()]
    );
    // a probability-1e-3 chain of 100 arcs reaches p = 1e-300, far below
    // the smallest f32; the log kernel keeps it: 100 additions of -ln 1e-3
    // (each rounded, |value| <= 691) and one log-sum-exp of one term each
    let c = chain(101, |_| ProbabilityWeight::new(1e-3));
    let d = ctx.shortest_distance(&c, &options).unwrap();
    let logs: Vec<f64> = d.iter().map(|w| -w.value().ln()).collect();
    let step = U * 6.91 + U * 691.0 + lse_step(1, 0, 1400.0, 691.0);
    for (i, &v) in logs.iter().enumerate() {
        let exact = i as f64 * -(1e-3f64.ln());
        assert!(
            (v - exact).abs() <= i as f64 * step,
            "state {i}: {v} vs {exact}"
        );
    }
    assert!(*d[100].value() > 0.0 && *d[100].value() < 1e-299);
}

#[test]
fn workgroup_boundaries_and_layers() {
    let Some(ctx) = context() else { return };
    let options = ShortestDistanceOptions::default();
    // layers of 255, 256, 257, 513 states and sinks with as many incoming
    // arcs; integer costs make every tropical sum exact in f32
    for width in [1, 255, 256, 257, 513, 2049] {
        let f = fan(width, |i| TropicalWeight::new((i % 7) as f32));
        let gpu = ctx.shortest_distance(&f, &options).unwrap();
        assert_eq!(
            gpu,
            shortest_distance_with(&f, &options).unwrap(),
            "width {width}"
        );
        let r = ShortestDistanceOptions {
            direction: Direction::Reverse,
            ..options
        };
        assert_eq!(
            ctx.shortest_distance(&f, &r).unwrap(),
            shortest_distance_with(&f, &r).unwrap()
        );
    }
    // a chain deeper than one submission of layers (4096)
    let c = chain(5000, |i| TropicalWeight::new((i % 3) as f32));
    assert_eq!(
        ctx.shortest_distance(&c, &options).unwrap(),
        shortest_distance_with(&c, &options).unwrap()
    );
}

#[test]
fn limits_are_chunked_or_refused() {
    let Some(_) = context() else { return };
    let f = fan(2000, |i| TropicalWeight::new((i % 5) as f32));
    let options = ShortestDistanceOptions::default();
    let expected = shortest_distance_with(&f, &options).unwrap();
    // 2000 states in one layer need 8 workgroups: a 4 x 2 grid
    let ctx4 = GpuContext::with_options_blocking(GpuOptions {
        max_compute_workgroups_per_dimension: Some(4),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(ctx4.shortest_distance(&f, &options).unwrap(), expected);
    let w: Vec<f32> = (0..5000).map(|i| (i % 11) as f32).collect();
    assert_eq!(
        ctx4.reduce_min(&ctx4.create_weight_buffer(&w).unwrap())
            .unwrap(),
        0.0
    );
    let ws: Vec<&[f32]> = (0..12).map(|i| &w[i * 100..i * 100 + 50]).collect();
    let expected_mins: Vec<f32> = (0..12)
        .map(|i| {
            w[i * 100..i * 100 + 50]
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min)
        })
        .collect();
    // 12 segments, one workgroup each: a 4 x 3 grid
    assert_eq!(ctx4.batch_reduce_min(&ws).unwrap(), expected_mins);
    // 20 segments exceed a 4 x 4 grid: refused
    let ws20: Vec<&[f32]> = (0..20).map(|i| &w[i * 100..i * 100 + 50]).collect();
    assert!(matches!(
        ctx4.batch_reduce_min(&ws20),
        Err(Error::GpuUnsupported { .. })
    ));
    // past a 2 x 2 grid: refused, naming the limit
    let ctx2 = GpuContext::with_options_blocking(GpuOptions {
        max_compute_workgroups_per_dimension: Some(2),
        ..Default::default()
    })
    .unwrap();
    match ctx2.shortest_distance(&f, &options) {
        Err(Error::GpuUnsupported { reason, .. }) => {
            assert!(
                reason.contains("max_compute_workgroups_per_dimension"),
                "{reason}"
            )
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    // a binding of 1 KiB holds 256 values: 4000 arcs are refused
    let small = GpuContext::with_options_blocking(GpuOptions {
        max_storage_buffer_binding_size: Some(1024),
        ..Default::default()
    })
    .unwrap();
    match small.shortest_distance(&f, &options) {
        Err(Error::GpuUnsupported { reason, .. }) => {
            assert!(
                reason.contains("max_storage_buffer_binding_size"),
                "{reason}"
            )
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert!(matches!(
        small.create_weight_buffer(&w),
        Err(Error::GpuUnsupported { .. })
    ));
}

#[test]
fn refusals_and_backends() {
    let Some(ctx) = context() else { return };
    let options = ShortestDistanceOptions::default();
    // real weights: no kernel; the gpu backend refuses, gpu-or-cpu computes
    let real = chain(4, |_| RealWeight::new(-0.5));
    assert!(matches!(
        ctx.shortest_distance(&real, &options),
        Err(Error::GpuUnsupported { .. })
    ));
    assert!(matches!(
        shortest_distance_on(&real, &options, Backend::Gpu),
        Err(Error::GpuUnsupported { .. })
    ));
    assert_eq!(
        shortest_distance_on(&real, &options, Backend::GpuOrCpu).unwrap(),
        shortest_distance_with(&real, &options).unwrap()
    );
    // exact closure of a cycle: refused on the gpu, computed on the cpu
    let mut cyc = VectorFst::<LogWeight>::new();
    let s = cyc.add_state();
    cyc.set_start(s);
    cyc.set_final(s, LogWeight::one());
    cyc.add_arc(s, Arc::new(1, 1, LogWeight::new(2f64.ln()), s));
    let exact = ShortestDistanceOptions {
        method: DistanceMethod::Exact,
        ..options
    };
    assert!(matches!(
        ctx.shortest_distance(&cyc, &exact),
        Err(Error::GpuUnsupported { .. })
    ));
    let d = shortest_distance_on(&cyc, &exact, Backend::GpuOrCpu).unwrap();
    // 1 + 1/2 + 1/4 + ... = 2: -ln 2
    assert!((d[0].value() + 2f64.ln()).abs() < 1e-12);
    // the same cycle by iteration on the gpu: -ln 2 within the stopping
    // rule's 1e-6 (the contraction is 1/2) and one step's rounding
    let g = shortest_distance_on(&cyc, &options, Backend::Gpu).unwrap();
    assert!((g[0].value() + 2f64.ln()).abs() <= 1e-6 + 2.0 * lse_step(2, 1, 2.0, 0.7));
    // a reachable negative tropical cycle diverges: refused like the cpu
    let mut neg = VectorFst::<TropicalWeight>::new();
    let (a, b) = (neg.add_state(), neg.add_state());
    neg.set_start(a);
    neg.add_arc(a, Arc::new(1, 1, TropicalWeight::new(1.0), b));
    neg.add_arc(b, Arc::new(1, 1, TropicalWeight::new(-2.0), a));
    assert!(matches!(
        ctx.shortest_distance(&neg, &options),
        Err(Error::Precondition { .. })
    ));
    assert!(matches!(
        shortest_distance_with(&neg, &options),
        Err(Error::Precondition { .. })
    ));
    // a log cycle of probability 2 diverges
    let mut big = VectorFst::<LogWeight>::new();
    let s = big.add_state();
    big.set_start(s);
    big.add_arc(s, Arc::new(1, 1, LogWeight::new(-(2f64.ln())), s));
    let few = ShortestDistanceOptions {
        max_relaxations: Some(64),
        ..options
    };
    assert!(matches!(
        ctx.shortest_distance(&big, &few),
        Err(Error::Precondition { .. })
    ));
    // a negative cycle no path reaches: by definition every distance is a
    // sum over no path or over the paths from the start, so the start is
    // one and the cycle's states are zero
    let mut far = VectorFst::<TropicalWeight>::new();
    let (a, b, c) = (far.add_state(), far.add_state(), far.add_state());
    far.set_start(a);
    far.add_arc(b, Arc::new(1, 1, TropicalWeight::new(-1.0), c));
    far.add_arc(c, Arc::new(1, 1, TropicalWeight::new(-1.0), b));
    let zero = TropicalWeight::zero();
    assert_eq!(
        ctx.shortest_distance(&far, &options).unwrap(),
        vec![TropicalWeight::one(), zero, zero]
    );
    // values past the f32 margin are refused, not overflowed
    let huge = chain(3, |_| LogWeight::new(1e31));
    assert!(matches!(
        ctx.shortest_distance(&huge, &options),
        Err(Error::GpuUnsupported { .. })
    ));
    // inputs the kernels cannot hold are refused on upload
    assert!(ctx.create_weight_buffer(&[1.0, f32::NAN]).is_err());
    assert!(ctx.create_weight_buffer(&[f32::NEG_INFINITY]).is_err());
    let near = ctx.create_weight_buffer(&[1e30; 4]).unwrap();
    assert!(ctx.reduce_sum(&near).is_err());
    assert!(ctx.elementwise_mul(&near, &near).is_err());
}

#[test]
fn relax_is_one_jacobi_step() {
    let Some(ctx) = context() else { return };
    // 0 -1-> 1 -2-> 2 and 0 -4-> 2: from init (0, inf, inf) one step gives
    // (0, 1, 4) and the next (0, 1, 3), the fixed point
    let graph = ctx
        .upload_graph(
            GpuSemiring::Tropical,
            3,
            &[0, 1, 0],
            &[1, 2, 2],
            &[1.0, 2.0, 4.0],
        )
        .unwrap();
    assert!(graph.is_acyclic());
    assert_eq!(graph.num_layers(), Some(3));
    let init = ctx
        .create_weight_buffer(&[0.0, f32::INFINITY, f32::INFINITY])
        .unwrap();
    let one = ctx.relax(&graph, &init, &init).unwrap();
    assert_eq!(ctx.read_buffer(&one).unwrap(), vec![0.0, 1.0, 4.0]);
    let two = ctx.relax(&graph, &init, &one).unwrap();
    assert_eq!(ctx.read_buffer(&two).unwrap(), vec![0.0, 1.0, 3.0]);
    let all = ctx
        .path_sums(&graph, &init, &PathSumOptions::default())
        .unwrap();
    assert_eq!(ctx.read_buffer(&all).unwrap(), vec![0.0, 1.0, 3.0]);
    // malformed graphs are refused
    assert!(
        ctx.upload_graph(GpuSemiring::Log, 2, &[0], &[2], &[1.0])
            .is_err()
    );
    assert!(
        ctx.upload_graph(GpuSemiring::Log, 2, &[0], &[1], &[])
            .is_err()
    );
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, ..ProptestConfig::default() })]

    /// the batched reductions are one segmented dispatch; each segment is
    /// the single-array reduction's result (min exact; sum within
    /// gamma_{n-1} sum |x|; log-sum-exp within lse_step of one chunk-sized
    /// pass, a segment being one workgroup's strided sum: depth
    /// ceil(k / 256) - 1 + 8).
    #[test]
    fn batch_reductions_match_cpu(ws in prop::collection::vec(prop::collection::vec(-50.0f32..50.0, 0..5000), 1..8)) {
        let Some(ctx) = context() else { return Ok(()) };
        let refs: Vec<&[f32]> = ws.iter().map(Vec::as_slice).collect();
        let mins = ctx.batch_reduce_min(&refs).unwrap();
        let sums = ctx.batch_reduce_sum(&refs).unwrap();
        let lses = ctx.batch_log_sum_exp(&refs).unwrap();
        for (i, w) in ws.iter().enumerate() {
            prop_assert_eq!(mins[i], w.iter().copied().fold(f32::INFINITY, f32::min));
            let exact: f64 = w.iter().map(|&x| x as f64).sum();
            let abs: f64 = w.iter().map(|&x| (x as f64).abs()).sum();
            let bound = gamma(w.len().saturating_sub(1)) * abs + w.len() as f64 * FTZ;
            prop_assert!((sums[i] as f64 - exact).abs() <= bound);
            let lse = log_plus_ref(w);
            if w.is_empty() {
                prop_assert_eq!(lses[i], f32::INFINITY);
            } else {
                let k = w.len();
                let out = lse.abs() + (k as f64).ln() + 1.0;
                let bound = lse_step(k, k.div_ceil(256) - 1 + 8, 2.0 * out, out);
                prop_assert!((lses[i] as f64 - lse).abs() <= bound, "{} vs {lse}", lses[i]);
            }
        }
    }
}

/// A divergent cycle that no counted path enters gives distance zero on the
/// GPU as on the CPU: states 0 (start), 1, 2 with arcs 1 -> 2 and 2 -> 1 of
/// tropical weight -1, no path from 0; forward distances one, zero, zero,
/// and every reverse distance zero (no final state). Once the start reaches
/// the cycle both backends refuse.
#[test]
fn an_unreachable_divergent_cycle_gives_zero_on_the_gpu() {
    let Some(ctx) = context() else { return };
    let mut t = VectorFst::<TropicalWeight>::new();
    for _ in 0..3 {
        t.add_state();
    }
    t.set_start(0);
    t.add_arc(1, Arc::new(1, 1, TropicalWeight::new(-1.0), 2));
    t.add_arc(2, Arc::new(1, 1, TropicalWeight::new(-1.0), 1));
    let zero = TropicalWeight::zero();
    for direction in [Direction::Forward, Direction::Reverse] {
        let o = ShortestDistanceOptions {
            direction,
            ..ShortestDistanceOptions::default()
        };
        let expected = match direction {
            Direction::Forward => vec![TropicalWeight::one(), zero, zero],
            Direction::Reverse => vec![zero; 3],
        };
        assert_eq!(
            ctx.shortest_distance(&t, &o).unwrap(),
            expected,
            "{direction:?}"
        );
        assert_eq!(
            shortest_distance_with(&t, &o).unwrap(),
            expected,
            "{direction:?}"
        );
    }
    t.add_arc(0, Arc::new(1, 1, TropicalWeight::new(0.0), 1));
    let o = ShortestDistanceOptions::default();
    assert!(shortest_distance_with(&t, &o).is_err());
    let g = ctx.shortest_distance(&t, &o);
    assert!(g.is_err(), "{g:?}");
}
