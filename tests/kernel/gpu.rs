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
        // f32 summation error is bounded by n * eps * sum |x|.
        prop_assert!((got - sum).abs() <= w.len() as f64 * 1.2e-7 * abs + 1e-3, "{got} vs {sum}");
        prop_assert_eq!(ctx.reduce_sum(&buf).unwrap() as f64, got);
        let lse = ctx.log_sum_exp_gpu(&buf).unwrap();
        prop_assert!(close(lse, log_plus_ref(&w), 1e-4), "{lse} vs {}", log_plus_ref(&w));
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
