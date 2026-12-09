//! Shortest distance and weight reductions on the GPU, through wgpu.
//!
//! This module computes the library's path sums, the
//! [shortest distance](crate::algorithms::distance), on a GPU for single
//! machines and for batches of machines, and provides the reductions and
//! elementwise operations of the tropical, log, and probability semirings
//! over weight buffers in GPU memory. Everything runs through
//! [wgpu](https://wgpu.rs) on its default backends: Metal on macOS, Vulkan
//! or GL on Linux, DX12 or Vulkan on Windows. The module requires the `gpu`
//! feature.
//!
//! A [`GpuContext`] holds the device and the compiled kernels.
//! [`GpuContext::shortest_distance`] and
//! [`GpuContext::shortest_distance_batch`] take machines;
//! [`shortest_distance_on`](crate::algorithms::distance::shortest_distance_on)
//! chooses between the CPU and the GPU with a
//! [`Backend`](crate::algorithms::distance::Backend). Underneath, a
//! [`GpuGraph`] is a weighted graph in GPU memory with its arcs grouped by
//! target; [`GpuContext::relax`] applies one relaxation step to every state
//! and [`GpuContext::path_sums`] iterates it to the path sums, by
//! topological layers when the graph is acyclic and by sweeps otherwise.
//!
//! | Task | Item |
//! | --- | --- |
//! | Create a context, read its adapter and limits | [`GpuContext::new_blocking`], [`GpuContext::with_options`], [`GpuContext::shared`], [`GpuLimits`] |
//! | Shortest distance of a machine or a batch | [`GpuContext::shortest_distance`], [`GpuContext::shortest_distance_batch`] |
//! | Shortest distance on a chosen backend | [`shortest_distance_on`](crate::algorithms::distance::shortest_distance_on) |
//! | Relaxation and path sums over a graph | [`GpuContext::upload_graph`], [`GpuContext::relax`], [`GpuContext::path_sums`] |
//! | Weights in GPU memory | [`GpuContext::create_weight_buffer`], [`GpuContext::read_buffer`] |
//! | Reductions of one buffer | [`GpuContext::reduce_min`], [`GpuContext::reduce_sum`], [`GpuContext::log_sum_exp_gpu`] |
//! | Reductions of many arrays in one dispatch | [`GpuContext::batch_reduce_min`], [`GpuContext::batch_reduce_sum`], [`GpuContext::batch_log_sum_exp`] |
//! | Elementwise operations | [`GpuContext::elementwise_min`], [`GpuContext::elementwise_add`], [`GpuContext::elementwise_mul`] |
//!
//! # Precision and values
//!
//! The kernels compute in `f32`, the only floating-point type every
//! backend provides in compute shaders (Metal has no `f64`). The unit
//! roundoff is $`u = 2^{-24}`$. WGSL rounds `+`, `-`, `*` and `min`
//! correctly, computes `exp(x)` within $`3 + 2|x|`$ units in the last place,
//! and `log(x)` within $`2^{-21}`$ on $`[0.5, 2]`$ and 3 units elsewhere;
//! the tests derive their tolerances from these bounds.
//!
//! Values are finite or `+inf`, the zero of the tropical and log
//! semirings. WGSL lets an implementation assume that no infinity or NaN
//! occurs while a shader runs (Metal compiles shaders with fast math), so
//! the kernels never pass `+inf` to floating-point arithmetic or
//! comparisons: they hold every value as its bit pattern and recognise
//! `+inf` by it. For the same reason every input is checked on the CPU,
//! NaN and `-inf` are refused, and an operation whose values could exceed
//! `2^100` in magnitude is refused before it runs, so no kernel overflows.
//!
//! # Limits
//!
//! The device is requested with the adapter's own limits. Every buffer is
//! checked against `max_buffer_size` and `max_storage_buffer_binding_size`
//! and refused with [`Error::GpuUnsupported`](crate::Error::GpuUnsupported)
//! beyond them; a dispatch of more workgroups than
//! `max_compute_workgroups_per_dimension` is laid out as a two-dimensional
//! grid. The kernels use 256 invocations per workgroup, 2 KiB of workgroup
//! memory and at most seven storage buffers per stage, and a context is
//! refused on an adapter that lacks them. [`GpuOptions`] caps the limits
//! below the device's.
//!
//! # Performance
//!
//! Measured times of every GPU path against its CPU counterpart, with the
//! machine they were measured on, are produced by the `gpu_report`
//! example (`cargo run --release --features gpu --example gpu_report`),
//! which writes them to a results file.
//!
//! # Examples
//!
//! ```
//! use arcweight::prelude::*;
//! use arcweight::algorithms::distance::{Backend, ShortestDistanceOptions, shortest_distance_on};
//!
//! # fn main() -> arcweight::Result<()> {
//! // a chain 0 -> 1 -> 2 with two parallel arcs into state 2
//! let mut f = VectorFst::<LogWeight>::new();
//! let (s0, s1, s2) = (f.add_state(), f.add_state(), f.add_state());
//! f.set_start(s0);
//! f.set_final(s2, LogWeight::one());
//! f.add_arc(s0, Arc::new(1, 1, LogWeight::new(1.0), s1));
//! f.add_arc(s1, Arc::new(2, 2, LogWeight::new(2.0), s2));
//! f.add_arc(s1, Arc::new(3, 3, LogWeight::new(2.0), s2));
//! let d = shortest_distance_on(&f, &ShortestDistanceOptions::default(), Backend::GpuOrCpu)?;
//! // -ln(e^-3 + e^-3) = 3 - ln 2; on the GPU within about 1.4e-6 (f32)
//! assert!((d[2].value() - (3.0 - 2f64.ln())).abs() < 1e-5);
//! # Ok(())
//! # }
//! ```

mod context;
mod relax;

pub use context::{GpuContext, GpuLimits, GpuOptions, GpuWeightBuffer, is_gpu_available};
pub use relax::{GpuGraph, GpuSemiring, PathSumOptions};
