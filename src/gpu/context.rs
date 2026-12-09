//! The device, its limits, weight buffers, and the reduction and
//! elementwise kernels.

use crate::{Error, Result};
use std::sync::OnceLock;
use wgpu::util::DeviceExt;

/// The number of invocations in every workgroup of every kernel.
pub(crate) const WORKGROUP: u32 = 256;

/// The largest magnitude a kernel may meet, `2^100`. Inputs and the bounds
/// derived from them are checked against it before a dispatch, so no `f32`
/// operation in a kernel overflows (`f32::MAX` is about `2^128`).
pub(crate) const VALUE_LIMIT: f64 = 1.2676506002282294e30;

/// Values each workgroup of a multi-pass reduction folds: 256 lanes times 8.
const REDUCE_CHUNK: u32 = 2048;

/// The storage buffers per shader stage the kernels bind at most.
const STORAGE_BUFFERS_NEEDED: u32 = 7;

/// Workgroup memory the reductions use: two arrays of 256 four-byte values.
const WORKGROUP_STORAGE_NEEDED: u32 = 2 * 256 * 4;

fn shader(body: &str) -> String {
    format!("{}\n{}", include_str!("shaders/common.wgsl"), body)
}

/// Caps on the device limits a [`GpuContext`] uses.
///
/// A context uses the smaller of each cap and the device's own limit. The
/// default sets no cap. Lower caps bound the memory a context allocates and
/// let the chunked and refused paths be exercised at small sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuOptions {
    /// The largest buffer, in bytes.
    pub max_buffer_size: Option<u64>,
    /// The largest storage buffer one binding may cover, in bytes.
    pub max_storage_buffer_binding_size: Option<u64>,
    /// The largest number of workgroups in one dimension of a dispatch.
    pub max_compute_workgroups_per_dimension: Option<u32>,
    /// Requests only the software fallback adapter (for example Mesa's
    /// lavapipe on Vulkan).
    pub force_fallback_adapter: bool,
}

/// The device limits a [`GpuContext`] relies on, after the caps of
/// [`GpuOptions`].
///
/// Every buffer is checked against `max_buffer_size` and
/// `max_storage_buffer_binding_size` when it is created and refused with
/// [`Error::GpuUnsupported`] beyond them. A dispatch of more than
/// `max_compute_workgroups_per_dimension` workgroups is laid out as a
/// two-dimensional grid; one that does not fit in two dimensions is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuLimits {
    /// The largest buffer, in bytes.
    pub max_buffer_size: u64,
    /// The largest storage buffer one binding may cover, in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// The largest number of workgroups in one dimension of a dispatch.
    pub max_compute_workgroups_per_dimension: u32,
    /// The alignment of uniform buffer offsets, in bytes.
    pub min_uniform_buffer_offset_alignment: u32,
}

/// The compiled kernels and their bind group layouts.
struct Kernels {
    reduce_layout: wgpu::BindGroupLayout,
    reduce_min: wgpu::ComputePipeline,
    reduce_sum: wgpu::ComputePipeline,
    reduce_lse: wgpu::ComputePipeline,
    elementwise_layout: wgpu::BindGroupLayout,
    elementwise_min: wgpu::ComputePipeline,
    elementwise_add: wgpu::ComputePipeline,
    elementwise_mul: wgpu::ComputePipeline,
    pub(crate) layer_layout: wgpu::BindGroupLayout,
    pub(crate) layer_tropical: wgpu::ComputePipeline,
    pub(crate) layer_log: wgpu::ComputePipeline,
    pub(crate) sweep_layout: wgpu::BindGroupLayout,
    pub(crate) sweep_tropical: wgpu::ComputePipeline,
    pub(crate) sweep_log: wgpu::ComputePipeline,
}

/// The kind of one binding of a bind group layout.
#[derive(Clone, Copy)]
enum Slot {
    Uniform { dynamic: bool },
    Storage { read_only: bool },
}

fn bind_group_layout(device: &wgpu::Device, label: &str, slots: &[Slot]) -> wgpu::BindGroupLayout {
    let entries: Vec<wgpu::BindGroupLayoutEntry> = slots
        .iter()
        .enumerate()
        .map(|(i, slot)| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match *slot {
                    Slot::Uniform { .. } => wgpu::BufferBindingType::Uniform,
                    Slot::Storage { read_only } => wgpu::BufferBindingType::Storage { read_only },
                },
                has_dynamic_offset: matches!(slot, Slot::Uniform { dynamic: true }),
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&pipeline_layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let module = |label: &str, body: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(shader(body).into()),
            })
        };
        let relax = include_str!("shaders/relax_common.wgsl");
        let reduce = module("reduce", include_str!("shaders/reduce.wgsl"));
        let elementwise = module("elementwise", include_str!("shaders/elementwise.wgsl"));
        let layer = module(
            "relax_layer",
            &format!("{relax}\n{}", include_str!("shaders/relax_layer.wgsl")),
        );
        let sweep = module(
            "relax_sweep",
            &format!("{relax}\n{}", include_str!("shaders/relax_sweep.wgsl")),
        );
        let read = Slot::Storage { read_only: true };
        let write = Slot::Storage { read_only: false };
        let reduce_layout = bind_group_layout(
            device,
            "reduce",
            &[Slot::Uniform { dynamic: false }, read, read, write],
        );
        let elementwise_layout = bind_group_layout(device, "elementwise", &[read, read, write]);
        let layer_layout = bind_group_layout(
            device,
            "relax_layer",
            &[
                Slot::Uniform { dynamic: true },
                read,
                read,
                read,
                read,
                write,
            ],
        );
        let sweep_layout = bind_group_layout(
            device,
            "relax_sweep",
            &[
                Slot::Uniform { dynamic: true },
                read,
                read,
                read,
                read,
                read,
                write,
                write,
            ],
        );
        Kernels {
            reduce_min: pipeline(device, &reduce_layout, &reduce, "reduce_min"),
            reduce_sum: pipeline(device, &reduce_layout, &reduce, "reduce_sum"),
            reduce_lse: pipeline(device, &reduce_layout, &reduce, "reduce_lse"),
            elementwise_min: pipeline(device, &elementwise_layout, &elementwise, "elementwise_min"),
            elementwise_add: pipeline(device, &elementwise_layout, &elementwise, "elementwise_add"),
            elementwise_mul: pipeline(device, &elementwise_layout, &elementwise, "elementwise_mul"),
            layer_tropical: pipeline(device, &layer_layout, &layer, "layer_tropical"),
            layer_log: pipeline(device, &layer_layout, &layer, "layer_log"),
            sweep_tropical: pipeline(device, &sweep_layout, &sweep, "sweep_tropical"),
            sweep_log: pipeline(device, &sweep_layout, &sweep, "sweep_log"),
            reduce_layout,
            elementwise_layout,
            layer_layout,
            sweep_layout,
        }
    }
}

/// A connection to one GPU through wgpu, with the compiled kernels.
///
/// A context holds the device, its queue, and every kernel of this module,
/// compiled once when the context is created. Creating a context requests
/// an adapter from wgpu's default backends (Metal on macOS, Vulkan or GL on
/// Linux, DX12 or Vulkan on Windows), a hardware adapter first and the
/// software fallback adapter second, and a device with the adapter's own
/// limits. [`GpuContext::shared`] keeps one context per process.
///
/// A context is [`Send`] and [`Sync`]; its methods take `&self`, allocate
/// their own buffers, and may be called from several threads at once.
///
/// # Examples
///
/// ```no_run
/// use arcweight::gpu::GpuContext;
///
/// # fn main() -> arcweight::Result<()> {
/// let ctx = GpuContext::new_blocking()?;
/// println!("{} through {:?}", ctx.adapter_info().name, ctx.adapter_info().backend);
/// # Ok(())
/// # }
/// ```
pub struct GpuContext {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    pub(crate) limits: GpuLimits,
    kernels: Kernels,
}

impl std::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuContext")
            .field("adapter", &self.adapter_info.name)
            .field("backend", &self.adapter_info.backend)
            .field("limits", &self.limits)
            .finish()
    }
}

pub(crate) fn unsupported(algorithm: &'static str, reason: impl Into<String>) -> Error {
    Error::GpuUnsupported {
        algorithm,
        reason: reason.into(),
    }
}

fn device_error(what: &str, e: impl std::fmt::Display) -> Error {
    Error::Algorithm(format!("{what} failed on the GPU: {e}"))
}

impl GpuContext {
    /// Creates a context with no caps on the device limits.
    ///
    /// # Errors
    ///
    /// As for [`Self::with_options`].
    pub async fn new() -> Result<Self> {
        Self::with_options(GpuOptions::default()).await
    }

    /// Creates a context, blocking the calling thread until the device is
    /// ready. See [`Self::new`].
    ///
    /// # Errors
    ///
    /// As for [`Self::with_options`].
    pub fn new_blocking() -> Result<Self> {
        pollster::block_on(Self::new())
    }

    /// Creates a context whose limits are capped by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GpuUnsupported`] when wgpu finds no adapter, when the
    /// device cannot be created, when the device lacks a limit the kernels
    /// need (256 invocations per workgroup, 2 KiB of workgroup memory, seven
    /// storage buffers per shader stage, and one dynamic uniform buffer), or
    /// when the backend's shader compiler rejects a kernel.
    pub async fn with_options(options: GpuOptions) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = request_adapter(&instance, options.force_fallback_adapter)
            .await
            .ok_or_else(|| {
                unsupported(
                    "GPU context",
                    "wgpu finds no adapter, hardware or software fallback, on its default backends",
                )
            })?;
        let available = adapter.limits();
        let checks = [
            (
                "max_compute_invocations_per_workgroup",
                available.max_compute_invocations_per_workgroup,
                WORKGROUP,
            ),
            (
                "max_compute_workgroup_size_x",
                available.max_compute_workgroup_size_x,
                WORKGROUP,
            ),
            (
                "max_compute_workgroup_storage_size",
                available.max_compute_workgroup_storage_size,
                WORKGROUP_STORAGE_NEEDED,
            ),
            (
                "max_storage_buffers_per_shader_stage",
                available.max_storage_buffers_per_shader_stage,
                STORAGE_BUFFERS_NEEDED,
            ),
            (
                "max_dynamic_uniform_buffers_per_pipeline_layout",
                available.max_dynamic_uniform_buffers_per_pipeline_layout,
                1,
            ),
        ];
        for (name, have, need) in checks {
            if have < need {
                return Err(unsupported(
                    "GPU context",
                    format!("the adapter's {name} is {have}; the kernels need {need}"),
                ));
            }
        }
        let adapter_info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("arcweight"),
                required_features: wgpu::Features::empty(),
                required_limits: available.clone(),
                ..Default::default()
            })
            .await
            .map_err(|e| unsupported("GPU context", format!("device request failed: {e}")))?;
        let device_limits = device.limits();
        let cap = |limit: u64, cap: Option<u64>| cap.map_or(limit, |c| c.min(limit));
        let limits = GpuLimits {
            max_buffer_size: cap(device_limits.max_buffer_size, options.max_buffer_size),
            max_storage_buffer_binding_size: cap(
                device_limits.max_storage_buffer_binding_size,
                options.max_storage_buffer_binding_size,
            ),
            max_compute_workgroups_per_dimension: options
                .max_compute_workgroups_per_dimension
                .map_or(device_limits.max_compute_workgroups_per_dimension, |c| {
                    c.clamp(1, device_limits.max_compute_workgroups_per_dimension)
                }),
            min_uniform_buffer_offset_alignment: device_limits.min_uniform_buffer_offset_alignment,
        };
        // a kernel the backend's shader compiler rejects is an error of
        // this call, not a panic of wgpu's uncaptured-error handler
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let kernels = Kernels::new(&device);
        if let Some(e) = scope.pop().await {
            return Err(unsupported(
                "GPU context",
                format!("the backend rejected a kernel: {e}"),
            ));
        }
        Ok(GpuContext {
            device,
            queue,
            adapter_info,
            limits,
            kernels,
        })
    }

    /// Creates a context whose limits are capped by `options`, blocking the
    /// calling thread. See [`Self::with_options`].
    ///
    /// # Errors
    ///
    /// As for [`Self::with_options`].
    pub fn with_options_blocking(options: GpuOptions) -> Result<Self> {
        pollster::block_on(Self::with_options(options))
    }

    /// Returns the process's shared context, created by
    /// [`Self::new_blocking`] on first use.
    ///
    /// The first call creates the context; later calls return it, or repeat
    /// the error the first call met.
    ///
    /// # Errors
    ///
    /// As for [`Self::with_options`].
    pub fn shared() -> Result<&'static GpuContext> {
        static SHARED: OnceLock<std::result::Result<GpuContext, (String, bool)>> = OnceLock::new();
        match SHARED.get_or_init(|| {
            GpuContext::new_blocking().map_err(|e| match e {
                Error::GpuUnsupported { reason, .. } => (reason, true),
                other => (other.to_string(), false),
            })
        }) {
            Ok(ctx) => Ok(ctx),
            Err((reason, true)) => Err(unsupported("GPU context", reason.clone())),
            Err((message, false)) => Err(Error::Algorithm(message.clone())),
        }
    }

    /// Returns the adapter's name, vendor, backend, and driver.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Returns the limits this context works within.
    pub fn limits(&self) -> &GpuLimits {
        &self.limits
    }

    /// Returns the wgpu device, for kernels outside this module.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Returns the wgpu queue, for command buffers outside this module.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Blocks until every submitted command has finished.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Algorithm`] when the device is lost.
    pub fn wait_idle(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| device_error("waiting", e))
    }

    /// Checks a buffer of `bytes` bytes against the limits.
    pub(crate) fn check_size(&self, what: &str, bytes: u64) -> Result<()> {
        let limit = self
            .limits
            .max_storage_buffer_binding_size
            .min(self.limits.max_buffer_size);
        if bytes > limit {
            return Err(unsupported(
                "GPU buffer",
                format!(
                    "{what} needs {bytes} bytes; the device binds at most {limit} bytes per \
                     buffer (max_storage_buffer_binding_size and max_buffer_size); split the \
                     input or use the CPU path"
                ),
            ));
        }
        Ok(())
    }

    /// Creates a storage buffer holding `data` (at least four bytes, since a
    /// binding may not be empty).
    pub(crate) fn storage_with(&self, label: &str, data: &[u32]) -> Result<wgpu::Buffer> {
        self.check_size(label, 4 * data.len() as u64)?;
        let contents: &[u8] = if data.is_empty() {
            &[0; 4]
        } else {
            bytemuck::cast_slice(data)
        };
        Ok(self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            }))
    }

    /// Creates an uninitialised storage buffer of `len` four-byte values.
    pub(crate) fn storage(&self, label: &str, len: usize) -> Result<wgpu::Buffer> {
        let bytes = 4 * len.max(1) as u64;
        self.check_size(label, bytes)?;
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    /// Creates a uniform buffer holding `data`.
    pub(crate) fn uniform_with(&self, label: &str, data: &[u8]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: data,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// Returns the dispatch grid for `workgroups` workgroups: as many as fit
    /// in the first dimension, the rest in rows of the second.
    pub(crate) fn grid(&self, workgroups: u64) -> Result<(u32, u32)> {
        let max = self.limits.max_compute_workgroups_per_dimension as u64;
        let x = workgroups.clamp(1, max);
        let y = workgroups.div_ceil(x).max(1);
        if y > max {
            return Err(unsupported(
                "GPU dispatch",
                format!(
                    "{workgroups} workgroups exceed a {max} by {max} grid \
                     (max_compute_workgroups_per_dimension)"
                ),
            ));
        }
        Ok((x as u32, y as u32))
    }

    /// Copies the first `len` values of `buffer` back to the CPU.
    pub(crate) fn read_u32(&self, buffer: &wgpu::Buffer, len: usize) -> Result<Vec<u32>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let bytes = 4 * len as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read back"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("read back"),
            });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
        self.queue.submit(Some(encoder.finish()));
        self.map_read(&staging)
    }

    /// Maps a `MAP_READ` buffer, waits for the device, and copies its
    /// contents out.
    pub(crate) fn map_read(&self, staging: &wgpu::Buffer) -> Result<Vec<u32>> {
        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.wait_idle()?;
        receiver
            .recv()
            .map_err(|_| Error::Algorithm("a GPU buffer mapping was dropped".to_string()))?
            .map_err(|e| device_error("mapping a buffer", e))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| device_error("reading a mapped buffer", e))?;
        let values = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(values)
    }

    /// Uploads weights to the GPU.
    ///
    /// The values are finite or `+inf` (the zero of the tropical and log
    /// semirings). The kernels never pass `+inf` to floating-point
    /// arithmetic, since WGSL lets an implementation assume that no
    /// infinity occurs at run time; they recognise it by its bit pattern.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] for a NaN or `-inf` value or a
    /// finite value of magnitude above `2^100` (the kernels' overflow
    /// margin), and [`Error::GpuUnsupported`] when the buffer exceeds the
    /// limits.
    ///
    /// # Complexity
    ///
    /// $`O(n)`$ time on the CPU to check the values, and one transfer.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use arcweight::gpu::GpuContext;
    ///
    /// # fn main() -> arcweight::Result<()> {
    /// let ctx = GpuContext::new_blocking()?;
    /// let buffer = ctx.create_weight_buffer(&[1.0, 2.0, f32::INFINITY])?;
    /// assert_eq!(buffer.len(), 3);
    /// assert_eq!(ctx.read_buffer(&buffer)?, vec![1.0, 2.0, f32::INFINITY]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn create_weight_buffer(&self, weights: &[f32]) -> Result<GpuWeightBuffer> {
        let bound = finite_bound(weights.iter().map(|&w| w as f64))?;
        let bits: Vec<u32> = weights.iter().map(|w| w.to_bits()).collect();
        Ok(GpuWeightBuffer {
            buffer: self.storage_with("weights", &bits)?,
            len: weights.len(),
            bound,
        })
    }

    /// Copies a buffer back to the CPU.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Algorithm`] when the device fails.
    pub fn read_buffer(&self, buffer: &GpuWeightBuffer) -> Result<Vec<f32>> {
        Ok(self
            .read_u32(&buffer.buffer, buffer.len)?
            .into_iter()
            .map(f32::from_bits)
            .collect())
    }

    /// Runs a reduction over regular chunks until one value remains, all
    /// passes in one submission, and reads it back.
    fn reduce(&self, kernel: &wgpu::ComputePipeline, input: &GpuWeightBuffer) -> Result<f32> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("reduce"),
            });
        let mut current = None::<wgpu::Buffer>;
        let mut n = input.len as u32;
        loop {
            let segments = n.div_ceil(REDUCE_CHUNK);
            let output = self.storage("partials", segments as usize)?;
            let source = current.as_ref().unwrap_or(&input.buffer);
            self.encode_reduce(
                &mut encoder,
                kernel,
                source,
                None,
                n,
                REDUCE_CHUNK,
                segments,
                &output,
            )?;
            current = Some(output);
            n = segments;
            if n == 1 {
                break;
            }
        }
        self.queue.submit(Some(encoder.finish()));
        let last = current.expect("a non-empty input makes at least one pass");
        Ok(f32::from_bits(self.read_u32(&last, 1)?[0]))
    }

    /// Encodes one pass of a segmented reduction.
    #[allow(clippy::too_many_arguments)]
    fn encode_reduce(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        kernel: &wgpu::ComputePipeline,
        input: &wgpu::Buffer,
        offsets: Option<&wgpu::Buffer>,
        n: u32,
        chunk: u32,
        segments: u32,
        output: &wgpu::Buffer,
    ) -> Result<()> {
        let (x, y) = self.grid(segments as u64)?;
        let params: [u32; 4] = [n, chunk, offsets.is_some() as u32, segments];
        let uniform = self.uniform_with("reduce params", bytemuck::cast_slice(&params));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reduce"),
            layout: &self.kernels.reduce_layout,
            entries: &[
                entry(0, &uniform),
                entry(1, input),
                // without explicit segments the offsets binding is unused
                entry(2, offsets.unwrap_or(input)),
                entry(3, output),
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("reduce"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(x, y, 1);
        Ok(())
    }

    /// Runs one segmented reduction over several arrays in one dispatch.
    fn batch_reduce(&self, kernel: &wgpu::ComputePipeline, arrays: &[&[f32]]) -> Result<Vec<f32>> {
        if arrays.is_empty() {
            return Ok(Vec::new());
        }
        let total: usize = arrays.iter().map(|a| a.len()).sum();
        if total > u32::MAX as usize - 1 {
            return Err(unsupported(
                "GPU batch reduction",
                format!("{total} values exceed the u32 index range of the kernels"),
            ));
        }
        let mut values = Vec::with_capacity(total);
        let mut offsets = Vec::with_capacity(arrays.len() + 1);
        offsets.push(0u32);
        for a in arrays {
            values.extend_from_slice(a);
            offsets.push(values.len() as u32);
        }
        let input = self.create_weight_buffer(&values)?;
        let offsets_buffer = self.storage_with("segment offsets", &offsets)?;
        let output = self.storage("segment results", arrays.len())?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("batch reduce"),
            });
        self.encode_reduce(
            &mut encoder,
            kernel,
            &input.buffer,
            Some(&offsets_buffer),
            total as u32,
            0,
            arrays.len() as u32,
            &output,
        )?;
        self.queue.submit(Some(encoder.finish()));
        Ok(self
            .read_u32(&output, arrays.len())?
            .into_iter()
            .map(f32::from_bits)
            .collect())
    }

    /// Returns the minimum of the values, the tropical sum, by a parallel
    /// reduction on the GPU.
    ///
    /// `+inf` is the identity, so an empty buffer or one of only `+inf`
    /// gives `+inf`. The result is exact. Each pass folds 2,048 values per
    /// workgroup; all passes go in one submission and one value is read
    /// back.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Algorithm`] when the device fails.
    ///
    /// # Complexity
    ///
    /// $`O(n)`$ work in $`\lceil \log_{2048} n \rceil`$ passes.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use arcweight::gpu::GpuContext;
    ///
    /// # fn main() -> arcweight::Result<()> {
    /// let ctx = GpuContext::new_blocking()?;
    /// let weights: Vec<f32> = (0..10_000).map(|i| (i % 97) as f32 + 1.0).collect();
    /// let buffer = ctx.create_weight_buffer(&weights)?;
    /// assert_eq!(ctx.reduce_min_gpu(&buffer)?, 1.0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn reduce_min_gpu(&self, weights: &GpuWeightBuffer) -> Result<f32> {
        if weights.is_empty() {
            return Ok(f32::INFINITY);
        }
        self.reduce(&self.kernels.reduce_min, weights)
    }

    /// Returns the minimum of the values; the same as
    /// [`Self::reduce_min_gpu`].
    ///
    /// # Errors
    ///
    /// As for [`Self::reduce_min_gpu`].
    pub fn reduce_min(&self, weights: &GpuWeightBuffer) -> Result<f32> {
        self.reduce_min_gpu(weights)
    }

    /// Returns the sum of the values, the probability-semiring sum, by a
    /// parallel reduction on the GPU.
    ///
    /// `+inf` absorbs: a buffer holding it sums to `+inf`. An empty buffer
    /// sums to `0`. The sum is formed by a tree of additions, each rounded
    /// to `f32`, so it is within $`(n - 1) u \sum_i |x_i|`$ of the exact sum
    /// with $`u = 2^{-24}`$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when the bound on the sum,
    /// $`n \max_i |x_i|`$, exceeds `2^100`, since the sum could then
    /// overflow `f32`; [`Error::Algorithm`] when the device fails.
    ///
    /// # Complexity
    ///
    /// As for [`Self::reduce_min_gpu`].
    pub fn reduce_sum_gpu(&self, weights: &GpuWeightBuffer) -> Result<f32> {
        if weights.is_empty() {
            return Ok(0.0);
        }
        let bound = weights.bound * weights.len as f64;
        if bound > VALUE_LIMIT {
            return Err(Error::InvalidOperation(format!(
                "a sum of {} values of magnitude up to {} could overflow f32",
                weights.len, weights.bound
            )));
        }
        self.reduce(&self.kernels.reduce_sum, weights)
    }

    /// Returns the sum of the values; the same as [`Self::reduce_sum_gpu`].
    ///
    /// # Errors
    ///
    /// As for [`Self::reduce_sum_gpu`].
    pub fn reduce_sum(&self, weights: &GpuWeightBuffer) -> Result<f32> {
        self.reduce_sum_gpu(weights)
    }

    /// Returns the log-semiring sum of negated logarithms,
    /// $`-\ln \sum_i e^{-x_i}`$, by a parallel reduction on the GPU.
    ///
    /// Each workgroup subtracts its smallest value before exponentiating,
    /// so every exponent is at most zero. `+inf` (probability zero) is the
    /// identity; an empty buffer or one of only `+inf` gives `+inf`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Algorithm`] when the device fails.
    ///
    /// # Complexity
    ///
    /// As for [`Self::reduce_min_gpu`].
    pub fn log_sum_exp_gpu(&self, weights: &GpuWeightBuffer) -> Result<f32> {
        if weights.is_empty() {
            return Ok(f32::INFINITY);
        }
        self.reduce(&self.kernels.reduce_lse, weights)
    }

    /// Returns the minimum of each array, in one dispatch: one workgroup
    /// per array. See [`Self::reduce_min_gpu`].
    ///
    /// # Errors
    ///
    /// As for [`Self::create_weight_buffer`], and
    /// [`Error::GpuUnsupported`] for more than `u32::MAX - 1` values in all.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use arcweight::gpu::GpuContext;
    ///
    /// # fn main() -> arcweight::Result<()> {
    /// let ctx = GpuContext::new_blocking()?;
    /// let mins = ctx.batch_reduce_min(&[&[5.0, 3.0], &[], &[2.0]])?;
    /// assert_eq!(mins, vec![3.0, f32::INFINITY, 2.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn batch_reduce_min(&self, arrays: &[&[f32]]) -> Result<Vec<f32>> {
        self.batch_reduce(&self.kernels.reduce_min, arrays)
    }

    /// Returns the sum of each array, in one dispatch: one workgroup per
    /// array. See [`Self::reduce_sum_gpu`].
    ///
    /// # Errors
    ///
    /// As for [`Self::batch_reduce_min`], and [`Error::InvalidOperation`]
    /// when the bound of [`Self::reduce_sum_gpu`] is exceeded for an array.
    pub fn batch_reduce_sum(&self, arrays: &[&[f32]]) -> Result<Vec<f32>> {
        for a in arrays {
            let bound = finite_bound(a.iter().map(|&w| w as f64))? * a.len() as f64;
            if bound > VALUE_LIMIT {
                return Err(Error::InvalidOperation(format!(
                    "a sum of {} values with this magnitude could overflow f32",
                    a.len()
                )));
            }
        }
        self.batch_reduce(&self.kernels.reduce_sum, arrays)
    }

    /// Returns the log-semiring sum of each array, in one dispatch: one
    /// workgroup per array. See [`Self::log_sum_exp_gpu`].
    ///
    /// # Errors
    ///
    /// As for [`Self::batch_reduce_min`].
    pub fn batch_log_sum_exp(&self, arrays: &[&[f32]]) -> Result<Vec<f32>> {
        self.batch_reduce(&self.kernels.reduce_lse, arrays)
    }

    /// Runs an elementwise kernel.
    fn elementwise(
        &self,
        kernel: &wgpu::ComputePipeline,
        a: &GpuWeightBuffer,
        b: &GpuWeightBuffer,
        bound: f64,
    ) -> Result<GpuWeightBuffer> {
        if a.len != b.len {
            return Err(Error::InvalidOperation(format!(
                "elementwise operation on buffers of {} and {} values",
                a.len, b.len
            )));
        }
        if bound > VALUE_LIMIT {
            return Err(Error::InvalidOperation(format!(
                "elementwise results could reach magnitude {bound} and overflow f32"
            )));
        }
        let result = self.storage("elementwise result", a.len)?;
        if a.len > 0 {
            let (x, y) = self.grid((a.len as u64).div_ceil(WORKGROUP as u64))?;
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("elementwise"),
                layout: &self.kernels.elementwise_layout,
                entries: &[
                    entry(0, &a.buffer),
                    entry(1, &b.buffer),
                    // bound to exactly the values, so arrayLength is len
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &result,
                            offset: 0,
                            size: wgpu::BufferSize::new(4 * a.len as u64),
                        }),
                    },
                ],
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("elementwise"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("elementwise"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(kernel);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(x, y, 1);
            }
            self.queue.submit(Some(encoder.finish()));
        }
        Ok(GpuWeightBuffer {
            buffer: result,
            len: a.len,
            bound,
        })
    }

    /// Returns the elementwise minimum, the tropical sum, of two buffers of
    /// equal length; `+inf` is the identity. Exact.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when the lengths differ.
    pub fn elementwise_min_gpu(
        &self,
        a: &GpuWeightBuffer,
        b: &GpuWeightBuffer,
    ) -> Result<GpuWeightBuffer> {
        self.elementwise(&self.kernels.elementwise_min, a, b, a.bound.max(b.bound))
    }

    /// Returns the elementwise minimum; the same as
    /// [`Self::elementwise_min_gpu`].
    ///
    /// # Errors
    ///
    /// As for [`Self::elementwise_min_gpu`].
    pub fn elementwise_min(
        &self,
        a: &GpuWeightBuffer,
        b: &GpuWeightBuffer,
    ) -> Result<GpuWeightBuffer> {
        self.elementwise_min_gpu(a, b)
    }

    /// Returns the elementwise sum, the tropical and log product, of two
    /// buffers of equal length; `+inf` absorbs. Each value is the `f32`
    /// sum, correctly rounded.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when the lengths differ or when
    /// the sum of the two buffers' largest magnitudes exceeds `2^100`.
    pub fn elementwise_add_gpu(
        &self,
        a: &GpuWeightBuffer,
        b: &GpuWeightBuffer,
    ) -> Result<GpuWeightBuffer> {
        self.elementwise(&self.kernels.elementwise_add, a, b, a.bound + b.bound)
    }

    /// Returns the elementwise sum; the same as
    /// [`Self::elementwise_add_gpu`].
    ///
    /// # Errors
    ///
    /// As for [`Self::elementwise_add_gpu`].
    pub fn elementwise_add(
        &self,
        a: &GpuWeightBuffer,
        b: &GpuWeightBuffer,
    ) -> Result<GpuWeightBuffer> {
        self.elementwise_add_gpu(a, b)
    }

    /// Returns the elementwise product, the probability product, of two
    /// buffers of equal length; `+inf` absorbs, including against `0`.
    /// Each value is the `f32` product, correctly rounded.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when the lengths differ or when
    /// the product of the two buffers' largest magnitudes exceeds `2^100`.
    pub fn elementwise_mul_gpu(
        &self,
        a: &GpuWeightBuffer,
        b: &GpuWeightBuffer,
    ) -> Result<GpuWeightBuffer> {
        self.elementwise(&self.kernels.elementwise_mul, a, b, a.bound * b.bound)
    }

    /// Returns the elementwise product; the same as
    /// [`Self::elementwise_mul_gpu`].
    ///
    /// # Errors
    ///
    /// As for [`Self::elementwise_mul_gpu`].
    pub fn elementwise_mul(
        &self,
        a: &GpuWeightBuffer,
        b: &GpuWeightBuffer,
    ) -> Result<GpuWeightBuffer> {
        self.elementwise_mul_gpu(a, b)
    }

    pub(crate) fn layer_kernel(&self, log: bool) -> &wgpu::ComputePipeline {
        if log {
            &self.kernels.layer_log
        } else {
            &self.kernels.layer_tropical
        }
    }

    pub(crate) fn sweep_kernel(&self, log: bool) -> &wgpu::ComputePipeline {
        if log {
            &self.kernels.sweep_log
        } else {
            &self.kernels.sweep_tropical
        }
    }

    pub(crate) fn layer_layout(&self) -> &wgpu::BindGroupLayout {
        &self.kernels.layer_layout
    }

    pub(crate) fn sweep_layout(&self) -> &wgpu::BindGroupLayout {
        &self.kernels.sweep_layout
    }
}

/// A whole-buffer binding.
pub(crate) fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Returns the largest finite magnitude among `values`, refusing NaN,
/// `-inf`, and magnitudes above [`VALUE_LIMIT`].
pub(crate) fn finite_bound(values: impl Iterator<Item = f64>) -> Result<f64> {
    let mut bound = 0.0f64;
    for v in values {
        if v.is_nan() || v == f64::NEG_INFINITY {
            return Err(Error::InvalidOperation(format!(
                "{v} cannot be a GPU weight: values are finite or +inf"
            )));
        }
        if v.is_finite() {
            if v.abs() > VALUE_LIMIT {
                return Err(Error::InvalidOperation(format!(
                    "{v} exceeds the GPU kernels' magnitude limit of 2^100"
                )));
            }
            bound = bound.max(v.abs());
        }
    }
    Ok(bound)
}

/// A buffer of `f32` weights in GPU memory.
///
/// Created by [`GpuContext::create_weight_buffer`] and by the kernels; read
/// back with [`GpuContext::read_buffer`]. The values are finite or `+inf`.
/// The buffer also carries an upper bound on the magnitude of its finite
/// values, which the kernels use to refuse an operation that could
/// overflow `f32` instead of computing an undefined value.
pub struct GpuWeightBuffer {
    pub(crate) buffer: wgpu::Buffer,
    pub(crate) len: usize,
    pub(crate) bound: f64,
}

impl GpuWeightBuffer {
    /// Returns the number of values.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns whether the buffer holds no value.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns an upper bound on the magnitude of the finite values.
    pub fn magnitude_bound(&self) -> f64 {
        self.bound
    }
}

impl std::fmt::Debug for GpuWeightBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuWeightBuffer")
            .field("len", &self.len)
            .field("bound", &self.bound)
            .finish()
    }
}

/// Returns whether wgpu finds an adapter, hardware or software fallback, on
/// its default backends.
///
/// This creates no device, so it is cheaper than [`GpuContext::new`]; a
/// context can still fail to be created when the adapter lacks a limit the
/// kernels need.
///
/// # Examples
///
/// ```no_run
/// use arcweight::gpu::is_gpu_available;
///
/// if is_gpu_available() {
///     println!("a wgpu adapter exists");
/// }
/// ```
pub fn is_gpu_available() -> bool {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    pollster::block_on(request_adapter(&instance, false)).is_some()
}

/// Requests a hardware adapter and then the software fallback adapter, or
/// only the fallback adapter when `fallback_only`.
async fn request_adapter(instance: &wgpu::Instance, fallback_only: bool) -> Option<wgpu::Adapter> {
    let order: &[bool] = if fallback_only {
        &[true]
    } else {
        &[false, true]
    };
    for &fallback in order {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: fallback,
                apply_limit_buckets: false,
            })
            .await;
        if let Ok(adapter) = adapter {
            return Some(adapter);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether an adapter exists; with `ARCWEIGHT_REQUIRE_GPU` set, a
    /// missing adapter fails the test instead of skipping it.
    fn gpu_present() -> bool {
        let present = is_gpu_available();
        assert!(
            present || std::env::var_os("ARCWEIGHT_REQUIRE_GPU").is_none(),
            "ARCWEIGHT_REQUIRE_GPU is set but no wgpu adapter can be created"
        );
        if !present {
            eprintln!("Skipping GPU test - no GPU available");
        }
        present
    }

    #[test]
    fn test_gpu_availability_check() {
        // This test just ensures the function doesn't panic
        let _available = is_gpu_available();
    }

    #[test]
    fn test_gpu_context_creation() {
        if !gpu_present() {
            return;
        }

        let ctx = pollster::block_on(GpuContext::new());
        assert!(ctx.is_ok(), "Failed to create GPU context: {:?}", ctx.err());

        let ctx = ctx.unwrap();
        println!(
            "GPU: {} ({:?})",
            ctx.adapter_info().name,
            ctx.adapter_info().backend
        );
    }

    #[test]
    fn test_weight_buffer_operations() {
        if !gpu_present() {
            return;
        }

        let ctx = pollster::block_on(GpuContext::new()).unwrap();

        let weights = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
        let buffer = ctx.create_weight_buffer(&weights).unwrap();

        assert_eq!(buffer.len(), 5);

        // Test reduce operations with GPU
        let min = ctx.reduce_min_gpu(&buffer).unwrap();
        assert_eq!(min, 1.0);

        let sum = ctx.reduce_sum_gpu(&buffer).unwrap();
        assert_eq!(sum, 15.0);
    }

    #[test]
    fn test_elementwise_operations() {
        if !gpu_present() {
            return;
        }

        let ctx = pollster::block_on(GpuContext::new()).unwrap();

        let a = ctx.create_weight_buffer(&[1.0, 3.0, 5.0, 7.0]).unwrap();
        let b = ctx.create_weight_buffer(&[2.0, 2.0, 6.0, 4.0]).unwrap();

        // Test elementwise min with GPU
        let min_result = ctx.elementwise_min_gpu(&a, &b).unwrap();
        let min_data = ctx.read_buffer(&min_result).unwrap();
        assert_eq!(min_data, vec![1.0, 2.0, 5.0, 4.0]);

        // Test elementwise add with GPU
        let add_result = ctx.elementwise_add_gpu(&a, &b).unwrap();
        let add_data = ctx.read_buffer(&add_result).unwrap();
        assert_eq!(add_data, vec![3.0, 5.0, 11.0, 11.0]);

        // Test elementwise mul with GPU
        let mul_result = ctx.elementwise_mul_gpu(&a, &b).unwrap();
        let mul_data = ctx.read_buffer(&mul_result).unwrap();
        assert_eq!(mul_data, vec![2.0, 6.0, 30.0, 28.0]);
    }

    #[test]
    fn test_large_reduction() {
        if !gpu_present() {
            return;
        }

        let ctx = pollster::block_on(GpuContext::new()).unwrap();

        // Create large buffer to test multi-pass reduction
        let weights: Vec<f32> = (0..10000).map(|i| i as f32).collect();
        let buffer = ctx.create_weight_buffer(&weights).unwrap();

        let min = ctx.reduce_min_gpu(&buffer).unwrap();
        assert_eq!(min, 0.0);

        let sum = ctx.reduce_sum_gpu(&buffer).unwrap();
        // The mathematically correct sum is n*(n-1)/2 = 10000*9999/2 = 49995000
        // The GPU uses pairwise summation which is more accurate than sequential f32 addition
        let expected_sum: f32 = 49995000.0;
        // Allow small relative error due to floating point
        let relative_error = (sum - expected_sum).abs() / expected_sum;
        assert!(
            relative_error < 0.001,
            "sum={}, expected={}, relative_error={}",
            sum,
            expected_sum,
            relative_error
        );
    }

    #[test]
    fn test_batch_reduce() {
        if !gpu_present() {
            return;
        }

        let ctx = pollster::block_on(GpuContext::new()).unwrap();

        let arrays: Vec<Vec<f32>> = vec![
            vec![5.0, 3.0, 7.0, 1.0],
            vec![10.0, 20.0, 5.0, 15.0],
            vec![100.0, 50.0, 75.0, 25.0],
        ];

        let array_refs: Vec<&[f32]> = arrays.iter().map(|v| v.as_slice()).collect();
        let mins = ctx.batch_reduce_min(&array_refs).unwrap();

        assert_eq!(mins, vec![1.0, 5.0, 25.0]);
    }
}
