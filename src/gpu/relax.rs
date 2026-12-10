//! Relaxation kernels over graphs on the device, path sums, and shortest
//! distance on the GPU.

use super::context::{
    GpuContext, GpuWeightBuffer, VALUE_LIMIT, WORKGROUP, entry, finite_bound, unsupported,
};
use crate::algorithms::distance::{Direction, DistanceMethod, ShortestDistanceOptions};
use crate::fst::Fst;
use crate::interchange::{ArrayWeight, WeightEncoding};
use crate::{Error, Result};

/// Layers whose parameters go in one uniform buffer, and one submission.
const LAYERS_PER_SUBMISSION: usize = 4096;

/// Sweeps per submission; their changed-state counts are read back together.
const SWEEPS_PER_SUBMISSION: usize = 16;

/// The bytes of one dispatch's parameters.
const PARAMS_BYTES: u64 = 16;

/// The semiring a relaxation kernel computes in.
///
/// Values are `f32` in the semiring's interchange encoding (see
/// [`WeightEncoding`]): costs for [`Tropical`](Self::Tropical) and negated
/// natural logarithms for [`Log`](Self::Log). In both, `+inf` is zero and
/// `0` is one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuSemiring {
    /// `min` and `+`.
    Tropical,
    /// $`-\ln(e^{-a} + e^{-b})`$ and `+`.
    Log,
}

/// Options of [`GpuContext::path_sums`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathSumOptions {
    /// The log semiring's convergence tolerance on a cyclic graph: a sweep
    /// in which no value moves by more than `max(delta, 2^-21 |value|)`
    /// ends the iteration. The tropical iteration stops at its exact fixed
    /// point and ignores `delta`.
    pub delta: f64,
    /// The largest number of sweeps on a cyclic graph before refusing.
    pub max_sweeps: usize,
}

impl Default for PathSumOptions {
    fn default() -> Self {
        PathSumOptions {
            delta: 1e-6,
            max_sweeps: 10_000,
        }
    }
}

/// The states of an acyclic graph in topological layers.
struct Layers {
    /// States ordered by layer.
    order: wgpu::Buffer,
    /// Layer `k` is `order[bounds[k]..bounds[k + 1]]`.
    bounds: Vec<u32>,
}

/// A weighted directed graph in GPU memory, its arcs grouped by target.
///
/// Built by [`GpuContext::upload_graph`] from a list of arcs. The graph
/// keeps, for every state `t`, the segment of its incoming arcs (their
/// sources and weights), so one kernel invocation can reduce all arcs into
/// `t` without atomics. An acyclic graph also keeps its states in
/// topological layers: layer `k` holds the states whose longest path from a
/// state without incoming arcs has `k` arcs.
pub struct GpuGraph {
    semiring: GpuSemiring,
    num_states: usize,
    num_arcs: usize,
    in_offsets: wgpu::Buffer,
    in_sources: wgpu::Buffer,
    in_weights: wgpu::Buffer,
    /// The bound by which one relaxation can grow a magnitude.
    step_bound: f64,
    layers: Option<Layers>,
}

impl std::fmt::Debug for GpuGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuGraph")
            .field("semiring", &self.semiring)
            .field("num_states", &self.num_states)
            .field("num_arcs", &self.num_arcs)
            .field("num_layers", &self.num_layers())
            .finish()
    }
}

impl GpuGraph {
    /// Returns the semiring of the graph's weights.
    pub fn semiring(&self) -> GpuSemiring {
        self.semiring
    }

    /// Returns the number of states.
    pub fn num_states(&self) -> usize {
        self.num_states
    }

    /// Returns the number of arcs.
    pub fn num_arcs(&self) -> usize {
        self.num_arcs
    }

    /// Returns whether the graph has no cycle.
    pub fn is_acyclic(&self) -> bool {
        self.layers.is_some()
    }

    /// Returns the number of topological layers of an acyclic graph, or
    /// `None` for a cyclic one.
    pub fn num_layers(&self) -> Option<usize> {
        self.layers.as_ref().map(|l| l.bounds.len() - 1)
    }
}

/// Groups `items` (indices into `0..n`) by `key`, stably: returns the
/// offsets and the permutation.
fn counting_sort(n: usize, keys: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = vec![0u32; n + 1];
    for &k in keys {
        offsets[k as usize + 1] += 1;
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut next = offsets.clone();
    let mut perm = vec![0u32; keys.len()];
    for (i, &k) in keys.iter().enumerate() {
        perm[next[k as usize] as usize] = i as u32;
        next[k as usize] += 1;
    }
    (offsets, perm)
}

/// Returns each state's layer (the arcs on its longest path from a state
/// without incoming arcs), or `None` when the graph has a cycle.
fn layer_of(n: usize, sources: &[u32], targets: &[u32]) -> Option<Vec<u32>> {
    let (out_offsets, out_perm) = counting_sort(n, sources);
    let mut indegree = vec![0u32; n];
    for &t in targets {
        indegree[t as usize] += 1;
    }
    let mut queue: Vec<u32> = (0..n as u32)
        .filter(|&q| indegree[q as usize] == 0)
        .collect();
    let mut layer = vec![0u32; n];
    let mut head = 0;
    while head < queue.len() {
        let s = queue[head] as usize;
        head += 1;
        for &a in &out_perm[out_offsets[s] as usize..out_offsets[s + 1] as usize] {
            let t = targets[a as usize] as usize;
            layer[t] = layer[t].max(layer[s] + 1);
            indegree[t] -= 1;
            if indegree[t] == 0 {
                queue.push(t as u32);
            }
        }
    }
    (queue.len() == n).then_some(layer)
}

impl GpuContext {
    /// Uploads a weighted graph for the relaxation kernels.
    ///
    /// Arc `i` goes from `sources[i]` to `targets[i]` with weight
    /// `weights[i]` in the encoding of `semiring`. The arcs are grouped by
    /// target on the CPU, and for an acyclic graph the states are put in
    /// topological layers (Kahn's algorithm), before one transfer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when the slices differ in length,
    /// a state is out of range, or a weight is not a GPU weight (see
    /// [`Self::create_weight_buffer`]); [`Error::GpuUnsupported`] when
    /// `num_states` or the number of arcs exceeds `u32::MAX - 1` or a
    /// buffer exceeds the limits.
    ///
    /// # Complexity
    ///
    /// $`O(V + E)`$ time and space on the CPU.
    pub fn upload_graph(
        &self,
        semiring: GpuSemiring,
        num_states: usize,
        sources: &[u32],
        targets: &[u32],
        weights: &[f32],
    ) -> Result<GpuGraph> {
        let a = sources.len();
        if targets.len() != a || weights.len() != a {
            return Err(Error::InvalidOperation(format!(
                "a graph needs as many targets and weights as sources ({a}), got {} and {}",
                targets.len(),
                weights.len()
            )));
        }
        if num_states >= u32::MAX as usize || a >= u32::MAX as usize {
            return Err(unsupported(
                "GPU graph",
                format!("{num_states} states and {a} arcs exceed the u32 indices of the kernels"),
            ));
        }
        if let Some(&q) = sources
            .iter()
            .chain(targets)
            .find(|&&q| q as usize >= num_states)
        {
            return Err(Error::InvalidOperation(format!(
                "arc endpoint {q} is not a state of a graph of {num_states} states"
            )));
        }
        let weight_bound = finite_bound(weights.iter().map(|&w| w as f64))?;
        let (in_offsets, perm) = counting_sort(num_states, targets);
        let in_sources: Vec<u32> = perm.iter().map(|&i| sources[i as usize]).collect();
        let in_weights: Vec<u32> = perm
            .iter()
            .map(|&i| weights[i as usize].to_bits())
            .collect();
        let max_in = (0..num_states)
            .map(|t| in_offsets[t + 1] - in_offsets[t])
            .max()
            .unwrap_or(0);
        // log: m - log(s) with s at most the number of terms
        let step_bound = match semiring {
            GpuSemiring::Tropical => weight_bound,
            GpuSemiring::Log => weight_bound + ((max_in + 1) as f64).ln(),
        };
        let layers = match layer_of(num_states, sources, targets) {
            Some(layer) => {
                let depth = layer.iter().copied().max().map_or(0, |d| d as usize + 1);
                let (bounds, order) = counting_sort(depth, &layer);
                Some(Layers {
                    order: self.storage_with("layer order", &order)?,
                    bounds,
                })
            }
            None => None,
        };
        Ok(GpuGraph {
            semiring,
            num_states,
            num_arcs: a,
            in_offsets: self.storage_with("in offsets", &in_offsets)?,
            in_sources: self.storage_with("in sources", &in_sources)?,
            in_weights: self.storage_with("in weights", &in_weights)?,
            step_bound,
            layers,
        })
    }

    /// Checks that values of magnitude `bound` stay within the kernels'
    /// overflow margin.
    fn check_bound(bound: f64) -> Result<()> {
        if bound > VALUE_LIMIT {
            return Err(unsupported(
                "GPU path sums",
                format!(
                    "path sums could reach magnitude {bound:e}, past the kernels' f32 margin of 2^100"
                ),
            ));
        }
        Ok(())
    }

    /// The binding of one dispatch's parameters, at a dynamic offset.
    fn params_binding(buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: wgpu::BufferSize::new(PARAMS_BYTES),
            }),
        }
    }

    /// Runs one Jacobi sweep: returns `next` with
    /// $`next[t] = init[t] \oplus \bigoplus_{a : s \to t} current[s] \otimes w_a`$
    /// for every state `t`.
    ///
    /// This is the relaxation step of the Bellman-Ford and generic
    /// single-source shortest-distance algorithms (Mohri 2002), applied to
    /// every state at once. One invocation per state reduces that state's
    /// segment of incoming arcs; no atomics are used.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when a buffer's length is not the
    /// number of states, [`Error::GpuUnsupported`] when the result could
    /// leave the kernels' magnitude margin of `2^100`.
    ///
    /// # Complexity
    ///
    /// $`O(V + E)`$ work in one dispatch.
    pub fn relax(
        &self,
        graph: &GpuGraph,
        init: &GpuWeightBuffer,
        current: &GpuWeightBuffer,
    ) -> Result<GpuWeightBuffer> {
        let n = graph.num_states;
        for (name, b) in [("initial", init), ("current", current)] {
            if b.len != n {
                return Err(Error::InvalidOperation(format!(
                    "{name} values: {} for a graph of {n} states",
                    b.len
                )));
            }
        }
        let bound = init.bound.max(current.bound) + graph.step_bound;
        Self::check_bound(bound)?;
        let next = self.storage("relaxed", n)?;
        if n > 0 {
            let changed = self.storage_with("changed", &[0])?;
            let params = self.sweep_params(1, n, 0.0);
            let bind = self.sweep_bind(
                graph,
                &params,
                &init.buffer,
                &current.buffer,
                &next,
                &changed,
            );
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.encode_sweep(&mut encoder, graph, &bind, 0, n)?;
            self.queue.submit(Some(encoder.finish()));
        }
        Ok(GpuWeightBuffer {
            buffer: next,
            len: n,
            bound,
        })
    }

    /// Returns the path sums from the initial values: for every state `t`,
    /// $`d[t] = \bigoplus_{s} \bigoplus_{\pi : s \to t} init[s] \otimes w(\pi)`$,
    /// the least fixed point of [`Self::relax`].
    ///
    /// On an acyclic graph the states are relaxed layer by layer, one
    /// dispatch per layer, all layers of a submission at once; each state is
    /// relaxed once, after every state with an arc into it. On a cyclic
    /// graph the whole graph is swept (Jacobi iteration) until a sweep
    /// changes nothing (tropical: exactly; log: by more than
    /// `max(delta, 2^-21 |value|)`), reading back a changed-state count per
    /// sweep after every 16 sweeps.
    ///
    /// # Precision
    ///
    /// Every operation is in `f32` (unit roundoff $`u = 2^{-24}`$); `+`
    /// and `min` are correctly rounded, `exp` is within $`3 + 2|x|`$ units
    /// in the last place and `log` within $`2^{-21}`$ on $`[0.5, 2]`$ and 3
    /// units elsewhere (the WGSL accuracy rules). A tropical value is the
    /// `f32` sum along one path, so its error is at most $`k u`$ times the
    /// sum of the magnitudes on that path for a path of `k` arcs. A log
    /// value carries at most the largest error of its sources plus, per
    /// relaxation of `m` terms, about $`(7 + 5 \ln m) u`$ and the error of
    /// the logarithm.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`] when `init` does not have one
    /// value per state; [`Error::GpuUnsupported`] when the values could
    /// leave the magnitude margin of `2^100` within `max_sweeps` sweeps or
    /// a dispatch exceeds the limits; [`Error::Precondition`] when a cyclic
    /// graph does not converge within `options.max_sweeps` sweeps (a
    /// tropical cycle of negative weight, or a log cycle of probability at
    /// least one).
    ///
    /// # Complexity
    ///
    /// Acyclic: $`O(V + E)`$ work in one dispatch per layer. Cyclic:
    /// $`O(V + E)`$ work per sweep; a tropical graph without a negative
    /// cycle converges in at most `V` sweeps.
    ///
    /// # References
    ///
    /// \[1\] Mohri, M. 2002. Semiring frameworks and algorithms for
    ///     shortest-distance problems. *Journal of Automata, Languages and
    ///     Combinatorics* 7, 3, 321–350. <https://doi.org/10.25596/jalc-2002-321>
    pub fn path_sums(
        &self,
        graph: &GpuGraph,
        init: &GpuWeightBuffer,
        options: &PathSumOptions,
    ) -> Result<GpuWeightBuffer> {
        let n = graph.num_states;
        if init.len != n {
            return Err(Error::InvalidOperation(format!(
                "{} initial values for a graph of {n} states",
                init.len
            )));
        }
        match &graph.layers {
            Some(layers) => self.layered(graph, layers, init),
            None => self.swept(graph, init, options),
        }
    }

    fn layered(
        &self,
        graph: &GpuGraph,
        layers: &Layers,
        init: &GpuWeightBuffer,
    ) -> Result<GpuWeightBuffer> {
        let n = graph.num_states;
        let steps = layers.bounds.len().saturating_sub(2);
        let bound = init.bound + steps as f64 * graph.step_bound;
        Self::check_bound(bound)?;
        let dist = self.storage("distances", n)?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&init.buffer, 0, &dist, 0, 4 * n as u64);
        // layer 0 has no incoming arcs and keeps its initial values
        let todo: Vec<(u32, u32)> = layers
            .bounds
            .windows(2)
            .skip(1)
            .map(|w| (w[0], w[1] - w[0]))
            .collect();
        if todo.is_empty() {
            self.queue.submit(Some(encoder.finish()));
            return Ok(GpuWeightBuffer {
                buffer: dist,
                len: n,
                bound,
            });
        }
        let align = (self.limits.min_uniform_buffer_offset_alignment as u64).max(PARAMS_BYTES);
        let slots = todo.len().min(LAYERS_PER_SUBMISSION);
        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("layer params"),
            size: align * slots as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relax layer"),
            layout: self.layer_layout(),
            entries: &[
                Self::params_binding(&params),
                entry(1, &layers.order),
                entry(2, &graph.in_offsets),
                entry(3, &graph.in_sources),
                entry(4, &graph.in_weights),
                entry(5, &dist),
            ],
        });
        let kernel = self.layer_kernel(graph.semiring == GpuSemiring::Log);
        let mut pending = Some(encoder);
        for chunk in todo.chunks(LAYERS_PER_SUBMISSION) {
            let mut bytes = vec![0u8; (align as usize) * chunk.len()];
            for (k, &(start, count)) in chunk.iter().enumerate() {
                let at = k * align as usize;
                bytes[at..at + 8].copy_from_slice(bytemuck::cast_slice(&[start, count]));
            }
            self.queue.write_buffer(&params, 0, &bytes);
            let mut encoder = pending
                .take()
                .unwrap_or_else(|| self.device.create_command_encoder(&Default::default()));
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relax layers"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(kernel);
                for (k, &(_, count)) in chunk.iter().enumerate() {
                    let (x, y) = self.grid((count as u64).div_ceil(WORKGROUP as u64))?;
                    pass.set_bind_group(0, &bind, &[(k as u64 * align) as u32]);
                    pass.dispatch_workgroups(x, y, 1);
                }
            }
            self.queue.submit(Some(encoder.finish()));
        }
        Ok(GpuWeightBuffer {
            buffer: dist,
            len: n,
            bound,
        })
    }

    /// A uniform buffer with the parameters of `slots` sweeps, one per
    /// aligned slot.
    fn sweep_params(&self, slots: usize, n: usize, delta: f64) -> wgpu::Buffer {
        let align =
            (self.limits.min_uniform_buffer_offset_alignment as usize).max(PARAMS_BYTES as usize);
        let mut bytes = vec![0u8; align * slots];
        for k in 0..slots {
            let at = k * align;
            let values: [u32; 4] = [n as u32, k as u32, (delta as f32).to_bits(), 0];
            bytes[at..at + 16].copy_from_slice(bytemuck::cast_slice(&values));
        }
        self.uniform_with("sweep params", &bytes)
    }

    fn sweep_bind(
        &self,
        graph: &GpuGraph,
        params: &wgpu::Buffer,
        init: &wgpu::Buffer,
        prev: &wgpu::Buffer,
        next: &wgpu::Buffer,
        changed: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relax sweep"),
            layout: self.sweep_layout(),
            entries: &[
                Self::params_binding(params),
                entry(1, &graph.in_offsets),
                entry(2, &graph.in_sources),
                entry(3, &graph.in_weights),
                entry(4, init),
                entry(5, prev),
                entry(6, next),
                entry(7, changed),
            ],
        })
    }

    fn encode_sweep(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        graph: &GpuGraph,
        bind: &wgpu::BindGroup,
        slot: usize,
        n: usize,
    ) -> Result<()> {
        let align = (self.limits.min_uniform_buffer_offset_alignment as u64).max(PARAMS_BYTES);
        let (x, y) = self.grid((n as u64).div_ceil(WORKGROUP as u64))?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relax sweep"),
            timestamp_writes: None,
        });
        pass.set_pipeline(self.sweep_kernel(graph.semiring == GpuSemiring::Log));
        pass.set_bind_group(0, bind, &[(slot as u64 * align) as u32]);
        pass.dispatch_workgroups(x, y, 1);
        Ok(())
    }

    fn swept(
        &self,
        graph: &GpuGraph,
        init: &GpuWeightBuffer,
        options: &PathSumOptions,
    ) -> Result<GpuWeightBuffer> {
        let n = graph.num_states;
        let cap = options.max_sweeps.max(1);
        Self::check_bound(init.bound + cap as f64 * graph.step_bound)?;
        let a = self.storage("sweep a", n)?;
        let b = self.storage("sweep b", n)?;
        let changed = self.storage_with("changed", &[0; SWEEPS_PER_SUBMISSION])?;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("changed read back"),
            size: 4 * SWEEPS_PER_SUBMISSION as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = self.sweep_params(SWEEPS_PER_SUBMISSION, n, options.delta);
        let a_to_b = self.sweep_bind(graph, &params, &init.buffer, &a, &b, &changed);
        let b_to_a = self.sweep_bind(graph, &params, &init.buffer, &b, &a, &changed);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&init.buffer, 0, &a, 0, 4 * n as u64);
        let mut done = 0usize;
        while done < cap {
            let k = SWEEPS_PER_SUBMISSION.min(cap - done);
            encoder.clear_buffer(&changed, 0, None);
            for i in 0..k {
                // sweep done + i reads a and writes b when even
                let bind = if (done + i).is_multiple_of(2) {
                    &a_to_b
                } else {
                    &b_to_a
                };
                self.encode_sweep(&mut encoder, graph, bind, i, n)?;
            }
            encoder.copy_buffer_to_buffer(
                &changed,
                0,
                &staging,
                0,
                4 * SWEEPS_PER_SUBMISSION as u64,
            );
            self.queue.submit(Some(encoder.finish()));
            let counts = self.map_read(&staging)?;
            done += k;
            if counts[..k].contains(&0) {
                let last = if (done - 1).is_multiple_of(2) { b } else { a };
                return Ok(GpuWeightBuffer {
                    buffer: last,
                    len: n,
                    bound: init.bound + done as f64 * graph.step_bound,
                });
            }
            encoder = self.device.create_command_encoder(&Default::default());
        }
        Err(Error::Precondition {
            algorithm: "shortest distance",
            message: format!(
                "the GPU iteration did not converge within {cap} sweeps over {n} states; the \
                 path sum diverges (a tropical cycle of negative weight or a log cycle of \
                 probability at least one) or needs more sweeps"
            ),
        })
    }

    /// Returns the shortest distances of every state, computed on the GPU;
    /// the GPU counterpart of
    /// [`shortest_distance_with`](crate::algorithms::distance::shortest_distance_with).
    ///
    /// Forward distances are the path sums from the start state, reverse
    /// distances those to the final states with their final weights (see
    /// [`Direction`]). States not reached get zero; a machine without a
    /// start state has all forward distances zero.
    ///
    /// The weights must have one of the interchange encodings
    /// [`Tropical`](WeightEncoding::Tropical) ([`TropicalWeight`](crate::semiring::TropicalWeight)),
    /// [`NegativeLog`](WeightEncoding::NegativeLog) ([`LogWeight`](crate::semiring::LogWeight)),
    /// or [`Probability`](WeightEncoding::Probability)
    /// ([`ProbabilityWeight`](crate::semiring::ProbabilityWeight), computed in
    /// the log semiring as $`-\ln p`$ so that small probabilities do not
    /// underflow `f32`). See [`Self::path_sums`] for the method and its
    /// precision; values are computed in `f32` and returned in the weight
    /// type.
    ///
    /// # Semiring requirements
    ///
    /// As for the CPU method. A cyclic machine is swept until it converges:
    /// at most `V + 1` sweeps for the tropical semiring, at most
    /// `max(V + 1, B / E)` for the others, where `B` is
    /// [`relaxation_budget`](crate::algorithms::distance::ShortestDistanceOptions::relaxation_budget)
    /// for the whole machine without the path property.
    ///
    /// # Preconditions
    ///
    /// None on the machine. [`DistanceMethod::Exact`] on a cyclic machine
    /// is refused (the GPU has no exact closure); `exact_threshold` and
    /// `queue` do not apply.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GpuUnsupported`] for another weight encoding, for
    /// [`DistanceMethod::Exact`] on a cyclic machine, for a weight of
    /// magnitude above `2^100` or distances that could leave that margin,
    /// or when a buffer exceeds the limits; [`Error::Precondition`] when a
    /// cyclic machine does not converge.
    ///
    /// # Complexity
    ///
    /// $`O(V + E)`$ on the CPU to build the graph, then as for
    /// [`Self::path_sums`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use arcweight::prelude::*;
    /// use arcweight::algorithms::distance::ShortestDistanceOptions;
    /// use arcweight::gpu::GpuContext;
    ///
    /// # fn main() -> arcweight::Result<()> {
    /// let mut f = VectorFst::<TropicalWeight>::new();
    /// let (s, t) = (f.add_state(), f.add_state());
    /// f.set_start(s);
    /// f.set_final(t, TropicalWeight::one());
    /// f.add_arc(s, Arc::new(1, 1, TropicalWeight::new(2.0), t));
    /// f.add_arc(s, Arc::new(2, 2, TropicalWeight::new(0.5), t));
    /// let ctx = GpuContext::new_blocking()?;
    /// let d = ctx.shortest_distance(&f, &ShortestDistanceOptions::default())?;
    /// assert_eq!(d, vec![TropicalWeight::one(), TropicalWeight::new(0.5)]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn shortest_distance<W: ArrayWeight, F: Fst<W>>(
        &self,
        fst: &F,
        options: &ShortestDistanceOptions,
    ) -> Result<Vec<W>> {
        let mut all = self.shortest_distance_batch(&[fst], options)?;
        Ok(all.pop().unwrap_or_default())
    }

    /// Returns the shortest distances of several machines at once.
    ///
    /// The machines are uploaded as one graph, their disjoint union, so
    /// layer `k` of every acyclic machine is relaxed by one dispatch, and a
    /// cyclic batch is swept together until every machine converges. The
    /// result for each machine is what [`Self::shortest_distance`] returns
    /// for it alone.
    ///
    /// # Errors
    ///
    /// As for [`Self::shortest_distance`]; one machine's refusal refuses the
    /// batch.
    pub fn shortest_distance_batch<W: ArrayWeight, F: Fst<W>>(
        &self,
        fsts: &[&F],
        options: &ShortestDistanceOptions,
    ) -> Result<Vec<Vec<W>>> {
        let encoding = KernelEncoding::of(W::ENCODING)?;
        let reverse = options.direction == Direction::Reverse;
        let mut sources = Vec::new();
        let mut targets = Vec::new();
        let mut weights = Vec::new();
        let mut init = Vec::new();
        let mut starts = Vec::with_capacity(fsts.len() + 1);
        for fst in fsts {
            let base = init.len();
            starts.push(base);
            let n = fst.num_states();
            init.resize(base + n, f32::INFINITY);
            for q in fst.states() {
                for arc in fst.arcs(q) {
                    let (s, t) = if reverse {
                        (arc.nextstate as usize, q as usize)
                    } else {
                        (q as usize, arc.nextstate as usize)
                    };
                    sources.push((base + s) as u32);
                    targets.push((base + t) as u32);
                    weights.push(encoding.encode(arc.weight.to_f64())?);
                }
                if reverse {
                    if let Some(f) = fst.final_weight(q) {
                        init[base + q as usize] = encoding.encode(f.to_f64())?;
                    }
                }
            }
            if !reverse {
                if let Some(s) = fst.start() {
                    init[base + s as usize] = 0.0;
                }
            }
        }
        starts.push(init.len());
        let n = init.len();
        if n >= u32::MAX as usize {
            return Err(unsupported(
                "GPU shortest distance",
                format!("{n} states exceed the u32 indices of the kernels"),
            ));
        }
        let graph = self.upload_graph(encoding.semiring, n, &sources, &targets, &weights)?;
        if !graph.is_acyclic() && options.method == DistanceMethod::Exact {
            return Err(unsupported(
                "GPU shortest distance",
                "DistanceMethod::Exact on a cyclic machine: the GPU closes cycles by iteration only",
            ));
        }
        let max_sweeps = match encoding.semiring {
            GpuSemiring::Tropical => n + 1,
            GpuSemiring::Log => (n + 1)
                .max(options.relaxation_budget(n, graph.num_arcs, false) / graph.num_arcs.max(1)),
        };
        let init = self.create_weight_buffer(&init)?;
        let d = self.path_sums(
            &graph,
            &init,
            &PathSumOptions {
                delta: options.delta,
                max_sweeps,
            },
        )?;
        let values = self.read_buffer(&d)?;
        starts
            .windows(2)
            .map(|w| {
                values[w[0]..w[1]]
                    .iter()
                    .map(|&x| W::from_f64(encoding.decode(x)))
                    .collect()
            })
            .collect()
    }
}

/// How an interchange encoding maps to a kernel semiring.
#[derive(Debug, Clone, Copy)]
struct KernelEncoding {
    semiring: GpuSemiring,
    /// Probabilities go to the log kernel as negated logarithms.
    negated_log: bool,
}

impl KernelEncoding {
    fn of(encoding: WeightEncoding) -> Result<Self> {
        let (semiring, negated_log) = match encoding {
            WeightEncoding::Tropical => (GpuSemiring::Tropical, false),
            WeightEncoding::NegativeLog => (GpuSemiring::Log, false),
            WeightEncoding::Probability => (GpuSemiring::Log, true),
            other => {
                return Err(unsupported(
                    "GPU shortest distance",
                    format!(
                        "weights in the {other:?} encoding; the GPU kernels compute in the \
                         Tropical, NegativeLog and Probability encodings"
                    ),
                ));
            }
        };
        Ok(KernelEncoding {
            semiring,
            negated_log,
        })
    }

    fn encode(self, value: f64) -> Result<f32> {
        let v = if self.negated_log {
            if value == 0.0 {
                f64::INFINITY
            } else {
                -value.ln()
            }
        } else {
            value
        };
        if v.is_finite() && v.abs() > VALUE_LIMIT {
            return Err(unsupported(
                "GPU shortest distance",
                format!("weight value {value:e} is past the kernels' f32 margin of 2^100"),
            ));
        }
        Ok(v as f32)
    }

    fn decode(self, value: f32) -> f64 {
        if self.negated_log {
            (-(value as f64)).exp()
        } else {
            value as f64
        }
    }
}
