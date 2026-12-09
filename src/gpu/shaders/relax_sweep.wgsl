// one jacobi sweep over every state: next[t] = init[t] (+) the relaxation
// of t from prev. a state whose value moves counts itself in
// changed[params.slot].

struct SweepParams {
    count: u32,
    slot: u32,
    delta: f32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> params: SweepParams;
@group(0) @binding(1) var<storage, read> in_offsets: array<u32>;
@group(0) @binding(2) var<storage, read> in_sources: array<u32>;
@group(0) @binding(3) var<storage, read> in_weights: array<u32>;
@group(0) @binding(4) var<storage, read> init: array<u32>;
@group(0) @binding(5) var<storage, read> prev: array<u32>;
@group(0) @binding(6) var<storage, read_write> next: array<u32>;
@group(0) @binding(7) var<storage, read_write> changed: array<atomic<u32>>;

fn source_value(s: u32) -> u32 {
    return prev[s];
}

@compute @workgroup_size(256)
fn sweep_tropical(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let t = group_index(wg, grid) * WG + local.x;
    if (t >= params.count) {
        return;
    }
    let value = relax_tropical(t, init[t]);
    next[t] = value;
    // min is exact, so the tropical fixed point is reached exactly.
    if (value != prev[t]) {
        atomicAdd(&changed[params.slot], 1u);
    }
}

// a log value counts as moved when it changes by more than
// max(delta, 2^-21 |value|), four units in the last place of an f32.
fn moved(before: u32, after: u32) -> bool {
    if (before == POS_INF || after == POS_INF) {
        return before != after;
    }
    let x = bitcast<f32>(before);
    let y = bitcast<f32>(after);
    let tolerance = max(params.delta, abs(y) * 4.76837158203125e-7);
    return abs(y - x) > tolerance;
}

@compute @workgroup_size(256)
fn sweep_log(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let t = group_index(wg, grid) * WG + local.x;
    if (t >= params.count) {
        return;
    }
    let value = relax_log(t, init[t]);
    next[t] = value;
    if (moved(prev[t], value)) {
        atomicAdd(&changed[params.slot], 1u);
    }
}
