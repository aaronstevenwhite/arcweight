// one topological layer of an acyclic graph: every state of the layer is
// relaxed in place from states of earlier layers, which earlier dispatches
// finished. dist holds the initial values on entry.

struct LayerParams {
    start: u32,
    count: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: LayerParams;
@group(0) @binding(1) var<storage, read> order: array<u32>;
@group(0) @binding(2) var<storage, read> in_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> in_sources: array<u32>;
@group(0) @binding(4) var<storage, read> in_weights: array<u32>;
@group(0) @binding(5) var<storage, read_write> dist: array<u32>;

fn source_value(s: u32) -> u32 {
    return dist[s];
}

@compute @workgroup_size(256)
fn layer_tropical(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let i = group_index(wg, grid) * WG + local.x;
    if (i >= params.count) {
        return;
    }
    let t = order[params.start + i];
    dist[t] = relax_tropical(t, dist[t]);
}

@compute @workgroup_size(256)
fn layer_log(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let i = group_index(wg, grid) * WG + local.x;
    if (i >= params.count) {
        return;
    }
    let t = order[params.start + i];
    dist[t] = relax_log(t, dist[t]);
}
