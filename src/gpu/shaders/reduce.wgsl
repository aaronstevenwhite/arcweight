// segmented reductions: workgroup g reduces segment g of the input to one
// value. segments are either regular chunks of params.chunk values or given
// by offsets[g]..offsets[g + 1].

struct ReduceParams {
    n: u32,
    chunk: u32,
    explicit_segments: u32,
    segments: u32,
}

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;

// finite partial values and, per lane, whether the partial holds a value
// (min, log-sum-exp) or saw +inf (sum).
var<workgroup> part: array<f32, 256>;
var<workgroup> flag: array<u32, 256>;

fn segment(g: u32) -> vec2<u32> {
    if (g >= params.segments) {
        return vec2<u32>(0u, 0u);
    }
    if (params.explicit_segments != 0u) {
        return vec2<u32>(offsets[g], offsets[g + 1u]);
    }
    let start = g * params.chunk;
    return vec2<u32>(start, min(start + params.chunk, params.n));
}

// the minimum of the finite values of the segment, by lanes then by a tree;
// flag[0] says whether there was one. leaves the result in part[0].
fn segment_min(seg: vec2<u32>, lid: u32) {
    var has = false;
    var m = 0.0;
    for (var i = seg.x + lid; i < seg.y; i += WG) {
        let x = input[i];
        if (x != POS_INF) {
            let v = bitcast<f32>(x);
            if (!has || v < m) {
                m = v;
                has = true;
            }
        }
    }
    part[lid] = m;
    flag[lid] = select(0u, 1u, has);
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride && flag[lid + stride] != 0u) {
            if (flag[lid] == 0u || part[lid + stride] < part[lid]) {
                part[lid] = part[lid + stride];
                flag[lid] = 1u;
            }
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn reduce_min(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let g = group_index(wg, grid);
    let lid = local.x;
    segment_min(segment(g), lid);
    if (lid == 0u && g < params.segments) {
        output[g] = select(POS_INF, bitcast<u32>(part[0]), flag[0] != 0u);
    }
}

@compute @workgroup_size(256)
fn reduce_sum(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let g = group_index(wg, grid);
    let lid = local.x;
    let seg = segment(g);
    var s = 0.0;
    var inf = 0u;
    for (var i = seg.x + lid; i < seg.y; i += WG) {
        let x = input[i];
        if (x == POS_INF) {
            inf = 1u;
        } else {
            s += bitcast<f32>(x);
        }
    }
    part[lid] = s;
    flag[lid] = inf;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            part[lid] += part[lid + stride];
            flag[lid] |= flag[lid + stride];
        }
        workgroupBarrier();
    }
    if (lid == 0u && g < params.segments) {
        output[g] = select(bitcast<u32>(part[0]), POS_INF, flag[0] != 0u);
    }
}

// log-semiring sum of negated logarithms: m - log(sum_i exp(m - v_i)) with
// m the smallest finite value, so every exponent is at most zero.
@compute @workgroup_size(256)
fn reduce_lse(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let g = group_index(wg, grid);
    let lid = local.x;
    let seg = segment(g);
    segment_min(seg, lid);
    let has = flag[0] != 0u;
    let m = part[0];
    workgroupBarrier();
    var s = 0.0;
    if (has) {
        for (var i = seg.x + lid; i < seg.y; i += WG) {
            let x = input[i];
            if (x != POS_INF) {
                s += exp(m - bitcast<f32>(x));
            }
        }
    }
    part[lid] = s;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            part[lid] += part[lid + stride];
        }
        workgroupBarrier();
    }
    if (lid == 0u && g < params.segments) {
        output[g] = select(POS_INF, bitcast<u32>(m - log(part[0])), has);
    }
}
