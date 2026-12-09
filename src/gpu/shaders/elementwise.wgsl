// elementwise operations on two buffers of equal length.

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

fn element(wg: vec3<u32>, grid: vec3<u32>, local: vec3<u32>) -> u32 {
    return group_index(wg, grid) * WG + local.x;
}

// +inf is the identity of min.
@compute @workgroup_size(256)
fn elementwise_min(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let i = element(wg, grid, local);
    if (i >= arrayLength(&result)) {
        return;
    }
    let x = a[i];
    let y = b[i];
    if (x == POS_INF) {
        result[i] = y;
    } else if (y == POS_INF) {
        result[i] = x;
    } else {
        result[i] = bitcast<u32>(min(bitcast<f32>(x), bitcast<f32>(y)));
    }
}

// +inf absorbs addition.
@compute @workgroup_size(256)
fn elementwise_add(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let i = element(wg, grid, local);
    if (i >= arrayLength(&result)) {
        return;
    }
    let x = a[i];
    let y = b[i];
    if (x == POS_INF || y == POS_INF) {
        result[i] = POS_INF;
    } else {
        result[i] = bitcast<u32>(bitcast<f32>(x) + bitcast<f32>(y));
    }
}

// +inf absorbs multiplication, including by zero.
@compute @workgroup_size(256)
fn elementwise_mul(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let i = element(wg, grid, local);
    if (i >= arrayLength(&result)) {
        return;
    }
    let x = a[i];
    let y = b[i];
    if (x == POS_INF || y == POS_INF) {
        result[i] = POS_INF;
    } else {
        result[i] = bitcast<u32>(bitcast<f32>(x) * bitcast<f32>(y));
    }
}
