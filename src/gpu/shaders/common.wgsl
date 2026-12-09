// shared declarations of every arcweight kernel.
//
// every buffer holds f32 values as u32 bit patterns. the semiring zero of the
// tropical and log encodings, +inf, is recognised and produced by its bit
// pattern only: wgsl lets an implementation assume that no infinity or nan
// occurs at run time (metal compiles with fast math), so no infinity ever
// reaches floating-point arithmetic or a floating-point comparison here.

const POS_INF: u32 = 0x7f800000u;
const WG: u32 = 256u;

// the index of a workgroup in a two-dimensional dispatch grid, which keeps
// each dimension within max_compute_workgroups_per_dimension.
fn group_index(wg: vec3<u32>, grid: vec3<u32>) -> u32 {
    return wg.y * grid.x + wg.x;
}
