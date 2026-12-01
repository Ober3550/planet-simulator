// One Jacobi pass of flow accumulation:
//   flow'(i) = runoff(i) + Σ flow(j) over the texels j that drain into i.
// Scattered with integer atomics, so the sum is exact and order-independent
// (deterministic). Flow persists between iterations, so a few passes per
// iteration converge as the river network settles. `dst` must be cleared.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> receiver: array<u32>;
@group(0) @binding(4) var<storage, read> src: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst: array<atomic<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let i = field_index(id.z, xy);
    if (is_sea(height[i])) {
        return;
    }
    atomicAdd(&dst[i], u32(params.rain * params.flow_scale));
    let r = receiver[i];
    if (r != no_receiver) {
        atomicAdd(&dst[neighbour(id.z, xy, offsets[r])], src[i]);
    }
}
