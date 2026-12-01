// One Jacobi pass of flow accumulation:
//   flow'(i) = runoff(i) + Σ share of flow(j) over the texels j that drain
//   into i, shared by the routing weights (terrain_route.wgsl). Integer
//   shares round down; the remainder goes to the steepest receiver, so no
//   flow is lost. Where water leaves a lake, the share its surface
//   evaporates is removed (terrain_lake.wgsl): all of it from a closed basin.
// Scattered with integer atomics, so the sum is exact and order-independent
// (deterministic). Flow persists between iterations, so a few passes per
// iteration converge as the river network settles. `dst` must be cleared.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> receiver: array<u32>;
@group(0) @binding(4) var<storage, read> src: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> lake_label: array<u32>;
@group(0) @binding(7) var<storage, read> lake_state: array<vec4f>;
// Runoff per texel, in units of params.rain (orographic rain, E3).
// Runoff and potential evaporation per texel (terrain_rain.wgsl).
@group(0) @binding(8) var<storage, read> runoff_field: array<vec2f>;
@group(0) @binding(9) var<storage, read> rain_total: array<u32>;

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
    atomicAdd(&dst[i], u32(runoff(runoff_field[i].x, rain_total[2], rain_total[1])));
    let packed = receiver[i];
    let r = packed & receiver_mask;
    if (r == no_receiver) {
        return;
    }
    var total = 0u;
    for (var d = 0u; d < 8u; d++) {
        total += (packed >> (8u + 3u * d)) & 7u;
    }
    var q = src[i];
    let l = lake_label[i];
    if (l != 0xffffffffu && lake_label[neighbour(id.z, xy, offsets[r])] != l) {
        q -= min(q, u32(round(f32(q) * lake_state[l].z)));
    }
    var given = 0u;
    for (var d = 0u; d < 8u; d++) {
        let wt = (packed >> (8u + 3u * d)) & 7u;
        if (wt > 0u && d != r) {
            // q < 2^29 (see flow_scale), so q × 7 fits.
            let share = q * wt / total;
            atomicAdd(&dst[neighbour(id.z, xy, offsets[d])], share);
            given += share;
        }
    }
    atomicAdd(&dst[neighbour(id.z, xy, offsets[r])], q - given);
}
