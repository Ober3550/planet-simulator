// One Jacobi pass of sediment transport (plan-erosion.md, E2):
//   qs_out(i) = qs_in(i) − deposited(i) + eroded(i)
// where qs_in is the flux arriving from upstream, `deposition` (terrain_
// common.wgsl) the share left behind, and eroded the rock the last erosion
// step removed at i (fluvial incision; hillslope diffusion moves rock
// between neighbours itself). The rest goes downstream, shared like the
// discharge on land (terrain_accumulate.wgsl) and down the steepest sea
// floor at sea. Scattered with integer atomics in fixed point
// (`sediment_scale`), so the sum is exact; the flux persists between steps
// and a few passes per step keep it converged. terrain_erode.wgsl then
// deposits exactly what this computes from the same inputs, so rock is
// conserved up to what leaves the converged network.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> water: array<f32>;
@group(0) @binding(4) var<storage, read> receiver: array<u32>;
@group(0) @binding(5) var<storage, read> flow: array<u32>;
@group(0) @binding(6) var<storage, read> eroded: array<f32>;
@group(0) @binding(7) var<storage, read> src: array<u32>;
@group(0) @binding(8) var<storage, read_write> dst: array<atomic<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let i = field_index(id.z, xy);
    let h = height[i];
    let packed = receiver[i];
    let r = packed & receiver_mask;
    let has_down = r != no_receiver;
    var h_down = h;
    var dist = 1.0;
    if (has_down) {
        h_down = height[neighbour(id.z, xy, offsets[r])];
        dist = neighbour_distance(topo_frame(id.z, texel_st(xy)), offsets[r]);
    }
    let qs = f32(src[i]) / sediment_scale;
    let texels = f32(flow[i]) / params.flow_scale;
    var out = qs - deposition(qs, h, water[i], texels, has_down, h_down, dist);
    if (!is_sea(h)) {
        out += eroded[i];
    }
    if (!has_down || out <= 0.0) {
        return;
    }
    let q = u32(round(out * sediment_scale));
    var total = 0u;
    for (var d = 0u; d < 8u; d++) {
        total += (packed >> (8u + 3u * d)) & 7u;
    }
    var given = 0u;
    for (var d = 0u; d < 8u; d++) {
        let wt = (packed >> (8u + 3u * d)) & 7u;
        if (wt > 0u && d != r) {
            let share = q * wt / total;
            atomicAdd(&dst[neighbour(id.z, xy, offsets[d])], share);
            given += share;
        }
    }
    atomicAdd(&dst[neighbour(id.z, xy, offsets[r])], q - given);
}
