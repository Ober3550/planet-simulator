// Fluvial erosion and hillslope diffusion, one time step.
//
// Stream power, detachment-limited, with n = 1:  dh/dt = −K · A^m · S,
// where A is the drainage area and S the slope to the receiver. Solved
// implicitly against the receiver's water surface (its base level):
//   h' = (h + F · base) / (1 + F),   F = K · dt · A^m / distance
// which is stable for any time step and never cuts below the base level.
// Lakes (water above the bed) do not erode. Then linear diffusion, κ∇²h,
// smooths hillslopes; its step is clamped to stay stable. The whole change is
// scaled by 1 − rebound (isostasy): the crust floats back up where load is
// removed and sinks where it is added. Scaling only the lowering would make
// diffusion, which moves material downhill, add mass every step.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> water: array<f32>;
@group(0) @binding(4) var<storage, read> receiver: array<u32>;
@group(0) @binding(5) var<storage, read> flow: array<u32>;
@group(0) @binding(6) var<storage, read_write> dst: array<f32>;
@group(0) @binding(7) var<storage, read_write> delta: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let i = field_index(id.z, xy);
    let h = height[i];
    if (is_sea(h)) {
        dst[i] = h;
        return;
    }
    let f = topo_frame(id.z, texel_st(xy));

    var h_new = h;
    let r = receiver[i];
    if (r != no_receiver && water[i] < h + lake_depth_m) {
        let j = neighbour(id.z, xy, offsets[r]);
        let base = max(water[j], sea_level_m);
        if (h > base) {
            let area = f32(flow[i]) / params.flow_scale * params.texel_area;
            let big_f = params.k_erosion * params.dt_years * pow(area, params.m) / neighbour_distance(f, offsets[r]);
            h_new = (h + big_f * base) / (1.0 + big_f);
        }
    }

    // Diffusion over the 8 neighbours (sea neighbours count as sea level).
    var lap = 0.0;
    var min_d2 = 1e30;
    for (var d = 0; d < 8; d++) {
        let j = neighbour(id.z, xy, offsets[d]);
        let dist = neighbour_distance(f, offsets[d]);
        let d2 = dist * dist;
        min_d2 = min(min_d2, d2);
        lap += (max(height[j], sea_level_m) - h) / d2;
    }
    let rate = min(params.kappa * params.dt_years, 0.1 * min_d2);
    h_new += rate * 0.5 * lap;
    h_new = h + (h_new - h) * (1.0 - params.rebound);
    dst[i] = h_new;
    delta[i] += h_new - h;
}
