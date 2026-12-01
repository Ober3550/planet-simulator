// Fluvial erosion and hillslope diffusion, one time step.
//
// Stream power, detachment-limited, with n = 1:  dh/dt = −K · A^m · S,
// where A is the drainage area and S the slope to the receiver. Solved
// implicitly against the receiver's water surface (its base level):
//   h' = (h + F · base) / (1 + F),   F = K · dt · A^m / distance
// which is stable for any time step and never cuts below the base level.
// Lakes (water above the bed) do not erode. Then linear diffusion, κ∇²h,
// smooths hillslopes; its step is clamped to stay stable. Sediment arriving
// from upstream (`sediment`, terrain_sediment.wgsl) is deposited by the
// shared rule `deposition`, on land and at sea. The change is the step's
// surface load change (`load`); terrain_isostasy.wgsl then lets the crust
// respond to it. `eroded` records the step's fluvial incision (the
// sediment source); `eroded_total` and `deposited_total` accumulate since
// reset (m, fixed in space).

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> water: array<f32>;
@group(0) @binding(4) var<storage, read> receiver: array<u32>;
@group(0) @binding(5) var<storage, read> flow: array<u32>;
@group(0) @binding(6) var<storage, read_write> dst: array<f32>;
@group(0) @binding(7) var<storage, read_write> load: array<f32>;
@group(0) @binding(8) var<storage, read> sediment: array<u32>;
@group(0) @binding(9) var<storage, read_write> eroded: array<f32>;
@group(0) @binding(10) var<storage, read_write> eroded_total: array<f32>;
@group(0) @binding(11) var<storage, read_write> deposited_total: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let i = field_index(id.z, xy);
    let h = height[i];
    let f = topo_frame(id.z, texel_st(xy));
    let r = receiver[i] & receiver_mask;
    let has_down = r != no_receiver;
    var h_down = h;
    var down_dist = 1.0;
    if (has_down) {
        h_down = height[neighbour(id.z, xy, offsets[r])];
        down_dist = neighbour_distance(f, offsets[r]);
    }
    let deposit = deposition(f32(sediment[i]) / sediment_scale, h, water[i], f32(flow[i]) / params.flow_scale, has_down, h_down, down_dist);
    deposited_total[i] += deposit;
    if (is_sea(h)) {
        dst[i] = h + deposit;
        load[i] = deposit;
        eroded[i] = 0.0;
        return;
    }

    var h_new = h;
    if (has_down && water[i] < h + lake_depth_m) {
        let j = neighbour(id.z, xy, offsets[r]);
        let base = max(water[j], sea_level_m);
        if (h > base) {
            let area = f32(flow[i]) / params.flow_scale * params.texel_area;
            let big_f = params.k_erosion * params.dt_years * pow(area, params.m) / neighbour_distance(f, offsets[r]);
            h_new = (h + big_f * base) / (1.0 + big_f);
        }
    }

    eroded[i] = h - h_new;
    eroded_total[i] += h - h_new;
    h_new += deposit;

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
    dst[i] = h_new;
    load[i] = h_new - h;
}
