// One Jacobi pass of Planchon–Darboux depression filling:
//   water' = max(height, min over neighbours of water_j + ε_j)
// with ε_j = min_slope × distance, so a filled depression keeps a slight
// gradient towards its outlet. Starting from "unknown" on land, repeated
// passes lower the water surface until every texel drains to the sea; where
// it stays above the bed, there is a lake. Converged passes change nothing,
// so a few per step keep it up to date.
//
// Uplift can also raise a depression's rim, so the lake must rise. Rising one
// ε per pass would take thousands of passes behind a new mountain belt, so a
// pit that needs to rise is reset to "unknown" instead. The reset spreads
// across the depression, then the surface refills from its outlet, from
// above, in about as many passes as the depression is wide.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> src: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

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
        dst[i] = sea_level_m;
        return;
    }
    let f = topo_frame(id.z, texel_st(xy));
    var m = unknown_water;
    for (var d = 0; d < 8; d++) {
        let j = neighbour(id.z, xy, offsets[d]);
        m = min(m, src[j] + params.min_slope * neighbour_distance(f, offsets[d]));
    }
    let old = src[i];
    if (old < unknown_water && m > h && m > old + 0.05) {
        dst[i] = unknown_water; // a pit that must rise: refill it from above
    } else {
        dst[i] = min(max(h, m), unknown_water);
    }
}
