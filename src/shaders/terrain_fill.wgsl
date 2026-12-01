// Depression filling (Planchon & Darboux 2001), in two kinds of Jacobi pass.
//
// `main` lowers: water' = min(water, max(height, min over neighbours of
// water_j + ε_j)), with ε_j = min_slope × distance, so a filled depression
// keeps a slight gradient towards its outlet. Starting from "unknown" on
// land, repeated passes lower the water surface until every texel drains to
// the sea; where it stays above the bed, there is a lake. Converged passes
// change nothing.
//
// Uplift can also raise a depression's rim, so the lake must rise. Rising
// one ε per pass would take thousands of passes behind a new mountain belt,
// so `reset` first marks such texels "unknown": a texel whose neighbours
// imply a higher surface than it has (it is no longer at the fixed point)
// is reset, which spreads up through the depression over the reset passes;
// the lowering passes then refill it from its new outlet. Kept as separate
// passes: when one pass both reset and refilled, unknown texels refilled
// from neighbours that were about to be reset, and the two fronts locked
// into alternating stripes of lake and "unknown" that never settled.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> src: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

// Lowest surface the neighbours allow, unknown neighbours excluded.
fn neighbour_min(tile: u32, xy: vec2i) -> f32 {
    let f = topo_frame(tile, texel_st(xy));
    var m = unknown_water;
    for (var d = 0; d < 8; d++) {
        let j = neighbour(tile, xy, offsets[d]);
        m = min(m, src[j] + params.min_slope * neighbour_distance(f, offsets[d]));
    }
    return m;
}

@compute @workgroup_size(8, 8, 1)
fn reset(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let i = field_index(id.z, xy);
    if (is_sea(height[i])) {
        dst[i] = sea_level_m;
        return;
    }
    let old = src[i];
    let m = neighbour_min(id.z, xy);
    // At the fixed point m ≤ old wherever old is above the bed, and old = bed
    // elsewhere; 1 cm absorbs rounding.
    if (old < unknown_water && m > max(old, height[i]) + 0.01) {
        dst[i] = unknown_water;
    } else {
        dst[i] = old;
    }
}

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
    let m = neighbour_min(id.z, xy);
    dst[i] = max(h, min(src[i], m));
}
