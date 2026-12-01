// Depression filling (Planchon & Darboux 2001) by Jacobi passes.
//
// `main` applies the fill equation: water' = max(height, min over neighbours
// of water_j + ε_j), with ε_j = min_slope × distance, so a filled depression
// keeps a slight gradient towards its outlet. Its fixed point is every
// depression filled to its spill point.
//
// Each step starts again from `clear` ("unknown" on all land) and lowers from
// above: the passes drain the land inwards from the coast, one texel per
// pass, so they must outnumber the texels along the longest drainage path
// (Terrain.fill_passes). Starting from the previous surface instead was
// tried and cut the drainage into small pieces: a depression that must
// rise (erosion or uplift raised its outlet, or deepened a pit) only climbs
// one ε per pass under the same equation, and the pits left behind ended
// rivers. Resetting just the texels that had to rise did not converge
// either: the reset climbed every river draining into a pit, or refilled
// part of a lake from the rest of it, still too low.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> src: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

// Lowest surface the neighbours allow, unknown neighbours excluded. ε uses
// the mean texel size (× √2 diagonally) rather than each texel's frame: the
// gradient only has to drain the surface, and this pass runs ~150 times a
// step.
fn neighbour_min(tile: u32, xy: vec2i) -> f32 {
    let e = params.min_slope * sqrt(params.texel_area);
    var m = unknown_water;
    for (var d = 0; d < 8; d++) {
        let o = offsets[d];
        let j = neighbour(tile, xy, o);
        m = min(m, src[j] + select(e, e * 1.4142135, o.x != 0 && o.y != 0));
    }
    return m;
}

@compute @workgroup_size(8, 8, 1)
fn clear(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let i = field_index(id.z, vec2i(id.xy));
    dst[i] = select(unknown_water, sea_level_m, is_sea(height[i]));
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
    // Unknown stays unknown until a neighbour is known.
    dst[i] = max(h, min(src[i], neighbour_min(id.z, xy)));
}
