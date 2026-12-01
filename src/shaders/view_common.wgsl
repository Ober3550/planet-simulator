// Shared sampling for the globe and net views.
//
// Views draw a `display` buffer: one packed RGBA8 colour per texel, laid out like
// any icosphere field (tiles with halos). Each simulation fills it, halo
// included, so the viewers know nothing about what the colours mean.

@group(0) @binding(1) var<storage, read> display: array<u32>;

fn display_load(tile: u32, xy: vec2i) -> vec3f {
    let lo = -grid_halo();
    let hi = grid_n() - 1 + grid_halo();
    return unpack4x8unorm(display[field_index(tile, clamp(xy, vec2i(lo), vec2i(hi)))]).rgb;
}

fn display_bilinear(tc: TileCoord) -> vec3f {
    let x = tc.st * f32(grid_n()) - 0.5;
    let base = vec2i(floor(x));
    let f = x - floor(x);
    let a = display_load(tc.tile, base);
    let b = display_load(tc.tile, base + vec2i(1, 0));
    let c = display_load(tc.tile, base + vec2i(0, 1));
    let d = display_load(tc.tile, base + vec2i(1, 1));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Draws tile edges (white) and each tile's internal diagonal (faint) over `colour`.
// `width` is the line width in texels.
fn overlay_edges(colour: vec3f, st: vec2f, width: f32) -> vec3f {
    let n = f32(topo.grid.x);
    let d_tile = min(min(st.x, st.y), min(1.0 - st.x, 1.0 - st.y)) * n;
    let d_diag = abs(st.x + st.y - 1.0) * n * 0.70710678;
    let tile_line = 1.0 - smoothstep(0.0, width, d_tile);
    let diag_line = 1.0 - smoothstep(0.0, width, d_diag);
    var c = mix(colour, vec3f(1.0), 0.85 * tile_line);
    c = mix(c, vec3f(1.0), 0.35 * diag_line);
    return c;
}
