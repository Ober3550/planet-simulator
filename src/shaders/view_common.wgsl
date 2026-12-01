// Shared colouring for the globe and net views.

@group(0) @binding(1) var<storage, read> field: array<f32>;

fn field_colour(v: f32) -> vec3f {
    let low = vec3f(0.06, 0.22, 0.34);
    let high = vec3f(0.94, 0.78, 0.46);
    return mix(low, high, v);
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
