// Flat torus viewer: maps each pixel to a world point and samples the display
// buffer. With wrapping on, the map repeats in every direction, so panning
// across an edge shows the world continuing seamlessly. Prepend
// flat_topology.wgsl, noise.wgsl and view_common.wgsl.

struct FlatView {
    xform: vec4f, // pixel uv (0..1) → world: scale.xy, offset.xy
    cfg: vec4f,   // chunk outline width in texels (0 = off), wrap (1) or clip (0)
}

@group(0) @binding(2) var<uniform> view: FlatView;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0; // full-screen triangle
    return VsOut(vec4f(xy, 0.0, 1.0), vec2f(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5));
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
    let world = in.uv * view.xform.xy + view.xform.zw;
    if (view.cfg.y < 0.5 && (any(world < vec2f(0.0)) || any(world >= vec2f(1.0)))) {
        return vec4f(0.03, 0.03, 0.04, 1.0);
    }
    let tc = topo_inverse(vec3f(world, 0.0));
    var colour = display_bilinear(tc);

    let width = view.cfg.x;
    if (width > 0.0) {
        let n = f32(grid_n());
        let d_chunk = min(min(tc.st.x, tc.st.y), min(1.0 - tc.st.x, 1.0 - tc.st.y)) * n;
        colour = mix(colour, vec3f(1.0), 0.5 * (1.0 - smoothstep(0.0, width, d_chunk)));
        // The world's own edge (where it wraps) is drawn stronger.
        let w = world - floor(world);
        let d_world = min(min(w.x, w.y), min(1.0 - w.x, 1.0 - w.y)) * n * f32(tiles_per_side());
        colour = mix(colour, vec3f(1.0), 0.85 * (1.0 - smoothstep(0.0, 1.5 * width, d_world)));
    }
    return vec4f(colour, 1.0);
}
