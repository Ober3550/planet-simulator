// Unfolded-net viewer: the 20 icosahedron faces laid flat. Each vertex carries
// its tile and (s, t); (s, t) is affine across a face, so interpolating it is exact.

struct NetView {
    xform: vec4f, // net units → clip space: scale.xy, offset.xy
    cfg: vec4f,   // edge width in texels (0 = off)
}

@group(0) @binding(2) var<uniform> view: NetView;

struct VsIn {
    @location(0) pos: vec2f,
    @location(1) st: vec2f,
    @location(2) tile: u32,
}

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) st: vec2f,
    @location(1) @interpolate(flat) tile: u32,
}

@vertex
fn vs(in: VsIn) -> VsOut {
    return VsOut(vec4f(in.pos * view.xform.xy + view.xform.zw, 0.0, 1.0), in.st, in.tile);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
    let tc = TileCoord(in.tile, in.st);
    var colour = field_colour(field_bilinear(tc, true));
    if (view.cfg.x > 0.0) {
        colour = overlay_edges(colour, in.st, view.cfg.x);
    }
    return vec4f(colour, 1.0);
}
