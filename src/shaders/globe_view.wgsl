// Ray-cast globe viewer. Each pixel casts a ray, hits either the unit sphere or
// the flat-faced icosahedron, maps the hit point to tile coordinates with the
// inverse map, and samples the field. No mesh is involved.

struct GlobeView {
    eye: vec4f,
    right: vec4f,
    up: vec4f,
    forward: vec4f,
    cfg: vec4f, // tan(fov/2), aspect, shape (0 sphere, 1 flat faces), edge width in texels (0 = off)
}

@group(0) @binding(2) var<uniform> view: GlobeView;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) ndc: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0; // full-screen triangle
    return VsOut(vec4f(xy, 0.0, 1.0), xy);
}

struct Hit {
    hit: bool,
    pos: vec3f,
    normal: vec3f,
}

fn hit_sphere(o: vec3f, d: vec3f) -> Hit {
    let b = dot(o, d);
    let disc = b * b - (dot(o, o) - 1.0);
    if (disc < 0.0) {
        return Hit(false, vec3f(0.0), vec3f(0.0));
    }
    let pos = o + d * (-b - sqrt(disc));
    return Hit(true, pos, normalize(pos));
}

// Ray against the convex icosahedron: the latest entering plane vs earliest exit.
fn hit_icosahedron(o: vec3f, d: vec3f) -> Hit {
    var t_enter = 0.0;
    var t_exit = 1e30;
    var n_enter = vec3f(0.0);
    for (var f = 0u; f < 20u; f++) {
        let plane = topo.faces[f].plane;
        let denom = dot(d, plane.xyz);
        let t = (plane.w - dot(o, plane.xyz)) / denom;
        if (denom < 0.0) {
            if (t > t_enter) {
                t_enter = t;
                n_enter = plane.xyz;
            }
        } else if (denom > 0.0) {
            t_exit = min(t_exit, t);
        }
    }
    if (t_enter <= 0.0 || t_enter > t_exit) {
        return Hit(false, vec3f(0.0), vec3f(0.0));
    }
    return Hit(true, o + d * t_enter, n_enter);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
    let tan_half = view.cfg.x;
    let d = normalize(view.forward.xyz + in.ndc.x * tan_half * view.cfg.y * view.right.xyz + in.ndc.y * tan_half * view.up.xyz);
    let o = view.eye.xyz;

    var h: Hit;
    if (view.cfg.z < 0.5) {
        h = hit_sphere(o, d);
    } else {
        h = hit_icosahedron(o, d);
    }
    if (!h.hit) {
        let g = 0.03 + 0.03 * (in.ndc.y * 0.5 + 0.5);
        return vec4f(g, g, g * 1.3, 1.0);
    }

    let tc = ico_inverse(normalize(h.pos));
    var colour = field_colour(field_bilinear(tc, true));
    if (view.cfg.w > 0.0) {
        colour = overlay_edges(colour, tc.st, view.cfg.w);
    }
    let light = normalize(-view.forward.xyz + 0.6 * view.up.xyz + 0.4 * view.right.xyz);
    let shade = 0.35 + 0.65 * max(dot(h.normal, light), 0.0);
    return vec4f(colour * shade, 1.0);
}
