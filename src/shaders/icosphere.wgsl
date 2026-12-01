// Icosphere topology on the GPU. Mirrors src/topology/icosphere.zig.
//
// Prepended to every shader that works on icosphere fields. It binds only the
// topology (binding 0). Shaders that sample a scalar `field` with the helpers in
// field_sampling.wgsl must declare `field` themselves.

struct Face {
    plane: vec4f, // normal.xyz, offset
    ms: vec4f,    // s = dot(q, ms.xyz) + ms.w
    mt: vec4f,    // t = dot(q, mt.xyz) + mt.w
    info: vec4u,  // tile, triangle
}

struct Topology {
    corners: array<vec4f, 40>, // tile * 4 + (c00, c10, c01, c11)
    faces: array<Face, 20>,
    grid: vec4u,               // n, halo, pitch, tile stride
}

@group(0) @binding(0) var<uniform> topo: Topology;

struct TileCoord {
    tile: u32,
    st: vec2f,
}

// Point on the flat icosahedron surface. Extrapolates outside [0,1]² (halos).
fn ico_planar(tile: u32, st: vec2f) -> vec3f {
    let c00 = topo.corners[tile * 4u + 0u].xyz;
    let c10 = topo.corners[tile * 4u + 1u].xyz;
    let c01 = topo.corners[tile * 4u + 2u].xyz;
    let c11 = topo.corners[tile * 4u + 3u].xyz;
    if (st.x + st.y <= 1.0) {
        return c00 + st.x * (c10 - c00) + st.y * (c01 - c00);
    }
    return c11 + (1.0 - st.y) * (c10 - c11) + (1.0 - st.x) * (c01 - c11);
}

fn ico_forward(tile: u32, st: vec2f) -> vec3f {
    return normalize(ico_planar(tile, st));
}

fn ico_face_of(p: vec3f) -> u32 {
    var best = 0u;
    var best_d = -2.0;
    for (var f = 0u; f < 20u; f++) {
        let d = dot(p, topo.faces[f].plane.xyz);
        if (d > best_d) {
            best_d = d;
            best = f;
        }
    }
    return best;
}

// Same result as ico_face_of, testing 4 candidates instead of 20 (about twice
// as fast for the plate kernels). Every face spans 72° of longitude: northern
// tile a = floor(lon / 72°) holds the faces at this longitude in the north,
// southern tile b = floor(lon / 72° − ½) in the south. Mirrors `faceOf` in
// icosphere.zig, which tests it against the full search.
fn ico_face_of_fast(p: vec3f) -> u32 {
    let u = atan2(p.y, p.x) * (5.0 / 6.2831853);
    // Within a hair of a sector edge, rounding can pick the neighbouring
    // sector: use the full search there.
    let eps = 1e-4;
    let fa = fract(u);
    let fb = fract(u - 0.5);
    if (min(fa, 1.0 - fa) < eps || min(fb, 1.0 - fb) < eps) {
        return ico_face_of(p);
    }
    let a = u32(i32(floor(u)) + 5) % 5u;
    let b = u32(i32(floor(u - 0.5)) + 5) % 5u;
    let cands = vec4u(2u * a, 2u * a + 1u, 10u + 2u * b, 11u + 2u * b);
    var best = cands.x;
    var best_d = dot(p, topo.faces[cands.x].plane.xyz);
    for (var i = 1; i < 4; i++) {
        let d = dot(p, topo.faces[cands[i]].plane.xyz);
        if (d > best_d) {
            best_d = d;
            best = cands[i];
        }
    }
    return best;
}

fn ico_inverse(p: vec3f) -> TileCoord {
    let face = topo.faces[ico_face_of_fast(p)];
    let q = p * (face.plane.w / dot(p, face.plane.xyz));
    return TileCoord(face.info.x, vec2f(dot(q, face.ms.xyz) + face.ms.w, dot(q, face.mt.xyz) + face.mt.w));
}

// Tangent directions (per unit of s and t) at a point. See `Frame` in icosphere.zig.
struct Frame {
    p: vec3f,
    e_s: vec3f,
    e_t: vec3f,
}

fn ico_frame(tile: u32, st: vec2f) -> Frame {
    let c00 = topo.corners[tile * 4u + 0u].xyz;
    let c10 = topo.corners[tile * 4u + 1u].xyz;
    let c01 = topo.corners[tile * 4u + 2u].xyz;
    let c11 = topo.corners[tile * 4u + 3u].xyz;
    let q = ico_planar(tile, st);
    let len = length(q);
    let p = q / len;
    var dq_ds = c10 - c00;
    var dq_dt = c01 - c00;
    if (st.x + st.y > 1.0) {
        dq_ds = c11 - c01;
        dq_dt = c11 - c10;
    }
    return Frame(p, (dq_ds - p * dot(p, dq_ds)) / len, (dq_dt - p * dot(p, dq_dt)) / len);
}

// ── Field storage: tiles of n×n texels, each padded by `halo` on every side ──

fn grid_n() -> i32 { return i32(topo.grid.x); }
fn grid_halo() -> i32 { return i32(topo.grid.y); }

fn field_index(tile: u32, xy: vec2i) -> u32 {
    let h = grid_halo();
    return tile * topo.grid.w + u32(xy.y + h) * topo.grid.z + u32(xy.x + h);
}
