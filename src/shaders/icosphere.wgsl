// Icosphere topology on the GPU. Mirrors src/topology/icosphere.zig.
//
// Prepended to every shader that works on icosphere fields. Consumers must
// declare `field` (an array<f32> holding all tiles, with halos) at binding 1.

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

fn ico_inverse(p: vec3f) -> TileCoord {
    let face = topo.faces[ico_face_of(p)];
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

// Loads a texel, clamping into [lo, hi] (inclusive, in interior texel coordinates).
fn field_load(tile: u32, xy: vec2i, lo: i32, hi: i32) -> f32 {
    return field[field_index(tile, clamp(xy, vec2i(lo), vec2i(hi)))];
}

// Bilinear sample. With `use_halo` false it only reads interior texels, which is
// what the halo fill itself must do.
fn field_bilinear(tc: TileCoord, use_halo: bool) -> f32 {
    let n = grid_n();
    var lo = 0;
    var hi = n - 1;
    if (use_halo) {
        lo = -grid_halo();
        hi = n - 1 + grid_halo();
    }
    let x = tc.st * f32(n) - 0.5;
    let base = vec2i(floor(x));
    let f = x - floor(x);
    let a = field_load(tc.tile, base, lo, hi);
    let b = field_load(tc.tile, base + vec2i(1, 0), lo, hi);
    let c = field_load(tc.tile, base + vec2i(0, 1), lo, hi);
    let d = field_load(tc.tile, base + vec2i(1, 1), lo, hi);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn catmull_rom_weights(f: f32) -> vec4f {
    let f2 = f * f;
    let f3 = f2 * f;
    return vec4f(
        -0.5 * f3 + f2 - 0.5 * f,
        1.5 * f3 - 2.5 * f2 + 1.0,
        -1.5 * f3 + 2.0 * f2 + 0.5 * f,
        0.5 * f3 - 0.5 * f2,
    );
}

// Bicubic (Catmull-Rom) sample over a 4×4 footprint, clamped to the range of the
// central 2×2 texels so it cannot overshoot. Needs a halo of at least 2.
fn field_bicubic(tc: TileCoord) -> f32 {
    let n = grid_n();
    let lo = -grid_halo();
    let hi = n - 1 + grid_halo();
    let x = tc.st * f32(n) - 0.5;
    let base = vec2i(floor(x));
    let f = x - floor(x);
    let wx = catmull_rom_weights(f.x);
    let wy = catmull_rom_weights(f.y);
    var sum = 0.0;
    var vmin = 1e30;
    var vmax = -1e30;
    for (var j = 0; j < 4; j++) {
        var row = 0.0;
        for (var i = 0; i < 4; i++) {
            let v = field_load(tc.tile, base + vec2i(i - 1, j - 1), lo, hi);
            row += wx[i] * v;
            if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                vmin = min(vmin, v);
                vmax = max(vmax, v);
            }
        }
        sum += wy[j] * row;
    }
    return clamp(sum, vmin, vmax);
}
