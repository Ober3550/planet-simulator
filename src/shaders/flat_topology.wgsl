// Flat torus topology: a square world that wraps in x and y, stored as a
// T×T grid of square chunks (tiles) of n×n texels, each with a halo like the
// icosphere's tiles. Implements the same `topo_*` interface as
// sphere_topology.wgsl. Needs noise.wgsl.
//
// Points are (x, y, 0) with x, y in [0, 1): one world unit is the world's width.
// Rigid plate motion is translation: `motion` = (velocity.xy, 0, speed).
// Shape-related scales (Voronoi weights, warp, noise frequency) are converted so
// a torus of area 1 behaves like a sphere of area 4π.

struct Topology {
    grid: vec4u,   // n (texels per tile edge), halo, pitch = n + 2·halo, tile stride = pitch²
    chunks: vec4u, // tiles per side, 0, 0, 0
}

@group(0) @binding(0) var<uniform> topo: Topology;

struct TileCoord {
    tile: u32,
    st: vec2f,
}

const sphere_scale = 3.5449077; // sqrt(4π): torus lengths × this ≈ sphere lengths
const topo_arrow_cells = 10.0;
const topo_is_sphere = false;

fn grid_n() -> i32 { return i32(topo.grid.x); }
fn grid_halo() -> i32 { return i32(topo.grid.y); }

fn field_index(tile: u32, xy: vec2i) -> u32 {
    let h = grid_halo();
    return tile * topo.grid.w + u32(xy.y + h) * topo.grid.z + u32(xy.x + h);
}

fn tiles_per_side() -> u32 { return topo.chunks.x; }
fn topo_tile_count() -> u32 { return topo.chunks.x * topo.chunks.x; }
fn topo_tile_extent() -> f32 { return 1.0 / f32(topo.chunks.x); }

fn wrap_point(p: vec3f) -> vec3f {
    return vec3f(p.xy - floor(p.xy), 0.0);
}

// Coordinates outside [0, 1]² continue into the neighbouring tile (wrapping).
fn topo_forward(tile: u32, st: vec2f) -> vec3f {
    let t = tiles_per_side();
    let origin = vec2f(f32(tile % t), f32(tile / t));
    return wrap_point(vec3f((origin + st) / f32(t), 0.0));
}

fn topo_inverse(p: vec3f) -> TileCoord {
    let t = tiles_per_side();
    let q = wrap_point(p).xy * f32(t);
    let cell = min(vec2u(floor(q)), vec2u(t - 1u));
    return TileCoord(cell.y * t + cell.x, q - vec2f(cell));
}

struct Frame {
    p: vec3f,
    e_s: vec3f,
    e_t: vec3f,
}

fn topo_frame(tile: u32, st: vec2f) -> Frame {
    let e = topo_tile_extent();
    return Frame(topo_forward(tile, st), vec3f(e, 0.0, 0.0), vec3f(0.0, e, 0.0));
}

fn topo_normal(p: vec3f) -> vec3f { return vec3f(0.0, 0.0, 1.0); }

fn topo_step(p: vec3f, d: vec3f) -> vec3f { return wrap_point(p + d); }

// Shortest displacement from a to b on the torus.
fn topo_delta(a: vec3f, b: vec3f) -> vec3f {
    let d = b.xy - a.xy;
    return vec3f(d - round(d), 0.0);
}

fn topo_rigid_velocity(motion: vec4f, p: vec3f) -> vec3f { return vec3f(motion.xy, 0.0); }

fn topo_rigid_departure(motion: vec4f, p: vec3f, t: f32) -> vec3f {
    return wrap_point(p - vec3f(motion.xy, 0.0) * t);
}

// Matches the sphere's dot(a, b) = 1 - |a - b|²/2, with distances scaled up to
// sphere size.
fn topo_similarity(a: vec3f, b: vec3f) -> f32 {
    let d = topo_delta(a, b) * sphere_scale;
    return 1.0 - 0.5 * dot(d, d);
}

// Periodic fBm. `freq` is per sphere radius, as on the sphere; the lattice
// period is rounded to whole cells across the world so it wraps.
fn topo_fbm(p: vec3f, freq: f32, seed: u32) -> f32 {
    let period = max(1, i32(round(freq * sphere_scale)));
    return fbm(vec3f(wrap_point(p).xy * f32(period), 0.5), seed, period);
}

fn topo_warp(p: vec3f, w: vec3f) -> vec3f { return wrap_point(p + vec3f(w.xy / sphere_scale, 0.0)); }
