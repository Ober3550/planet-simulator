// Topology interface, sphere implementation. Append after icosphere.wgsl and
// noise.wgsl. flat_topology.wgsl implements the same functions for the torus,
// so kernels written against `topo_*` run on either world.
//
// Points are unit vectors; one world unit is one planet radius. Rigid plate
// motion is rotation about an Euler pole: `motion` = (ω axis · rate, rate).

const topo_arrow_cells = 12.0; // velocity arrows per tile side
const topo_is_sphere = true;

fn topo_tile_count() -> u32 { return 10u; }

// Arc length of a tile side (an icosahedron edge), in world units.
fn topo_tile_extent() -> f32 { return 1.1071487; }

// Point for tile coordinates. Coordinates outside [0, 1]² extrapolate the
// tile's face (used for halos).
fn topo_forward(tile: u32, st: vec2f) -> vec3f { return ico_forward(tile, st); }
fn topo_inverse(p: vec3f) -> TileCoord { return ico_inverse(p); }

// `Frame` (p, tangent per unit s, tangent per unit t) is defined in icosphere.wgsl.
fn topo_frame(tile: u32, st: vec2f) -> Frame { return ico_frame(tile, st); }

fn topo_normal(p: vec3f) -> vec3f { return p; }

// Moves from p by the small tangent displacement d.
fn topo_step(p: vec3f, d: vec3f) -> vec3f { return normalize(p + d); }

// Displacement from a to b (for nearby points).
fn topo_delta(a: vec3f, b: vec3f) -> vec3f { return b - a; }

fn topo_rotate(p: vec3f, axis: vec3f, angle: f32) -> vec3f {
    let c = cos(angle);
    let s = sin(angle);
    return p * c + cross(axis, p) * s + axis * dot(axis, p) * (1.0 - c);
}

fn topo_rigid_velocity(motion: vec4f, p: vec3f) -> vec3f { return cross(motion.xyz, p); }

// Where material now at p was `t` ago under the rigid motion.
fn topo_rigid_departure(motion: vec4f, p: vec3f, t: f32) -> vec3f {
    if (motion.w <= 0.0) {
        return p;
    }
    return normalize(topo_rotate(p, motion.xyz / motion.w, -motion.w * t));
}

// Voronoi similarity: larger is closer. dot(a, b) = 1 - |a - b|²/2.
fn topo_similarity(a: vec3f, b: vec3f) -> f32 { return dot(a, b); }

// fBm at roughly `freq` features per planet radius.
fn topo_fbm(p: vec3f, freq: f32, seed: u32) -> f32 { return fbm(p * freq, seed, 0); }

// Displaces p by `w` (world units) and puts it back on the surface.
fn topo_warp(p: vec3f, w: vec3f) -> vec3f { return normalize(p + w); }
