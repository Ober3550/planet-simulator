// Shared declarations for the tectonic plate kernels. Append after icosphere.wgsl.
// Layouts must match `Params` and `PlateGpu` in src/sim/plates.zig.

struct PlateParams {
    plate_count: u32,
    seed: u32,
    layer: u32,           // display layer: 0 plates, 1 crust, 2 crust age, 3 speed
    flags: u32,           // display overlays: bit 0 boundaries, bit 1 velocity arrows
    warp: f32,            // domain-warp strength for the initial Voronoi partition
    warp_frequency: f32,
    continent_level: f32, // noise threshold above which crust starts continental
    t_anchor: f32,        // Myr since the keyframe was taken
    transform_ratio: f32, // |normal| < ratio·|v_rel| counts as a transform boundary
    boundary_width: f32,  // texels either side of a plate edge marked as boundary
    _pad0: f32,
    _pad1: f32,
}

struct Plate {
    omega: vec4f,  // xyz: angular velocity (rad/Myr), w: its magnitude
    centre: vec4f, // xyz: Voronoi seed, w: additive weight (larger = bigger plate)
    colour: vec4f, // rgb: display colour, a: buoyancy rank (higher stays on top)
}

@group(0) @binding(1) var<uniform> params: PlateParams;
@group(0) @binding(2) var<storage, read> plates: array<Plate>;

const no_plate = 0xffffffffu;

// Boundary codes, stored in the boundary field. Mirror `Boundary` in plates.zig.
const boundary_none = 0u;
const boundary_divergent = 1u;
const boundary_convergent = 2u;
const boundary_transform = 3u;

// Surface velocity of plate k at p (radians of arc per Myr), v = ω × p.
fn plate_velocity(k: u32, p: vec3f) -> vec3f {
    return cross(plates[k].omega.xyz, p);
}

// Rotates p about the unit `axis` by `angle` (Rodrigues).
fn rotate(p: vec3f, axis: vec3f, angle: f32) -> vec3f {
    let c = cos(angle);
    let s = sin(angle);
    return p * c + cross(axis, p) * s + axis * dot(axis, p) * (1.0 - c);
}

// Where the material of plate k that is now at p sat when the keyframe was taken.
fn plate_departure(k: u32, p: vec3f) -> vec3f {
    let w = plates[k].omega;
    if (w.w <= 0.0) {
        return p;
    }
    return normalize(rotate(p, w.xyz / w.w, -w.w * params.t_anchor));
}

// Classifies a boundary from the neighbour's velocity relative to this plate and
// the unit normal pointing from this plate towards the neighbour.
// Mirrors `classify` in plates.zig.
fn classify(v_rel: vec3f, normal: vec3f, transform_ratio: f32) -> u32 {
    let speed = length(v_rel);
    if (speed <= 1e-9) {
        return boundary_transform; // plates moving together: an inactive suture
    }
    let along = dot(v_rel, normal);
    if (abs(along) < transform_ratio * speed) {
        return boundary_transform;
    }
    if (along > 0.0) {
        return boundary_divergent;
    }
    return boundary_convergent;
}

// Index of the interior texel nearest a tile coordinate. Categorical fields
// (plate ids) must never be interpolated, so plate kernels sample this way.
fn nearest_index(tc: TileCoord) -> u32 {
    let n = grid_n();
    let xy = clamp(vec2i(floor(tc.st * f32(n))), vec2i(0), vec2i(n - 1));
    return field_index(tc.tile, xy);
}

fn texel_st(xy: vec2i) -> vec2f {
    return (vec2f(xy) + 0.5) / f32(grid_n());
}

// ── Seeded noise ────────────────────────────────────────────────────────────

fn hash_u32(x: u32) -> u32 {
    // PCG output permutation
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

fn hash3(i: vec3i, seed: u32) -> u32 {
    return hash_u32(bitcast<u32>(i.x) ^ hash_u32(bitcast<u32>(i.y) ^ hash_u32(bitcast<u32>(i.z) ^ hash_u32(seed))));
}

fn lattice_gradient(i: vec3i, seed: u32) -> vec3f {
    let h = hash3(i, seed);
    let v = vec3f(f32(h & 1023u), f32((h >> 10u) & 1023u), f32((h >> 20u) & 1023u)) / 511.5 - 1.0;
    return v;
}

// 3D gradient noise, roughly in [-1, 1].
fn gradient_noise(x: vec3f, seed: u32) -> f32 {
    let i = vec3i(floor(x));
    let f = x - floor(x);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var corners: array<f32, 8>;
    for (var c = 0; c < 8; c++) {
        let o = vec3i(c & 1, (c >> 1) & 1, (c >> 2) & 1);
        corners[c] = dot(lattice_gradient(i + o, seed), f - vec3f(o));
    }
    let x00 = mix(corners[0], corners[1], u.x);
    let x10 = mix(corners[2], corners[3], u.x);
    let x01 = mix(corners[4], corners[5], u.x);
    let x11 = mix(corners[6], corners[7], u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn fbm(x: vec3f, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = x;
    for (var o = 0u; o < 5u; o++) {
        sum += amp * gradient_noise(q, seed + o * 1013u);
        q = q * 2.03 + vec3f(1.7, 9.2, 4.1);
        amp *= 0.5;
    }
    return sum;
}
