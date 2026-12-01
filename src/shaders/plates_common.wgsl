// Shared declarations for the tectonic plate kernels. Topology-independent:
// append after a topology (sphere_topology.wgsl or flat_topology.wgsl) and
// noise.wgsl. Layouts must match `Params` and `PlateGpu` in src/sim/plates.zig.

struct PlateParams {
    plate_count: u32,
    seed: u32,
    layer: u32,           // display layer: 0 plates, 1 crust, 2 crust age, 3 speed, 4 height
    flags: u32,           // display: bit 0 boundaries, bit 1 velocity arrows, bit 2 height land only, bits 3–4 grey scale
    warp: f32,            // domain-warp strength for the initial Voronoi partition
    warp_frequency: f32,
    continent_level: f32, // noise threshold above which crust starts continental
    t_anchor: f32,        // Myr since the keyframe was taken
    transform_ratio: f32, // |normal| < ratio·|v_rel| counts as a transform boundary
    boundary_width: f32,  // texels either side of a plate edge marked as boundary
    km_per_unit: f32,     // world unit in km (planet radius, or torus width)
    reach_radius: f32,    // world units a plate can move between keyframes (+ margin)
    collision: f32,       // fraction of a subducting continent's crust added to the overriding plate
    arc: f32,             // fraction of a subducting ocean's crust added as arc volcanism
    relax: f32,           // thickness relaxation rate per pass (plates_relax.wgsl)
    grey_range: f32,      // height layer: metres mapped to full white
    max_thickness: f32,   // km; crust thicker than this spreads out instead
    grey_knee: f32,       // stretched grey scale: metres of near-linear range
    km_per_radian: f32,   // km per radian of sqrt(2 (1 − topo_similarity)): radius, or torus width / sqrt(4π)
    continent_focus: f32, // continent noise bias at a continental plate's edge
}

// Crust attributes, per texel: x continental (0/1), y age (Myr),
// z thickness (km), w terrain offset (m; erosion, written by the terrain
// kernels). Elevation follows from them (relief.wgsl).

// Plate culling works on blocks of block_texels² texels (see plates_reach.wgsl).
const block_texels = 16;

fn blocks_per_side() -> u32 { return topo.grid.x / u32(block_texels); }

fn block_index(tile: u32, xy: vec2i) -> u32 {
    let nb = blocks_per_side();
    let b = vec2u(clamp(xy / block_texels, vec2i(0), vec2i(i32(nb) - 1)));
    return (tile * nb + b.y) * nb + b.x;
}

struct Plate {
    motion: vec4f, // rigid motion (see topo_rigid_velocity); w: speed in world units/Myr
    centre: vec4f, // xyz: Voronoi seed, w: additive weight (larger = bigger plate)
    colour: vec4f, // rgb: display colour, a: buoyancy rank (higher stays on top)
    continent: vec4f, // w > 0: xyz continent centre, w falloff scale; w < 0: oceanic plate; 0: no bias
}

@group(0) @binding(1) var<uniform> params: PlateParams;
@group(0) @binding(2) var<storage, read> plates: array<Plate>;

const no_plate = 0xffffffffu;

// Boundary codes, stored in the boundary field. Mirror `Boundary` in plates.zig.
const boundary_none = 0u;
const boundary_divergent = 1u;
const boundary_convergent = 2u;
const boundary_transform = 3u;

// Surface velocity of plate k at p (world units per Myr).
fn plate_velocity(k: u32, p: vec3f) -> vec3f {
    return topo_rigid_velocity(plates[k].motion, p);
}

// Where the material of plate k that is now at p sat when the keyframe was taken.
fn plate_departure(k: u32, p: vec3f) -> vec3f {
    return topo_rigid_departure(plates[k].motion, p, params.t_anchor);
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

// Noise that decides where the starting crust is continental: above
// `continent_level` (solved for the configured continental fraction from a
// histogram of this noise, plates_continent_hist.wgsl).
fn continent_noise(p: vec3f) -> f32 {
    return topo_fbm(p, 1.8, params.seed ^ 0xc0ffee11u);
}

// Continent noise on plate k, biased by where the plate's continent sits
// (Plates.placeContinents): falling from 0 at the continent's centre to
// −continent_focus at the plate's edge, and −oceanic_plate_bias on oceanic
// plates, which leaves them only rare microcontinents. The threshold is solved
// over this value.
const oceanic_plate_bias = 0.6;

fn continent_value(p: vec3f, k: u32) -> f32 {
    let c = plates[k].continent;
    var bias = 0.0;
    if (c.w > 0.0) {
        bias = -params.continent_focus * (1.0 - topo_similarity(p, c.xyz)) / c.w;
    } else if (c.w < 0.0) {
        bias = -oceanic_plate_bias;
    }
    return continent_noise(p) + bias;
}

// Histogram bin of continent noise over [−1, 1] (hist_bins bins).
fn continent_bin(v: f32) -> u32 {
    return u32(clamp((v + 1.0) * 0.5 * f32(hist_bins), 0.0, f32(hist_bins) - 0.5));
}

fn texel_st(xy: vec2i) -> vec2f {
    return (vec2f(xy) + 0.5) / f32(grid_n());
}
