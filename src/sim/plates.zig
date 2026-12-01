//! Milestone 1: Voronoi tectonic plates, on the icosphere or the flat torus.
//!
//! A run is fully determined by its `Config` (seed, plate count, shape and
//! motion parameters, Myr per iteration) and the number of iterations run:
//! the same seed and iteration count always give the same world.
//!
//! - **Generation.** The seed drives plate centres, sizes, Euler poles, speeds
//!   and colours (here, on the CPU) and the noise used for domain warping and
//!   continents (on the GPU, via `Params.seed`). Plates are an additively
//!   weighted Voronoi partition of the domain-warped world, which gives a mix
//!   of large and small plates with natural outlines.
//! - **Motion.** Plates move rigidly: on the sphere each rotates about its
//!   Euler pole (`v = ω × p`); on the torus each drifts in a straight line.
//!   The state at the last *keyframe* is kept, and each iteration moves every
//!   plate exactly from that keyframe (see plates_move.wgsl). Renewing the
//!   keyframe re-samples plate ids to the nearest texel, which rounds each
//!   plate's motion by up to half a texel. Keyframes are therefore renewed only
//!   once the *slowest* plate has moved `anchor_texels`, keeping that rounding
//!   to a few percent of the motion.
//! - **Boundaries** are classified per texel as divergent, convergent or
//!   transform from the relative velocity of the two plates.
//!
//! The kernels only use the `topo_*` interface (sphere_topology.wgsl,
//! flat_topology.wgsl), so the same physics runs on both worlds.

const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const Gpu = gpu_mod.Gpu;
const icosphere = @import("../topology/icosphere.zig");
const flat = @import("../topology/flat.zig");
const grid_mod = @import("../topology/grid.zig");
pub const Grid = grid_mod.Grid;
pub const Kind = grid_mod.Kind;

pub const max_plates = 64;
pub const halo = 2;

/// The slowest plate moves this many texels between keyframes.
const anchor_texels = 6.0;
/// Kilometres per degree of arc on an Earth-sized planet: plate speeds are
/// drawn in degrees/Myr at Earth's radius, then converted to each world.
const km_per_degree = 6371.0 * std.math.pi / 180.0;

/// The topology implementation plus the shared noise and relief functions:
/// the start of every simulation kernel's source.
pub fn topologyPrelude(comptime kind: Kind) []const u8 {
    const topology = switch (kind) {
        .sphere => @embedFile("../shaders/icosphere.wgsl") ++ @embedFile("../shaders/sphere_topology.wgsl"),
        .torus => @embedFile("../shaders/flat_topology.wgsl"),
    };
    return topology ++ @embedFile("../shaders/noise.wgsl") ++ @embedFile("../shaders/relief.wgsl");
}

fn shaderPrelude(comptime kind: Kind) []const u8 {
    return topologyPrelude(kind) ++ @embedFile("../shaders/plates_common.wgsl");
}

fn shader(kind: Kind, comptime file: []const u8) []const u8 {
    return switch (kind) {
        inline else => |k| comptime shaderPrelude(k) ++ @embedFile("../shaders/" ++ file),
    };
}

pub const Config = struct {
    seed: u32 = 1,
    /// Sphere radius, in km. Sets plate angular speeds and the speed display.
    radius_km: f32 = 6371,
    /// Torus side length, in km. 22 585 km gives Earth's surface area.
    width_km: f32 = 20000,
    plate_count: u32 = 14,
    /// Domain-warp strength and frequency for plate outlines.
    warp: f32 = 0.3,
    warp_frequency: f32 = 1.6,
    /// Share of the surface that starts as continental crust. Earth's is
    /// ~0.4 (including shelves); about a quarter of it ends up below sea level.
    continental_fraction: f32 = 0.4,
    /// Plate speeds are drawn from [0.15, 1.0] deg/Myr at Earth's radius
    /// (1.7 to 11 cm/yr), times this.
    speed_scale: f32 = 1.0,
    /// How much plate speed follows plate type (0..1): mostly oceanic plates,
    /// pulled by their subducting slabs, move 5–10 cm/yr, mostly continental
    /// ones 1–3 cm/yr (Forsyth & Uyeda 1975). 0 keeps the type-blind speeds.
    slab_pull: f32 = 1.0,
    /// Share of the surface on oceanic plates, which start with no continent
    /// (only rare microcontinents). Earth: ~0.35 (Pacific, Nazca, Cocos,
    /// Philippine Sea, Juan de Fuca and smaller). 0: continents ignore plates.
    oceanic_plates: f32 = 0.35,
    /// How strongly a continental plate's continent gathers around its
    /// centre: the continent noise is lowered by this at the plate's edge (0
    /// at the continent's centre). The noise spans about ±0.5; at 0.2 and
    /// above continents become round and smooth-coasted. (Oceanic plates are
    /// lowered by a fixed 0.6, which clears them; see plates_common.wgsl.)
    continent_focus: f32 = 0.1,
    /// Simulated time per iteration.
    myr_per_iteration: f32 = 0.5,
    /// Crust thickening where plates converge (see plates_move.wgsl): the
    /// share of a subducting continent's / ocean's crust added to the
    /// overriding plate, per keyframe.
    collision: f32 = 1.0,
    arc: f32 = 0.15,
    /// Crust thicker than this (km) is capped; about Tibet's. Between
    /// keyframes a collision stacks a whole interval's convergence into one
    /// band, which relaxation (only at keyframes) cannot spread in time;
    /// without the cap, belts reach 90 km and 7–9 km elevations.
    max_thickness: f32 = 70,
    /// Share of the excess thickness difference moved per relaxation pass
    /// (plates_relax.wgsl); stable below 0.25.
    relax: f32 = 0.2,
    /// Collapse diffusivity (km²/Myr): relaxation passes per keyframe follow
    /// from it, the time since the last keyframe and the texel size, so
    /// spreading depends on neither the keyframe interval nor the
    /// resolution. 1550 is 10 passes per Myr on the default sphere (28 km
    /// texels); the 8 passes per keyframe used before T1 were ~200.
    collapse_km2_per_myr: f32 = 1550,
};

pub const Layer = enum(u32) { plates = 0, crust = 1, age = 2, speed = 3, height = 4 };

pub const Boundary = enum(u32) { none = 0, divergent = 1, convergent = 2, transform = 3 };

/// Must match `Plate` in plates_common.wgsl.
pub const PlateGpu = extern struct {
    /// Rigid motion. Sphere: xyz angular velocity (rad/Myr). Torus: xy drift
    /// velocity (widths/Myr). w: the speed, in world units per Myr.
    motion: [4]f32,
    /// xyz: Voronoi seed (unit sphere, or (x, y, 0) on the torus), w: additive weight.
    centre: [4]f32,
    /// rgb: display colour, a: buoyancy rank in [0, 1). Where two plates overlap
    /// on crust of the same type, the less buoyant one subducts.
    colour: [4]f32,
    /// Where the plate's continent sits (see `placeContinents`). w > 0: a
    /// continental plate; xyz is its continent's centre and w the falloff
    /// scale (1 − similarity at the plate's edge). w < 0: an oceanic plate.
    /// w = 0: no bias (continents from global noise alone).
    continent: [4]f32 = @splat(0),
};

/// Must match `PlateParams` in plates_common.wgsl.
pub const Params = extern struct {
    plate_count: u32,
    seed: u32,
    layer: u32 = 0,
    flags: u32 = 0,
    warp: f32,
    warp_frequency: f32,
    continent_level: f32,
    t_anchor: f32 = 0,
    transform_ratio: f32 = 0.5,
    boundary_width: f32 = 1.5,
    km_per_unit: f32 = 6371,
    reach_radius: f32 = 0,
    collision: f32 = 0,
    arc: f32 = 0,
    relax: f32 = 0,
    grey_range: f32 = 6000,
    max_thickness: f32 = 70,
    grey_knee: f32 = 300,
    /// km per radian of sqrt(2 (1 − similarity)): the sphere's radius, or
    /// the torus' width / sqrt(4π). Converts similarity to distance.
    km_per_radian: f32 = 6371,
    continent_focus: f32 = 0.1,
};

comptime {
    std.debug.assert(@sizeOf(Params) == 80);
}

/// Bounds on thickness-relaxation passes per keyframe.
const min_relax_passes = 2;
const max_relax_passes = 256;

/// Culling block size (texels per side); tile sizes must be multiples of it.
const block_texels = 16;

pub const flag_boundaries: u32 = 1;
pub const flag_arrows: u32 = 2;
pub const flag_land_only: u32 = 4;
const grey_mode_shift = 3;

/// Heightmap grey scale; mirrors the grey_* constants in relief.wgsl.
pub const GreyMode = enum(u32) { linear = 0, stretched = 1, equalised = 2 };
/// Height histogram bins for the equalised grey scale (relief.wgsl).
pub const hist_bins = 2048;

/// Display options; they never affect the simulation.
pub const DisplayOptions = struct {
    layer: Layer = .plates,
    boundaries: bool = true,
    arrows: bool = true,
    /// Height layer: metres shown as full white, and whether the sea is all
    /// black (land-only grey scale) or part of the ramp.
    grey_range: f32 = 6000,
    land_only: bool = false,
    grey_mode: GreyMode = .stretched,
    /// Stretched scale: metres around sea level kept near-linear.
    grey_knee: f32 = 300,
    /// Height layer with the terrain sim on: rivers and lakes in blue.
    rivers: bool = true,
};

// ── Generation (CPU, deterministic) ─────────────────────────────────────────

const V3 = @Vector(3, f64);

fn randomSphere(r: std.Random) V3 {
    // Uniform on the sphere: z uniform in [-1, 1], longitude uniform.
    const z = r.float(f64) * 2 - 1;
    const lon = r.float(f64) * 2 * std.math.pi;
    const rxy = @sqrt(@max(0, 1 - z * z));
    return .{ rxy * @cos(lon), rxy * @sin(lon), z };
}

fn hsv(h: f64, s: f64, v: f64) [3]f32 {
    const i = @floor(h * 6);
    const f = h * 6 - i;
    const p = v * (1 - s);
    const q = v * (1 - f * s);
    const t = v * (1 - (1 - f) * s);
    const rgb: [3]f64 = switch (@as(u32, @intFromFloat(i)) % 6) {
        0 => .{ v, t, p },
        1 => .{ q, v, p },
        2 => .{ p, v, t },
        3 => .{ p, q, v },
        4 => .{ t, p, v },
        else => .{ v, p, q },
    };
    return .{ @floatCast(rgb[0]), @floatCast(rgb[1]), @floatCast(rgb[2]) };
}

fn randomPoint(kind: Kind, r: std.Random) V3 {
    return switch (kind) {
        .sphere => randomSphere(r),
        .torus => .{ r.float(f64), r.float(f64), 0 },
    };
}

/// 0 for coincident points, growing with distance (sphere-scaled on the torus).
fn separation(kind: Kind, a: V3, b: V3) f64 {
    return switch (kind) {
        .sphere => 1 - @reduce(.Add, a * b),
        .torus => 1 - flat.similarity(a, b),
    };
}

/// World size in km per world unit: the sphere's radius or the torus' width.
pub fn kmPerUnit(kind: Kind, cfg: Config) f64 {
    return switch (kind) {
        .sphere => cfg.radius_km,
        .torus => cfg.width_km,
    };
}

/// The plate table for a config. Only the first `cfg.plate_count` entries are used.
pub fn generatePlates(kind: Kind, cfg: Config) [max_plates]PlateGpu {
    var prng = std.Random.DefaultPrng.init(cfg.seed);
    const r = prng.random();
    var out = std.mem.zeroes([max_plates]PlateGpu);
    const hue0 = r.float(f64);
    const count = @min(cfg.plate_count, max_plates);
    for (out[0..count], 0..) |*plate, k| {
        // Best of a few candidates: keeps seeds from clumping while staying random.
        var centre = randomPoint(kind, r);
        var best_gap: f64 = -1;
        for (0..3) |_| {
            const cand = randomPoint(kind, r);
            var gap: f64 = 2;
            for (out[0..k]) |prev| gap = @min(gap, separation(kind, cand, .{ prev.centre[0], prev.centre[1], prev.centre[2] }));
            if (gap > best_gap) {
                best_gap = gap;
                centre = cand;
            }
        }
        const weight = 0.2 * r.float(f64) * r.float(f64); // mostly small, a few large plates

        // Speed in km/Myr, then in world units/Myr.
        const direction = randomSphere(r);
        const km_per_myr = (0.15 + 0.85 * r.float(f64)) * cfg.speed_scale * km_per_degree;
        const speed = km_per_myr / kmPerUnit(kind, cfg);
        const motion: [4]f64 = switch (kind) {
            // Euler pole: angular speed = surface speed at the equator / radius.
            .sphere => .{ direction[0] * speed, direction[1] * speed, direction[2] * speed, speed },
            // Drift: a random heading in the plane.
            .torus => blk: {
                const heading = std.math.atan2(direction[1], direction[0]);
                break :blk .{ @cos(heading) * speed, @sin(heading) * speed, 0, speed };
            },
        };

        const buoyancy = r.float(f64);
        const colour = hsv(@mod(hue0 + @as(f64, @floatFromInt(k)) * 0.618033988749895, 1.0), 0.55, 0.85);
        plate.* = .{
            .motion = .{ @floatCast(motion[0]), @floatCast(motion[1]), @floatCast(motion[2]), @floatCast(motion[3]) },
            .centre = .{ @floatCast(centre[0]), @floatCast(centre[1]), @floatCast(centre[2]), @floatCast(weight) },
            .colour = .{ colour[0], colour[1], colour[2], @floatCast(buoyancy) },
        };
    }
    return out;
}

/// Chooses the oceanic plates and places each continental plate's continent,
/// from the plates' surface fractions `area`. The largest plate is oceanic
/// (a Pacific); further plates, in a seeded random order, are added until
/// oceanic plates cover `cfg.oceanic_plates` of the surface, keeping enough
/// room on continental plates for `cfg.continental_fraction`. Each
/// continent is centred off its plate's seed by 20–50% of the plate's
/// radius, so its margin meets the plate's edge on one side (an active
/// margin) and lies inside the plate on the other (a passive one).
pub fn placeContinents(kind: Kind, cfg: Config, table: *[max_plates]PlateGpu, area: *const [max_plates]f64) void {
    const count = @min(cfg.plate_count, max_plates);
    for (table) |*p| p.continent = @splat(0);
    if (cfg.oceanic_plates <= 0 or count < 2) return;
    var prng = std.Random.DefaultPrng.init(cfg.seed ^ 0x0cea_17c5);
    const r = prng.random();

    var order: [max_plates]usize = undefined;
    for (order[0..count], 0..) |*o, k| o.* = k;
    r.shuffle(usize, order[0..count]);
    var largest: usize = 0;
    for (order[0..count], 0..) |k, i| {
        if (area[k] > area[order[largest]]) largest = i;
    }
    std.mem.swap(usize, &order[0], &order[largest]);

    var oceanic: [max_plates]bool = @splat(false);
    var total: f64 = 0;
    // Continental plates need room for the continents, which fill at most
    // ~85% of them.
    const room = @as(f64, cfg.continental_fraction) / 0.85;
    for (order[0..count]) |k| {
        if (total >= cfg.oceanic_plates) break;
        if (1 - total - area[k] < room) continue;
        oceanic[k] = true;
        total += area[k];
    }

    for (table[0..count], 0..) |*p, k| {
        if (oceanic[k]) {
            p.continent = .{ 0, 0, 0, -1 };
            continue;
        }
        const f = std.math.clamp(area[k], 1e-4, 0.5);
        // The plate's radius in radians as if it were a disc (on the torus,
        // in sphere-equivalent units), and 1 − similarity at that radius.
        const radius = switch (kind) {
            .sphere => std.math.acos(1 - 2 * f),
            .torus => 2 * @sqrt(f),
        };
        const shift = radius * (0.2 + 0.3 * r.float(f64));
        const seed_point: V3 = .{ p.centre[0], p.centre[1], p.centre[2] };
        const cc: V3 = switch (kind) {
            .sphere => blk: {
                const v = randomSphere(r);
                var t = v - seed_point * @as(V3, @splat(@reduce(.Add, v * seed_point)));
                t /= @as(V3, @splat(@sqrt(@reduce(.Add, t * t))));
                break :blk seed_point * @as(V3, @splat(@cos(shift))) + t * @as(V3, @splat(@sin(shift)));
            },
            .torus => blk: {
                const heading = 2 * std.math.pi * r.float(f64);
                const units = shift / flat.sphere_scale;
                break :blk .{ @mod(seed_point[0] + @cos(heading) * units, 1), @mod(seed_point[1] + @sin(heading) * units, 1), 0 };
            },
        };
        p.continent = .{ @floatCast(cc[0]), @floatCast(cc[1]), @floatCast(cc[2]), @floatCast(2 * f) };
    }
}

/// Rescales each plate's speed (keeping its direction) towards a speed set by
/// its continental share: 5–10 cm/yr for an oceanic plate, 1–3 cm/yr for a
/// continental one, by `cfg.slab_pull` (0 keeps the generated speed). The
/// change is sharp, as on Earth, where plates with any large continent
/// (Eurasia, the Americas, Africa: 30–60% continental) move 1–3 cm/yr and
/// only nearly all-oceanic ones are fast (Forsyth & Uyeda 1975): a smoothstep
/// from 10% to 35% continental. Where a plate falls in its range comes from where its
/// generated speed fell in [0.15, 1.0] deg/Myr, so the PRNG sequence and
/// everything else generated stay the same.
pub fn applyPlateTypeSpeeds(kind: Kind, cfg: Config, table: *[max_plates]PlateGpu, share: *const [max_plates]f32) void {
    const unit_km = kmPerUnit(kind, cfg);
    const scale = cfg.speed_scale * km_per_degree; // km/Myr per deg/Myr
    for (table[0..@min(cfg.plate_count, max_plates)], share[0..@min(cfg.plate_count, max_plates)]) |*plate, s| {
        const old = @as(f64, plate.motion[3]) * unit_km; // km/Myr
        if (old <= 0) continue;
        const u = std.math.clamp((old / scale - 0.15) / 0.85, 0, 1);
        const x = std.math.clamp((@as(f64, s) - 0.1) / 0.25, 0, 1);
        const cm_per_yr = std.math.lerp(5 + 5 * u, 1 + 2 * u, x * x * (3 - 2 * x));
        const typed = cm_per_yr * 10 * cfg.speed_scale; // 1 cm/yr = 10 km/Myr
        const new = std.math.lerp(old, typed, @as(f64, std.math.clamp(cfg.slab_pull, 0, 1)));
        const f: f32 = @floatCast(new / old);
        for (&plate.motion) |*m| m.* *= f;
    }
}

/// Keyframe interval in Myr: the time for the slowest moving plate to move
/// `anchor_texels` on `grid`.
pub fn anchorInterval(plates: []const PlateGpu, grid: Grid) f64 {
    var min_speed: f64 = std.math.inf(f64);
    for (plates) |p| {
        if (p.motion[3] > 0) min_speed = @min(min_speed, p.motion[3]);
    }
    return anchor_texels * grid.texelUnits() / min_speed;
}

/// CPU reference for `classify` in plates_common.wgsl.
pub fn classify(v_rel: V3, normal: V3, transform_ratio: f64) Boundary {
    const speed = @sqrt(@reduce(.Add, v_rel * v_rel));
    if (speed <= 1e-9) return .transform;
    const along = @reduce(.Add, v_rel * normal);
    if (@abs(along) < transform_ratio * speed) return .transform;
    return if (along > 0) .divergent else .convergent;
}

// ── GPU state ───────────────────────────────────────────────────────────────

pub const Plates = struct {
    grid: Grid,
    config: Config,
    params: Params,
    plate_table: [max_plates]PlateGpu,

    topology: c.WGPUBuffer,
    params_buffer: c.WGPUBuffer,
    plates_buffer: c.WGPUBuffer,
    key_plate: c.WGPUBuffer,
    key_crust: c.WGPUBuffer,
    cur_plate: c.WGPUBuffer,
    cur_crust: c.WGPUBuffer,
    /// Sediment thickness (m) per texel, carried with the plates like the
    /// crust: keyframe and current state (see relief.wgsl, "Sediment").
    key_sediment: c.WGPUBuffer,
    cur_sediment: c.WGPUBuffer,
    boundary: c.WGPUBuffer,
    /// Per culling block: plates owning keyframe texels in it, and plates that
    /// can reach it before the next keyframe (64-bit masks).
    presence: c.WGPUBuffer,
    reach: c.WGPUBuffer,
    /// Packed RGBA8 per texel (halos included), drawn by the views.
    display: c.WGPUBuffer,
    /// Height histogram and its CDF, for the equalised grey scale. The
    /// terrain fills the histogram with its own kernel and shares the CDF.
    hist: c.WGPUBuffer,
    cdf: c.WGPUBuffer,
    hist_pipeline: c.WGPUComputePipeline,
    cdf_pipeline: c.WGPUComputePipeline,
    continent_hist_pipeline: c.WGPUComputePipeline,
    continent_hist_group: c.WGPUBindGroup,
    /// Per-plate texel and continental-texel counts (into `hist`).
    count_pipeline: c.WGPUComputePipeline,
    count_group: c.WGPUBindGroup,
    /// Each plate's continental fraction at generation (for display and tests).
    continental_share: [max_plates]f32 = @splat(0),
    hist_group: c.WGPUBindGroup,
    cdf_group: c.WGPUBindGroup,

    init_pipeline: c.WGPUComputePipeline,
    move_pipeline: c.WGPUComputePipeline,
    boundary_pipeline: c.WGPUComputePipeline,
    display_pipeline: c.WGPUComputePipeline,
    fill_pipeline: c.WGPUComputePipeline,
    relax_pipeline: c.WGPUComputePipeline,
    /// relax_groups[0] reads cur_crust and writes key_crust; [1] the reverse.
    relax_groups: [2]c.WGPUBindGroup,
    presence_pipeline: c.WGPUComputePipeline,
    reach_pipeline: c.WGPUComputePipeline,
    presence_group: c.WGPUBindGroup,
    reach_group: c.WGPUBindGroup,
    init_group: c.WGPUBindGroup,
    move_group: c.WGPUBindGroup,
    boundary_group: c.WGPUBindGroup,
    display_group: c.WGPUBindGroup,
    /// fill_groups[0] reads cur_plate and writes key_plate; [1] the reverse.
    fill_groups: [2]c.WGPUBindGroup,

    iteration: u64 = 0,
    /// Myr since the keyframe.
    t_anchor: f64 = 0,
    anchor_interval: f64 = 0,
    keyframes: u64 = 0,

    pub fn init(gpu: *Gpu, grid: Grid, config: Config) Plates {
        std.debug.assert(grid.n % block_texels == 0);
        const nb = grid.n / block_texels;
        const blocks: u64 = @as(u64, nb) * nb * grid.tileCount();
        const texels = grid.totalTexels(halo);
        const storage = c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst | c.WGPUBufferUsage_CopySrc;

        var self: Plates = .{
            .grid = grid,
            .config = config,
            .params = .{ .plate_count = 0, .seed = 0, .warp = 0, .warp_frequency = 0, .continent_level = 0 },
            .plate_table = undefined,
            .topology = undefined,
            .params_buffer = gpu.buffer("plate params", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(Params)),
            .plates_buffer = gpu.buffer("plate table", c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst, @sizeOf([max_plates]PlateGpu)),
            .key_plate = gpu.buffer("key plate", storage, texels * 4),
            .key_crust = gpu.buffer("key crust", storage, texels * 16),
            .cur_plate = gpu.buffer("plate", storage, texels * 4),
            .cur_crust = gpu.buffer("crust", storage, texels * 16),
            .key_sediment = gpu.buffer("key sediment", storage, texels * 4),
            .cur_sediment = gpu.buffer("sediment", storage, texels * 4),
            .boundary = gpu.buffer("boundary", storage, texels * 4),
            .presence = gpu.buffer("plate presence", storage, blocks * 8),
            .reach = gpu.buffer("plate reach", storage, blocks * 8),
            .presence_pipeline = gpu.computePipeline("plates presence", shader(grid.kind, "plates_presence.wgsl")),
            .reach_pipeline = gpu.computePipeline("plates reach", shader(grid.kind, "plates_reach.wgsl")),
            .presence_group = undefined,
            .reach_group = undefined,
            .display = gpu.buffer("plates display", storage, texels * 4),
            .hist = gpu.buffer("height histogram", storage, hist_bins * 4),
            .cdf = gpu.buffer("height cdf", storage, (hist_bins + 4) * 4),
            .hist_pipeline = gpu.computePipeline("plates histogram", shader(grid.kind, "plates_histogram.wgsl")),
            .cdf_pipeline = gpu.computePipeline("height cdf", @embedFile("../shaders/relief.wgsl") ++ @embedFile("../shaders/height_cdf.wgsl")),
            .hist_group = undefined,
            .cdf_group = undefined,
            .continent_hist_pipeline = gpu.computePipeline("continent histogram", shader(grid.kind, "plates_continent_hist.wgsl")),
            .continent_hist_group = undefined,
            .count_pipeline = gpu.computePipeline("plates count", shader(grid.kind, "plates_count.wgsl")),
            .count_group = undefined,
            .init_pipeline = gpu.computePipeline("plates init", shader(grid.kind, "plates_init.wgsl")),
            .move_pipeline = gpu.computePipeline("plates move", shader(grid.kind, "plates_move.wgsl")),
            .boundary_pipeline = gpu.computePipeline("plates boundary", shader(grid.kind, "plates_boundary.wgsl")),
            .display_pipeline = gpu.computePipeline("plates display", shader(grid.kind, "plates_display.wgsl")),
            .fill_pipeline = gpu.computePipeline("plates fill", shader(grid.kind, "plates_fill.wgsl")),
            .relax_pipeline = gpu.computePipeline("plates relax", shader(grid.kind, "plates_relax.wgsl")),
            .relax_groups = undefined,
            .init_group = undefined,
            .move_group = undefined,
            .boundary_group = undefined,
            .display_group = undefined,
            .fill_groups = undefined,
        };
        switch (grid.kind) {
            .sphere => self.topology = gpu.uniformBuffer("plates topology", icosphere.gpuTopology(grid.n, halo)),
            .torus => self.topology = gpu.uniformBuffer("plates topology", flat.gpuTopology(grid.tiles_per_side, grid.n, halo)),
        }

        const common = [_]Gpu.Binding{ .{ .buffer = self.topology }, .{ .buffer = self.params_buffer }, .{ .buffer = self.plates_buffer } };
        self.init_group = makeGroup(gpu, self.init_pipeline, &(common ++ [_]Gpu.Binding{ .{ .buffer = self.key_plate }, .{ .buffer = self.key_crust }, .{ .buffer = self.key_sediment } }));
        self.move_group = makeGroup(gpu, self.move_pipeline, &(common ++ [_]Gpu.Binding{
            .{ .buffer = self.key_plate }, .{ .buffer = self.key_crust }, .{ .buffer = self.cur_plate }, .{ .buffer = self.cur_crust },
            .{ .buffer = self.reach },        .{ .buffer = self.key_sediment }, .{ .buffer = self.cur_sediment },
        }));
        self.presence_group = makeGroup(gpu, self.presence_pipeline, &.{ .{ .buffer = self.topology }, .none, .none, .{ .buffer = self.key_plate }, .{ .buffer = self.presence } });
        self.reach_group = makeGroup(gpu, self.reach_pipeline, &.{ .{ .buffer = self.topology }, .{ .buffer = self.params_buffer }, .none, .{ .buffer = self.presence }, .{ .buffer = self.reach } });
        self.boundary_group = makeGroup(gpu, self.boundary_pipeline, &(common ++ [_]Gpu.Binding{ .{ .buffer = self.cur_plate }, .{ .buffer = self.boundary } }));
        self.display_group = makeGroup(gpu, self.display_pipeline, &(common ++ [_]Gpu.Binding{
            .{ .buffer = self.cur_plate }, .{ .buffer = self.cur_crust }, .{ .buffer = self.boundary }, .{ .buffer = self.display }, .{ .buffer = self.cdf },
            .{ .buffer = self.cur_sediment },
        }));
        self.hist_group = makeGroup(gpu, self.hist_pipeline, &.{ .{ .buffer = self.topology }, .none, .none, .{ .buffer = self.cur_crust }, .{ .buffer = self.hist }, .{ .buffer = self.cur_sediment } });
        self.cdf_group = makeGroup(gpu, self.cdf_pipeline, &.{ .{ .buffer = self.hist }, .{ .buffer = self.cdf } });
        self.count_group = makeGroup(gpu, self.count_pipeline, &.{ .{ .buffer = self.topology }, .none, .none, .{ .buffer = self.key_plate }, .{ .buffer = self.key_crust }, .{ .buffer = self.hist } });
        self.continent_hist_group = makeGroup(gpu, self.continent_hist_pipeline, &.{ .{ .buffer = self.topology }, .{ .buffer = self.params_buffer }, .{ .buffer = self.plates_buffer }, .{ .buffer = self.hist }, .{ .buffer = self.key_plate } });

        self.fill_groups = .{
            makeGroup(gpu, self.fill_pipeline, &.{ .{ .buffer = self.topology }, .none, .none, .{ .buffer = self.cur_plate }, .{ .buffer = self.key_plate } }),
            makeGroup(gpu, self.fill_pipeline, &.{ .{ .buffer = self.topology }, .none, .none, .{ .buffer = self.key_plate }, .{ .buffer = self.cur_plate } }),
        };
        const relax_common = [_]Gpu.Binding{ .{ .buffer = self.topology }, .{ .buffer = self.params_buffer }, .none, .{ .buffer = self.cur_plate } };
        self.relax_groups = .{
            makeGroup(gpu, self.relax_pipeline, &(relax_common ++ [_]Gpu.Binding{ .{ .buffer = self.cur_crust }, .{ .buffer = self.key_crust } })),
            makeGroup(gpu, self.relax_pipeline, &(relax_common ++ [_]Gpu.Binding{ .{ .buffer = self.key_crust }, .{ .buffer = self.cur_crust } })),
        };

        self.regenerate(gpu, config);
        return self;
    }

    fn makeGroup(gpu: *Gpu, pipeline: c.WGPUComputePipeline, bindings: []const Gpu.Binding) c.WGPUBindGroup {
        const layout = c.wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(layout);
        return gpu.bindGroup(layout, bindings);
    }

    pub fn deinit(self: *Plates) void {
        for ([_]c.WGPUBindGroup{ self.presence_group, self.reach_group, self.relax_groups[0], self.relax_groups[1] }) |g| c.wgpuBindGroupRelease(g);
        for ([_]c.WGPUComputePipeline{ self.presence_pipeline, self.reach_pipeline, self.relax_pipeline, self.hist_pipeline, self.cdf_pipeline, self.continent_hist_pipeline, self.count_pipeline }) |p| c.wgpuComputePipelineRelease(p);
        for ([_]c.WGPUBindGroup{ self.hist_group, self.cdf_group, self.continent_hist_group, self.count_group }) |g| c.wgpuBindGroupRelease(g);
        for ([_]c.WGPUBuffer{ self.hist, self.cdf }) |b| c.wgpuBufferRelease(b);
        for ([_]c.WGPUBuffer{ self.presence, self.reach }) |b| c.wgpuBufferRelease(b);
        for ([_]c.WGPUBindGroup{ self.init_group, self.move_group, self.boundary_group, self.display_group, self.fill_groups[0], self.fill_groups[1] }) |g| c.wgpuBindGroupRelease(g);
        for ([_]c.WGPUComputePipeline{ self.init_pipeline, self.move_pipeline, self.boundary_pipeline, self.display_pipeline, self.fill_pipeline }) |p| c.wgpuComputePipelineRelease(p);
        for ([_]c.WGPUBuffer{ self.display, self.boundary, self.cur_crust, self.cur_plate, self.key_crust, self.key_plate, self.key_sediment, self.cur_sediment, self.plates_buffer, self.params_buffer, self.topology }) |b| c.wgpuBufferRelease(b);
    }

    pub fn fieldBytes(self: *const Plates) u64 {
        var total: u64 = 0;
        for ([_]c.WGPUBuffer{ self.key_plate, self.key_crust, self.cur_plate, self.cur_crust, self.key_sediment, self.cur_sediment, self.boundary, self.display }) |b| total += c.wgpuBufferGetSize(b);
        return total;
    }

    pub fn simTimeMyr(self: *const Plates) f64 {
        return @as(f64, @floatFromInt(self.iteration)) * self.config.myr_per_iteration;
    }

    pub fn plates(self: *const Plates) []const PlateGpu {
        return self.plate_table[0..self.params.plate_count];
    }

    /// Starts a new run from `config`: generates plates, fills the keyframe and
    /// derives the current state and boundaries at iteration 0.
    pub fn regenerate(self: *Plates, gpu: *Gpu, config: Config) void {
        self.config = config;
        self.config.plate_count = std.math.clamp(config.plate_count, 2, max_plates);
        self.plate_table = generatePlates(self.grid.kind, self.config);
        self.params = .{
            .plate_count = self.config.plate_count,
            .seed = self.config.seed,
            .warp = self.config.warp,
            .warp_frequency = self.config.warp_frequency,
            .continent_level = 0,
            .km_per_unit = @floatCast(kmPerUnit(self.grid.kind, self.config)),
            .km_per_radian = @floatCast(switch (self.grid.kind) {
                .sphere => kmPerUnit(.sphere, self.config),
                .torus => kmPerUnit(.torus, self.config) / flat.sphere_scale,
            }),
            .continent_focus = self.config.continent_focus,
            .collision = self.config.collision,
            .arc = self.config.arc,
            .relax = self.config.relax,
            .max_thickness = self.config.max_thickness,
            .layer = self.params.layer,
            .flags = self.params.flags,
            .grey_range = self.params.grey_range,
        };
        self.iteration = 0;
        self.t_anchor = 0;
        self.keyframes = 0;
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));
        c.wgpuQueueWriteBuffer(gpu.queue, self.plates_buffer, 0, &self.plate_table, @sizeOf([max_plates]PlateGpu));

        // Plate areas (the partition only: the continent threshold is not
        // solved yet), then which plates are oceanic and where continents go.
        var area: [max_plates]f64 = @splat(0);
        if (self.initAndCount(gpu)) |counts| {
            var total: f64 = 0;
            for (0..self.config.plate_count) |k| total += @floatFromInt(counts[2 * k]);
            for (0..self.config.plate_count) |k| area[k] = @as(f64, @floatFromInt(counts[2 * k])) / @max(total, 1);
        }
        placeContinents(self.grid.kind, self.config, &self.plate_table, &area);
        c.wgpuQueueWriteBuffer(gpu.queue, self.plates_buffer, 0, &self.plate_table, @sizeOf([max_plates]PlateGpu));
        self.params.continent_level = self.solveContinentLevel(gpu);
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));

        // The starting crust, then each plate's speed from how continental it is.
        self.continental_share = @splat(0);
        if (self.initAndCount(gpu)) |counts| {
            for (0..self.config.plate_count) |k| {
                if (counts[2 * k] > 0) self.continental_share[k] = @as(f32, @floatFromInt(counts[2 * k + 1])) / @as(f32, @floatFromInt(counts[2 * k]));
            }
        }
        applyPlateTypeSpeeds(self.grid.kind, self.config, &self.plate_table, &self.continental_share);

        self.anchor_interval = anchorInterval(self.plates(), self.grid);
        {
            // Furthest any plate moves before the keyframe is renewed (the last
            // iteration can overshoot by one step), plus 10% for the tangent-plane
            // sampling and two texels for nearest-texel rounding.
            var max_speed: f64 = 0;
            for (self.plates()) |p| max_speed = @max(max_speed, p.motion[3]);
            const reach = max_speed * (self.anchor_interval + self.config.myr_per_iteration);
            self.params.reach_radius = @floatCast(reach * 1.1 + 2 * self.grid.texelUnits());
        }
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));
        c.wgpuQueueWriteBuffer(gpu.queue, self.plates_buffer, 0, &self.plate_table, @sizeOf([max_plates]PlateGpu));

        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);
        // The reach masks first: move skips plates they leave out, and the
        // masks left from a previous run would punch holes in the new world.
        self.recordCull(encoder);
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        gpu_mod.dispatchTiles(pass, self.move_pipeline, self.move_group, self.grid.n, self.grid.tileCount());
        gpu_mod.dispatchTiles(pass, self.boundary_pipeline, self.boundary_group, self.grid.n, self.grid.tileCount());
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
        submit(gpu, encoder);
    }

    /// Writes the starting keyframe (plates_init.wgsl) and counts each plate's
    /// texels and continental texels: [2k] and [2k + 1]. Null if the readback fails.
    fn initAndCount(self: *Plates, gpu: *Gpu) ?[2 * max_plates]u32 {
        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);
        c.wgpuCommandEncoderClearBuffer(encoder, self.hist, 0, hist_bins * 4);
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        gpu_mod.dispatchTiles(pass, self.init_pipeline, self.init_group, self.grid.n, self.grid.tileCount());
        gpu_mod.dispatchTiles(pass, self.count_pipeline, self.count_group, self.grid.n, self.grid.tileCount());
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
        submit(gpu, encoder);
        const bytes = gpu.readBuffer(std.heap.page_allocator, self.hist) catch return null;
        defer std.heap.page_allocator.free(bytes);
        var counts: [2 * max_plates]u32 = undefined;
        @memcpy(std.mem.sliceAsBytes(&counts), bytes[0 .. 2 * max_plates * 4]);
        return counts;
    }

    /// The continent-noise threshold that makes `continental_fraction` of the
    /// texels continental: a GPU histogram of the noise, read back (8 KB).
    fn solveContinentLevel(self: *Plates, gpu: *Gpu) f32 {
        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);
        c.wgpuCommandEncoderClearBuffer(encoder, self.hist, 0, hist_bins * 4);
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        gpu_mod.dispatchTiles(pass, self.continent_hist_pipeline, self.continent_hist_group, self.grid.n, self.grid.tileCount());
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
        submit(gpu, encoder);
        const bytes = gpu.readBuffer(std.heap.page_allocator, self.hist) catch return 0;
        defer std.heap.page_allocator.free(bytes);
        var counts: [hist_bins]u32 = undefined;
        @memcpy(std.mem.sliceAsBytes(&counts), bytes[0 .. hist_bins * 4]);
        return continentLevel(&counts, self.config.continental_fraction);
    }

    /// Rebuilds the per-block plate masks from the keyframe.
    fn recordCull(self: *Plates, encoder: c.WGPUCommandEncoder) void {
        c.wgpuCommandEncoderClearBuffer(encoder, self.presence, 0, c.wgpuBufferGetSize(self.presence));
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        gpu_mod.dispatchTiles(pass, self.presence_pipeline, self.presence_group, self.grid.n, self.grid.tileCount());
        gpu_mod.dispatchTiles(pass, self.reach_pipeline, self.reach_group, self.grid.n / block_texels, self.grid.tileCount());
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
    }

    /// GPU time per dispatch of each kernel (move, boundary, fill, display,
    /// reach), in ms, at mid-interval. Restarts the run afterwards.
    pub fn benchKernels(self: *Plates, gpu: *Gpu, reps: u32) [5]f64 {
        self.t_anchor = self.anchor_interval * 0.5;
        self.params.t_anchor = @floatCast(self.t_anchor);
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));
        const Job = struct { p: c.WGPUComputePipeline, g: c.WGPUBindGroup, extent: u32 };
        const jobs = [_]Job{
            .{ .p = self.move_pipeline, .g = self.move_group, .extent = self.grid.n },
            .{ .p = self.boundary_pipeline, .g = self.boundary_group, .extent = self.grid.n },
            .{ .p = self.fill_pipeline, .g = self.fill_groups[0], .extent = self.grid.n },
            .{ .p = self.display_pipeline, .g = self.display_group, .extent = self.grid.n + 2 * halo },
            .{ .p = self.reach_pipeline, .g = self.reach_group, .extent = self.grid.n / block_texels },
        };
        var out: [5]f64 = undefined;
        for (jobs, 0..) |j, i| {
            gpu.waitIdle();
            const t0 = c.glfwGetTime();
            const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
            defer c.wgpuCommandEncoderRelease(encoder);
            const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
            for (0..reps) |_| gpu_mod.dispatchTiles(pass, j.p, j.g, j.extent, self.grid.tileCount());
            c.wgpuComputePassEncoderEnd(pass);
            c.wgpuComputePassEncoderRelease(pass);
            submit(gpu, encoder);
            gpu.waitIdle();
            out[i] = (c.glfwGetTime() - t0) * 1000 / @as(f64, @floatFromInt(reps));
        }
        self.regenerate(gpu, self.config);
        gpu.waitIdle();
        return out;
    }

    /// Runs up to `count` iterations. Each is its own submission, because the
    /// parameters (time since keyframe) change between iterations.
    pub fn advance(self: *Plates, gpu: *Gpu, count: u32) void {
        for (0..count) |_| {
            self.iteration += 1;
            self.t_anchor += self.config.myr_per_iteration;
            self.params.t_anchor = @floatCast(self.t_anchor);
            c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));

            const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
            defer c.wgpuCommandEncoderRelease(encoder);
            const keyframe = self.t_anchor >= self.anchor_interval * (1 - 1e-9);

            var pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
            gpu_mod.dispatchTiles(pass, self.move_pipeline, self.move_group, self.grid.n, self.grid.tileCount());
            if (keyframe) {
                // Close the rifts. An even number of ping-pong passes leaves the
                // result in cur_plate.
                for (0..self.fillPasses()) |i| gpu_mod.dispatchTiles(pass, self.fill_pipeline, self.fill_groups[i % 2], self.grid.n, self.grid.tileCount());
                // Spread the thickening into mountain belts (ping-pong, ends in cur_crust).
                for (0..self.relaxPasses()) |i| gpu_mod.dispatchTiles(pass, self.relax_pipeline, self.relax_groups[i % 2], self.grid.n, self.grid.tileCount());
            }
            c.wgpuComputePassEncoderEnd(pass);
            c.wgpuComputePassEncoderRelease(pass);

            // Renew the keyframe once plates have moved far enough. The current
            // state then becomes the new reference, and t_anchor restarts.
            if (keyframe) {
                c.wgpuCommandEncoderCopyBufferToBuffer(encoder, self.cur_plate, 0, self.key_plate, 0, c.wgpuBufferGetSize(self.cur_plate));
                c.wgpuCommandEncoderCopyBufferToBuffer(encoder, self.cur_crust, 0, self.key_crust, 0, c.wgpuBufferGetSize(self.cur_crust));
                c.wgpuCommandEncoderCopyBufferToBuffer(encoder, self.cur_sediment, 0, self.key_sediment, 0, c.wgpuBufferGetSize(self.cur_sediment));
                self.t_anchor = 0;
                self.keyframes += 1;
                self.recordCull(encoder);
            }

            pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
            gpu_mod.dispatchTiles(pass, self.boundary_pipeline, self.boundary_group, self.grid.n, self.grid.tileCount());
            c.wgpuComputePassEncoderEnd(pass);
            c.wgpuComputePassEncoderRelease(pass);
            submit(gpu, encoder);
        }
    }

    /// Rift-closing passes needed at a keyframe: a rift is at most as wide as
    /// the fastest plate moved since the last keyframe. Always even.
    /// Relaxation passes for the keyframe just reached, even (the result ends
    /// in cur_crust). Each pass moves `relax` of the difference per texel
    /// spacing, a diffusivity of relax × texel² per pass.
    fn relaxPasses(self: *const Plates) usize {
        if (self.config.relax <= 0) return 0;
        const texel_km = self.grid.texelUnits() * kmPerUnit(self.grid.kind, self.config);
        const want = @round(self.config.collapse_km2_per_myr * self.t_anchor / (self.config.relax * texel_km * texel_km));
        const passes: usize = @intFromFloat(std.math.clamp(want, min_relax_passes, max_relax_passes));
        return passes + passes % 2;
    }

    fn fillPasses(self: *const Plates) usize {
        var max_speed: f64 = 0;
        for (self.plates()) |p| max_speed = @max(max_speed, p.motion[3]);
        const passes: usize = @intFromFloat(@ceil(max_speed * self.t_anchor / self.grid.texelUnits()) + 2);
        return passes + passes % 2;
    }

    /// Records the display pass for the current state.
    pub fn recordDisplay(self: *Plates, gpu: *Gpu, encoder: c.WGPUCommandEncoder, options: DisplayOptions) void {
        self.params.layer = @backingInt(options.layer);
        self.params.flags = (if (options.boundaries) flag_boundaries else 0) | (if (options.arrows) flag_arrows else 0) |
            (if (options.land_only) flag_land_only else 0) | (@backingInt(options.grey_mode) << grey_mode_shift);
        self.params.grey_range = options.grey_range;
        self.params.grey_knee = options.grey_knee;
        self.params.t_anchor = @floatCast(self.t_anchor);
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));

        if (options.layer == .height and options.grey_mode == .equalised)
            self.recordEqualise(encoder, self.hist_pipeline, self.hist_group);
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        gpu_mod.dispatchTiles(pass, self.display_pipeline, self.display_group, self.grid.n + 2 * halo, self.grid.tileCount());
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
    }

    /// Rebuilds the CDF for the equalised grey scale: clears the histogram,
    /// runs `pipeline` (a histogram kernel over interior texels, writing
    /// `hist`) and the CDF kernel.
    pub fn recordEqualise(self: *Plates, encoder: c.WGPUCommandEncoder, pipeline: c.WGPUComputePipeline, group: c.WGPUBindGroup) void {
        c.wgpuCommandEncoderClearBuffer(encoder, self.hist, 0, hist_bins * 4);
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        gpu_mod.dispatchTiles(pass, pipeline, group, self.grid.n, self.grid.tileCount());
        c.wgpuComputePassEncoderSetPipeline(pass, self.cdf_pipeline);
        c.wgpuComputePassEncoderSetBindGroup(pass, 0, self.cdf_group, 0, null);
        c.wgpuComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1);
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
    }

    fn submit(gpu: *Gpu, encoder: c.WGPUCommandEncoder) void {
        const commands = c.wgpuCommandEncoderFinish(encoder, null);
        defer c.wgpuCommandBufferRelease(commands);
        c.wgpuQueueSubmit(gpu.queue, 1, &commands);
    }
};

/// Noise threshold (over [−1, 1], `hist_bins` bins) above which `fraction`
/// of the histogram lies, interpolated within the bin.
pub fn continentLevel(counts: *const [hist_bins]u32, fraction: f32) f32 {
    var total: u64 = 0;
    for (counts) |n| total += n;
    if (total == 0) return 0;
    const want: f64 = @as(f64, std.math.clamp(fraction, 0, 1)) * @as(f64, @floatFromInt(total));
    var above: f64 = 0;
    var b: usize = hist_bins;
    while (b > 0) {
        b -= 1;
        const n: f64 = @floatFromInt(counts[b]);
        if (above + n >= want) {
            const t = if (n > 0) (want - above) / n else 0; // share of this bin above the level
            return @floatCast((@as(f64, @floatFromInt(b)) + 1 - t) / hist_bins * 2 - 1);
        }
        above += n;
    }
    return -1;
}

// ── Tests ───────────────────────────────────────────────────────────────────

test "continents are placed by plate" {
    const cfg: Config = .{};
    var table = generatePlates(.sphere, cfg);
    var area: [max_plates]f64 = @splat(0);
    for (0..cfg.plate_count) |k| area[k] = if (k == 3) 0.2 else 0.8 / @as(f64, @floatFromInt(cfg.plate_count - 1));
    placeContinents(.sphere, cfg, &table, &area);
    try std.testing.expect(table[3].continent[3] < 0); // the largest is oceanic
    var oceanic: f64 = 0;
    for (0..cfg.plate_count) |k| {
        if (table[k].continent[3] < 0) oceanic += area[k] else {
            try std.testing.expect(table[k].continent[3] > 0);
            const cc: V3 = .{ table[k].continent[0], table[k].continent[1], table[k].continent[2] };
            try std.testing.expectApproxEqAbs(@as(f64, 1), @sqrt(@reduce(.Add, cc * cc)), 1e-5);
        }
    }
    try std.testing.expect(oceanic >= cfg.oceanic_plates);
    try std.testing.expect(1 - oceanic >= cfg.continental_fraction);
    // oceanic_plates 0: no bias anywhere.
    placeContinents(.sphere, .{ .oceanic_plates = 0 }, &table, &area);
    for (table) |p| try std.testing.expectEqual(@as(f32, 0), p.continent[3]);
}

test "plate speeds follow plate type" {
    const cfg: Config = .{};
    var table = generatePlates(.sphere, cfg);
    const before = table;
    var share: [max_plates]f32 = @splat(0);
    share[0] = 1; // fully continental
    share[1] = 0; // fully oceanic
    applyPlateTypeSpeeds(.sphere, cfg, &table, &share);
    const cm = struct {
        fn of(p: PlateGpu) f64 {
            return @as(f64, p.motion[3]) * kmPerUnit(.sphere, Config{}) / 10;
        }
    }.of;
    try std.testing.expect(cm(table[0]) >= 1 - 1e-3 and cm(table[0]) <= 3 + 1e-3);
    try std.testing.expect(cm(table[1]) >= 5 - 1e-3 and cm(table[1]) <= 10 + 1e-3);
    // Direction is kept.
    const ratio = table[1].motion[0] / before[1].motion[0];
    try std.testing.expectApproxEqRel(ratio, table[1].motion[3] / before[1].motion[3], 1e-5);
    // slab_pull 0 changes nothing.
    var same = before;
    applyPlateTypeSpeeds(.sphere, .{ .slab_pull = 0 }, &same, &share);
    try std.testing.expectEqualSlices(f32, &before[0].motion, &same[0].motion);
}

test "continent level splits the histogram at the fraction" {
    const counts: [hist_bins]u32 = @splat(10); // uniform over [−1, 1]
    try std.testing.expectApproxEqAbs(@as(f32, 0), continentLevel(&counts, 0.5), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), continentLevel(&counts, 0.2), 1e-3);
    try std.testing.expectEqual(@as(f32, 1), continentLevel(&counts, 0));
}

const testing = std.testing;

test "plate generation is deterministic per seed" {
    const a = generatePlates(.sphere, .{ .seed = 42 });
    const b = generatePlates(.sphere, .{ .seed = 42 });
    const other = generatePlates(.sphere, .{ .seed = 43 });
    try testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
    try testing.expect(!std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&other)));
}

test "generated plates: unit centres, consistent omega, speeds and weights in range" {
    const cfg: Config = .{ .seed = 7, .plate_count = 20, .speed_scale = 2 };
    const table = generatePlates(.sphere, cfg);
    for (table[0..cfg.plate_count]) |p| {
        const centre = V3{ p.centre[0], p.centre[1], p.centre[2] };
        try testing.expectApproxEqAbs(@as(f64, 1), @sqrt(@reduce(.Add, centre * centre)), 1e-6);
        const w = V3{ p.motion[0], p.motion[1], p.motion[2] };
        try testing.expectApproxEqRel(@as(f64, p.motion[3]), @sqrt(@reduce(.Add, w * w)), 1e-5);
        // At Earth's radius, angular speed in degrees/Myr is the drawn speed.
        const deg = std.math.radiansToDegrees(@as(f64, p.motion[3]));
        try testing.expect(deg >= 0.15 * 2 - 1e-4 and deg <= 1.0 * 2 + 1e-4);
        try testing.expect(p.centre[3] >= 0 and p.centre[3] <= 0.2);
    }
    // Unused entries stay zeroed (zero motion means "doesn't move" in the shaders).
    try testing.expectEqual(@as(f32, 0), table[cfg.plate_count].motion[3]);
}

test "torus plates: centres in the unit square, planar drift at the same km speeds" {
    const cfg: Config = .{ .seed = 7, .plate_count = 20 };
    const torus = generatePlates(.torus, cfg);
    for (torus[0..cfg.plate_count]) |p| {
        try testing.expect(p.centre[0] >= 0 and p.centre[0] < 1 and p.centre[1] >= 0 and p.centre[1] < 1);
        try testing.expectEqual(@as(f32, 0), p.centre[2]);
        try testing.expectEqual(@as(f32, 0), p.motion[2]);
        try testing.expectApproxEqRel(@as(f64, p.motion[3]), @sqrt(@as(f64, p.motion[0] * p.motion[0] + p.motion[1] * p.motion[1])), 1e-5);
        const cm_per_yr = p.motion[3] * cfg.width_km / 10.0;
        try testing.expect(cm_per_yr >= 0.15 * km_per_degree / 10.0 - 1e-3 and cm_per_yr <= km_per_degree / 10.0 + 1e-3);
    }
}

test "keyframe interval moves the slowest plate anchor_texels" {
    for ([_]Grid{ .{ .kind = .sphere, .n = 256 }, .{ .kind = .torus, .n = 128, .tiles_per_side = 4 } }) |grid| {
        const table = generatePlates(grid.kind, .{ .seed = 3, .plate_count = 10 });
        const interval = anchorInterval(table[0..10], grid);
        var min_speed: f64 = std.math.inf(f64);
        for (table[0..10]) |p| min_speed = @min(min_speed, p.motion[3]);
        try testing.expectApproxEqRel(anchor_texels * grid.texelUnits(), min_speed * interval, 1e-9);
    }
}

test "boundary classification" {
    const normal = V3{ 1, 0, 0 }; // towards the neighbouring plate
    try testing.expectEqual(Boundary.divergent, classify(.{ 1, 0.1, 0 }, normal, 0.5));
    try testing.expectEqual(Boundary.convergent, classify(.{ -1, 0.1, 0 }, normal, 0.5));
    try testing.expectEqual(Boundary.transform, classify(.{ 0.1, 1, 0 }, normal, 0.5));
    try testing.expectEqual(Boundary.transform, classify(.{ 0, 0, 0 }, normal, 0.5));
    // A 45° relative motion is transform only when the ratio exceeds cos 45°.
    try testing.expectEqual(Boundary.divergent, classify(.{ 1, 1, 0 }, normal, 0.5));
    try testing.expectEqual(Boundary.transform, classify(.{ 1, 1, 0 }, normal, 0.8));
}
