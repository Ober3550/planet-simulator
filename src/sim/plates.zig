//! Milestone 1: Voronoi tectonic plates on the icosphere.
//!
//! A run is fully determined by its `Config` (seed, plate count, shape and
//! motion parameters, Myr per iteration) and the number of iterations run:
//! the same seed and iteration count always give the same world.
//!
//! - **Generation.** The seed drives plate centres, sizes, Euler poles, speeds
//!   and colours (here, on the CPU) and the noise used for domain warping and
//!   continents (on the GPU, via `Params.seed`). Plates are an additively
//!   weighted spherical Voronoi partition of the domain-warped sphere, which
//!   gives a mix of large and small plates with natural outlines.
//! - **Motion.** Each plate rotates rigidly about its Euler pole, `v = ω × p`.
//!   The state at the last *keyframe* is kept, and each iteration rotates every
//!   plate exactly from that keyframe (see plates_move.wgsl). Renewing the
//!   keyframe re-samples plate ids to the nearest texel, which rounds each
//!   plate's motion by up to half a texel. Keyframes are therefore renewed only
//!   once the *slowest* plate has moved `anchor_texels`, keeping that rounding
//!   to a few percent of the motion.
//! - **Boundaries** are classified per texel as divergent, convergent or
//!   transform from the relative velocity of the two plates.

const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const Gpu = gpu_mod.Gpu;
const icosphere = @import("../topology/icosphere.zig");

pub const max_plates = 64;
pub const halo = 2;

/// The slowest plate moves this many texels between keyframes.
const anchor_texels = 6.0;
/// Arc length of one tile side (an icosahedron edge), in radians.
const tile_arc = 1.1071487177940904;

const shader_common = @embedFile("../shaders/icosphere.wgsl") ++ @embedFile("../shaders/plates_common.wgsl");

pub const Config = struct {
    seed: u32 = 1,
    plate_count: u32 = 14,
    /// Domain-warp strength and frequency for plate outlines.
    warp: f32 = 0.3,
    warp_frequency: f32 = 1.6,
    /// Noise threshold for continental crust; higher means less land.
    continent_level: f32 = 0.06,
    /// Plate angular speeds are drawn from [0.15, 1.0] deg/Myr, times this.
    speed_scale: f32 = 1.0,
    /// Simulated time per iteration.
    myr_per_iteration: f32 = 0.5,
};

pub const Layer = enum(u32) { plates = 0, crust = 1, age = 2, speed = 3 };

pub const Boundary = enum(u32) { none = 0, divergent = 1, convergent = 2, transform = 3 };

/// Must match `Plate` in plates_common.wgsl.
pub const PlateGpu = extern struct {
    /// xyz: angular velocity (rad/Myr), w: its magnitude.
    omega: [4]f32,
    /// xyz: Voronoi seed on the unit sphere, w: additive weight.
    centre: [4]f32,
    /// rgb: display colour, a: buoyancy rank in [0, 1). Where two plates overlap
    /// on crust of the same type, the less buoyant one subducts.
    colour: [4]f32,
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
    _pad: [2]f32 = .{ 0, 0 },
};

pub const flag_boundaries: u32 = 1;
pub const flag_arrows: u32 = 2;

/// Display options; they never affect the simulation.
pub const DisplayOptions = struct {
    layer: Layer = .plates,
    boundaries: bool = true,
    arrows: bool = true,
};

// ── Generation (CPU, deterministic) ─────────────────────────────────────────

const V3 = @Vector(3, f64);

fn randomUnit(r: std.Random) V3 {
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

/// The plate table for a config. Only the first `cfg.plate_count` entries are used.
pub fn generatePlates(cfg: Config) [max_plates]PlateGpu {
    var prng = std.Random.DefaultPrng.init(cfg.seed);
    const r = prng.random();
    var out = std.mem.zeroes([max_plates]PlateGpu);
    const hue0 = r.float(f64);
    const count = @min(cfg.plate_count, max_plates);
    for (out[0..count], 0..) |*plate, k| {
        // Best of a few candidates: keeps seeds from clumping while staying random.
        var centre = randomUnit(r);
        var best_gap: f64 = -1;
        for (0..3) |_| {
            const cand = randomUnit(r);
            var gap: f64 = 2;
            for (out[0..k]) |prev| gap = @min(gap, 1 - @reduce(.Add, cand * V3{ prev.centre[0], prev.centre[1], prev.centre[2] }));
            if (gap > best_gap) {
                best_gap = gap;
                centre = cand;
            }
        }
        const weight = 0.2 * r.float(f64) * r.float(f64); // mostly small, a few large plates

        const pole = randomUnit(r);
        const deg_per_myr = (0.15 + 0.85 * r.float(f64)) * cfg.speed_scale;
        const w = std.math.degreesToRadians(deg_per_myr);

        const buoyancy = r.float(f64);
        const colour = hsv(@mod(hue0 + @as(f64, @floatFromInt(k)) * 0.618033988749895, 1.0), 0.55, 0.85);
        plate.* = .{
            .omega = .{ @floatCast(pole[0] * w), @floatCast(pole[1] * w), @floatCast(pole[2] * w), @floatCast(w) },
            .centre = .{ @floatCast(centre[0]), @floatCast(centre[1]), @floatCast(centre[2]), @floatCast(weight) },
            .colour = .{ colour[0], colour[1], colour[2], @floatCast(buoyancy) },
        };
    }
    return out;
}

/// Keyframe interval in Myr: the time for the slowest moving plate to move
/// `anchor_texels` at tile size `n`.
pub fn anchorInterval(plates: []const PlateGpu, n: u32) f64 {
    var min_w: f64 = std.math.inf(f64);
    for (plates) |p| {
        if (p.omega[3] > 0) min_w = @min(min_w, p.omega[3]);
    }
    return anchor_texels * tile_arc / @as(f64, @floatFromInt(n)) / min_w;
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
    n: u32,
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
    boundary: c.WGPUBuffer,
    /// Packed RGBA8 per texel (halos included), drawn by the views.
    display: c.WGPUBuffer,

    init_pipeline: c.WGPUComputePipeline,
    move_pipeline: c.WGPUComputePipeline,
    boundary_pipeline: c.WGPUComputePipeline,
    display_pipeline: c.WGPUComputePipeline,
    fill_pipeline: c.WGPUComputePipeline,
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

    pub fn init(gpu: *Gpu, n: u32, config: Config) Plates {
        const topo = icosphere.gpuTopology(n, halo);
        const texels: u64 = @as(u64, topo.grid[3]) * icosphere.tile_count;
        const storage = c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst | c.WGPUBufferUsage_CopySrc;

        var self: Plates = .{
            .n = n,
            .config = config,
            .params = .{ .plate_count = 0, .seed = 0, .warp = 0, .warp_frequency = 0, .continent_level = 0 },
            .plate_table = undefined,
            .topology = gpu.buffer("plates topology", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(icosphere.GpuTopology)),
            .params_buffer = gpu.buffer("plate params", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(Params)),
            .plates_buffer = gpu.buffer("plate table", c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst, @sizeOf([max_plates]PlateGpu)),
            .key_plate = gpu.buffer("key plate", storage, texels * 4),
            .key_crust = gpu.buffer("key crust", storage, texels * 8),
            .cur_plate = gpu.buffer("plate", storage, texels * 4),
            .cur_crust = gpu.buffer("crust", storage, texels * 8),
            .boundary = gpu.buffer("boundary", storage, texels * 4),
            .display = gpu.buffer("plates display", storage, texels * 4),
            .init_pipeline = gpu.computePipeline("plates init", shader_common ++ @embedFile("../shaders/plates_init.wgsl")),
            .move_pipeline = gpu.computePipeline("plates move", shader_common ++ @embedFile("../shaders/plates_move.wgsl")),
            .boundary_pipeline = gpu.computePipeline("plates boundary", shader_common ++ @embedFile("../shaders/plates_boundary.wgsl")),
            .display_pipeline = gpu.computePipeline("plates display", shader_common ++ @embedFile("../shaders/plates_display.wgsl")),
            .fill_pipeline = gpu.computePipeline("plates fill", shader_common ++ @embedFile("../shaders/plates_fill.wgsl")),
            .init_group = undefined,
            .move_group = undefined,
            .boundary_group = undefined,
            .display_group = undefined,
            .fill_groups = undefined,
        };
        c.wgpuQueueWriteBuffer(gpu.queue, self.topology, 0, &topo, @sizeOf(icosphere.GpuTopology));

        const common = [_]Gpu.Binding{ .{ .buffer = self.topology }, .{ .buffer = self.params_buffer }, .{ .buffer = self.plates_buffer } };
        self.init_group = makeGroup(gpu, self.init_pipeline, &(common ++ [_]Gpu.Binding{ .{ .buffer = self.key_plate }, .{ .buffer = self.key_crust } }));
        self.move_group = makeGroup(gpu, self.move_pipeline, &(common ++ [_]Gpu.Binding{
            .{ .buffer = self.key_plate }, .{ .buffer = self.key_crust }, .{ .buffer = self.cur_plate }, .{ .buffer = self.cur_crust },
        }));
        self.boundary_group = makeGroup(gpu, self.boundary_pipeline, &(common ++ [_]Gpu.Binding{ .{ .buffer = self.cur_plate }, .{ .buffer = self.boundary } }));
        self.display_group = makeGroup(gpu, self.display_pipeline, &(common ++ [_]Gpu.Binding{
            .{ .buffer = self.cur_plate }, .{ .buffer = self.cur_crust }, .{ .buffer = self.boundary }, .{ .buffer = self.display },
        }));

        self.fill_groups = .{
            makeGroup(gpu, self.fill_pipeline, &.{ .{ .buffer = self.topology }, .none, .none, .{ .buffer = self.cur_plate }, .{ .buffer = self.key_plate } }),
            makeGroup(gpu, self.fill_pipeline, &.{ .{ .buffer = self.topology }, .none, .none, .{ .buffer = self.key_plate }, .{ .buffer = self.cur_plate } }),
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
        for ([_]c.WGPUBindGroup{ self.init_group, self.move_group, self.boundary_group, self.display_group, self.fill_groups[0], self.fill_groups[1] }) |g| c.wgpuBindGroupRelease(g);
        for ([_]c.WGPUComputePipeline{ self.init_pipeline, self.move_pipeline, self.boundary_pipeline, self.display_pipeline, self.fill_pipeline }) |p| c.wgpuComputePipelineRelease(p);
        for ([_]c.WGPUBuffer{ self.display, self.boundary, self.cur_crust, self.cur_plate, self.key_crust, self.key_plate, self.plates_buffer, self.params_buffer, self.topology }) |b| c.wgpuBufferRelease(b);
    }

    pub fn fieldBytes(self: *const Plates) u64 {
        var total: u64 = 0;
        for ([_]c.WGPUBuffer{ self.key_plate, self.key_crust, self.cur_plate, self.cur_crust, self.boundary, self.display }) |b| total += c.wgpuBufferGetSize(b);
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
        self.plate_table = generatePlates(self.config);
        self.params = .{
            .plate_count = self.config.plate_count,
            .seed = self.config.seed,
            .warp = self.config.warp,
            .warp_frequency = self.config.warp_frequency,
            .continent_level = self.config.continent_level,
            .layer = self.params.layer,
            .flags = self.params.flags,
        };
        self.iteration = 0;
        self.t_anchor = 0;
        self.keyframes = 0;
        self.anchor_interval = anchorInterval(self.plates(), self.n);
        c.wgpuQueueWriteBuffer(gpu.queue, self.plates_buffer, 0, &self.plate_table, @sizeOf([max_plates]PlateGpu));
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));

        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        gpu_mod.dispatchTiles(pass, self.init_pipeline, self.init_group, self.n);
        gpu_mod.dispatchTiles(pass, self.move_pipeline, self.move_group, self.n);
        gpu_mod.dispatchTiles(pass, self.boundary_pipeline, self.boundary_group, self.n);
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
        submit(gpu, encoder);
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
            gpu_mod.dispatchTiles(pass, self.move_pipeline, self.move_group, self.n);
            if (keyframe) {
                // Close the rifts. An even number of ping-pong passes leaves the
                // result in cur_plate.
                for (0..self.fillPasses()) |i| gpu_mod.dispatchTiles(pass, self.fill_pipeline, self.fill_groups[i % 2], self.n);
            }
            c.wgpuComputePassEncoderEnd(pass);
            c.wgpuComputePassEncoderRelease(pass);

            // Renew the keyframe once plates have moved far enough. The current
            // state then becomes the new reference, and t_anchor restarts.
            if (keyframe) {
                c.wgpuCommandEncoderCopyBufferToBuffer(encoder, self.cur_plate, 0, self.key_plate, 0, c.wgpuBufferGetSize(self.cur_plate));
                c.wgpuCommandEncoderCopyBufferToBuffer(encoder, self.cur_crust, 0, self.key_crust, 0, c.wgpuBufferGetSize(self.cur_crust));
                self.t_anchor = 0;
                self.keyframes += 1;
            }

            pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
            gpu_mod.dispatchTiles(pass, self.boundary_pipeline, self.boundary_group, self.n);
            c.wgpuComputePassEncoderEnd(pass);
            c.wgpuComputePassEncoderRelease(pass);
            submit(gpu, encoder);
        }
    }

    /// Rift-closing passes needed at a keyframe: a rift is at most as wide as
    /// the fastest plate moved since the last keyframe. Always even.
    fn fillPasses(self: *const Plates) usize {
        var max_w: f64 = 0;
        for (self.plates()) |p| max_w = @max(max_w, p.omega[3]);
        const texel = tile_arc / @as(f64, @floatFromInt(self.n));
        const passes: usize = @intFromFloat(@ceil(max_w * self.t_anchor / texel) + 2);
        return passes + passes % 2;
    }

    /// Records the display pass for the current state.
    pub fn recordDisplay(self: *Plates, gpu: *Gpu, encoder: c.WGPUCommandEncoder, options: DisplayOptions) void {
        self.params.layer = @intFromEnum(options.layer);
        self.params.flags = (if (options.boundaries) flag_boundaries else 0) | (if (options.arrows) flag_arrows else 0);
        self.params.t_anchor = @floatCast(self.t_anchor);
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));

        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        gpu_mod.dispatchTiles(pass, self.display_pipeline, self.display_group, self.n + 2 * halo);
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
    }

    fn submit(gpu: *Gpu, encoder: c.WGPUCommandEncoder) void {
        const commands = c.wgpuCommandEncoderFinish(encoder, null);
        defer c.wgpuCommandBufferRelease(commands);
        c.wgpuQueueSubmit(gpu.queue, 1, &commands);
    }
};

// ── Tests ───────────────────────────────────────────────────────────────────

const testing = std.testing;

test "plate generation is deterministic per seed" {
    const a = generatePlates(.{ .seed = 42 });
    const b = generatePlates(.{ .seed = 42 });
    const other = generatePlates(.{ .seed = 43 });
    try testing.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
    try testing.expect(!std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&other)));
}

test "generated plates: unit centres, consistent omega, speeds and weights in range" {
    const cfg: Config = .{ .seed = 7, .plate_count = 20, .speed_scale = 2 };
    const table = generatePlates(cfg);
    for (table[0..cfg.plate_count]) |p| {
        const centre = V3{ p.centre[0], p.centre[1], p.centre[2] };
        try testing.expectApproxEqAbs(@as(f64, 1), @sqrt(@reduce(.Add, centre * centre)), 1e-6);
        const w = V3{ p.omega[0], p.omega[1], p.omega[2] };
        try testing.expectApproxEqRel(@as(f64, p.omega[3]), @sqrt(@reduce(.Add, w * w)), 1e-5);
        const deg = std.math.radiansToDegrees(@as(f64, p.omega[3]));
        try testing.expect(deg >= 0.15 * 2 - 1e-6 and deg <= 1.0 * 2 + 1e-6);
        try testing.expect(p.centre[3] >= 0 and p.centre[3] <= 0.2);
    }
    // Unused entries stay zeroed (a zero ω means "doesn't move" in the shaders).
    try testing.expectEqual(@as(f32, 0), table[cfg.plate_count].omega[3]);
}

test "keyframe interval moves the slowest plate anchor_texels" {
    const table = generatePlates(.{ .seed = 3, .plate_count = 10 });
    const n: u32 = 256;
    const interval = anchorInterval(table[0..10], n);
    var min_w: f64 = std.math.inf(f64);
    for (table[0..10]) |p| min_w = @min(min_w, p.omega[3]);
    try testing.expectApproxEqRel(anchor_texels * tile_arc / @as(f64, n), min_w * interval, 1e-9);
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
