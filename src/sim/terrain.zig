//! Hydrology and fluvial erosion on the terrain height field (GPU).
//!
//! The terrain starts from the tectonic crust (its isostatic elevation, see
//! relief.wgsl) and then evolves under:
//!   - depression filling (Planchon–Darboux, Jacobi passes): the water
//!     surface, which sets the flow directions and marks lakes;
//!   - flow routing: each land texel drains to its steepest-descent neighbour
//!     on the water surface;
//!   - flow accumulation (Jacobi passes with integer atomics, deterministic):
//!     discharge, from uniform rain for now;
//!   - stream-power erosion (E = K·A^m·S, implicit) plus hillslope diffusion,
//!     with isostatic rebound.
//! The height is composed from the crust: its isostatic elevation, plus a
//! terrain offset the crust carries in `crust.w` (so erosion moves with the
//! plates, exactly like crust age), plus `delta`, the erosion since the last
//! plate keyframe, which is fixed in space and folded into `crust.w` at each
//! keyframe. Coupled to running tectonics, each tectonic iteration re-composes
//! the height, then erodes for the same simulated time in
//! `steps_per_iteration` steps.
//!
//! Filling and accumulation are iterative and persist between steps, so they
//! converge over the first few dozen steps after a reset and then track the
//! terrain. Kernels are written against the `topo_*` interface, so this runs
//! on both the sphere and the torus.

const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const Gpu = gpu_mod.Gpu;
const plates_mod = @import("plates.zig");
const Plates = plates_mod.Plates;
const Grid = plates_mod.Grid;
const Kind = plates_mod.Kind;

fn shader(kind: Kind, comptime file: []const u8) []const u8 {
    return switch (kind) {
        inline else => |k| comptime plates_mod.topologyPrelude(k) ++
            @embedFile("../shaders/terrain_common.wgsl") ++ @embedFile("../shaders/" ++ file),
    };
}

pub const Mode = enum(c_int) {
    /// No terrain: the height layer shows the crust's isostatic elevation.
    off = 0,
    /// Erosion runs alongside the tectonics, which also lift the terrain.
    coupled = 1,
    /// Tectonics frozen; the terrain erodes on its own.
    erosion_only = 2,
};

pub const Config = struct {
    /// Erosion steps per tectonic iteration; each covers myr_per_iteration / steps.
    steps_per_iteration: u32 = 2,
    /// Stream-power K, in m^(1−2m)/yr.
    k_erosion: f32 = 5e-8,
    m: f32 = 0.5,
    /// Hillslope diffusivity, m²/yr.
    kappa: f32 = 50,
    /// Runoff per texel, 0..1.
    rain: f32 = 1,
    /// Share of eroded thickness the crust floats back up (0 none, ~0.8 Airy).
    rebound: f32 = 0.75,
    /// Metres of fine-scale relief added at reset.
    roughness: f32 = 150,
    /// Gradient imposed across filled depressions (also sets how fast a lake
    /// rises when uplift raises its outlet).
    min_slope: f32 = 2e-5,
};

/// Depression-filling and accumulation passes per erosion step. Even, so the
/// ping-pong ends in the primary buffer.
const fill_passes = 16;
const accumulate_passes = 8;
/// Fill passes right after a reset, to drain most land before the first step.
const reset_fill_passes = 128;
/// Fixed-point units of flow per texel of rain. 64 × 5.3 M texels (sphere at
/// 512²) fits in a u32 with room to spare.
const flow_scale = 64;

/// Must match `TerrainParams` in terrain_common.wgsl.
pub const Params = extern struct {
    dt_years: f32 = 0,
    k_erosion: f32 = 0,
    m: f32 = 0.5,
    kappa: f32 = 0,
    rain: f32 = 1,
    flow_scale: f32 = flow_scale,
    texel_area: f32 = 0,
    km_per_unit: f32 = 0,
    min_slope: f32 = 0,
    grey_range: f32 = 6000,
    flags: u32 = 0,
    river_texels: f32 = 100,
    seed: u32 = 0,
    rebound: f32 = 0,
    roughness: f32 = 0,
    _pad: f32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Params) == 64);
}

pub const flag_land_only: u32 = 1;
pub const flag_rivers: u32 = 2;

pub const Terrain = struct {
    grid: Grid,
    config: Config = .{},
    params: Params = .{},
    params_buffer: c.WGPUBuffer,

    height: c.WGPUBuffer,
    height_next: c.WGPUBuffer,
    water: c.WGPUBuffer,
    water_next: c.WGPUBuffer,
    receiver: c.WGPUBuffer,
    flow: c.WGPUBuffer,
    flow_next: c.WGPUBuffer,
    /// Erosion since the last plate keyframe, fixed in space (m).
    delta: c.WGPUBuffer,

    init_pipeline: c.WGPUComputePipeline,
    compose_pipeline: c.WGPUComputePipeline,
    fold_pipeline: c.WGPUComputePipeline,
    fill_pipeline: c.WGPUComputePipeline,
    route_pipeline: c.WGPUComputePipeline,
    accumulate_pipeline: c.WGPUComputePipeline,
    erode_pipeline: c.WGPUComputePipeline,
    display_pipeline: c.WGPUComputePipeline,
    init_group: c.WGPUBindGroup,
    compose_group: c.WGPUBindGroup,
    fold_group: c.WGPUBindGroup,
    /// [0] water → water_next, [1] the reverse; likewise for accumulation.
    fill_groups: [2]c.WGPUBindGroup,
    route_group: c.WGPUBindGroup,
    accumulate_groups: [2]c.WGPUBindGroup,
    erode_group: c.WGPUBindGroup,
    display_group: c.WGPUBindGroup,

    steps: u64 = 0,
    /// Simulated years of erosion since the last reset.
    years: f64 = 0,
    /// Tectonic time the terrain was reset at.
    reset_myr: f64 = 0,

    /// `plates` provides the topology, the crust it starts from and the
    /// display buffer it colours into; it must outlive the terrain.
    pub fn init(gpu: *Gpu, plates: *const Plates) Terrain {
        const grid = plates.grid;
        const texels = grid.totalTexels(plates_mod.halo);
        const storage = c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst | c.WGPUBufferUsage_CopySrc;
        var self: Terrain = .{
            .grid = grid,
            .params_buffer = gpu.buffer("terrain params", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(Params)),
            .height = gpu.buffer("height", storage, texels * 4),
            .height_next = gpu.buffer("height next", storage, texels * 4),
            .water = gpu.buffer("water", storage, texels * 4),
            .water_next = gpu.buffer("water next", storage, texels * 4),
            .receiver = gpu.buffer("receiver", storage, texels * 4),
            .flow = gpu.buffer("flow", storage, texels * 4),
            .flow_next = gpu.buffer("flow next", storage, texels * 4),
            .delta = gpu.buffer("erosion since keyframe", storage, texels * 4),
            .init_pipeline = gpu.computePipeline("terrain init", shader(grid.kind, "terrain_init.wgsl")),
            .compose_pipeline = gpu.computePipeline("terrain compose", shader(grid.kind, "terrain_compose.wgsl")),
            .fold_pipeline = gpu.computePipeline("terrain fold", shader(grid.kind, "terrain_fold.wgsl")),
            .fill_pipeline = gpu.computePipeline("terrain fill", shader(grid.kind, "terrain_fill.wgsl")),
            .route_pipeline = gpu.computePipeline("terrain route", shader(grid.kind, "terrain_route.wgsl")),
            .accumulate_pipeline = gpu.computePipeline("terrain accumulate", shader(grid.kind, "terrain_accumulate.wgsl")),
            .erode_pipeline = gpu.computePipeline("terrain erode", shader(grid.kind, "terrain_erode.wgsl")),
            .display_pipeline = gpu.computePipeline("terrain display", shader(grid.kind, "terrain_display.wgsl")),
            .init_group = undefined,
            .compose_group = undefined,
            .fold_group = undefined,
            .fill_groups = undefined,
            .route_group = undefined,
            .accumulate_groups = undefined,
            .erode_group = undefined,
            .display_group = undefined,
        };
        const topo: Gpu.Binding = .{ .buffer = plates.topology };
        const params: Gpu.Binding = .{ .buffer = self.params_buffer };
        const b = struct {
            fn of(buf: c.WGPUBuffer) Gpu.Binding {
                return .{ .buffer = buf };
            }
        }.of;
        self.init_group = group(gpu, self.init_pipeline, &.{ topo, params, b(plates.cur_crust), b(plates.key_crust), b(self.height), b(self.water), b(self.flow), b(self.delta) });
        self.compose_group = group(gpu, self.compose_pipeline, &.{ topo, .none, b(plates.cur_crust), b(self.delta), b(self.height), b(self.water) });
        self.fold_group = group(gpu, self.fold_pipeline, &.{ topo, .none, b(plates.cur_crust), b(plates.key_crust), b(self.delta) });
        self.fill_groups = .{
            group(gpu, self.fill_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.water_next) }),
            group(gpu, self.fill_pipeline, &.{ topo, params, b(self.height), b(self.water_next), b(self.water) }),
        };
        self.route_group = group(gpu, self.route_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.receiver) });
        self.accumulate_groups = .{
            group(gpu, self.accumulate_pipeline, &.{ topo, params, b(self.height), b(self.receiver), b(self.flow), b(self.flow_next) }),
            group(gpu, self.accumulate_pipeline, &.{ topo, params, b(self.height), b(self.receiver), b(self.flow_next), b(self.flow) }),
        };
        self.erode_group = group(gpu, self.erode_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.receiver), b(self.flow), b(self.height_next), b(self.delta) });
        self.display_group = group(gpu, self.display_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.flow), b(plates.display) });
        return self;
    }

    fn group(gpu: *Gpu, pipeline: c.WGPUComputePipeline, bindings: []const Gpu.Binding) c.WGPUBindGroup {
        const layout = c.wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(layout);
        return gpu.bindGroup(layout, bindings);
    }

    pub fn deinit(self: *Terrain) void {
        for ([_]c.WGPUBindGroup{
            self.init_group,           self.compose_group,        self.fold_group,  self.fill_groups[0], self.fill_groups[1], self.route_group,
            self.accumulate_groups[0], self.accumulate_groups[1], self.erode_group, self.display_group,
        }) |g| c.wgpuBindGroupRelease(g);
        for ([_]c.WGPUComputePipeline{
            self.init_pipeline,       self.compose_pipeline, self.fold_pipeline,    self.fill_pipeline, self.route_pipeline,
            self.accumulate_pipeline, self.erode_pipeline,   self.display_pipeline,
        }) |p| c.wgpuComputePipelineRelease(p);
        for ([_]c.WGPUBuffer{
            self.params_buffer, self.height, self.height_next, self.water, self.water_next,
            self.receiver,      self.flow,   self.flow_next,   self.delta,
        }) |buf| c.wgpuBufferRelease(buf);
    }

    pub fn fieldBytes(self: *const Terrain) u64 {
        var total: u64 = 0;
        for ([_]c.WGPUBuffer{ self.height, self.height_next, self.water, self.water_next, self.receiver, self.flow, self.flow_next, self.delta }) |buf|
            total += c.wgpuBufferGetSize(buf);
        return total;
    }

    /// Erosion time per tectonic iteration is split into this many steps.
    fn stepYears(self: *const Terrain, plates: *const Plates) f64 {
        return @as(f64, plates.config.myr_per_iteration) * 1e6 / @as(f64, @floatFromInt(@max(1, self.config.steps_per_iteration)));
    }

    fn writeParams(self: *Terrain, gpu: *Gpu, plates: *const Plates) void {
        const km: f64 = plates_mod.kmPerUnit(self.grid.kind, plates.config);
        const area_units: f64 = switch (self.grid.kind) {
            .sphere => 4 * std.math.pi,
            .torus => 1,
        };
        const texels: f64 = @floatFromInt(@as(u64, self.grid.n) * self.grid.n * self.grid.tileCount());
        self.params.dt_years = @floatCast(self.stepYears(plates));
        self.params.k_erosion = self.config.k_erosion;
        self.params.m = self.config.m;
        self.params.kappa = self.config.kappa;
        self.params.rain = self.config.rain;
        self.params.texel_area = @floatCast(area_units * km * km * 1e6 / texels);
        self.params.km_per_unit = @floatCast(km);
        self.params.min_slope = self.config.min_slope;
        self.params.seed = plates.config.seed;
        self.params.rebound = self.config.rebound;
        self.params.roughness = self.config.roughness;
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));
    }

    /// Restarts the terrain from the current crust.
    pub fn reset(self: *Terrain, gpu: *Gpu, plates: *const Plates) void {
        self.writeParams(gpu, plates);
        self.steps = 0;
        self.years = 0;
        self.reset_myr = plates.simTimeMyr();
        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        self.dispatch(pass, self.init_pipeline, self.init_group);
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
        self.recordHydrology(encoder, reset_fill_passes);
        submit(gpu, encoder);
    }

    /// Water surface, flow directions and discharge for the current height:
    /// `fill` depression-filling passes (even), routing, then accumulation.
    fn recordHydrology(self: *Terrain, encoder: c.WGPUCommandEncoder, fill: usize) void {
        var pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        for (0..fill) |i| self.dispatch(pass, self.fill_pipeline, self.fill_groups[i % 2]);
        self.dispatch(pass, self.route_pipeline, self.route_group);
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);

        // Accumulation scatters with atomics into a cleared buffer.
        for (0..accumulate_passes) |i| {
            const dst = if (i % 2 == 0) self.flow_next else self.flow;
            c.wgpuCommandEncoderClearBuffer(encoder, dst, 0, c.wgpuBufferGetSize(dst));
            pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
            self.dispatch(pass, self.accumulate_pipeline, self.accumulate_groups[i % 2]);
            c.wgpuComputePassEncoderEnd(pass);
            c.wgpuComputePassEncoderRelease(pass);
        }
    }

    /// Follows a plate iteration: at a keyframe (`keyframe`: the plates just
    /// renewed it) folds `delta` into the crust, then re-composes the height.
    pub fn followTectonics(self: *Terrain, gpu: *Gpu, keyframe: bool) void {
        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        if (keyframe) self.dispatch(pass, self.fold_pipeline, self.fold_group);
        self.dispatch(pass, self.compose_pipeline, self.compose_group);
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
        submit(gpu, encoder);
    }

    /// Runs `count` erosion steps (each myr_per_iteration / steps_per_iteration).
    pub fn advance(self: *Terrain, gpu: *Gpu, plates: *const Plates, count: u32) void {
        if (count == 0) return;
        self.writeParams(gpu, plates);
        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);
        for (0..count) |_| {
            // Erode with the current drainage, then bring the water, routing
            // and discharge up to date with the new height (so the display
            // and the next step both see a consistent state).
            const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
            self.dispatch(pass, self.erode_pipeline, self.erode_group);
            c.wgpuComputePassEncoderEnd(pass);
            c.wgpuComputePassEncoderRelease(pass);
            c.wgpuCommandEncoderCopyBufferToBuffer(encoder, self.height_next, 0, self.height, 0, c.wgpuBufferGetSize(self.height));
            self.recordHydrology(encoder, fill_passes);
            self.steps += 1;
            self.years += self.params.dt_years;
        }
        submit(gpu, encoder);
    }

    /// Records the height layer into the plates' display buffer.
    pub fn recordDisplay(self: *Terrain, gpu: *Gpu, encoder: c.WGPUCommandEncoder, options: plates_mod.DisplayOptions) void {
        self.params.grey_range = options.grey_range;
        self.params.flags = (if (options.land_only) flag_land_only else 0) | (if (options.rivers) flag_rivers else 0);
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        gpu_mod.dispatchTiles(pass, self.display_pipeline, self.display_group, self.grid.n + 2 * plates_mod.halo, self.grid.tileCount());
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
    }

    fn dispatch(self: *const Terrain, pass: c.WGPUComputePassEncoder, pipeline: c.WGPUComputePipeline, g: c.WGPUBindGroup) void {
        gpu_mod.dispatchTiles(pass, pipeline, g, self.grid.n, self.grid.tileCount());
    }

    fn submit(gpu: *Gpu, encoder: c.WGPUCommandEncoder) void {
        const commands = c.wgpuCommandEncoderFinish(encoder, null);
        defer c.wgpuCommandBufferRelease(commands);
        c.wgpuQueueSubmit(gpu.queue, 1, &commands);
    }
};
