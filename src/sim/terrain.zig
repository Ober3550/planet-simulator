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
//!   - stream-power erosion (E = K·A^m·S, implicit) plus hillslope diffusion;
//!   - flexural isostasy: the crust floats up under the smoothed load
//!     removed, and the compensated part thins the crust.
//! The height is composed from the crust: its isostatic elevation (from its
//! thickness), plus a terrain offset the crust carries in `crust.w`, plus
//! `delta`, the surface change since the last plate keyframe, which is fixed
//! in space. At each keyframe `delta` and `delta_thick` are folded into the
//! crust's offset and thickness, so the terrain moves with the plates exactly
//! like crust age. Coupled to running tectonics, each tectonic iteration re-composes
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
    /// Flexural length scale (km): the Gaussian sigma over which the crust
    /// supports a load before isostasy compensates it. 0 is local Airy
    /// isostasy. ~60 km matches an elastic thickness of ~25 km.
    flexure_km: f32 = 60,
    /// Metres of fine-scale relief added at reset.
    roughness: f32 = 150,
    /// Gradient imposed across filled depressions (also sets how fast a lake
    /// rises when uplift raises its outlet).
    min_slope: f32 = 2e-5,
    /// Evaporation from a lake's surface per unit area, in units of the
    /// runoff from land (`rain`). Earth: open water ~1.2 m/yr against land
    /// runoff ~0.3 m/yr, so ~4. A lake whose inflow cannot supply it stands
    /// below its spill point (terrain_lake.wgsl); 0 fills every depression.
    evaporation: f32 = 4,
};

/// Depression-filling and accumulation passes per erosion step. Even, so the
/// ping-pong ends in the primary buffer.
const fill_passes = 16;
/// Reset passes before them (even), how far a rising lake's reset spreads
/// per step, in texels.
const reset_passes = 8;
const accumulate_passes = 8;
/// Lake labelling passes per step (even, ping-pong); with pointer jumping
/// they label lakes far wider than this many texels.
const label_passes = 16;
const lake_stats = 5;
/// Fill passes right after a reset, to drain most land before the first step.
const reset_fill_passes = 128;
/// Fixed-point units of flow per texel of rain. 64 × 5.3 M texels (sphere at
/// 512²) fits in a u32 with room to spare.
const flow_scale = 64;
/// Cap on flexure blur passes per step; strides 1, 2, …, 64 reach a sigma of
/// ~52 texels.
const max_flexure_passes = 7;

/// Must match `TerrainParams` in terrain_common.wgsl.
pub const Params = extern struct {
    dt_years: f32 = 0,
    k_erosion: f32 = 5e-8,
    m: f32 = 0.5,
    kappa: f32 = 50,
    rain: f32 = 1,
    flow_scale: f32 = flow_scale,
    texel_area: f32 = 0,
    km_per_unit: f32 = 0,
    min_slope: f32 = 0,
    grey_range: f32 = 6000,
    flags: u32 = 0,
    river_texels: f32 = 100,
    seed: u32 = 0,
    grey_knee: f32 = 300,
    roughness: f32 = 0,
    evaporation: f32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Params) == 64);
}

pub const flag_land_only: u32 = 1;
pub const flag_rivers: u32 = 2;
const grey_mode_shift = 2;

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
    /// Lake labels (ping-pong), per-lake statistics and state, and the lake
    /// surface (terrain_lake.wgsl).
    lake_label: [2]c.WGPUBuffer,
    lake_stats: c.WGPUBuffer,
    lake_state: c.WGPUBuffer,
    lake: c.WGPUBuffer,
    /// Surface change since the last plate keyframe, fixed in space (m).
    delta: c.WGPUBuffer,
    /// Compensated load change since the keyframe (m of rock): crust thickness.
    delta_thick: c.WGPUBuffer,
    /// The current step's load change, and its flexural smoothing (ping-pong).
    load: c.WGPUBuffer,
    smooth: [2]c.WGPUBuffer,

    init_pipeline: c.WGPUComputePipeline,
    compose_pipeline: c.WGPUComputePipeline,
    fold_pipeline: c.WGPUComputePipeline,
    fill_pipeline: c.WGPUComputePipeline,
    reset_pipeline: c.WGPUComputePipeline,
    route_pipeline: c.WGPUComputePipeline,
    accumulate_pipeline: c.WGPUComputePipeline,
    lake_pipelines: [7]c.WGPUComputePipeline,
    /// label_init, label_step ×2, stats, inflow, wet, finalize, surface.
    lake_groups: [8]c.WGPUBindGroup,
    erode_pipeline: c.WGPUComputePipeline,
    flex_pipeline: c.WGPUComputePipeline,
    isostasy_pipeline: c.WGPUComputePipeline,
    display_pipeline: c.WGPUComputePipeline,
    hist_pipeline: c.WGPUComputePipeline,
    hist_group: c.WGPUBindGroup,
    init_group: c.WGPUBindGroup,
    compose_group: c.WGPUBindGroup,
    fold_group: c.WGPUBindGroup,
    /// [0] water → water_next, [1] the reverse; likewise for accumulation.
    fill_groups: [2]c.WGPUBindGroup,
    reset_groups: [2]c.WGPUBindGroup,
    route_group: c.WGPUBindGroup,
    accumulate_groups: [2]c.WGPUBindGroup,
    erode_group: c.WGPUBindGroup,
    /// Per blur pass k: its stride (a vec4i uniform), and its bind group:
    /// pass 0 reads load, then the passes ping-pong smooth[0] and smooth[1].
    flex_strides: [max_flexure_passes]c.WGPUBuffer,
    flex_groups: [max_flexure_passes]c.WGPUBindGroup,
    flex_passes: u32 = 0,
    /// Isostasy reading the smoothed load from load (no flexure), smooth[0], smooth[1].
    isostasy_groups: [3]c.WGPUBindGroup,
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
            .lake_label = .{ gpu.buffer("lake label a", storage, texels * 4), gpu.buffer("lake label b", storage, texels * 4) },
            .lake_stats = gpu.buffer("lake stats", storage, texels * 4 * lake_stats),
            .lake_state = gpu.buffer("lake state", storage, texels * 16),
            .lake = gpu.buffer("lake surface", storage, texels * 4),
            .delta = gpu.buffer("terrain change since keyframe", storage, texels * 4),
            .delta_thick = gpu.buffer("thickness change since keyframe", storage, texels * 4),
            .load = gpu.buffer("load change", storage, texels * 4),
            .smooth = .{ gpu.buffer("smoothed load a", storage, texels * 4), gpu.buffer("smoothed load b", storage, texels * 4) },
            .init_pipeline = gpu.computePipeline("terrain init", shader(grid.kind, "terrain_init.wgsl")),
            .compose_pipeline = gpu.computePipeline("terrain compose", shader(grid.kind, "terrain_compose.wgsl")),
            .fold_pipeline = gpu.computePipeline("terrain fold", shader(grid.kind, "terrain_fold.wgsl")),
            .fill_pipeline = gpu.computePipeline("terrain fill", shader(grid.kind, "terrain_fill.wgsl")),
            .reset_pipeline = gpu.computePipelineEntry("terrain fill reset", shader(grid.kind, "terrain_fill.wgsl"), "reset"),
            .route_pipeline = gpu.computePipeline("terrain route", shader(grid.kind, "terrain_route.wgsl")),
            .accumulate_pipeline = gpu.computePipeline("terrain accumulate", shader(grid.kind, "terrain_accumulate.wgsl")),
            .lake_pipelines = .{
                gpu.computePipelineEntry("lake label init", shader(grid.kind, "terrain_lake.wgsl"), "label_init"),
                gpu.computePipelineEntry("lake label step", shader(grid.kind, "terrain_lake.wgsl"), "label_step"),
                gpu.computePipelineEntry("lake stats", shader(grid.kind, "terrain_lake.wgsl"), "stats_pass"),
                gpu.computePipelineEntry("lake inflow", shader(grid.kind, "terrain_lake.wgsl"), "inflow_pass"),
                gpu.computePipelineEntry("lake wet", shader(grid.kind, "terrain_lake.wgsl"), "wet_pass"),
                gpu.computePipelineEntry("lake finalize", shader(grid.kind, "terrain_lake.wgsl"), "finalize"),
                gpu.computePipelineEntry("lake surface", shader(grid.kind, "terrain_lake.wgsl"), "surface_pass"),
            },
            .lake_groups = undefined,
            .erode_pipeline = gpu.computePipeline("terrain erode", shader(grid.kind, "terrain_erode.wgsl")),
            .flex_pipeline = gpu.computePipeline("terrain flex", shader(grid.kind, "terrain_flex.wgsl")),
            .isostasy_pipeline = gpu.computePipeline("terrain isostasy", shader(grid.kind, "terrain_isostasy.wgsl")),
            .display_pipeline = gpu.computePipeline("terrain display", shader(grid.kind, "terrain_display.wgsl")),
            .hist_pipeline = gpu.computePipeline("terrain histogram", shader(grid.kind, "terrain_histogram.wgsl")),
            .hist_group = undefined,
            .init_group = undefined,
            .compose_group = undefined,
            .fold_group = undefined,
            .fill_groups = undefined,
            .reset_groups = undefined,
            .route_group = undefined,
            .accumulate_groups = undefined,
            .erode_group = undefined,
            .flex_strides = undefined,
            .flex_groups = undefined,
            .isostasy_groups = undefined,
            .display_group = undefined,
        };
        const topo: Gpu.Binding = .{ .buffer = plates.topology };
        const params: Gpu.Binding = .{ .buffer = self.params_buffer };
        const b = struct {
            fn of(buf: c.WGPUBuffer) Gpu.Binding {
                return .{ .buffer = buf };
            }
        }.of;
        self.init_group = group(gpu, self.init_pipeline, &.{ topo, params, b(plates.cur_crust), b(plates.key_crust), b(self.height), b(self.water), b(self.flow), b(self.delta), b(self.delta_thick), b(plates.cur_sediment) });
        self.compose_group = group(gpu, self.compose_pipeline, &.{ topo, .none, b(plates.cur_crust), b(self.delta), b(self.height), b(self.water), b(plates.cur_sediment) });
        self.fold_group = group(gpu, self.fold_pipeline, &.{ topo, .none, b(plates.cur_crust), b(plates.key_crust), b(self.delta), b(self.delta_thick) });
        self.fill_groups = .{
            group(gpu, self.fill_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.water_next) }),
            group(gpu, self.fill_pipeline, &.{ topo, params, b(self.height), b(self.water_next), b(self.water) }),
        };
        self.reset_groups = .{
            group(gpu, self.reset_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.water_next) }),
            group(gpu, self.reset_pipeline, &.{ topo, params, b(self.height), b(self.water_next), b(self.water) }),
        };
        self.route_group = group(gpu, self.route_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.receiver), b(self.flow) });
        const lab = self.lake_label[0];
        self.accumulate_groups = .{
            group(gpu, self.accumulate_pipeline, &.{ topo, params, b(self.height), b(self.receiver), b(self.flow), b(self.flow_next), b(lab), b(self.lake_state) }),
            group(gpu, self.accumulate_pipeline, &.{ topo, params, b(self.height), b(self.receiver), b(self.flow_next), b(self.flow), b(lab), b(self.lake_state) }),
        };
        // Bindings: 2 height, 3 water, 4 flow, 5 receiver, 6 label_src, 7 label,
        // 8 stats, 9 state, 10 surface. Labels end in lake_label[0].
        const lp = self.lake_pipelines;
        self.lake_groups = .{
            group(gpu, lp[0], &.{ topo, .none, b(self.height), b(self.water), .none, .none, .none, b(lab) }),
            group(gpu, lp[1], &.{ topo, .none, .none, .none, .none, .none, b(lab), b(self.lake_label[1]) }),
            group(gpu, lp[1], &.{ topo, .none, .none, .none, .none, .none, b(self.lake_label[1]), b(lab) }),
            group(gpu, lp[2], &.{ topo, .none, b(self.height), b(self.water), .none, .none, .none, b(lab), b(self.lake_stats) }),
            group(gpu, lp[3], &.{ topo, params, b(self.height), .none, b(self.flow), b(self.receiver), .none, b(lab), b(self.lake_stats), b(self.lake_state) }),
            group(gpu, lp[4], &.{ topo, .none, b(self.height), .none, .none, .none, .none, b(lab), b(self.lake_stats), b(self.lake_state) }),
            group(gpu, lp[5], &.{ topo, params, .none, .none, .none, .none, .none, b(lab), b(self.lake_stats), b(self.lake_state) }),
            group(gpu, lp[6], &.{ topo, .none, b(self.height), .none, .none, .none, .none, b(lab), .none, b(self.lake_state), b(self.lake) }),
        };
        self.erode_group = group(gpu, self.erode_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.receiver), b(self.flow), b(self.height_next), b(self.load) });
        for (&self.flex_strides, &self.flex_groups, 0..) |*stride, *g, k| {
            stride.* = gpu.buffer("flexure stride", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, 16);
            const src = if (k == 0) self.load else self.smooth[(k + 1) % 2];
            g.* = group(gpu, self.flex_pipeline, &.{ topo, .none, b(src), b(self.smooth[k % 2]), b(stride.*) });
        }
        for (&self.isostasy_groups, [_]c.WGPUBuffer{ self.load, self.smooth[0], self.smooth[1] }) |*g, smoothed|
            g.* = group(gpu, self.isostasy_pipeline, &.{ topo, .none, b(self.height_next), b(smoothed), b(self.height), b(self.delta), b(self.delta_thick) });
        self.display_group = group(gpu, self.display_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.flow), b(plates.display), b(plates.cdf), b(self.lake) });
        self.hist_group = group(gpu, self.hist_pipeline, &.{ topo, .none, b(self.height), b(plates.hist) });
        return self;
    }

    fn group(gpu: *Gpu, pipeline: c.WGPUComputePipeline, bindings: []const Gpu.Binding) c.WGPUBindGroup {
        const layout = c.wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(layout);
        return gpu.bindGroup(layout, bindings);
    }

    pub fn deinit(self: *Terrain) void {
        for ([_]c.WGPUBindGroup{
            self.init_group,           self.compose_group,        self.fold_group,  self.fill_groups[0], self.fill_groups[1], self.reset_groups[0], self.reset_groups[1], self.route_group,
            self.accumulate_groups[0], self.accumulate_groups[1], self.erode_group, self.display_group,
        }) |g| c.wgpuBindGroupRelease(g);
        for (self.flex_groups ++ self.isostasy_groups ++ self.lake_groups) |g| c.wgpuBindGroupRelease(g);
        for (self.lake_pipelines) |p| c.wgpuComputePipelineRelease(p);
        for ([_]c.WGPUBuffer{ self.lake_label[0], self.lake_label[1], self.lake_stats, self.lake_state, self.lake }) |buf| c.wgpuBufferRelease(buf);
        c.wgpuBindGroupRelease(self.hist_group);
        c.wgpuComputePipelineRelease(self.hist_pipeline);
        for (self.flex_strides) |buf| c.wgpuBufferRelease(buf);
        for ([_]c.WGPUComputePipeline{
            self.init_pipeline,       self.compose_pipeline, self.fold_pipeline,    self.fill_pipeline, self.reset_pipeline, self.route_pipeline,
            self.accumulate_pipeline, self.erode_pipeline,   self.display_pipeline, self.flex_pipeline, self.isostasy_pipeline,
        }) |p| c.wgpuComputePipelineRelease(p);
        for ([_]c.WGPUBuffer{
            self.params_buffer, self.height, self.height_next, self.water, self.water_next,
            self.receiver,      self.flow,   self.flow_next,   self.delta,
            self.delta_thick,   self.load,   self.smooth[0],   self.smooth[1],
        }) |buf| c.wgpuBufferRelease(buf);
    }

    pub fn fieldBytes(self: *const Terrain) u64 {
        var total: u64 = 0;
        for ([_]c.WGPUBuffer{ self.height, self.height_next, self.water, self.water_next, self.receiver, self.flow, self.flow_next, self.delta, self.delta_thick, self.load, self.smooth[0], self.smooth[1], self.lake_label[0], self.lake_label[1], self.lake_stats, self.lake_state, self.lake }) |buf|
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
        self.params.roughness = self.config.roughness;
        self.params.evaporation = self.config.evaporation;
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));
        self.writeFlexure(gpu);
    }

    /// Blur strides approximating a Gaussian of variance `variance` texels²:
    /// strides 1, 2, 4, … while they fit (each adds stride² / 2), then one
    /// pass for the remainder. Returns the number of passes.
    pub fn flexurePlan(variance: f32, strides: *[max_flexure_passes]i32) u32 {
        var acc: f32 = 0;
        var count: u32 = 0;
        var s: f32 = 1;
        while (count < max_flexure_passes and acc + 0.5 * s * s <= variance) : (s *= 2) {
            strides[count] = @intFromFloat(s);
            acc += 0.5 * s * s;
            count += 1;
        }
        const rest = variance - acc;
        if (count < max_flexure_passes and rest > 0.25) {
            strides[count] = @intFromFloat(@max(1, @round(@sqrt(2 * rest))));
            count += 1;
        }
        return count;
    }

    fn writeFlexure(self: *Terrain, gpu: *Gpu) void {
        const texel_km = @sqrt(self.params.texel_area) / 1000;
        const r = if (texel_km > 0) self.config.flexure_km / texel_km else 0;
        var strides: [max_flexure_passes]i32 = undefined;
        self.flex_passes = flexurePlan(r * r, &strides);
        for (strides[0..self.flex_passes], self.flex_strides[0..self.flex_passes]) |stride, buf| {
            const v = [4]i32{ stride, 0, 0, 0 };
            c.wgpuQueueWriteBuffer(gpu.queue, buf, 0, &v, @sizeOf(@TypeOf(v)));
        }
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
        self.recordHydrology(encoder, 0, reset_fill_passes);
        submit(gpu, encoder);
    }

    /// Water surface, flow directions and discharge for the current height:
    /// `resets` and `fill` depression-filling passes (each even), routing, then
    /// accumulation.
    fn recordHydrology(self: *Terrain, encoder: c.WGPUCommandEncoder, resets: usize, fill: usize) void {
        var pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        for (0..resets) |i| self.dispatch(pass, self.reset_pipeline, self.reset_groups[i % 2]);
        for (0..fill) |i| self.dispatch(pass, self.fill_pipeline, self.fill_groups[i % 2]);
        self.dispatch(pass, self.route_pipeline, self.route_group);
        // Lakes at their water balance, from the previous step's discharge.
        self.dispatch(pass, self.lake_pipelines[0], self.lake_groups[0]);
        for (0..label_passes) |i| self.dispatch(pass, self.lake_pipelines[1], self.lake_groups[1 + i % 2]);
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
        c.wgpuCommandEncoderClearBuffer(encoder, self.lake_stats, 0, c.wgpuBufferGetSize(self.lake_stats));
        pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        for (2..7) |k| self.dispatch(pass, self.lake_pipelines[k], self.lake_groups[k + 1]);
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
        const flex = self.flex_passes;
        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);
        for (0..count) |_| {
            // Erode with the current drainage, then bring the water, routing
            // and discharge up to date with the new height (so the display
            // and the next step both see a consistent state).
            // Then the crust responds to the load change, smoothed over
            // the flexural length, which also replaces the height.
            const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
            self.dispatch(pass, self.erode_pipeline, self.erode_group);
            for (self.flex_groups[0..flex]) |g| self.dispatch(pass, self.flex_pipeline, g);
            // The last pass wrote smooth[(flex − 1) % 2]; isostasy group 0 reads load.
            const result: usize = if (flex == 0) 0 else 1 + (flex - 1) % 2;
            self.dispatch(pass, self.isostasy_pipeline, self.isostasy_groups[result]);
            c.wgpuComputePassEncoderEnd(pass);
            c.wgpuComputePassEncoderRelease(pass);
            self.recordHydrology(encoder, reset_passes, fill_passes);
            self.steps += 1;
            self.years += self.params.dt_years;
        }
        submit(gpu, encoder);
    }

    /// Records the height layer into the plates' display buffer.
    pub fn recordDisplay(self: *Terrain, gpu: *Gpu, encoder: c.WGPUCommandEncoder, plates: *Plates, options: plates_mod.DisplayOptions) void {
        self.params.grey_range = options.grey_range;
        self.params.grey_knee = options.grey_knee;
        self.params.flags = (if (options.land_only) flag_land_only else 0) | (if (options.rivers) flag_rivers else 0) |
            (@backingInt(options.grey_mode) << grey_mode_shift);
        if (options.grey_mode == .equalised) plates.recordEqualise(encoder, self.hist_pipeline, self.hist_group);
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

test "flexure plan matches the target variance" {
    var strides: [max_flexure_passes]i32 = undefined;
    try std.testing.expectEqual(@as(u32, 0), Terrain.flexurePlan(0, &strides));
    for ([_]f32{ 1, 4.6, 18.4, 100, 400 }) |v| {
        const count = Terrain.flexurePlan(v, &strides);
        var acc: f32 = 0;
        for (strides[0..count]) |s| acc += 0.5 * @as(f32, @floatFromInt(s * s));
        try std.testing.expect(@abs(acc - v) <= 0.35 * v);
    }
}
