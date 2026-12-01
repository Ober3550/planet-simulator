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
    /// Stream-power K, in m^(1−2m)/yr, at `k_reference_km` texels. 1.5e-7
    /// gives Earth's inland relief and largest drainage basins, at half
    /// Earth's mean denudation; higher K denudes faster but shrinks the
    /// basins (plan-erosion.md, E1).
    k_erosion: f32 = 1.5e-7,
    m: f32 = 0.5,
    /// K is scaled by (texel / k_reference_km)^k_resolution_exponent so the
    /// same setting gives the same denudation at any resolution. Measured
    /// (sphere, 100 Myr, 56/28/14 km texels): at fixed K, denudation grows
    /// ~texel^0.45 (coarser texels erode faster: the implicit step cuts each
    /// texel towards its receiver whatever the texel size), so the exponent
    /// is −0.45, not the +(1 − m) that shallower coarse slopes suggest.
    k_resolution_exponent: f32 = -0.45,
    k_reference_km: f32 = 27.9,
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
    /// potential evaporation where it lies (`pet_ratio`): open water
    /// evaporates at about the potential rate. A lake whose inflow cannot
    /// supply it stands below its spill point (terrain_lake.wgsl); 0 fills
    /// every depression.
    evaporation: f32 = 1,
    /// Davy & Lague deposition coefficient G: a river deposits G / (its
    /// drainage in texels) of its sediment flux per texel; ~1 (Yuan et al.
    /// 2019). 0 is detachment-limited (rock leaves the system).
    deposition: f32 = 1,
    /// Marine sediment fills up to this depth below sea level (m): wave
    /// base, the shelf.
    shelf_m: f32 = 100,
    /// Steepest gradient marine sediment builds: the continental slope (~3°).
    marine_slope: f32 = 0.05,
    /// Orographic rain (terrain_rain.wgsl, plan-erosion.md E3): rain over
    /// flat land fades inland over this distance.
    rain_length_km: f32 = 1500,
    /// Rise that rains out 1 − 1/e of the moisture: water vapour's scale
    /// height.
    vapour_m: f32 = 5000,
    /// Air lifted over a range stays dry until lifted that high again; the
    /// level sinks back to the ground over this distance.
    lift_relax_km: f32 = 500,
    /// Share of the air each texel receives from all its neighbours rather
    /// than from upwind (eddies, weather systems).
    eddy: f32 = 0.3,
    /// Moisture floor, as a share of sea air: air sinking from aloft and the
    /// free troposphere, so no land is entirely without rain.
    background_moisture: f32 = 0.15,
    /// Potential evaporation at the equator over the mean land rain
    /// (terrain_rain.wgsl `runoff_pass`). Earth: ~1500 mm/yr in the tropics
    /// against ~800 mm/yr of rain on land.
    pet_ratio: f32 = 2,
    /// Fu's Budyko parameter: higher keeps more rain as runoff where wet.
    /// ~2.6 fits Earth's catchments (Zhang et al. 2004).
    budyko_w: f32 = 2.6,
    /// Torus wind direction, degrees from +x.
    wind_deg: f32 = 0,
    /// 0..1: how strongly sphere rain follows latitude (wet tropics, dry
    /// subtropics, wet mid-latitudes, dry poles).
    climate_bands: f32 = 1,
};

/// Depression filling starts from "unknown" every step and drains the land
/// one texel per pass from the coast (terrain_fill.wgsl), so its passes must
/// span the longest drainage path: this far, in km. Measured on the torus at
/// 100 Myr: a full fill converges in 79–87 passes of 39 km (~3400 km).
const fill_reach_km = 3000;
/// Accumulation passes per erosion step. Even, so the ping-pong ends in the
/// primary buffer.
const accumulate_passes = 8;
/// Lake labelling passes per step (even, ping-pong); with pointer jumping
/// they label lakes far wider than this many texels.
const label_passes = 16;
const lake_stats = 5;
/// Sediment transport passes per step (even, ping-pong).
const sediment_passes = 8;
/// Moisture passes per step (even, ping-pong): how far, in texels, the wind
/// carries moisture per step. It persists between steps; after a reset,
/// twice the fill passes carry it across continents.
const rain_passes = 8;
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
    deposition: f32 = 0,
    shelf_m: f32 = 0,
    marine_slope: f32 = 0,
    rain_base: f32 = 0,
    vapour_m: f32 = 0,
    wind_angle: f32 = 0,
    climate_bands: f32 = 0,
    lift_relax: f32 = 0,
    eddy: f32 = 0,
    background_moisture: f32 = 0,
    pet_ratio: f32 = 0,
    budyko_w: f32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Params) == 112);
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
    /// Sediment flux arriving at each texel (fixed point, ping-pong), the
    /// last step's fluvial incision, and since reset: rock eroded and
    /// deposited (m).
    sediment: [2]c.WGPUBuffer,
    /// Orographic rain (E3): per texel upwind neighbours and latitude factor,
    /// moisture (ping-pong), and runoff in units of `rain`.
    wind: c.WGPUBuffer,
    moisture: [2]c.WGPUBuffer,
    rain: c.WGPUBuffer,
    /// Land total of rain and land texel count, to normalise runoff.
    rain_total: c.WGPUBuffer,
    /// Per texel: runoff (Budyko, from rain) and potential evaporation.
    runoff: c.WGPUBuffer,
    eroded: c.WGPUBuffer,
    eroded_total: c.WGPUBuffer,
    deposited_total: c.WGPUBuffer,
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
    clear_pipeline: c.WGPUComputePipeline,
    route_pipeline: c.WGPUComputePipeline,
    accumulate_pipeline: c.WGPUComputePipeline,
    sediment_pipeline: c.WGPUComputePipeline,
    sediment_groups: [2]c.WGPUBindGroup,
    wind_pipeline: c.WGPUComputePipeline,
    moisture_pipeline: c.WGPUComputePipeline,
    wind_group: c.WGPUBindGroup,
    moisture_groups: [2]c.WGPUBindGroup,
    rain_total_pipeline: c.WGPUComputePipeline,
    rain_total_group: c.WGPUBindGroup,
    runoff_pipeline: c.WGPUComputePipeline,
    runoff_group: c.WGPUBindGroup,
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
    clear_group: c.WGPUBindGroup,
    route_group: c.WGPUBindGroup,
    accumulate_groups: [2]c.WGPUBindGroup,
    erode_group: c.WGPUBindGroup,
    /// Per blur pass k: its stride (a vec4i uniform), and its bind group:
    /// pass 0 reads load, then the passes ping-pong smooth[0] and smooth[1].
    flex_strides: [max_flexure_passes]c.WGPUBuffer,
    flex_groups: [max_flexure_passes]c.WGPUBindGroup,
    flex_passes: u32 = 0,
    /// Depression-filling passes per step (even), from `fill_reach_km`.
    fill_passes: u32 = 2,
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
            .sediment = .{ gpu.buffer("sediment flux a", storage, texels * 4), gpu.buffer("sediment flux b", storage, texels * 4) },
            .wind = gpu.buffer("wind", storage, texels * 16),
            .moisture = .{ gpu.buffer("moisture a", storage, texels * 8), gpu.buffer("moisture b", storage, texels * 8) },
            .rain = gpu.buffer("rain", storage, texels * 4),
            .rain_total = gpu.buffer("rain total", storage, 16),
            .runoff = gpu.buffer("runoff", storage, texels * 8),
            .eroded = gpu.buffer("eroded this step", storage, texels * 4),
            .eroded_total = gpu.buffer("eroded since reset", storage, texels * 4),
            .deposited_total = gpu.buffer("deposited since reset", storage, texels * 4),
            .delta = gpu.buffer("terrain change since keyframe", storage, texels * 4),
            .delta_thick = gpu.buffer("thickness change since keyframe", storage, texels * 4),
            .load = gpu.buffer("load change", storage, texels * 4),
            .smooth = .{ gpu.buffer("smoothed load a", storage, texels * 4), gpu.buffer("smoothed load b", storage, texels * 4) },
            .init_pipeline = gpu.computePipeline("terrain init", shader(grid.kind, "terrain_init.wgsl")),
            .compose_pipeline = gpu.computePipeline("terrain compose", shader(grid.kind, "terrain_compose.wgsl")),
            .fold_pipeline = gpu.computePipeline("terrain fold", shader(grid.kind, "terrain_fold.wgsl")),
            .fill_pipeline = gpu.computePipeline("terrain fill", shader(grid.kind, "terrain_fill.wgsl")),
            .clear_pipeline = gpu.computePipelineEntry("terrain fill clear", shader(grid.kind, "terrain_fill.wgsl"), "clear"),
            .route_pipeline = gpu.computePipeline("terrain route", shader(grid.kind, "terrain_route.wgsl")),
            .accumulate_pipeline = gpu.computePipeline("terrain accumulate", shader(grid.kind, "terrain_accumulate.wgsl")),
            .sediment_pipeline = gpu.computePipeline("terrain sediment", shader(grid.kind, "terrain_sediment.wgsl")),
            .sediment_groups = undefined,
            .wind_pipeline = gpu.computePipelineEntry("terrain wind", shader(grid.kind, "terrain_rain.wgsl"), "wind_init"),
            .moisture_pipeline = gpu.computePipelineEntry("terrain moisture", shader(grid.kind, "terrain_rain.wgsl"), "moisture"),
            .wind_group = undefined,
            .moisture_groups = undefined,
            .rain_total_pipeline = gpu.computePipelineEntry("terrain rain total", shader(grid.kind, "terrain_rain.wgsl"), "rain_total"),
            .rain_total_group = undefined,
            .runoff_pipeline = gpu.computePipelineEntry("terrain runoff", shader(grid.kind, "terrain_rain.wgsl"), "runoff_pass"),
            .runoff_group = undefined,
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
            .clear_group = undefined,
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
        self.clear_group = group(gpu, self.clear_pipeline, &.{ topo, .none, b(self.height), .none, b(self.water) });
        self.route_group = group(gpu, self.route_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.receiver), b(self.flow) });
        const lab = self.lake_label[0];
        self.accumulate_groups = .{
            group(gpu, self.accumulate_pipeline, &.{ topo, params, b(self.height), b(self.receiver), b(self.flow), b(self.flow_next), b(lab), b(self.lake_state), b(self.runoff), b(self.rain_total) }),
            group(gpu, self.accumulate_pipeline, &.{ topo, params, b(self.height), b(self.receiver), b(self.flow_next), b(self.flow), b(lab), b(self.lake_state), b(self.runoff), b(self.rain_total) }),
        };
        // Bindings: 2 height, 3 water, 4 flow, 5 receiver, 6 label_src, 7 label,
        // 8 stats, 9 state, 10 surface, 11 runoff, 12 rain total. Labels end in lake_label[0].
        const lp = self.lake_pipelines;
        self.lake_groups = .{
            group(gpu, lp[0], &.{ topo, .none, b(self.height), b(self.water), .none, .none, .none, b(lab) }),
            group(gpu, lp[1], &.{ topo, .none, .none, .none, .none, .none, b(lab), b(self.lake_label[1]) }),
            group(gpu, lp[1], &.{ topo, .none, .none, .none, .none, .none, b(self.lake_label[1]), b(lab) }),
            group(gpu, lp[2], &.{ topo, .none, b(self.height), b(self.water), .none, .none, .none, b(lab), b(self.lake_stats) }),
            group(gpu, lp[3], &.{ topo, params, b(self.height), .none, b(self.flow), b(self.receiver), .none, b(lab), b(self.lake_stats), b(self.lake_state), .none, b(self.runoff), b(self.rain_total) }),
            group(gpu, lp[4], &.{ topo, .none, b(self.height), .none, .none, .none, .none, b(lab), b(self.lake_stats), b(self.lake_state) }),
            group(gpu, lp[5], &.{ topo, params, .none, .none, .none, .none, .none, b(lab), b(self.lake_stats), b(self.lake_state), .none, b(self.runoff), b(self.rain_total) }),
            group(gpu, lp[6], &.{ topo, .none, b(self.height), .none, .none, .none, .none, b(lab), .none, b(self.lake_state), b(self.lake) }),
        };
        self.erode_group = group(gpu, self.erode_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.receiver), b(self.flow), b(self.height_next), b(self.load), b(self.sediment[0]), b(self.eroded), b(self.eroded_total), b(self.deposited_total) });
        self.wind_group = group(gpu, self.wind_pipeline, &.{ topo, params, .none, b(self.wind) });
        self.moisture_groups = .{
            group(gpu, self.moisture_pipeline, &.{ topo, params, b(self.height), b(self.wind), b(self.moisture[0]), b(self.moisture[1]), b(self.rain) }),
            group(gpu, self.moisture_pipeline, &.{ topo, params, b(self.height), b(self.wind), b(self.moisture[1]), b(self.moisture[0]), b(self.rain) }),
        };
        self.rain_total_group = group(gpu, self.rain_total_pipeline, &.{ topo, .none, b(self.height), .none, .none, .none, b(self.rain), b(self.rain_total) });
        self.runoff_group = group(gpu, self.runoff_pipeline, &.{ topo, params, b(self.height), .none, .none, .none, b(self.rain), b(self.rain_total), b(self.runoff) });
        self.sediment_groups = .{
            group(gpu, self.sediment_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.receiver), b(self.flow), b(self.eroded), b(self.sediment[0]), b(self.sediment[1]) }),
            group(gpu, self.sediment_pipeline, &.{ topo, params, b(self.height), b(self.water), b(self.receiver), b(self.flow), b(self.eroded), b(self.sediment[1]), b(self.sediment[0]) }),
        };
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
            self.init_group,           self.compose_group,        self.fold_group,  self.fill_groups[0], self.fill_groups[1], self.clear_group, self.route_group,
            self.accumulate_groups[0], self.accumulate_groups[1], self.erode_group, self.display_group,
        }) |g| c.wgpuBindGroupRelease(g);
        for (self.flex_groups ++ self.isostasy_groups ++ self.lake_groups ++ self.sediment_groups ++ self.moisture_groups ++ [_]c.WGPUBindGroup{ self.wind_group, self.rain_total_group, self.runoff_group }) |g| c.wgpuBindGroupRelease(g);
        c.wgpuComputePipelineRelease(self.sediment_pipeline);
        c.wgpuComputePipelineRelease(self.wind_pipeline);
        c.wgpuComputePipelineRelease(self.moisture_pipeline);
        c.wgpuComputePipelineRelease(self.rain_total_pipeline);
        c.wgpuComputePipelineRelease(self.runoff_pipeline);
        for ([_]c.WGPUBuffer{ self.wind, self.moisture[0], self.moisture[1], self.rain, self.rain_total, self.runoff }) |buf| c.wgpuBufferRelease(buf);
        for ([_]c.WGPUBuffer{ self.sediment[0], self.sediment[1], self.eroded, self.eroded_total, self.deposited_total }) |buf| c.wgpuBufferRelease(buf);
        for (self.lake_pipelines) |p| c.wgpuComputePipelineRelease(p);
        for ([_]c.WGPUBuffer{ self.lake_label[0], self.lake_label[1], self.lake_stats, self.lake_state, self.lake }) |buf| c.wgpuBufferRelease(buf);
        c.wgpuBindGroupRelease(self.hist_group);
        c.wgpuComputePipelineRelease(self.hist_pipeline);
        for (self.flex_strides) |buf| c.wgpuBufferRelease(buf);
        for ([_]c.WGPUComputePipeline{
            self.init_pipeline,       self.compose_pipeline, self.fold_pipeline,    self.fill_pipeline, self.clear_pipeline, self.route_pipeline,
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
        for ([_]c.WGPUBuffer{ self.height, self.height_next, self.water, self.water_next, self.receiver, self.flow, self.flow_next, self.delta, self.delta_thick, self.load, self.smooth[0], self.smooth[1], self.lake_label[0], self.lake_label[1], self.lake_stats, self.lake_state, self.lake, self.sediment[0], self.sediment[1], self.eroded, self.eroded_total, self.deposited_total, self.wind, self.moisture[0], self.moisture[1], self.rain, self.rain_total, self.runoff }) |buf|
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
        const texel_km = @sqrt(area_units / texels) * km;
        self.params.k_erosion = @floatCast(self.config.k_erosion * std.math.pow(f64, texel_km / self.config.k_reference_km, self.config.k_resolution_exponent));
        self.params.m = self.config.m;
        self.params.kappa = self.config.kappa;
        self.params.rain = self.config.rain;
        self.params.texel_area = @floatCast(area_units * km * km * 1e6 / texels);
        self.fill_passes = 2 * @as(u32, @intFromFloat(@ceil(fill_reach_km / texel_km / 2)));
        self.params.km_per_unit = @floatCast(km);
        self.params.min_slope = self.config.min_slope;
        self.params.seed = plates.config.seed;
        self.params.roughness = self.config.roughness;
        self.params.evaporation = self.config.evaporation;
        self.params.deposition = self.config.deposition;
        self.params.shelf_m = self.config.shelf_m;
        self.params.marine_slope = self.config.marine_slope;
        self.params.rain_base = @floatCast(@min(texel_km / self.config.rain_length_km, 0.9));
        self.params.vapour_m = self.config.vapour_m;
        self.params.wind_angle = std.math.degreesToRadians(self.config.wind_deg);
        self.params.climate_bands = self.config.climate_bands;
        self.params.lift_relax = @floatCast(@min(texel_km / self.config.lift_relax_km, 1));
        self.params.eddy = self.config.eddy;
        self.params.background_moisture = self.config.background_moisture;
        self.params.pet_ratio = self.config.pet_ratio;
        self.params.budyko_w = self.config.budyko_w;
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
        for ([_]c.WGPUBuffer{ self.sediment[0], self.sediment[1], self.eroded, self.eroded_total, self.deposited_total, self.lake_state, self.moisture[0], self.moisture[1] }) |buf|
            c.wgpuCommandEncoderClearBuffer(encoder, buf, 0, c.wgpuBufferGetSize(buf));
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        self.dispatch(pass, self.init_pipeline, self.init_group);
        self.dispatch(pass, self.wind_pipeline, self.wind_group);
        // Carry moisture across the continents before the first step.
        for (0..2 * self.fill_passes) |i| self.dispatch(pass, self.moisture_pipeline, self.moisture_groups[i % 2]);
        c.wgpuComputePassEncoderEnd(pass);
        c.wgpuComputePassEncoderRelease(pass);
        self.recordHydrology(encoder);
        submit(gpu, encoder);
    }

    /// Water surface, flow directions and discharge for the current height:
    /// depression filling from scratch, routing, lakes, then accumulation.
    fn recordHydrology(self: *Terrain, encoder: c.WGPUCommandEncoder) void {
        c.wgpuCommandEncoderClearBuffer(encoder, self.rain_total, 0, c.wgpuBufferGetSize(self.rain_total));
        var pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        for (0..rain_passes) |i| self.dispatch(pass, self.moisture_pipeline, self.moisture_groups[i % 2]);
        self.dispatch(pass, self.rain_total_pipeline, self.rain_total_group);
        self.dispatch(pass, self.runoff_pipeline, self.runoff_group);
        self.dispatch(pass, self.clear_pipeline, self.clear_group);
        for (0..self.fill_passes) |i| self.dispatch(pass, self.fill_pipeline, self.fill_groups[i % 2]);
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

        // Sediment flux over the new routing (ends in sediment[0], which the
        // next erosion step deposits from).
        for (0..sediment_passes) |i| {
            const dst = self.sediment[1 - i % 2];
            c.wgpuCommandEncoderClearBuffer(encoder, dst, 0, c.wgpuBufferGetSize(dst));
            pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
            self.dispatch(pass, self.sediment_pipeline, self.sediment_groups[i % 2]);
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
            self.recordHydrology(encoder);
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
