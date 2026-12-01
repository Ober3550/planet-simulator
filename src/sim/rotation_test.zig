//! Topology test: diagonal stripes on the icosphere, carried around by rigid
//! rotation. The rotation alternates between west→east and north→south every
//! `phase_seconds`.
//!
//! This exercises everything later simulation stages rely on: the forward and
//! inverse maps, tiled float32 storage with halos, refilling halos across seams,
//! and semi-Lagrangian advection driven by a 3D tangent velocity field.

const std = @import("std");
const c = @import("c");
const Gpu = @import("../gpu.zig").Gpu;
const icosphere = @import("../topology/icosphere.zig");

pub const halo = 2; // bicubic sampling needs a 2-texel halo
const workgroup = 8;
pub const phase_seconds = 5.0;

const shader_common = @embedFile("../shaders/icosphere.wgsl") ++ @embedFile("../shaders/sim_params.wgsl");

/// Must match `Params` in sim_params.wgsl.
pub const Params = extern struct {
    omega: [3]f32 = .{ 0, 0, 0 },
    dt: f32 = 0,
    stripe_axis: [3]f32 = .{ 0.70710678, 0, 0.70710678 },
    stripe_count: f32 = 6,
    cubic: u32 = 1,
    _pad: [3]u32 = .{ 0, 0, 0 },
};

pub const Phase = enum { west_to_east, north_to_south };

pub const RotationTest = struct {
    n: u32,
    topology: c.WGPUBuffer,
    params_buffer: c.WGPUBuffer,
    fields: [2]c.WGPUBuffer,
    init_pipeline: c.WGPUComputePipeline,
    halo_pipeline: c.WGPUComputePipeline,
    advect_pipeline: c.WGPUComputePipeline,
    init_group: c.WGPUBindGroup,
    /// halo_groups[i] refreshes the halo of fields[i].
    halo_groups: [2]c.WGPUBindGroup,
    /// advect_groups[i] reads fields[i] and writes fields[1 - i].
    advect_groups: [2]c.WGPUBindGroup,
    current: u1 = 0,
    steps: u64 = 0,
    sim_time: f64 = 0,
    params: Params = .{},
    /// Rotation speed in degrees per second.
    speed_deg: f32 = 30,

    pub fn init(gpu: *Gpu, n: u32) RotationTest {
        const topo = icosphere.gpuTopology(n, halo);
        const field_bytes = @as(u64, topo.grid[3]) * icosphere.tile_count * @sizeOf(f32);

        var self: RotationTest = .{
            .n = n,
            .topology = gpu.buffer("topology", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(icosphere.GpuTopology)),
            .params_buffer = gpu.buffer("rotation params", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(Params)),
            .fields = .{
                gpu.buffer("field A", c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst, field_bytes),
                gpu.buffer("field B", c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst, field_bytes),
            },
            .init_pipeline = gpu.computePipeline("stripes init", shader_common ++ @embedFile("../shaders/stripes_init.wgsl")),
            .halo_pipeline = gpu.computePipeline("halo fill", shader_common ++ @embedFile("../shaders/halo_fill.wgsl")),
            .advect_pipeline = gpu.computePipeline("advect", shader_common ++ @embedFile("../shaders/advect.wgsl")),
            .init_group = undefined,
            .halo_groups = undefined,
            .advect_groups = undefined,
        };
        c.wgpuQueueWriteBuffer(gpu.queue, self.topology, 0, &topo, @sizeOf(icosphere.GpuTopology));

        const init_layout = c.wgpuComputePipelineGetBindGroupLayout(self.init_pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(init_layout);
        const halo_layout = c.wgpuComputePipelineGetBindGroupLayout(self.halo_pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(halo_layout);
        const advect_layout = c.wgpuComputePipelineGetBindGroupLayout(self.advect_pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(advect_layout);

        self.init_group = gpu.bindGroup(init_layout, &.{ .{ .buffer = self.topology }, .{ .buffer = self.fields[0] }, .{ .buffer = self.params_buffer } });
        for (0..2) |i| {
            self.halo_groups[i] = gpu.bindGroup(halo_layout, &.{ .{ .buffer = self.topology }, .{ .buffer = self.fields[i] } });
            self.advect_groups[i] = gpu.bindGroup(advect_layout, &.{
                .{ .buffer = self.topology },
                .{ .buffer = self.fields[i] },
                .{ .buffer = self.params_buffer },
                .{ .buffer = self.fields[1 - i] },
            });
        }
        return self;
    }

    pub fn deinit(self: *RotationTest) void {
        c.wgpuBindGroupRelease(self.init_group);
        for (0..2) |i| {
            c.wgpuBindGroupRelease(self.halo_groups[i]);
            c.wgpuBindGroupRelease(self.advect_groups[i]);
            c.wgpuBufferRelease(self.fields[i]);
        }
        c.wgpuComputePipelineRelease(self.init_pipeline);
        c.wgpuComputePipelineRelease(self.halo_pipeline);
        c.wgpuComputePipelineRelease(self.advect_pipeline);
        c.wgpuBufferRelease(self.params_buffer);
        c.wgpuBufferRelease(self.topology);
    }

    pub fn fieldBytes(self: *const RotationTest) u64 {
        return c.wgpuBufferGetSize(self.fields[0]) * 2;
    }

    pub fn phase(self: *const RotationTest) Phase {
        const index: u64 = @intFromFloat(@floor(self.sim_time / phase_seconds));
        return if (index % 2 == 0) .west_to_east else .north_to_south;
    }

    pub fn phaseRemaining(self: *const RotationTest) f64 {
        return phase_seconds - @mod(self.sim_time, phase_seconds);
    }

    /// Records a reset: stripes into fields[0], then its halo.
    pub fn reset(self: *RotationTest, gpu: *Gpu, encoder: c.WGPUCommandEncoder) void {
        self.current = 0;
        self.steps = 0;
        self.sim_time = 0;
        self.params.dt = 0;
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));

        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        defer c.wgpuComputePassEncoderRelease(pass);
        self.dispatch(pass, self.init_pipeline, self.init_group, self.n);
        self.dispatch(pass, self.halo_pipeline, self.halo_groups[0], self.n + 2 * halo);
        c.wgpuComputePassEncoderEnd(pass);
    }

    /// Records one advection step of `dt` seconds. `view_yaw` sets the north→south
    /// axis so the motion is southward at the longitude facing the camera.
    pub fn step(self: *RotationTest, gpu: *Gpu, encoder: c.WGPUCommandEncoder, dt: f32, view_yaw: f32) void {
        const w = std.math.degreesToRadians(self.speed_deg);
        self.params.omega = switch (self.phase()) {
            .west_to_east => .{ 0, 0, w },
            .north_to_south => .{ -@sin(view_yaw) * w, @cos(view_yaw) * w, 0 },
        };
        self.params.dt = dt;
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));

        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        defer c.wgpuComputePassEncoderRelease(pass);
        self.dispatch(pass, self.advect_pipeline, self.advect_groups[self.current], self.n);
        self.current = 1 - self.current;
        self.dispatch(pass, self.halo_pipeline, self.halo_groups[self.current], self.n + 2 * halo);
        c.wgpuComputePassEncoderEnd(pass);

        self.steps += 1;
        self.sim_time += dt;
    }

    fn dispatch(_: *RotationTest, pass: c.WGPUComputePassEncoder, pipeline: c.WGPUComputePipeline, group: c.WGPUBindGroup, extent: u32) void {
        c.wgpuComputePassEncoderSetPipeline(pass, pipeline);
        c.wgpuComputePassEncoderSetBindGroup(pass, 0, group, 0, null);
        const groups = (extent + workgroup - 1) / workgroup;
        c.wgpuComputePassEncoderDispatchWorkgroups(pass, groups, groups, icosphere.tile_count);
    }
};
