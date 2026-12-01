//! Placeholder simulation: Gray-Scott reaction-diffusion on a wrapping grid.
//!
//! It exists to prove the pieces the real stages need, before plates replace it:
//! float32 state in GPU textures, ping-pong compute steps, many steps per frame,
//! live parameters, and a display texture the UI draws without copying to the CPU.

const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const Gpu = gpu_mod.Gpu;
const sv = gpu_mod.sv;

const workgroup = 8;

pub const Params = extern struct {
    feed: f32 = 0.0367,
    kill: f32 = 0.0649,
    diff_a: f32 = 1.0,
    diff_b: f32 = 0.5,
};

pub const ReactionDiffusion = struct {
    size: u32,
    state: [2]c.WGPUTexture,
    state_views: [2]c.WGPUTextureView,
    display: c.WGPUTexture,
    display_view: c.WGPUTextureView,
    params_buffer: c.WGPUBuffer,
    step_pipeline: c.WGPUComputePipeline,
    display_pipeline: c.WGPUComputePipeline,
    /// step_groups[i] reads state[i] and writes state[1 - i].
    step_groups: [2]c.WGPUBindGroup,
    /// display_groups[i] reads state[i].
    display_groups: [2]c.WGPUBindGroup,
    current: u1 = 0,
    steps: u64 = 0,
    params: Params = .{},

    pub fn init(gpu: *Gpu, gpa: std.mem.Allocator, size: u32, seed: u64) !ReactionDiffusion {
        var self: ReactionDiffusion = undefined;
        self.size = size;
        self.current = 0;
        self.steps = 0;
        self.params = .{};

        for (0..2) |i| {
            self.state[i] = createTexture(gpu, size, c.WGPUTextureFormat_RGBA32Float, c.WGPUTextureUsage_TextureBinding | c.WGPUTextureUsage_StorageBinding | c.WGPUTextureUsage_CopyDst);
            self.state_views[i] = c.wgpuTextureCreateView(self.state[i], null);
        }
        self.display = createTexture(gpu, size, c.WGPUTextureFormat_RGBA8Unorm, c.WGPUTextureUsage_TextureBinding | c.WGPUTextureUsage_StorageBinding);
        self.display_view = c.wgpuTextureCreateView(self.display, null);

        self.params_buffer = c.wgpuDeviceCreateBuffer(gpu.device, &std.mem.zeroInit(c.WGPUBufferDescriptor, .{
            .label = sv("rd params"),
            .usage = c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst,
            .size = @sizeOf(Params),
        }));

        self.step_pipeline = computePipeline(gpu, "rd step", @embedFile("../shaders/rd_step.wgsl"));
        self.display_pipeline = computePipeline(gpu, "rd display", @embedFile("../shaders/rd_display.wgsl"));

        const step_layout = c.wgpuComputePipelineGetBindGroupLayout(self.step_pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(step_layout);
        const display_layout = c.wgpuComputePipelineGetBindGroupLayout(self.display_pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(display_layout);

        for (0..2) |i| {
            const step_entries = [_]c.WGPUBindGroupEntry{
                std.mem.zeroInit(c.WGPUBindGroupEntry, .{ .binding = 0, .textureView = self.state_views[i] }),
                std.mem.zeroInit(c.WGPUBindGroupEntry, .{ .binding = 1, .textureView = self.state_views[1 - i] }),
                std.mem.zeroInit(c.WGPUBindGroupEntry, .{ .binding = 2, .buffer = self.params_buffer, .size = @sizeOf(Params) }),
            };
            self.step_groups[i] = c.wgpuDeviceCreateBindGroup(gpu.device, &std.mem.zeroInit(c.WGPUBindGroupDescriptor, .{
                .layout = step_layout,
                .entryCount = step_entries.len,
                .entries = &step_entries,
            }));
            const display_entries = [_]c.WGPUBindGroupEntry{
                std.mem.zeroInit(c.WGPUBindGroupEntry, .{ .binding = 0, .textureView = self.state_views[i] }),
                std.mem.zeroInit(c.WGPUBindGroupEntry, .{ .binding = 1, .textureView = self.display_view }),
            };
            self.display_groups[i] = c.wgpuDeviceCreateBindGroup(gpu.device, &std.mem.zeroInit(c.WGPUBindGroupDescriptor, .{
                .layout = display_layout,
                .entryCount = display_entries.len,
                .entries = &display_entries,
            }));
        }

        self.uploadParams(gpu);
        try self.reseed(gpu, gpa, seed);
        return self;
    }

    pub fn deinit(self: *ReactionDiffusion) void {
        for (0..2) |i| {
            c.wgpuBindGroupRelease(self.step_groups[i]);
            c.wgpuBindGroupRelease(self.display_groups[i]);
            c.wgpuTextureViewRelease(self.state_views[i]);
            c.wgpuTextureRelease(self.state[i]);
        }
        c.wgpuComputePipelineRelease(self.step_pipeline);
        c.wgpuComputePipelineRelease(self.display_pipeline);
        c.wgpuBufferRelease(self.params_buffer);
        c.wgpuTextureViewRelease(self.display_view);
        c.wgpuTextureRelease(self.display);
    }

    /// Resets the state: chemical A everywhere, with random square seeds of B.
    pub fn reseed(self: *ReactionDiffusion, gpu: *Gpu, gpa: std.mem.Allocator, seed: u64) !void {
        const n = self.size;
        const texels = try gpa.alloc([4]f32, @as(usize, n) * n);
        defer gpa.free(texels);
        @memset(texels, .{ 1, 0, 0, 1 });

        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        for (0..40) |_| {
            const cx = rand.uintLessThan(u32, n);
            const cy = rand.uintLessThan(u32, n);
            const r = 3 + rand.uintLessThan(u32, 6);
            var y: u32 = 0;
            while (y < 2 * r) : (y += 1) {
                var x: u32 = 0;
                while (x < 2 * r) : (x += 1) {
                    const px = (cx + x) % n;
                    const py = (cy + y) % n;
                    texels[@as(usize, py) * n + px] = .{ 0.5, 1, 0, 1 };
                }
            }
        }

        const bytes = std.mem.sliceAsBytes(texels);
        c.wgpuQueueWriteTexture(
            gpu.queue,
            &std.mem.zeroInit(c.WGPUTexelCopyTextureInfo, .{ .texture = self.state[0], .aspect = c.WGPUTextureAspect_All }),
            bytes.ptr,
            bytes.len,
            &std.mem.zeroInit(c.WGPUTexelCopyBufferLayout, .{ .bytesPerRow = n * @sizeOf([4]f32), .rowsPerImage = n }),
            &c.WGPUExtent3D{ .width = n, .height = n, .depthOrArrayLayers = 1 },
        );
        self.current = 0;
        self.steps = 0;
    }

    pub fn uploadParams(self: *ReactionDiffusion, gpu: *Gpu) void {
        c.wgpuQueueWriteBuffer(gpu.queue, self.params_buffer, 0, &self.params, @sizeOf(Params));
    }

    /// Records `count` simulation steps into one compute pass.
    pub fn encodeSteps(self: *ReactionDiffusion, encoder: c.WGPUCommandEncoder, count: u32) void {
        if (count == 0) return;
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        defer c.wgpuComputePassEncoderRelease(pass);
        c.wgpuComputePassEncoderSetPipeline(pass, self.step_pipeline);
        const groups = (self.size + workgroup - 1) / workgroup;
        for (0..count) |_| {
            c.wgpuComputePassEncoderSetBindGroup(pass, 0, self.step_groups[self.current], 0, null);
            c.wgpuComputePassEncoderDispatchWorkgroups(pass, groups, groups, 1);
            self.current = 1 - self.current;
        }
        c.wgpuComputePassEncoderEnd(pass);
        self.steps += count;
    }

    /// Records the pass that colours the current state into `display`.
    pub fn encodeDisplay(self: *ReactionDiffusion, encoder: c.WGPUCommandEncoder) void {
        const pass = c.wgpuCommandEncoderBeginComputePass(encoder, null);
        defer c.wgpuComputePassEncoderRelease(pass);
        c.wgpuComputePassEncoderSetPipeline(pass, self.display_pipeline);
        c.wgpuComputePassEncoderSetBindGroup(pass, 0, self.display_groups[self.current], 0, null);
        const groups = (self.size + workgroup - 1) / workgroup;
        c.wgpuComputePassEncoderDispatchWorkgroups(pass, groups, groups, 1);
        c.wgpuComputePassEncoderEnd(pass);
    }
};

fn createTexture(gpu: *Gpu, size: u32, format: c.WGPUTextureFormat, usage: c.WGPUTextureUsage) c.WGPUTexture {
    return c.wgpuDeviceCreateTexture(gpu.device, &std.mem.zeroInit(c.WGPUTextureDescriptor, .{
        .usage = usage,
        .dimension = c.WGPUTextureDimension_2D,
        .size = c.WGPUExtent3D{ .width = size, .height = size, .depthOrArrayLayers = 1 },
        .format = format,
        .mipLevelCount = 1,
        .sampleCount = 1,
    }));
}

fn computePipeline(gpu: *Gpu, label: []const u8, wgsl: []const u8) c.WGPUComputePipeline {
    const module = gpu.shaderModule(label, wgsl);
    defer c.wgpuShaderModuleRelease(module);
    return c.wgpuDeviceCreateComputePipeline(gpu.device, &std.mem.zeroInit(c.WGPUComputePipelineDescriptor, .{
        .label = sv(label),
        .compute = std.mem.zeroInit(c.WGPUComputeState, .{ .module = module, .entryPoint = sv("main") }),
    }));
}
