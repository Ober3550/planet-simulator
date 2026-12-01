//! Viewers for icosphere fields: a ray-cast globe and the unfolded net. Each
//! renders into its own texture, which the UI then draws.

const std = @import("std");
const c = @import("c");
const Gpu = @import("../gpu.zig").Gpu;
const icosphere = @import("../topology/icosphere.zig");

const target_format = c.WGPUTextureFormat_RGBA8Unorm;
const shader_common = @embedFile("../shaders/icosphere.wgsl") ++ @embedFile("../shaders/view_common.wgsl");

pub const Shape = enum(c_int) { sphere = 0, flat_faces = 1 };

pub const Camera = struct {
    yaw: f32 = 0.3,
    pitch: f32 = 0.35,
    distance: f32 = 3.4,
    fov_deg: f32 = 35,

    pub fn orbit(self: *Camera, dx: f32, dy: f32) void {
        self.yaw -= dx * 0.008;
        self.pitch = std.math.clamp(self.pitch + dy * 0.008, -1.5, 1.5);
    }

    pub fn zoom(self: *Camera, wheel: f32) void {
        self.distance = std.math.clamp(self.distance * @exp(-wheel * 0.1), 1.25, 8);
    }

    fn uniforms(self: Camera, aspect: f32, shape: Shape, edge_width: f32) GlobeUniforms {
        const cp = @cos(self.pitch);
        const eye = [3]f32{ self.distance * cp * @cos(self.yaw), self.distance * cp * @sin(self.yaw), self.distance * @sin(self.pitch) };
        const fwd = normalize(.{ -eye[0], -eye[1], -eye[2] });
        const right = normalize(cross(fwd, .{ 0, 0, 1 }));
        const up = cross(right, fwd);
        return .{
            .eye = .{ eye[0], eye[1], eye[2], 0 },
            .right = .{ right[0], right[1], right[2], 0 },
            .up = .{ up[0], up[1], up[2], 0 },
            .forward = .{ fwd[0], fwd[1], fwd[2], 0 },
            .cfg = .{ @tan(std.math.degreesToRadians(self.fov_deg) / 2), aspect, @floatFromInt(@intFromEnum(shape)), edge_width },
        };
    }
};

const GlobeUniforms = extern struct { eye: [4]f32, right: [4]f32, up: [4]f32, forward: [4]f32, cfg: [4]f32 };
const NetUniforms = extern struct { xform: [4]f32, cfg: [4]f32 };

pub const RenderTarget = struct {
    texture: c.WGPUTexture,
    view: c.WGPUTextureView,
    width: u32,
    height: u32,

    fn init(gpu: *Gpu, label: []const u8, width: u32, height: u32) RenderTarget {
        const texture = gpu.texture2d(label, width, height, target_format, c.WGPUTextureUsage_RenderAttachment | c.WGPUTextureUsage_TextureBinding | c.WGPUTextureUsage_CopySrc);
        return .{ .texture = texture, .view = c.wgpuTextureCreateView(texture, null), .width = width, .height = height };
    }

    fn deinit(self: *RenderTarget) void {
        c.wgpuTextureViewRelease(self.view);
        c.wgpuTextureRelease(self.texture);
    }

    pub fn aspect(self: RenderTarget) f32 {
        return @as(f32, @floatFromInt(self.width)) / @as(f32, @floatFromInt(self.height));
    }

    fn beginPass(self: RenderTarget, encoder: c.WGPUCommandEncoder) c.WGPURenderPassEncoder {
        const attachment = std.mem.zeroInit(c.WGPURenderPassColorAttachment, .{
            .view = self.view,
            .depthSlice = c.WGPU_DEPTH_SLICE_UNDEFINED,
            .loadOp = c.WGPULoadOp_Clear,
            .storeOp = c.WGPUStoreOp_Store,
            .clearValue = c.WGPUColor{ .r = 0.03, .g = 0.03, .b = 0.04, .a = 1 },
        });
        return c.wgpuCommandEncoderBeginRenderPass(encoder, &std.mem.zeroInit(c.WGPURenderPassDescriptor, .{
            .colorAttachmentCount = 1,
            .colorAttachments = &attachment,
        }));
    }
};

pub const Views = struct {
    globe: RenderTarget,
    net: RenderTarget,
    globe_pipeline: c.WGPURenderPipeline,
    net_pipeline: c.WGPURenderPipeline,
    globe_uniforms: c.WGPUBuffer,
    net_uniforms: c.WGPUBuffer,
    net_vertices: c.WGPUBuffer,
    /// [i] samples fields[i].
    globe_groups: [2]c.WGPUBindGroup,
    net_groups: [2]c.WGPUBindGroup,

    pub fn init(gpu: *Gpu, topology: c.WGPUBuffer, fields: [2]c.WGPUBuffer) Views {
        const net_attributes = [_]c.WGPUVertexAttribute{
            std.mem.zeroInit(c.WGPUVertexAttribute, .{ .format = c.WGPUVertexFormat_Float32x2, .offset = @offsetOf(icosphere.NetVertex, "pos"), .shaderLocation = 0 }),
            std.mem.zeroInit(c.WGPUVertexAttribute, .{ .format = c.WGPUVertexFormat_Float32x2, .offset = @offsetOf(icosphere.NetVertex, "st"), .shaderLocation = 1 }),
            std.mem.zeroInit(c.WGPUVertexAttribute, .{ .format = c.WGPUVertexFormat_Uint32, .offset = @offsetOf(icosphere.NetVertex, "tile"), .shaderLocation = 2 }),
        };
        const net_layout = [_]c.WGPUVertexBufferLayout{std.mem.zeroInit(c.WGPUVertexBufferLayout, .{
            .stepMode = c.WGPUVertexStepMode_Vertex,
            .arrayStride = @sizeOf(icosphere.NetVertex),
            .attributeCount = net_attributes.len,
            .attributes = &net_attributes,
        })};

        var self: Views = .{
            .globe = .init(gpu, "globe view", 1024, 1024),
            .net = .init(gpu, "net view", 1760, 820),
            .globe_pipeline = gpu.renderPipeline("globe view", shader_common ++ @embedFile("../shaders/globe_view.wgsl"), &.{}, target_format),
            .net_pipeline = gpu.renderPipeline("net view", shader_common ++ @embedFile("../shaders/net_view.wgsl"), &net_layout, target_format),
            .globe_uniforms = gpu.buffer("globe uniforms", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(GlobeUniforms)),
            .net_uniforms = gpu.buffer("net uniforms", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(NetUniforms)),
            .net_vertices = undefined,
            .globe_groups = undefined,
            .net_groups = undefined,
        };

        const vertices = icosphere.netVertices();
        self.net_vertices = gpu.buffer("net vertices", c.WGPUBufferUsage_Vertex | c.WGPUBufferUsage_CopyDst, @sizeOf(@TypeOf(vertices)));
        c.wgpuQueueWriteBuffer(gpu.queue, self.net_vertices, 0, &vertices, @sizeOf(@TypeOf(vertices)));

        const globe_layout = c.wgpuRenderPipelineGetBindGroupLayout(self.globe_pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(globe_layout);
        const net_bind_layout = c.wgpuRenderPipelineGetBindGroupLayout(self.net_pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(net_bind_layout);
        for (0..2) |i| {
            self.globe_groups[i] = gpu.bindGroup(globe_layout, &.{ .{ .buffer = topology }, .{ .buffer = fields[i] }, .{ .buffer = self.globe_uniforms } });
            self.net_groups[i] = gpu.bindGroup(net_bind_layout, &.{ .{ .buffer = topology }, .{ .buffer = fields[i] }, .{ .buffer = self.net_uniforms } });
        }
        return self;
    }

    pub fn deinit(self: *Views) void {
        for (0..2) |i| {
            c.wgpuBindGroupRelease(self.globe_groups[i]);
            c.wgpuBindGroupRelease(self.net_groups[i]);
        }
        c.wgpuBufferRelease(self.net_vertices);
        c.wgpuBufferRelease(self.net_uniforms);
        c.wgpuBufferRelease(self.globe_uniforms);
        c.wgpuRenderPipelineRelease(self.net_pipeline);
        c.wgpuRenderPipelineRelease(self.globe_pipeline);
        self.net.deinit();
        self.globe.deinit();
    }

    /// Records both views of fields[`current`].
    pub fn render(self: *Views, gpu: *Gpu, encoder: c.WGPUCommandEncoder, current: u1, camera: Camera, shape: Shape, edge_width: f32) void {
        const globe_u = camera.uniforms(self.globe.aspect(), shape, edge_width);
        c.wgpuQueueWriteBuffer(gpu.queue, self.globe_uniforms, 0, &globe_u, @sizeOf(GlobeUniforms));
        const net_u = netUniforms(self.net, edge_width);
        c.wgpuQueueWriteBuffer(gpu.queue, self.net_uniforms, 0, &net_u, @sizeOf(NetUniforms));

        const globe_pass = self.globe.beginPass(encoder);
        c.wgpuRenderPassEncoderSetPipeline(globe_pass, self.globe_pipeline);
        c.wgpuRenderPassEncoderSetBindGroup(globe_pass, 0, self.globe_groups[current], 0, null);
        c.wgpuRenderPassEncoderDraw(globe_pass, 3, 1, 0, 0);
        c.wgpuRenderPassEncoderEnd(globe_pass);
        c.wgpuRenderPassEncoderRelease(globe_pass);

        const net_pass = self.net.beginPass(encoder);
        c.wgpuRenderPassEncoderSetPipeline(net_pass, self.net_pipeline);
        c.wgpuRenderPassEncoderSetBindGroup(net_pass, 0, self.net_groups[current], 0, null);
        c.wgpuRenderPassEncoderSetVertexBuffer(net_pass, 0, self.net_vertices, 0, c.wgpuBufferGetSize(self.net_vertices));
        c.wgpuRenderPassEncoderDraw(net_pass, 6 * icosphere.tile_count, 1, 0, 0);
        c.wgpuRenderPassEncoderEnd(net_pass);
        c.wgpuRenderPassEncoderRelease(net_pass);
    }
};

/// Fits the net's bounds into the target with a small margin, keeping its shape.
fn netUniforms(target: RenderTarget, edge_width: f32) NetUniforms {
    const margin = 0.03;
    const w: f64 = @floatFromInt(target.width);
    const h: f64 = @floatFromInt(target.height);
    const net_w = icosphere.net_max[0] - icosphere.net_min[0];
    const net_h = icosphere.net_max[1] - icosphere.net_min[1];
    const px_per_unit = @min(w * (1 - 2 * margin) / net_w, h * (1 - 2 * margin) / net_h);
    const sx = 2 * px_per_unit / w;
    const sy = 2 * px_per_unit / h;
    const cx = (icosphere.net_min[0] + icosphere.net_max[0]) / 2;
    const cy = (icosphere.net_min[1] + icosphere.net_max[1]) / 2;
    return .{
        .xform = .{ @floatCast(sx), @floatCast(sy), @floatCast(-cx * sx), @floatCast(-cy * sy) },
        .cfg = .{ edge_width, 0, 0, 0 },
    };
}

fn cross(a: [3]f32, b: [3]f32) [3]f32 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

fn normalize(a: [3]f32) [3]f32 {
    const l = @sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    return .{ a[0] / l, a[1] / l, a[2] / l };
}
