//! Viewers for a simulation's display buffer. Each renders into its own
//! texture, which the UI then draws:
//! - sphere: a ray-cast globe (main) and the unfolded net (overview);
//! - torus: a pannable map that wraps seamlessly (main) and the whole world
//!   with its chunk grid (overview).

const std = @import("std");
const c = @import("c");
const Gpu = @import("../gpu.zig").Gpu;
const icosphere = @import("../topology/icosphere.zig");
const Grid = @import("../topology/grid.zig").Grid;

const target_format = c.WGPUTextureFormat_RGBA8Unorm;
const shader_common = @embedFile("../shaders/icosphere.wgsl") ++ @embedFile("../shaders/view_common.wgsl");
const flat_shader = @embedFile("../shaders/flat_topology.wgsl") ++ @embedFile("../shaders/noise.wgsl") ++
    @embedFile("../shaders/view_common.wgsl") ++ @embedFile("../shaders/flat_view.wgsl");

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

/// Pan and zoom over the torus. The map wraps, so the centre is kept in [0, 1).
pub const MapCamera = struct {
    centre: [2]f32 = .{ 0.5, 0.5 },
    /// World widths shown across the view.
    span: f32 = 1.0,

    /// Drags the map by (dx, dy) pixels of a view `view_px` pixels wide.
    pub fn pan(self: *MapCamera, dx: f32, dy: f32, view_px: f32) void {
        const k = self.span / @max(1, view_px);
        self.centre[0] = wrap01(self.centre[0] - dx * k);
        self.centre[1] = wrap01(self.centre[1] - dy * k);
    }

    pub fn zoom(self: *MapCamera, wheel: f32) void {
        self.span = std.math.clamp(self.span * @exp(-wheel * 0.1), 0.02, 3);
    }

    fn uniforms(self: MapCamera, aspect: f32, outline_width: f32) FlatUniforms {
        const sx = self.span * @max(aspect, 1);
        const sy = self.span / @min(aspect, 1);
        return .{
            .xform = .{ sx, sy, self.centre[0] - sx / 2, self.centre[1] - sy / 2 },
            .cfg = .{ outline_width, 1, 0, 0 },
        };
    }
};

fn wrap01(x: f32) f32 {
    return x - @floor(x);
}

const FlatUniforms = extern struct { xform: [4]f32, cfg: [4]f32 };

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

pub const Views = union(enum) {
    sphere: SphereViews,
    torus: TorusViews,

    /// `display` holds one packed RGBA8 colour per texel, halos included, laid
    /// out like any field on `grid` (whose layout `topology` describes).
    pub fn init(gpu: *Gpu, grid: Grid, topology: c.WGPUBuffer, display: c.WGPUBuffer) Views {
        return switch (grid.kind) {
            .sphere => .{ .sphere = .init(gpu, topology, display) },
            .torus => .{ .torus = .init(gpu, topology, display) },
        };
    }

    pub fn deinit(self: *Views) void {
        switch (self.*) {
            inline else => |*v| v.deinit(),
        }
    }

    /// The large interactive view: the globe, or the torus map.
    pub fn main(self: *const Views) RenderTarget {
        return switch (self.*) {
            .sphere => |v| v.globe,
            .torus => |v| v.map,
        };
    }

    /// The whole-world view: the unfolded net, or the torus overview.
    pub fn overview(self: *const Views) RenderTarget {
        return switch (self.*) {
            .sphere => |v| v.net,
            .torus => |v| v.overview,
        };
    }

    pub const State = struct {
        camera: Camera,
        map: MapCamera,
        shape: Shape,
        /// Tile or chunk outline width in texels; 0 hides them.
        edge_width: f32,
    };

    pub fn render(self: *Views, gpu: *Gpu, encoder: c.WGPUCommandEncoder, state: State) void {
        switch (self.*) {
            .sphere => |*v| v.render(gpu, encoder, state.camera, state.shape, state.edge_width),
            .torus => |*v| v.render(gpu, encoder, state.map, state.edge_width),
        }
    }
};

pub const TorusViews = struct {
    map: RenderTarget,
    overview: RenderTarget,
    pipeline: c.WGPURenderPipeline,
    map_uniforms: c.WGPUBuffer,
    overview_uniforms: c.WGPUBuffer,
    map_group: c.WGPUBindGroup,
    overview_group: c.WGPUBindGroup,

    fn init(gpu: *Gpu, topology: c.WGPUBuffer, display: c.WGPUBuffer) TorusViews {
        var self: TorusViews = .{
            .map = .init(gpu, "map view", 1024, 1024),
            .overview = .init(gpu, "overview", 1760, 820),
            .pipeline = gpu.renderPipeline("flat view", flat_shader, &.{}, target_format),
            .map_uniforms = gpu.buffer("map uniforms", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(FlatUniforms)),
            .overview_uniforms = gpu.buffer("overview uniforms", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(FlatUniforms)),
            .map_group = undefined,
            .overview_group = undefined,
        };
        const layout = c.wgpuRenderPipelineGetBindGroupLayout(self.pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(layout);
        self.map_group = gpu.bindGroup(layout, &.{ .{ .buffer = topology }, .{ .buffer = display }, .{ .buffer = self.map_uniforms } });
        self.overview_group = gpu.bindGroup(layout, &.{ .{ .buffer = topology }, .{ .buffer = display }, .{ .buffer = self.overview_uniforms } });
        return self;
    }

    fn deinit(self: *TorusViews) void {
        c.wgpuBindGroupRelease(self.overview_group);
        c.wgpuBindGroupRelease(self.map_group);
        c.wgpuBufferRelease(self.overview_uniforms);
        c.wgpuBufferRelease(self.map_uniforms);
        c.wgpuRenderPipelineRelease(self.pipeline);
        self.overview.deinit();
        self.map.deinit();
    }

    fn render(self: *TorusViews, gpu: *Gpu, encoder: c.WGPUCommandEncoder, map: MapCamera, edge_width: f32) void {
        const map_u = map.uniforms(self.map.aspect(), edge_width);
        c.wgpuQueueWriteBuffer(gpu.queue, self.map_uniforms, 0, &map_u, @sizeOf(FlatUniforms));
        // The overview always shows the whole world once, with its chunk grid.
        const over_u = overviewUniforms(self.overview);
        c.wgpuQueueWriteBuffer(gpu.queue, self.overview_uniforms, 0, &over_u, @sizeOf(FlatUniforms));

        for ([_]struct { RenderTarget, c.WGPUBindGroup }{ .{ self.map, self.map_group }, .{ self.overview, self.overview_group } }) |v| {
            const pass = v[0].beginPass(encoder);
            c.wgpuRenderPassEncoderSetPipeline(pass, self.pipeline);
            c.wgpuRenderPassEncoderSetBindGroup(pass, 0, v[1], 0, null);
            c.wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
            c.wgpuRenderPassEncoderEnd(pass);
            c.wgpuRenderPassEncoderRelease(pass);
        }
    }
};

/// Fits the unit square into the target with a small margin; outside is blank.
fn overviewUniforms(target: RenderTarget) FlatUniforms {
    const margin: f32 = 0.03;
    const aspect = target.aspect();
    const sy = 1 / (1 - 2 * margin);
    const sx = sy * aspect;
    return .{
        .xform = .{ sx, sy, 0.5 - sx / 2, 0.5 - sy / 2 },
        .cfg = .{ 1.5, 0, 0, 0 },
    };
}

pub const SphereViews = struct {
    globe: RenderTarget,
    net: RenderTarget,
    globe_pipeline: c.WGPURenderPipeline,
    net_pipeline: c.WGPURenderPipeline,
    globe_uniforms: c.WGPUBuffer,
    net_uniforms: c.WGPUBuffer,
    net_vertices: c.WGPUBuffer,
    globe_group: c.WGPUBindGroup,
    net_group: c.WGPUBindGroup,

    fn init(gpu: *Gpu, topology: c.WGPUBuffer, display: c.WGPUBuffer) SphereViews {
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

        var self: SphereViews = .{
            .globe = .init(gpu, "globe view", 1024, 1024),
            .net = .init(gpu, "net view", 1760, 820),
            .globe_pipeline = gpu.renderPipeline("globe view", shader_common ++ @embedFile("../shaders/globe_view.wgsl"), &.{}, target_format),
            .net_pipeline = gpu.renderPipeline("net view", shader_common ++ @embedFile("../shaders/net_view.wgsl"), &net_layout, target_format),
            .globe_uniforms = gpu.buffer("globe uniforms", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(GlobeUniforms)),
            .net_uniforms = gpu.buffer("net uniforms", c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(NetUniforms)),
            .net_vertices = undefined,
            .globe_group = undefined,
            .net_group = undefined,
        };

        const vertices = icosphere.netVertices();
        self.net_vertices = gpu.buffer("net vertices", c.WGPUBufferUsage_Vertex | c.WGPUBufferUsage_CopyDst, @sizeOf(@TypeOf(vertices)));
        c.wgpuQueueWriteBuffer(gpu.queue, self.net_vertices, 0, &vertices, @sizeOf(@TypeOf(vertices)));

        const globe_layout = c.wgpuRenderPipelineGetBindGroupLayout(self.globe_pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(globe_layout);
        const net_bind_layout = c.wgpuRenderPipelineGetBindGroupLayout(self.net_pipeline, 0);
        defer c.wgpuBindGroupLayoutRelease(net_bind_layout);
        self.globe_group = gpu.bindGroup(globe_layout, &.{ .{ .buffer = topology }, .{ .buffer = display }, .{ .buffer = self.globe_uniforms } });
        self.net_group = gpu.bindGroup(net_bind_layout, &.{ .{ .buffer = topology }, .{ .buffer = display }, .{ .buffer = self.net_uniforms } });
        return self;
    }

    fn deinit(self: *SphereViews) void {
        c.wgpuBindGroupRelease(self.globe_group);
        c.wgpuBindGroupRelease(self.net_group);
        c.wgpuBufferRelease(self.net_vertices);
        c.wgpuBufferRelease(self.net_uniforms);
        c.wgpuBufferRelease(self.globe_uniforms);
        c.wgpuRenderPipelineRelease(self.net_pipeline);
        c.wgpuRenderPipelineRelease(self.globe_pipeline);
        self.net.deinit();
        self.globe.deinit();
    }

    /// Records both views of the display buffer.
    fn render(self: *SphereViews, gpu: *Gpu, encoder: c.WGPUCommandEncoder, camera: Camera, shape: Shape, edge_width: f32) void {
        const globe_u = camera.uniforms(self.globe.aspect(), shape, edge_width);
        c.wgpuQueueWriteBuffer(gpu.queue, self.globe_uniforms, 0, &globe_u, @sizeOf(GlobeUniforms));
        const net_u = netUniforms(self.net, edge_width);
        c.wgpuQueueWriteBuffer(gpu.queue, self.net_uniforms, 0, &net_u, @sizeOf(NetUniforms));

        const globe_pass = self.globe.beginPass(encoder);
        c.wgpuRenderPassEncoderSetPipeline(globe_pass, self.globe_pipeline);
        c.wgpuRenderPassEncoderSetBindGroup(globe_pass, 0, self.globe_group, 0, null);
        c.wgpuRenderPassEncoderDraw(globe_pass, 3, 1, 0, 0);
        c.wgpuRenderPassEncoderEnd(globe_pass);
        c.wgpuRenderPassEncoderRelease(globe_pass);

        const net_pass = self.net.beginPass(encoder);
        c.wgpuRenderPassEncoderSetPipeline(net_pass, self.net_pipeline);
        c.wgpuRenderPassEncoderSetBindGroup(net_pass, 0, self.net_group, 0, null);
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
