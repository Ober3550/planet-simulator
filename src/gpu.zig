//! WebGPU device and window surface, via wgpu-native.

const std = @import("std");
const c = @import("c");

const log = std.log.scoped(.gpu);

pub const Gpu = struct {
    instance: c.WGPUInstance,
    surface: c.WGPUSurface,
    adapter: c.WGPUAdapter,
    device: c.WGPUDevice,
    queue: c.WGPUQueue,
    surface_format: c.WGPUTextureFormat,
    width: u32 = 0,
    height: u32 = 0,
    adapter_name: [128:0]u8 = @splat(0),

    pub fn init(window: *c.GLFWwindow) !Gpu {
        const instance = c.wgpuCreateInstance(null) orelse return error.InstanceCreationFailed;
        errdefer c.wgpuInstanceRelease(instance);

        const surface = c.ui_backend_create_surface(instance, window) orelse return error.SurfaceCreationFailed;
        errdefer c.wgpuSurfaceRelease(surface);

        const adapter = try requestAdapter(instance, surface);
        errdefer c.wgpuAdapterRelease(adapter);

        const device = try requestDevice(instance, adapter);
        errdefer c.wgpuDeviceRelease(device);

        var caps = std.mem.zeroes(c.WGPUSurfaceCapabilities);
        if (c.wgpuSurfaceGetCapabilities(surface, adapter, &caps) != c.WGPUStatus_Success or caps.formatCount == 0)
            return error.SurfaceCapabilitiesUnavailable;
        defer c.wgpuSurfaceCapabilitiesFreeMembers(caps);

        var self = Gpu{
            .instance = instance,
            .surface = surface,
            .adapter = adapter,
            .device = device,
            .queue = c.wgpuDeviceGetQueue(device),
            .surface_format = caps.formats[0],
        };

        var info = std.mem.zeroes(c.WGPUAdapterInfo);
        if (c.wgpuAdapterGetInfo(adapter, &info) == c.WGPUStatus_Success) {
            defer c.wgpuAdapterInfoFreeMembers(info);
            const name = viewSlice(info.device);
            const n = @min(name.len, self.adapter_name.len);
            @memcpy(self.adapter_name[0..n], name[0..n]);
            log.info("adapter: {s} ({s})", .{ name, backendName(info.backendType) });
        }
        return self;
    }

    pub fn deinit(self: *Gpu) void {
        c.wgpuQueueRelease(self.queue);
        c.wgpuDeviceRelease(self.device);
        c.wgpuAdapterRelease(self.adapter);
        c.wgpuSurfaceRelease(self.surface);
        c.wgpuInstanceRelease(self.instance);
    }

    /// (Re)configures the swap chain. Call on startup and whenever the framebuffer size changes.
    pub fn configureSurface(self: *Gpu, width: u32, height: u32) void {
        self.width = width;
        self.height = height;
        if (width == 0 or height == 0) return; // minimised
        c.wgpuSurfaceConfigure(self.surface, &std.mem.zeroInit(c.WGPUSurfaceConfiguration, .{
            .device = self.device,
            .format = self.surface_format,
            .usage = c.WGPUTextureUsage_RenderAttachment,
            .width = width,
            .height = height,
            .alphaMode = c.WGPUCompositeAlphaMode_Auto,
            .presentMode = c.WGPUPresentMode_Fifo,
        }));
    }

    /// Returns the next swap-chain texture, or null if this frame should be skipped
    /// (the surface is reconfigured automatically when it is outdated or lost).
    pub fn acquireFrame(self: *Gpu) ?c.WGPUTexture {
        var st = std.mem.zeroes(c.WGPUSurfaceTexture);
        c.wgpuSurfaceGetCurrentTexture(self.surface, &st);
        switch (st.status) {
            c.WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal,
            c.WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal,
            => return st.texture,
            c.WGPUSurfaceGetCurrentTextureStatus_Timeout => {},
            else => self.configureSurface(self.width, self.height),
        }
        if (st.texture) |t| c.wgpuTextureRelease(t);
        return null;
    }

    pub fn buffer(self: *Gpu, label: []const u8, usage: c.WGPUBufferUsage, size: u64) c.WGPUBuffer {
        return c.wgpuDeviceCreateBuffer(self.device, &std.mem.zeroInit(c.WGPUBufferDescriptor, .{
            .label = sv(label),
            .usage = usage,
            .size = size,
        }));
    }

    /// Blocks until all submitted GPU work has finished.
    pub fn waitIdle(self: *Gpu) void {
        _ = c.wgpuDevicePoll(self.device, 1, null);
    }

    /// Copies a storage buffer (needs CopySrc) back to the CPU. Blocks.
    pub fn readBuffer(self: *Gpu, gpa: std.mem.Allocator, src: c.WGPUBuffer) ![]u8 {
        const size = c.wgpuBufferGetSize(src);
        const readback = self.buffer("readback", c.WGPUBufferUsage_MapRead | c.WGPUBufferUsage_CopyDst, size);
        defer c.wgpuBufferRelease(readback);
        const encoder = c.wgpuDeviceCreateCommandEncoder(self.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);
        c.wgpuCommandEncoderCopyBufferToBuffer(encoder, src, 0, readback, 0, size);
        const commands = c.wgpuCommandEncoderFinish(encoder, null);
        defer c.wgpuCommandBufferRelease(commands);
        c.wgpuQueueSubmit(self.queue, 1, &commands);
        const State = struct { done: bool = false, ok: bool = false };
        var state: State = .{};
        const cb = struct {
            fn f(status: c.WGPUMapAsyncStatus, _: c.WGPUStringView, ud1: ?*anyopaque, _: ?*anyopaque) callconv(.c) void {
                const st: *State = @ptrCast(@alignCast(ud1));
                st.ok = status == c.WGPUMapAsyncStatus_Success;
                st.done = true;
            }
        }.f;
        _ = c.wgpuBufferMapAsync(readback, c.WGPUMapMode_Read, 0, size, .{ .nextInChain = null, .mode = c.WGPUCallbackMode_AllowProcessEvents, .callback = cb, .userdata1 = &state, .userdata2 = null });
        while (!state.done) {
            _ = c.wgpuDevicePoll(self.device, 1, null);
            c.wgpuInstanceProcessEvents(self.instance);
        }
        if (!state.ok) return error.MapFailed;
        defer c.wgpuBufferUnmap(readback);
        const mapped: [*]const u8 = @ptrCast(c.wgpuBufferGetConstMappedRange(readback, 0, size) orelse return error.MapFailed);
        return gpa.dupe(u8, mapped[0..size]);
    }

    /// A uniform buffer holding `value`.
    pub fn uniformBuffer(self: *Gpu, label: []const u8, value: anytype) c.WGPUBuffer {
        const b = self.buffer(label, c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst, @sizeOf(@TypeOf(value)));
        c.wgpuQueueWriteBuffer(self.queue, b, 0, &value, @sizeOf(@TypeOf(value)));
        return b;
    }

    pub fn texture2d(self: *Gpu, label: []const u8, width: u32, height: u32, format: c.WGPUTextureFormat, usage: c.WGPUTextureUsage) c.WGPUTexture {
        return c.wgpuDeviceCreateTexture(self.device, &std.mem.zeroInit(c.WGPUTextureDescriptor, .{
            .label = sv(label),
            .usage = usage,
            .dimension = c.WGPUTextureDimension_2D,
            .size = c.WGPUExtent3D{ .width = width, .height = height, .depthOrArrayLayers = 1 },
            .format = format,
            .mipLevelCount = 1,
            .sampleCount = 1,
        }));
    }

    /// Compute pipeline with an automatic layout (only bindings the entry point uses).
    pub fn computePipeline(self: *Gpu, label: []const u8, wgsl: []const u8) c.WGPUComputePipeline {
        return self.computePipelineEntry(label, wgsl, "main");
    }

    /// Compute pipeline for a named entry point, with an automatic layout.
    pub fn computePipelineEntry(self: *Gpu, label: []const u8, wgsl: []const u8, entry: []const u8) c.WGPUComputePipeline {
        const module = self.shaderModule(label, wgsl);
        defer c.wgpuShaderModuleRelease(module);
        return c.wgpuDeviceCreateComputePipeline(self.device, &std.mem.zeroInit(c.WGPUComputePipelineDescriptor, .{
            .label = sv(label),
            .compute = std.mem.zeroInit(c.WGPUComputeState, .{ .module = module, .entryPoint = sv(entry) }),
        }));
    }

    /// Render pipeline (entry points `vs`/`fs`) with an automatic layout, drawing
    /// opaque triangles into a single colour target.
    pub fn renderPipeline(
        self: *Gpu,
        label: []const u8,
        wgsl: []const u8,
        vertex_buffers: []const c.WGPUVertexBufferLayout,
        format: c.WGPUTextureFormat,
    ) c.WGPURenderPipeline {
        const module = self.shaderModule(label, wgsl);
        defer c.wgpuShaderModuleRelease(module);
        const target = std.mem.zeroInit(c.WGPUColorTargetState, .{ .format = format, .writeMask = c.WGPUColorWriteMask_All });
        const fragment = std.mem.zeroInit(c.WGPUFragmentState, .{
            .module = module,
            .entryPoint = sv("fs"),
            .targetCount = 1,
            .targets = &target,
        });
        return c.wgpuDeviceCreateRenderPipeline(self.device, &std.mem.zeroInit(c.WGPURenderPipelineDescriptor, .{
            .label = sv(label),
            .vertex = std.mem.zeroInit(c.WGPUVertexState, .{
                .module = module,
                .entryPoint = sv("vs"),
                .bufferCount = vertex_buffers.len,
                .buffers = vertex_buffers.ptr,
            }),
            .primitive = std.mem.zeroInit(c.WGPUPrimitiveState, .{ .topology = c.WGPUPrimitiveTopology_TriangleList }),
            .multisample = std.mem.zeroInit(c.WGPUMultisampleState, .{ .count = 1, .mask = 0xFFFF_FFFF }),
            .fragment = &fragment,
        }));
    }

    pub const Binding = union(enum) {
        buffer: c.WGPUBuffer,
        texture: c.WGPUTextureView,
        /// A binding the entry point doesn't use (automatic layouts drop those).
        none,
    };

    /// Bind group 0 for `layout`; entry i goes to binding i. `.none` entries are skipped.
    pub fn bindGroup(self: *Gpu, layout: c.WGPUBindGroupLayout, bindings: []const Binding) c.WGPUBindGroup {
        var entries: [12]c.WGPUBindGroupEntry = undefined;
        var count: usize = 0;
        for (bindings, 0..) |b, i| {
            const binding: u32 = @intCast(i);
            entries[count] = switch (b) {
                .buffer => |buf| std.mem.zeroInit(c.WGPUBindGroupEntry, .{
                    .binding = binding,
                    .buffer = buf,
                    .size = c.wgpuBufferGetSize(buf),
                }),
                .texture => |view| std.mem.zeroInit(c.WGPUBindGroupEntry, .{ .binding = binding, .textureView = view }),
                .none => continue,
            };
            count += 1;
        }
        return c.wgpuDeviceCreateBindGroup(self.device, &std.mem.zeroInit(c.WGPUBindGroupDescriptor, .{
            .layout = layout,
            .entryCount = count,
            .entries = &entries,
        }));
    }

    pub fn shaderModule(self: *Gpu, label: []const u8, wgsl: []const u8) c.WGPUShaderModule {
        var source = std.mem.zeroInit(c.WGPUShaderSourceWGSL, .{
            .chain = .{ .next = null, .sType = c.WGPUSType_ShaderSourceWGSL },
            .code = sv(wgsl),
        });
        return c.wgpuDeviceCreateShaderModule(self.device, &std.mem.zeroInit(c.WGPUShaderModuleDescriptor, .{
            .nextInChain = &source.chain,
            .label = sv(label),
        }));
    }
};

/// Workgroup size (x and y) used by every per-texel compute kernel.
pub const tile_workgroup = 8;

/// Dispatches `pipeline` over an `extent`×`extent` grid on each of `tiles`
/// tiles (global_invocation_id.z is the tile).
pub fn dispatchTiles(pass: c.WGPUComputePassEncoder, pipeline: c.WGPUComputePipeline, group: c.WGPUBindGroup, extent: u32, tiles: u32) void {
    c.wgpuComputePassEncoderSetPipeline(pass, pipeline);
    c.wgpuComputePassEncoderSetBindGroup(pass, 0, group, 0, null);
    const groups = (extent + tile_workgroup - 1) / tile_workgroup;
    c.wgpuComputePassEncoderDispatchWorkgroups(pass, groups, groups, tiles);
}

pub fn sv(s: []const u8) c.WGPUStringView {
    return .{ .data = s.ptr, .length = s.len };
}

pub fn viewSlice(v: c.WGPUStringView) []const u8 {
    const data = v.data orelse return "";
    if (v.length == std.math.maxInt(usize)) return std.mem.span(@as([*:0]const u8, @ptrCast(data)));
    return data[0..v.length];
}

fn backendName(t: c.WGPUBackendType) []const u8 {
    return switch (t) {
        c.WGPUBackendType_Metal => "Metal",
        c.WGPUBackendType_Vulkan => "Vulkan",
        c.WGPUBackendType_D3D12 => "D3D12",
        else => "other",
    };
}

// ── Async request plumbing ──────────────────────────────────────────────────

fn RequestResult(comptime T: type) type {
    return struct { done: bool = false, value: T = null };
}

fn requestAdapter(instance: c.WGPUInstance, surface: c.WGPUSurface) !c.WGPUAdapter {
    var result: RequestResult(c.WGPUAdapter) = .{};
    const cb = struct {
        fn f(status: c.WGPURequestAdapterStatus, adapter: c.WGPUAdapter, msg: c.WGPUStringView, ud1: ?*anyopaque, _: ?*anyopaque) callconv(.c) void {
            const r: *RequestResult(c.WGPUAdapter) = @ptrCast(@alignCast(ud1));
            if (status == c.WGPURequestAdapterStatus_Success) r.value = adapter else log.err("adapter request failed: {s}", .{viewSlice(msg)});
            r.done = true;
        }
    }.f;
    _ = c.wgpuInstanceRequestAdapter(instance, &std.mem.zeroInit(c.WGPURequestAdapterOptions, .{
        .powerPreference = c.WGPUPowerPreference_HighPerformance,
        .compatibleSurface = surface,
    }), .{ .nextInChain = null, .mode = c.WGPUCallbackMode_AllowProcessEvents, .callback = cb, .userdata1 = &result, .userdata2 = null });
    while (!result.done) c.wgpuInstanceProcessEvents(instance);
    return result.value orelse error.NoAdapter;
}

fn requestDevice(instance: c.WGPUInstance, adapter: c.WGPUAdapter) !c.WGPUDevice {
    var result: RequestResult(c.WGPUDevice) = .{};
    const cb = struct {
        fn f(status: c.WGPURequestDeviceStatus, device: c.WGPUDevice, msg: c.WGPUStringView, ud1: ?*anyopaque, _: ?*anyopaque) callconv(.c) void {
            const r: *RequestResult(c.WGPUDevice) = @ptrCast(@alignCast(ud1));
            if (status == c.WGPURequestDeviceStatus_Success) r.value = device else log.err("device request failed: {s}", .{viewSlice(msg)});
            r.done = true;
        }
    }.f;
    const lost = struct {
        fn f(_: [*c]const c.WGPUDevice, reason: c.WGPUDeviceLostReason, msg: c.WGPUStringView, _: ?*anyopaque, _: ?*anyopaque) callconv(.c) void {
            if (reason != c.WGPUDeviceLostReason_Destroyed and reason != c.WGPUDeviceLostReason_CallbackCancelled)
                log.err("device lost ({d}): {s}", .{ reason, viewSlice(msg) });
        }
    }.f;
    const uncaptured = struct {
        fn f(_: [*c]const c.WGPUDevice, kind: c.WGPUErrorType, msg: c.WGPUStringView, _: ?*anyopaque, _: ?*anyopaque) callconv(.c) void {
            log.err("WebGPU error ({d}): {s}", .{ kind, viewSlice(msg) });
        }
    }.f;

    // Simulation fields are large float32 storage buffers/textures, so ask for the
    // adapter's real limits instead of WebGPU's conservative defaults.
    var limits = std.mem.zeroes(c.WGPULimits);
    if (c.wgpuAdapterGetLimits(adapter, &limits) != c.WGPUStatus_Success) return error.LimitsUnavailable;

    _ = c.wgpuAdapterRequestDevice(adapter, &std.mem.zeroInit(c.WGPUDeviceDescriptor, .{
        .label = sv("planet-simulator"),
        .requiredLimits = &limits,
        .deviceLostCallbackInfo = std.mem.zeroInit(c.WGPUDeviceLostCallbackInfo, .{
            .mode = c.WGPUCallbackMode_AllowSpontaneous,
            .callback = lost,
        }),
        .uncapturedErrorCallbackInfo = std.mem.zeroInit(c.WGPUUncapturedErrorCallbackInfo, .{ .callback = uncaptured }),
    }), .{ .nextInChain = null, .mode = c.WGPUCallbackMode_AllowProcessEvents, .callback = cb, .userdata1 = &result, .userdata2 = null });
    while (!result.done) c.wgpuInstanceProcessEvents(instance);
    return result.value orelse error.NoDevice;
}
