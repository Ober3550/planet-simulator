//! Saves a GPU texture to disk as a BMP image, for debugging and regression checks.
//! Blocks until the GPU has finished, so only use it outside the hot path.

const std = @import("std");
const c = @import("c");
const Gpu = @import("../gpu.zig").Gpu;

/// `texture` must be RGBA8Unorm with CopySrc usage.
pub fn saveBmp(gpu: *Gpu, gpa: std.mem.Allocator, texture: c.WGPUTexture, width: u32, height: u32, path: [:0]const u8) !void {
    const row_bytes = width * 4;
    const padded_row = (row_bytes + 255) / 256 * 256; // copy rows must be 256-byte aligned
    const size: u64 = @as(u64, padded_row) * height;

    const readback = gpu.buffer("capture readback", c.WGPUBufferUsage_MapRead | c.WGPUBufferUsage_CopyDst, size);
    defer c.wgpuBufferRelease(readback);

    const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
    defer c.wgpuCommandEncoderRelease(encoder);
    c.wgpuCommandEncoderCopyTextureToBuffer(
        encoder,
        &std.mem.zeroInit(c.WGPUTexelCopyTextureInfo, .{ .texture = texture, .aspect = c.WGPUTextureAspect_All }),
        &std.mem.zeroInit(c.WGPUTexelCopyBufferInfo, .{
            .layout = std.mem.zeroInit(c.WGPUTexelCopyBufferLayout, .{ .bytesPerRow = padded_row, .rowsPerImage = height }),
            .buffer = readback,
        }),
        &c.WGPUExtent3D{ .width = width, .height = height, .depthOrArrayLayers = 1 },
    );
    const commands = c.wgpuCommandEncoderFinish(encoder, null);
    defer c.wgpuCommandBufferRelease(commands);
    c.wgpuQueueSubmit(gpu.queue, 1, &commands);

    const MapState = struct { done: bool = false, ok: bool = false };
    var state: MapState = .{};
    const cb = struct {
        fn f(status: c.WGPUMapAsyncStatus, _: c.WGPUStringView, ud1: ?*anyopaque, _: ?*anyopaque) callconv(.c) void {
            const s: *MapState = @ptrCast(@alignCast(ud1));
            s.ok = status == c.WGPUMapAsyncStatus_Success;
            s.done = true;
        }
    }.f;
    _ = c.wgpuBufferMapAsync(readback, c.WGPUMapMode_Read, 0, size, .{
        .nextInChain = null,
        .mode = c.WGPUCallbackMode_AllowProcessEvents,
        .callback = cb,
        .userdata1 = &state,
        .userdata2 = null,
    });
    while (!state.done) {
        _ = c.wgpuDevicePoll(gpu.device, 1, null);
        c.wgpuInstanceProcessEvents(gpu.instance);
    }
    if (!state.ok) return error.MapFailed;
    defer c.wgpuBufferUnmap(readback);
    const mapped: [*]const u8 = @ptrCast(c.wgpuBufferGetConstMappedRange(readback, 0, size) orelse return error.MapFailed);

    // 24-bit BMP, rows stored bottom-up and padded to 4 bytes.
    const bmp_row = (width * 3 + 3) / 4 * 4;
    const pixel_bytes = bmp_row * height;
    const out = try gpa.alloc(u8, 54 + pixel_bytes);
    defer gpa.free(out);
    @memset(out, 0);
    out[0] = 'B';
    out[1] = 'M';
    std.mem.writeInt(u32, out[2..6], @intCast(out.len), .little);
    std.mem.writeInt(u32, out[10..14], 54, .little);
    std.mem.writeInt(u32, out[14..18], 40, .little);
    std.mem.writeInt(i32, out[18..22], @intCast(width), .little);
    std.mem.writeInt(i32, out[22..26], @intCast(height), .little);
    std.mem.writeInt(u16, out[26..28], 1, .little);
    std.mem.writeInt(u16, out[28..30], 24, .little);
    std.mem.writeInt(u32, out[34..38], pixel_bytes, .little);
    for (0..height) |y| {
        const src = mapped + y * padded_row;
        const dst = out[54 + (height - 1 - y) * bmp_row ..];
        for (0..width) |x| {
            dst[x * 3 + 0] = src[x * 4 + 2];
            dst[x * 3 + 1] = src[x * 4 + 1];
            dst[x * 3 + 2] = src[x * 4 + 0];
        }
    }

    const file = std.c.fopen(path, "wb") orelse return error.OpenFailed;
    defer _ = std.c.fclose(file);
    if (std.c.fwrite(out.ptr, 1, out.len, file) != out.len) return error.WriteFailed;
}
