const std = @import("std");
const c = @import("c");
const Gpu = @import("gpu.zig").Gpu;
const ReactionDiffusion = @import("sim/reaction_diffusion.zig").ReactionDiffusion;

const log = std.log.scoped(.app);

const sim_size = 512;

const RunState = struct {
    running: bool = false,
    steps_per_frame: i32 = 8,
    step_once: bool = false,
    seed: u64 = 1,
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;

    _ = c.glfwSetErrorCallback(glfwError);
    if (c.glfwInit() == c.GLFW_FALSE) return error.GlfwInitFailed;
    defer c.glfwTerminate();

    c.glfwWindowHint(c.GLFW_CLIENT_API, c.GLFW_NO_API);
    const window = c.glfwCreateWindow(1600, 1000, "Planet Simulator", null, null) orelse return error.WindowCreationFailed;
    defer c.glfwDestroyWindow(window);

    var gpu = try Gpu.init(window);
    defer gpu.deinit();
    var fb_w: c_int = 0;
    var fb_h: c_int = 0;
    c.glfwGetFramebufferSize(window, &fb_w, &fb_h);
    gpu.configureSurface(@intCast(fb_w), @intCast(fb_h));

    if (!c.ui_backend_init(window, gpu.device, gpu.surface_format)) return error.UiInitFailed;
    defer c.ui_backend_shutdown();

    var sim = try ReactionDiffusion.init(&gpu, gpa, sim_size, 1);
    defer sim.deinit();

    var run: RunState = .{};
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    // --run: start stepping immediately. --frames N: quit after N frames (smoke tests).
    var frame_limit: ?u64 = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--run")) {
            run.running = true;
        } else if (std.mem.eql(u8, args[i], "--frames") and i + 1 < args.len) {
            i += 1;
            frame_limit = try std.fmt.parseInt(u64, args[i], 10);
        } else {
            log.err("unknown argument: {s}", .{args[i]});
            return error.InvalidArguments;
        }
    }
    var frames: u64 = 0;
    defer log.info("exiting after {d} frames, {d} simulation steps", .{ frames, sim.steps });
    var last_time = c.glfwGetTime();
    var frame_ms: f64 = 0;

    while (c.glfwWindowShouldClose(window) == c.GLFW_FALSE) {
        c.glfwPollEvents();

        c.glfwGetFramebufferSize(window, &fb_w, &fb_h);
        if (fb_w != gpu.width or fb_h != gpu.height) gpu.configureSurface(@intCast(fb_w), @intCast(fb_h));
        if (fb_w == 0 or fb_h == 0) {
            c.glfwWaitEvents(); // minimised: sleep until something happens
            continue;
        }

        const surface_texture = gpu.acquireFrame() orelse continue;
        defer c.wgpuTextureRelease(surface_texture);
        const surface_view = c.wgpuTextureCreateView(surface_texture, null);
        defer c.wgpuTextureViewRelease(surface_view);

        const now = c.glfwGetTime();
        frame_ms = std.math.lerp(frame_ms, (now - last_time) * 1000.0, 0.1);
        last_time = now;

        // ── UI ──────────────────────────────────────────────────────────────
        c.ui_backend_new_frame();
        try drawControls(&gpu, gpa, &sim, &run, frame_ms);
        drawViewport(&sim);

        // ── GPU work ────────────────────────────────────────────────────────
        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);

        const steps: u32 = if (run.running) @intCast(run.steps_per_frame) else if (run.step_once) 1 else 0;
        run.step_once = false;
        sim.encodeSteps(encoder, steps);
        sim.encodeDisplay(encoder);

        const attachment = std.mem.zeroInit(c.WGPURenderPassColorAttachment, .{
            .view = surface_view,
            .depthSlice = c.WGPU_DEPTH_SLICE_UNDEFINED,
            .loadOp = c.WGPULoadOp_Clear,
            .storeOp = c.WGPUStoreOp_Store,
            .clearValue = c.WGPUColor{ .r = 0.02, .g = 0.02, .b = 0.03, .a = 1 },
        });
        const pass = c.wgpuCommandEncoderBeginRenderPass(encoder, &std.mem.zeroInit(c.WGPURenderPassDescriptor, .{
            .colorAttachmentCount = 1,
            .colorAttachments = &attachment,
        }));
        c.ui_backend_render(pass);
        c.wgpuRenderPassEncoderEnd(pass);
        c.wgpuRenderPassEncoderRelease(pass);

        const commands = c.wgpuCommandEncoderFinish(encoder, null);
        defer c.wgpuCommandBufferRelease(commands);
        c.wgpuQueueSubmit(gpu.queue, 1, &commands);
        _ = c.wgpuSurfacePresent(gpu.surface);

        frames += 1;
        if (frame_limit) |limit| if (frames >= limit) break;
    }
}

fn drawControls(gpu: *Gpu, gpa: std.mem.Allocator, sim: *ReactionDiffusion, run: *RunState, frame_ms: f64) !void {
    c.igSetNextWindowPos(.{ .x = 16, .y = 16 }, c.ImGuiCond_FirstUseEver, .{ .x = 0, .y = 0 });
    c.igSetNextWindowSize(.{ .x = 340, .y = 0 }, c.ImGuiCond_FirstUseEver);
    defer c.igEnd();
    if (!c.igBegin("Simulation", null, 0)) return;

    c.igText("GPU: %s", &gpu.adapter_name);
    c.igText("Frame: %.2f ms", frame_ms);
    c.igSeparator();

    if (c.igButton(if (run.running) "Pause" else "Run", .{ .x = 80, .y = 0 })) run.running = !run.running;
    c.igSameLine(0, -1);
    c.igBeginDisabled(run.running);
    if (c.igButton("Step", .{ .x = 80, .y = 0 })) run.step_once = true;
    c.igEndDisabled();
    c.igSameLine(0, -1);
    if (c.igButton("Reseed", .{ .x = 80, .y = 0 })) {
        run.seed +%= 1;
        try sim.reseed(gpu, gpa, run.seed);
    }

    _ = c.igSliderInt("Steps / frame", &run.steps_per_frame, 1, 256, "%d", 0);
    c.igText("Steps: %llu", @as(c_ulonglong, sim.steps));
    c.igSeparator();

    c.igTextUnformatted("Placeholder kernel: Gray-Scott reaction-diffusion", null);
    var changed = false;
    changed = c.igSliderFloat("Feed", &sim.params.feed, 0.01, 0.10, "%.4f", 0) or changed;
    changed = c.igSliderFloat("Kill", &sim.params.kill, 0.04, 0.07, "%.4f", 0) or changed;
    if (changed) sim.uploadParams(gpu);
}

fn drawViewport(sim: *ReactionDiffusion) void {
    c.igSetNextWindowPos(.{ .x = 372, .y = 16 }, c.ImGuiCond_FirstUseEver, .{ .x = 0, .y = 0 });
    c.igSetNextWindowSize(.{ .x = 820, .y = 860 }, c.ImGuiCond_FirstUseEver);
    defer c.igEnd();
    if (!c.igBegin("World", null, 0)) return;

    const avail = c.igGetContentRegionAvail();
    const side = @max(64, @min(avail.x, avail.y));
    // The backend treats ImTextureID as a WGPUTextureView, so the simulation's
    // display texture is drawn straight from GPU memory.
    const tex: c.ImTextureRef_c = .{ ._TexData = null, ._TexID = @intFromPtr(sim.display_view) };
    c.igImage(tex, .{ .x = side, .y = side }, .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 1 });
}

fn glfwError(code: c_int, description: [*c]const u8) callconv(.c) void {
    log.err("GLFW error {d}: {s}", .{ code, description });
}
