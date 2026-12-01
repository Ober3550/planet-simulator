const std = @import("std");
const c = @import("c");
const Gpu = @import("gpu.zig").Gpu;
const RotationTest = @import("sim/rotation_test.zig").RotationTest;
const rotation_test = @import("sim/rotation_test.zig");
const views_mod = @import("view/views.zig");
const Views = views_mod.Views;
const Camera = views_mod.Camera;
const Shape = views_mod.Shape;
const capture = @import("view/capture.zig");

const log = std.log.scoped(.app);

const Ui = struct {
    running: bool = true,
    reset_requested: bool = true,
    shape: c_int = @intFromEnum(Shape.sphere),
    show_edges: bool = true,
    stripe_count: c_int = 6,
    camera: Camera = .{},
    orbiting: bool = false,
    reset_layout: bool = false,
};

const controls_title = "Simulation";
const globe_title = "Globe";
const net_title = "Net (20 faces unfolded)";

const Options = struct {
    tile_size: u32 = 512,
    frame_limit: ?u64 = null,
    paused: bool = false,
    /// Save the globe and net views as BMPs here every `capture_every` simulated seconds.
    capture_dir: ?[:0]const u8 = null,
    capture_every: f64 = 2.5,
};

fn parseArgs(args: []const [:0]const u8) !Options {
    var o: Options = .{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--paused")) {
            o.paused = true;
        } else if (std.mem.eql(u8, a, "--frames") and i + 1 < args.len) {
            i += 1;
            o.frame_limit = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--tile-size") and i + 1 < args.len) {
            i += 1;
            o.tile_size = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--capture") and i + 1 < args.len) {
            i += 1;
            o.capture_dir = args[i];
        } else if (std.mem.eql(u8, a, "--capture-every") and i + 1 < args.len) {
            i += 1;
            o.capture_every = try std.fmt.parseFloat(f64, args[i]);
        } else {
            log.err("unknown argument: {s} (options: --paused, --frames N, --tile-size N, --capture DIR, --capture-every SECONDS)", .{a});
            return error.InvalidArguments;
        }
    }
    return o;
}

pub fn main(init: std.process.Init) !void {
    const options = try parseArgs(try init.minimal.args.toSlice(init.arena.allocator()));

    _ = c.glfwSetErrorCallback(glfwError);
    if (c.glfwInit() == c.GLFW_FALSE) return error.GlfwInitFailed;
    defer c.glfwTerminate();

    c.glfwWindowHint(c.GLFW_CLIENT_API, c.GLFW_NO_API);
    const window = c.glfwCreateWindow(1680, 1050, "Planet Simulator", null, null) orelse return error.WindowCreationFailed;
    defer c.glfwDestroyWindow(window);

    var gpu = try Gpu.init(window);
    defer gpu.deinit();
    var fb_w: c_int = 0;
    var fb_h: c_int = 0;
    c.glfwGetFramebufferSize(window, &fb_w, &fb_h);
    gpu.configureSurface(@intCast(fb_w), @intCast(fb_h));

    if (!c.ui_backend_init(window, gpu.device, gpu.surface_format)) return error.UiInitFailed;
    defer c.ui_backend_shutdown();

    var sim = RotationTest.init(&gpu, options.tile_size);
    defer sim.deinit();
    var views = Views.init(&gpu, sim.topology, sim.fields);
    defer views.deinit();

    var ui: Ui = .{ .running = !options.paused };
    var last_time = c.glfwGetTime();
    var frame_ms: f64 = 0;
    var frames: u64 = 0;
    var next_capture: f64 = 0;
    var capture_index: u32 = 0;
    defer log.info("exiting after {d} frames, {d} steps, {d:.2}s simulated", .{ frames, sim.steps, sim.sim_time });

    while (c.glfwWindowShouldClose(window) == c.GLFW_FALSE) {
        c.glfwPollEvents();

        c.glfwGetFramebufferSize(window, &fb_w, &fb_h);
        if (fb_w != gpu.width or fb_h != gpu.height) gpu.configureSurface(@intCast(fb_w), @intCast(fb_h));
        if (fb_w == 0 or fb_h == 0) {
            c.glfwWaitEvents(); // minimised
            continue;
        }

        const surface_texture = gpu.acquireFrame() orelse continue;
        defer c.wgpuTextureRelease(surface_texture);
        const surface_view = c.wgpuTextureCreateView(surface_texture, null);
        defer c.wgpuTextureViewRelease(surface_view);

        const now = c.glfwGetTime();
        const dt: f32 = @floatCast(@min(now - last_time, 1.0 / 20.0));
        frame_ms = std.math.lerp(frame_ms, (now - last_time) * 1000.0, 0.1);
        last_time = now;

        // ── UI ──────────────────────────────────────────────────────────────
        c.ui_backend_new_frame();
        c.ui_backend_dockspace(controls_title, globe_title, net_title, views.net.aspect(), ui.reset_layout);
        ui.reset_layout = false;
        drawControls(&gpu, &sim, &ui, frame_ms);
        drawGlobe(&views, &ui);
        drawNet(&views);

        // ── GPU work ────────────────────────────────────────────────────────
        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);

        if (ui.reset_requested) {
            sim.params.stripe_count = @floatFromInt(ui.stripe_count);
            sim.reset(&gpu, encoder);
            ui.reset_requested = false;
        } else if (ui.running) {
            sim.step(&gpu, encoder, dt, ui.camera.yaw);
        }
        const edge_width: f32 = if (ui.show_edges) 2.5 else 0;
        views.render(&gpu, encoder, sim.current, ui.camera, @enumFromInt(ui.shape), edge_width);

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

        if (options.capture_dir) |dir| {
            if (sim.sim_time >= next_capture) {
                try saveCaptures(&gpu, init.gpa, &views, dir, capture_index);
                capture_index += 1;
                next_capture += options.capture_every;
            }
        }

        frames += 1;
        if (options.frame_limit) |limit| if (frames >= limit) break;
    }
}

fn saveCaptures(gpu: *Gpu, gpa: std.mem.Allocator, views: *Views, dir: []const u8, index: u32) !void {
    var path_buf: [1024]u8 = undefined;
    const targets = [_]struct { name: []const u8, target: views_mod.RenderTarget }{
        .{ .name = "globe", .target = views.globe },
        .{ .name = "net", .target = views.net },
    };
    for (targets) |t| {
        const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}_{d:0>3}.bmp", .{ dir, t.name, index }, 0);
        try capture.saveBmp(gpu, gpa, t.target.texture, t.target.width, t.target.height, path);
        log.info("saved {s}", .{path});
    }
}

fn drawControls(gpu: *Gpu, sim: *RotationTest, ui: *Ui, frame_ms: f64) void {
    defer c.igEnd();
    if (!c.igBegin(controls_title, null, 0)) return;

    c.igText("GPU: %s", &gpu.adapter_name);
    c.igText("Frame: %.2f ms", frame_ms);
    c.igText("Tiles: 10 x %u^2 texels (+%d halo)", sim.n, @as(c_int, rotation_test.halo));
    c.igText("Field memory: %.1f MB", @as(f64, @floatFromInt(sim.fieldBytes())) / (1024 * 1024));
    c.igSeparator();

    if (c.igButton(if (ui.running) "Pause" else "Run", .{ .x = 90, .y = 0 })) ui.running = !ui.running;
    c.igSameLine(0, -1);
    if (c.igButton("Reset", .{ .x = 90, .y = 0 })) ui.reset_requested = true;
    c.igText("Steps: %llu   Time: %.1f s", @as(c_ulonglong, sim.steps), sim.sim_time);

    const label: [*:0]const u8 = switch (sim.phase()) {
        .west_to_east => "Rotating west -> east",
        .north_to_south => "Rotating north -> south",
    };
    c.igTextUnformatted(label, null);
    const progress: f32 = @floatCast(1 - sim.phaseRemaining() / rotation_test.phase_seconds);
    c.igProgressBar(progress, .{ .x = -1, .y = 0 }, null);
    _ = c.igSliderFloat("Speed (deg/s)", &sim.speed_deg, 0, 120, "%.0f", 0);
    var cubic = sim.params.cubic != 0;
    if (c.igCheckbox("Bicubic sampling", &cubic)) sim.params.cubic = @intFromBool(cubic);
    if (c.igSliderInt("Stripes", &ui.stripe_count, 1, 16, "%d", 0)) ui.reset_requested = true;
    c.igSeparator();

    c.igTextUnformatted("Globe", null);
    _ = c.igRadioButton_IntPtr("Sphere", &ui.shape, @intFromEnum(Shape.sphere));
    c.igSameLine(0, -1);
    _ = c.igRadioButton_IntPtr("Flat faces", &ui.shape, @intFromEnum(Shape.flat_faces));
    _ = c.igCheckbox("Show tile edges", &ui.show_edges);
    c.igTextDisabled("Drag the globe to orbit, scroll to zoom.");
    c.igSeparator();
    if (c.igButton("Reset layout", .{ .x = 0, .y = 0 })) ui.reset_layout = true;
}

fn drawGlobe(views: *Views, ui: *Ui) void {
    defer c.igEnd();
    if (!c.igBegin(globe_title, null, c.ImGuiWindowFlags_NoScrollbar | c.ImGuiWindowFlags_NoScrollWithMouse)) return;

    const avail = c.igGetContentRegionAvail();
    const side = @max(64, @min(avail.x, avail.y));
    centerItem(avail, .{ .x = side, .y = side });
    c.igImage(textureRef(views.globe.view), .{ .x = side, .y = side }, .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 1 });

    const mouse = c.ui_backend_mouse();
    if (c.igIsItemHovered(0)) {
        if (c.igIsMouseClicked_Bool(0, false)) ui.orbiting = true;
        if (mouse.wheel != 0) ui.camera.zoom(mouse.wheel);
    }
    if (ui.orbiting) {
        if (c.igIsMouseDown_Nil(0)) ui.camera.orbit(mouse.dx, mouse.dy) else ui.orbiting = false;
    }
}

fn drawNet(views: *Views) void {
    defer c.igEnd();
    if (!c.igBegin(net_title, null, c.ImGuiWindowFlags_NoScrollbar)) return;

    const avail = c.igGetContentRegionAvail();
    const aspect = @as(f32, @floatFromInt(views.net.width)) / @as(f32, @floatFromInt(views.net.height));
    const w = @max(64, @min(avail.x, avail.y * aspect));
    centerItem(avail, .{ .x = w, .y = w / aspect });
    c.igImage(textureRef(views.net.view), .{ .x = w, .y = w / aspect }, .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 1 });
}

/// Moves the cursor so an item of `size` sits centred in the `avail` region.
fn centerItem(avail: c.ImVec2_c, size: c.ImVec2_c) void {
    const cur = c.igGetCursorPos();
    c.igSetCursorPos(.{ .x = cur.x + @max(0, (avail.x - size.x) / 2), .y = cur.y + @max(0, (avail.y - size.y) / 2) });
}

/// The ImGui WebGPU backend treats ImTextureID as a WGPUTextureView, so view
/// textures are drawn straight from GPU memory.
fn textureRef(view: c.WGPUTextureView) c.ImTextureRef_c {
    return .{ ._TexData = null, ._TexID = @intFromPtr(view) };
}

fn glfwError(code: c_int, description: [*c]const u8) callconv(.c) void {
    log.err("GLFW error {d}: {s}", .{ code, description });
}
