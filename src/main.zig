const std = @import("std");
const c = @import("c");
const Gpu = @import("gpu.zig").Gpu;
const RotationTest = @import("sim/rotation_test.zig").RotationTest;
const rotation_test = @import("sim/rotation_test.zig");
const plates_mod = @import("sim/plates.zig");
const Plates = plates_mod.Plates;
const terrain_mod = @import("sim/terrain.zig");
const Terrain = terrain_mod.Terrain;
const views_mod = @import("view/views.zig");
const Views = views_mod.Views;
const Camera = views_mod.Camera;
const Shape = views_mod.Shape;
const MapCamera = views_mod.MapCamera;
const Grid = plates_mod.Grid;
const capture = @import("view/capture.zig");

const log = std.log.scoped(.app);

/// View and app state shared by every simulation.
const Ui = struct {
    running: bool = true,
    shape: c_int = @backingInt(Shape.sphere),
    show_edges: bool = false,
    camera: Camera = .{},
    orbiting: bool = false,
    map: MapCamera = .{},
    panning: bool = false,
    reset_layout: bool = false,
    // Rotation test only.
    reset_requested: bool = true,
    stripe_count: c_int = 6,
};

/// Plate simulation controls. Editing `config` starts a new run; editing
/// `grid` rebuilds the world (new buffers and pipelines), then starts a new run.
const PlateUi = struct {
    grid: Grid,
    rebuild: bool = false,
    config: plates_mod.Config,
    target_iterations: c_int,
    iterations_per_frame: c_int = 4,
    display: plates_mod.DisplayOptions = .{},
    regenerate: bool = false,
    step_once: bool = false,
    // Hydrology. The terrain is (re)started from the crust on `reset_terrain`,
    // and whenever the tectonics restart while it is on.
    terrain_mode: c_int = @backingInt(terrain_mod.Mode.off),
    terrain_config: terrain_mod.Config = .{},
    reset_terrain: bool = false,
};

fn terrainMode(pu: *const PlateUi) terrain_mod.Mode {
    return @fromBackingInt(@intCast(pu.terrain_mode));
}

// The text after "###" is the window's ID (and its key in imgui.ini), so the
// visible titles can change with the world without losing the docked layout.
const controls_title = "Simulation";
const Titles = struct { main: [*:0]const u8, overview: [*:0]const u8 };
fn titles(kind: plates_mod.Kind) Titles {
    return switch (kind) {
        .sphere => .{ .main = "Globe###main_view", .overview = "Net (20 faces unfolded)###overview" },
        .torus => .{ .main = "Map (wraps)###main_view", .overview = "Whole world (chunk grid)###overview" },
    };
}

/// Texel bytes across all plate and terrain fields (see fieldBytes).
const plate_bytes_per_texel = 48;
const terrain_bytes_per_texel = 48;

const usage =
    \\options:
    \\  --seed N                 world seed (default 1)
    \\  --plates N               number of tectonic plates, 2-64 (default 14)
    \\  --iterations N           iterations to run, then stop (default 400)
    \\  --myr-per-iteration X    simulated Myr per iteration (default 0.5)
    \\  --set NAME=VALUE         set any numeric plate or terrain setting (e.g. slab_pull=0, k_erosion=1e-7)
    \\  --paused                 start paused
    \\  --torus                  flat torus world instead of the sphere
    \\  --chunks N               torus chunks per side (default 4)
    \\  --tile-size N            texels per tile/chunk side (default 256 sphere, 128 torus)
    \\  --erosion                run hydrology and erosion with the tectonics; show the heightmap
    \\  --layer NAME             display layer: plates, crust, age, speed, height
    \\  --grey NAME              height grey scale: linear, stretched, equalised
    \\  --frames N               quit after N frames (smoke tests)
    \\  --capture DIR            save globe/net BMPs to DIR
    \\  --capture-every X        capture interval in simulated time (default 2.5)
    \\  --bench N                time N iterations on the GPU, log per-kernel times, exit
    \\  --freeze-after N         with --bench --erosion: stop the plates after N iterations, erode only
    \\  --dump FILE              with --bench: write the final plate ids to FILE; with --erosion
    \\                           also FILE.height/.water/.flow/.crust and FILE.json (tools/compare.py)
    \\  --rotation-test          run the icosphere rotation test instead of plates
;

const Options = struct {
    tile_size: ?u32 = null,
    torus: bool = false,
    chunks: u32 = 4,
    frame_limit: ?u64 = null,
    paused: bool = false,
    erosion: bool = false,
    layer: ?plates_mod.Layer = null,
    grey: ?plates_mod.GreyMode = null,
    rotation_test: bool = false,
    plates: plates_mod.Config = .{},
    terrain: terrain_mod.Config = .{},
    iterations: u32 = 400,
    /// Save the globe and net views as BMPs here every `capture_every` units of
    /// simulated time (Myr for plates, seconds for the rotation test).
    capture_dir: ?[:0]const u8 = null,
    capture_every: f64 = 2.5,
    /// Time `bench` iterations on the GPU (no window loop or vsync), log, exit.
    bench: ?u32 = null,
    /// With --bench: write the final plate ids here, to diff runs texel by texel.
    dump: ?[]const u8 = null,
    /// With --bench --erosion: freeze the plates after this many iterations
    /// and only erode (the decay test, plan-erosion.md E0).
    freeze_after: ?u32 = null,
};

fn parseArgs(args: []const [:0]const u8) !Options {
    var o: Options = .{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const has_value = i + 1 < args.len;
        if (std.mem.eql(u8, a, "--paused")) {
            o.paused = true;
        } else if (std.mem.eql(u8, a, "--bench") and has_value) {
            i += 1;
            o.bench = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--dump") and has_value) {
            i += 1;
            o.dump = args[i];
        } else if (std.mem.eql(u8, a, "--freeze-after") and has_value) {
            i += 1;
            o.freeze_after = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--layer") and has_value) {
            i += 1;
            o.layer = std.meta.stringToEnum(plates_mod.Layer, args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--erosion")) {
            o.erosion = true;
        } else if (std.mem.eql(u8, a, "--torus")) {
            o.torus = true;
        } else if (std.mem.eql(u8, a, "--chunks") and has_value) {
            i += 1;
            o.chunks = std.math.clamp(try std.fmt.parseInt(u32, args[i], 10), 1, 16);
        } else if (std.mem.eql(u8, a, "--rotation-test")) {
            o.rotation_test = true;
        } else if (std.mem.eql(u8, a, "--seed") and has_value) {
            i += 1;
            o.plates.seed = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--plates") and has_value) {
            i += 1;
            o.plates.plate_count = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--iterations") and has_value) {
            i += 1;
            o.iterations = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--myr-per-iteration") and has_value) {
            i += 1;
            o.plates.myr_per_iteration = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--grey") and has_value) {
            i += 1;
            o.grey = std.meta.stringToEnum(plates_mod.GreyMode, args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--frames") and has_value) {
            i += 1;
            o.frame_limit = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--tile-size") and has_value) {
            i += 1;
            o.tile_size = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--capture") and has_value) {
            i += 1;
            o.capture_dir = args[i];
        } else if (std.mem.eql(u8, a, "--capture-every") and has_value) {
            i += 1;
            o.capture_every = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, a, "--set") and has_value) {
            i += 1;
            try setConfig(&o, args[i]);
        } else {
            log.err("unknown argument: {s}\n" ++ usage, .{a});
            return error.InvalidArguments;
        }
    }
    if (o.rotation_test and o.torus) {
        log.err("--rotation-test runs on the sphere only", .{});
        return error.InvalidArguments;
    }
    return o;
}

/// `--set NAME=VALUE`: any numeric field of the plate or terrain config, by
/// name (plate settings first).
fn setConfig(o: *Options, arg: []const u8) !void {
    const eq = std.mem.indexOfScalar(u8, arg, '=') orelse return error.InvalidArguments;
    const name, const value = .{ arg[0..eq], arg[eq + 1 ..] };
    if (try setField(plates_mod.Config, &o.plates, name, value)) return;
    if (try setField(terrain_mod.Config, &o.terrain, name, value)) return;
    log.err("--set: no plate or terrain setting named {s}", .{name});
    return error.InvalidArguments;
}

fn setField(comptime Config: type, cfg: *Config, name: []const u8, value: []const u8) !bool {
    const info = @typeInfo(Config).@"struct";
    inline for (info.field_names, info.field_types) |field, T| {
        if (std.mem.eql(u8, field, name)) {
            switch (@typeInfo(T)) {
                .float => @field(cfg, field) = try std.fmt.parseFloat(T, value),
                .int => @field(cfg, field) = try std.fmt.parseInt(T, value, 10),
                else => return error.InvalidArguments,
            }
            return true;
        }
    }
    return false;
}

fn optionsGrid(o: Options) Grid {
    return if (o.torus)
        .{ .kind = .torus, .n = o.tile_size orelse 128, .tiles_per_side = o.chunks }
    else
        .{ .kind = .sphere, .n = o.tile_size orelse 256 };
}

/// The simulation driving the views.
const Sim = union(enum) {
    plates: Plates,
    rotation: RotationTest,

    fn topology(self: *const Sim) c.WGPUBuffer {
        return switch (self.*) {
            inline else => |*s| s.topology,
        };
    }

    fn grid(self: *const Sim) Grid {
        return switch (self.*) {
            .plates => |*p| p.grid,
            .rotation => |*r| .{ .kind = .sphere, .n = r.n },
        };
    }

    fn display(self: *const Sim) c.WGPUBuffer {
        return switch (self.*) {
            inline else => |*s| s.display,
        };
    }

    fn simTime(self: *const Sim) f64 {
        return switch (self.*) {
            .plates => |*p| p.simTimeMyr(),
            .rotation => |*r| r.sim_time,
        };
    }

    fn deinit(self: *Sim) void {
        switch (self.*) {
            inline else => |*s| s.deinit(),
        }
    }
};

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

    const start_grid = optionsGrid(options);
    if (options.bench) |iterations| return bench(&gpu, init.gpa, init.io, start_grid, options, iterations);
    var sim: Sim = if (options.rotation_test)
        .{ .rotation = RotationTest.init(&gpu, start_grid.n) }
    else
        .{ .plates = Plates.init(&gpu, start_grid, options.plates) };
    defer sim.deinit();
    var views = Views.init(&gpu, sim.grid(), sim.topology(), sim.display());
    defer views.deinit();
    // Shares the plates' topology, crust and display buffers; freed first.
    var terrain: ?Terrain = if (sim == .plates) Terrain.init(&gpu, &sim.plates) else null;
    defer if (terrain) |*tr| tr.deinit();

    var ui: Ui = .{ .running = !options.paused, .show_edges = options.rotation_test };
    var plate_ui: PlateUi = .{ .grid = start_grid, .config = options.plates, .target_iterations = @intCast(options.iterations) };
    if (options.erosion) {
        plate_ui.terrain_mode = @backingInt(terrain_mod.Mode.coupled);
        plate_ui.reset_terrain = true;
        plate_ui.display.layer = .height;
    }
    if (options.layer) |l| plate_ui.display.layer = l;
    if (options.grey) |g| plate_ui.display.grey_mode = g;
    var last_time = c.glfwGetTime();
    var frame_ms: f64 = 0;
    var frames: u64 = 0;
    var next_capture: f64 = 0;
    var capture_index: u32 = 0;
    defer switch (sim) {
        .plates => |*p| log.info("exiting after {d} frames: seed {d}, {d} plates, iteration {d}, {d:.1} Myr, {d} keyframes", .{ frames, p.config.seed, p.config.plate_count, p.iteration, p.simTimeMyr(), p.keyframes }),
        .rotation => |*r| log.info("exiting after {d} frames, {d} steps, {d:.2}s simulated", .{ frames, r.steps, r.sim_time }),
    };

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

        // ── World rebuild (before the UI, which draws the views' textures) ──
        if (sim == .plates and plate_ui.rebuild) {
            plate_ui.rebuild = false;
            plate_ui.regenerate = false;
            views.deinit();
            if (terrain) |*tr| tr.deinit();
            sim.deinit();
            sim = .{ .plates = Plates.init(&gpu, plate_ui.grid, plate_ui.config) };
            views = Views.init(&gpu, sim.grid(), sim.topology(), sim.display());
            terrain = Terrain.init(&gpu, &sim.plates);
            plate_ui.reset_terrain = terrainMode(&plate_ui) != .off;
            ui.map = .{};
            log.info("rebuilt world: {s}, {d} tiles of {d}^2 texels", .{ @tagName(plate_ui.grid.kind), plate_ui.grid.tileCount(), plate_ui.grid.n });
        }

        // ── UI ──────────────────────────────────────────────────────────────
        const t = titles(sim.grid().kind);
        c.ui_backend_new_frame();
        c.ui_backend_dockspace(controls_title, t.main, t.overview, views.overview().aspect(), ui.reset_layout);
        ui.reset_layout = false;
        switch (sim) {
            .plates => |*p| drawPlateControls(&gpu, p, &terrain.?, &ui, &plate_ui, frame_ms),
            .rotation => |*r| drawRotationControls(&gpu, r, &ui, frame_ms),
        }
        drawMainView(&views, &ui, t.main);
        drawOverview(&views, t.overview);

        // ── Simulation (plates submit their own iterations) ─────────────────
        if (sim == .plates) {
            const p = &sim.plates;
            const tr = &terrain.?;
            const mode = terrainMode(&plate_ui);
            tr.config = plate_ui.terrain_config;
            if (plate_ui.regenerate) {
                p.regenerate(&gpu, plate_ui.config);
                plate_ui.regenerate = false;
                plate_ui.reset_terrain = mode != .off;
            }
            if (plate_ui.reset_terrain) {
                tr.reset(&gpu, p);
                plate_ui.reset_terrain = false;
            }
            const target: u64 = @intCast(plate_ui.target_iterations);
            const per_frame: u64 = @intCast(plate_ui.iterations_per_frame);
            // Erosion-only runs until paused; tectonics stop at the target.
            const count: u32 = if (plate_ui.step_once) 1 else if (!ui.running) 0 else if (mode == .erosion_only)
                @intCast(per_frame)
            else
                @intCast(@min(per_frame, target -| p.iteration));
            plate_ui.step_once = false;
            const steps = @max(1, plate_ui.terrain_config.steps_per_iteration);
            switch (mode) {
                .off => p.advance(&gpu, count),
                .coupled => for (0..count) |_| {
                    const keyframes = p.keyframes;
                    p.advance(&gpu, 1);
                    tr.followTectonics(&gpu, p.keyframes != keyframes);
                    tr.advance(&gpu, p, steps);
                },
                .erosion_only => tr.advance(&gpu, p, count * steps),
            }
        }

        // ── Frame: display colours, views, UI ───────────────────────────────
        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, null);
        defer c.wgpuCommandEncoderRelease(encoder);

        switch (sim) {
            .plates => |*p| if (plate_ui.display.layer == .height and terrainMode(&plate_ui) != .off)
                terrain.?.recordDisplay(&gpu, encoder, p, plate_ui.display)
            else
                p.recordDisplay(&gpu, encoder, plate_ui.display),
            .rotation => |*r| {
                if (ui.reset_requested) {
                    r.params.stripe_count = @floatFromInt(ui.stripe_count);
                    r.reset(&gpu, encoder);
                    ui.reset_requested = false;
                } else if (ui.running) {
                    r.step(&gpu, encoder, dt, ui.camera.yaw);
                }
            },
        }
        views.render(&gpu, encoder, .{
            .camera = ui.camera,
            .map = ui.map,
            .shape = @fromBackingInt(@intCast(ui.shape)),
            .edge_width = if (ui.show_edges) 2.5 else 0,
        });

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
            if (sim.simTime() >= next_capture) {
                try saveCaptures(&gpu, init.gpa, &views, dir, capture_index);
                capture_index += 1;
                next_capture += options.capture_every;
            }
        }

        frames += 1;
        if (options.frame_limit) |limit| if (frames >= limit) break;
    }
}

/// Per-kernel GPU times, then a full run of `iterations`; optionally
/// dumps the final plate ids so variants can be compared texel for texel.
fn bench(gpu: *Gpu, gpa: std.mem.Allocator, io: std.Io, g: Grid, options: Options, iterations: u32) !void {
    var p = Plates.init(gpu, g, options.plates);
    defer p.deinit();
    gpu.waitIdle();
    const k = p.benchKernels(gpu, 20);
    // Warm up, then time the run from a fresh start.
    p.advance(gpu, 20);
    p.regenerate(gpu, options.plates);
    gpu.waitIdle();
    const t0 = c.glfwGetTime();
    p.advance(gpu, iterations);
    gpu.waitIdle();
    const total = (c.glfwGetTime() - t0) * 1000;
    log.info("bench {s} n={d} tiles={d} plates={d}: move {d:.3} boundary {d:.3} fill {d:.3} display {d:.3} reach {d:.3} ms/dispatch; run {d:.0} ms = {d:.3} ms/iteration, {d} keyframes", .{
        @tagName(g.kind), g.n, g.tileCount(), p.config.plate_count, k[0], k[1], k[2], k[3], k[4], total, total / @as(f64, @floatFromInt(iterations)), p.keyframes,
    });
    if (options.erosion) {
        // The same run, coupled to erosion.
        var tr = Terrain.init(gpu, &p);
        defer tr.deinit();
        tr.config = options.terrain;
        const steps = tr.config.steps_per_iteration;
        p.regenerate(gpu, options.plates);
        tr.reset(gpu, &p);
        if (options.dump) |path| {
            // FILE.start.crust: the starting crust, for budgets over the run.
            const bytes = try gpu.readBuffer(gpa, p.cur_crust);
            defer gpa.free(bytes);
            var name_buf: [1024]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "{s}.start.crust", .{path});
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = name, .data = bytes });
        }
        gpu.waitIdle();
        const t1 = c.glfwGetTime();
        for (0..iterations) |it| {
            if (options.freeze_after == null or it < options.freeze_after.?) {
                const keyframes = p.keyframes;
                p.advance(gpu, 1);
                tr.followTectonics(gpu, p.keyframes != keyframes);
            }
            tr.advance(gpu, &p, steps);
        }
        gpu.waitIdle();
        const coupled = (c.glfwGetTime() - t1) * 1000;
        log.info("bench with erosion ({d} steps/iteration): {d:.0} ms = {d:.3} ms/iteration, {d:.3} ms/erosion step", .{
            steps, coupled, coupled / @as(f64, @floatFromInt(iterations)), (coupled - total) / @as(f64, @floatFromInt(iterations * steps)),
        });
        if (options.dump) |path| {
            // FILE.height, .water, .flow, .lake, .eroded, .deposited, .rain, .runoff, .crust, .sediment:
            // raw f32/u32/vec4f fields, halos included.
            const fields = [_]struct { ext: []const u8, buf: c.WGPUBuffer }{
                .{ .ext = ".height", .buf = tr.height }, .{ .ext = ".water", .buf = tr.water },
                .{ .ext = ".flow", .buf = tr.flow },     .{ .ext = ".crust", .buf = p.cur_crust },
                .{ .ext = ".sediment", .buf = p.cur_sediment }, .{ .ext = ".lake", .buf = tr.lake },
                .{ .ext = ".eroded", .buf = tr.eroded_total }, .{ .ext = ".deposited", .buf = tr.deposited_total },
                .{ .ext = ".rain", .buf = tr.rain }, .{ .ext = ".runoff", .buf = tr.runoff },
            };
            for (fields) |f| {
                const bytes = try gpu.readBuffer(gpa, f.buf);
                defer gpa.free(bytes);
                var name_buf: [1024]u8 = undefined;
                const name = try std.fmt.bufPrint(&name_buf, "{s}{s}", .{ path, f.ext });
                try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = name, .data = bytes });
            }
            // FILE.json: the layout the fields need to be read back (tools/compare.py).
            var name_buf: [1024]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "{s}.json", .{path});
            var json_buf: [512]u8 = undefined;
            const json = try std.fmt.bufPrint(&json_buf, "{{\"kind\": \"{s}\", \"n\": {d}, \"tiles_per_side\": {d}, \"tiles\": {d}, \"halo\": {d}, \"texel_km\": {d:.4}, \"myr\": {d:.3}, \"iterations\": {d}}}\n", .{ @tagName(g.kind), g.n, g.tiles_per_side, g.tileCount(), plates_mod.halo, @sqrt(tr.params.texel_area) / 1000, p.simTimeMyr(), iterations });
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = name, .data = json });
        }
    }
    if (options.dump) |path| {
        const bytes = try gpu.readBuffer(gpa, p.cur_plate);
        defer gpa.free(bytes);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
    }
}

fn saveCaptures(gpu: *Gpu, gpa: std.mem.Allocator, views: *Views, dir: []const u8, index: u32) !void {
    var path_buf: [1024]u8 = undefined;
    const sphere = views.* == .sphere;
    const targets = [_]struct { name: []const u8, target: views_mod.RenderTarget }{
        .{ .name = if (sphere) "globe" else "map", .target = views.main() },
        .{ .name = if (sphere) "net" else "world", .target = views.overview() },
    };
    for (targets) |t| {
        const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}_{d:0>3}.bmp", .{ dir, t.name, index }, 0);
        try capture.saveBmp(gpu, gpa, t.target.texture, t.target.width, t.target.height, path);
        log.info("saved {s}", .{path});
    }
}

fn drawStats(gpu: *Gpu, g: Grid, halo: u32, bytes: u64, frame_ms: f64) void {
    c.igText("GPU: %s", &gpu.adapter_name);
    c.igText("Frame: %.2f ms", frame_ms);
    switch (g.kind) {
        .sphere => c.igText("Tiles: 10 x %u^2 texels (+%u halo)", g.n, halo),
        .torus => c.igText("Chunks: %u x %u of %u^2 texels (+%u halo)", g.tiles_per_side, g.tiles_per_side, g.n, halo),
    }
    c.igText("Field memory: %.1f MB", @as(f64, @floatFromInt(bytes)) / (1024 * 1024));
    c.igSeparator();
}

fn drawViewControls(ui: *Ui, kind: plates_mod.Kind) void {
    switch (kind) {
        .sphere => {
            c.igSeparatorText("Globe");
            _ = c.igRadioButton_IntPtr("Sphere", &ui.shape, @backingInt(Shape.sphere));
            c.igSameLine(0, -1);
            _ = c.igRadioButton_IntPtr("Flat faces", &ui.shape, @backingInt(Shape.flat_faces));
            _ = c.igCheckbox("Show tile edges", &ui.show_edges);
            c.igTextDisabled("Drag the globe to orbit, scroll to zoom.");
        },
        .torus => {
            c.igSeparatorText("Map");
            _ = c.igCheckbox("Show chunk edges", &ui.show_edges);
            if (c.igButton("Reset map", .{ .x = 0, .y = 0 })) ui.map = .{};
            c.igSameLine(0, -1);
            c.igText("zoom %.2fx", 1 / ui.map.span);
            c.igTextDisabled("Drag the map to pan, scroll to zoom. It wraps both ways.");
        },
    }
    c.igSeparator();
    if (c.igButton("Reset layout", .{ .x = 0, .y = 0 })) ui.reset_layout = true;
}

fn drawPlateControls(gpu: *Gpu, sim: *Plates, terrain: *const Terrain, ui: *Ui, pu: *PlateUi, frame_ms: f64) void {
    defer c.igEnd();
    if (!c.igBegin(controls_title, null, 0)) return;
    drawStats(gpu, sim.grid, plates_mod.halo, sim.fieldBytes() + terrain.fieldBytes(), frame_ms);
    c.igPushItemWidth(@max(120, c.igGetContentRegionAvail().x * 0.5));
    defer c.igPopItemWidth();

    // Running sits above the tabs: it is needed whichever tab is open.
    if (c.igInputInt("Iterations", &pu.target_iterations, 50, 500, 0)) pu.target_iterations = @max(0, pu.target_iterations);
    _ = c.igSliderInt("Iterations / frame", &pu.iterations_per_frame, 1, 64, "%d", 0);
    if (c.igButton(if (ui.running) "Pause" else "Run", .{ .x = 80, .y = 0 })) ui.running = !ui.running;
    c.igSameLine(0, -1);
    if (c.igButton("Step", .{ .x = 80, .y = 0 })) pu.step_once = true;
    c.igSameLine(0, -1);
    if (c.igButton("Restart", .{ .x = 80, .y = 0 })) pu.regenerate = true;
    const target: f64 = @floatFromInt(@max(1, pu.target_iterations));
    const done = sim.iteration >= @as(u64, @intCast(pu.target_iterations));
    c.igText("Iteration %llu / %d   %.1f Myr%s", @as(c_ulonglong, sim.iteration), pu.target_iterations, sim.simTimeMyr(), @as([*:0]const u8, if (done) "   (done)" else ""));
    c.igProgressBar(@floatCast(@min(1, @as(f64, @floatFromInt(sim.iteration)) / target)), .{ .x = -1, .y = 0 }, null);
    if (terrainMode(pu) != .off) {
        c.igText("Erosion: %llu steps, %.2f Myr (since %.1f Myr)%s", @as(c_ulonglong, terrain.steps), terrain.years / 1e6, terrain.reset_myr, @as([*:0]const u8, if (terrainMode(pu) == .erosion_only) "   tectonics frozen" else ""));
    }
    c.igSpacing();

    if (!c.igBeginTabBar("settings", 0)) return;
    defer c.igEndTabBar();
    if (c.igBeginTabItem("World", null, 0)) {
        drawWorldTab(sim, pu);
        c.igEndTabItem();
    }
    if (c.igBeginTabItem("Tectonics", null, 0)) {
        drawTectonicsTab(sim, pu);
        c.igEndTabItem();
    }
    if (c.igBeginTabItem("Hydrology", null, 0)) {
        drawHydrologyTab(sim, pu);
        c.igEndTabItem();
    }
    if (c.igBeginTabItem("View", null, 0)) {
        drawViewControls(ui, sim.grid.kind);
        c.igEndTabItem();
    }
}

/// Seed, shape, resolution and size: everything that is not tectonics.
fn drawWorldTab(sim: *Plates, pu: *PlateUi) void {
    const cfg = &pu.config;
    var changed = false;

    c.igSeparatorText("Seed");
    const seed_step: u32 = 1;
    changed = c.igInputScalar("Seed", c.ImGuiDataType_U32, &cfg.seed, &seed_step, null, "%u", 0) or changed;
    c.igSameLine(0, -1);
    if (c.igButton("Random", .{ .x = 0, .y = 0 })) {
        const now: u64 = @bitCast(c.glfwGetTime());
        cfg.seed = @truncate(std.hash.Wyhash.hash(cfg.seed, std.mem.asBytes(&now)));
        changed = true;
    }
    c.igTextDisabled("Seed + settings + iteration count = the same world, every time.");

    // Topology and resolution reallocate the fields, so they rebuild the world.
    c.igSeparatorText("Topology");
    var kind: c_int = @backingInt(pu.grid.kind);
    if (c.igRadioButton_IntPtr("Sphere (icosphere)", &kind, @backingInt(plates_mod.Kind.sphere))) {
        pu.grid = .{ .kind = .sphere, .n = 256 };
        pu.rebuild = true;
    }
    c.igSameLine(0, -1);
    if (c.igRadioButton_IntPtr("Flat torus (chunks)", &kind, @backingInt(plates_mod.Kind.torus))) {
        pu.grid = .{ .kind = .torus, .n = 128, .tiles_per_side = 4 };
        pu.rebuild = true;
    }

    const size_label: [*:0]const u8 = if (pu.grid.kind == .sphere) "Tile size" else "Chunk size";
    const sizes = [_]u32{ 128, 256, 512, 1024 };
    var size_index: c_int = 0;
    for (sizes, 0..) |v, i| if (v == pu.grid.n) {
        size_index = @intCast(i);
    };
    if (c.igCombo_Str(size_label, &size_index, "128\x00256\x00512\x001024\x00\x00", -1)) {
        pu.grid.n = sizes[@intCast(size_index)];
        pu.rebuild = true;
    }
    switch (pu.grid.kind) {
        .sphere => {
            c.igTextDisabled("10 rhombic tiles of %u^2 texels (~%.0f km per texel).", pu.grid.n, pu.grid.texelUnits() * cfg.radius_km);
            changed = c.igSliderFloat("Radius (km)", &cfg.radius_km, 1000, 20000, "%.0f", 0) or changed;
        },
        .torus => {
            var chunks: c_int = @intCast(pu.grid.tiles_per_side);
            if (c.igSliderInt("Chunks per side", &chunks, 1, 8, "%d", 0)) pu.grid.tiles_per_side = @intCast(chunks);
            // Apply on release so dragging doesn't rebuild every frame.
            if (c.igIsItemDeactivatedAfterEdit()) pu.rebuild = true;
            const side = pu.grid.n * pu.grid.tiles_per_side;
            c.igTextDisabled("%u x %u texels, wrapping (~%.1f km per texel).", side, side, pu.grid.texelUnits() * cfg.width_km);
            changed = c.igSliderFloat("Width (km)", &cfg.width_km, 1000, 40000, "%.0f", 0) or changed;
        },
    }
    const mb = @as(f64, @floatFromInt(pu.grid.totalTexels(plates_mod.halo) * (plate_bytes_per_texel + terrain_bytes_per_texel))) / (1024 * 1024);
    if (pu.grid.tiles_per_side != sim.grid.tiles_per_side and pu.grid.kind == .torus and !pu.rebuild) {
        c.igTextDisabled("Release to apply (%.0f MB).", mb);
    } else {
        c.igTextDisabled("Field memory: %.0f MB.", mb);
    }
    if (changed) pu.regenerate = true;
}

fn drawTectonicsTab(sim: *Plates, pu: *PlateUi) void {
    const cfg = &pu.config;
    var changed = false;

    // Generation: any change starts a new run from iteration 0.
    c.igSeparatorText("Plates");
    var plate_count: c_int = @intCast(cfg.plate_count);
    if (c.igSliderInt("Plates", &plate_count, 2, plates_mod.max_plates, "%d", 0)) {
        cfg.plate_count = @intCast(plate_count);
        changed = true;
    }
    changed = c.igSliderFloat("Warp", &cfg.warp, 0, 0.8, "%.2f", 0) or changed;
    changed = c.igSliderFloat("Warp frequency", &cfg.warp_frequency, 0.5, 4, "%.2f", 0) or changed;
    var continental_pct = cfg.continental_fraction * 100;
    if (c.igSliderFloat("Continental crust (%)", &continental_pct, 0, 100, "%.0f", 0)) {
        cfg.continental_fraction = continental_pct / 100;
        changed = true;
    }
    c.igSetItemTooltip("Share of the surface that starts continental. Earth: ~40%, about a quarter of it shelves below sea level.");

    c.igSeparatorText("Motion");
    changed = c.igSliderFloat("Speed scale", &cfg.speed_scale, 0.1, 3, "%.2f", 0) or changed;
    changed = c.igSliderFloat("Slab pull", &cfg.slab_pull, 0, 1, "%.2f", 0) or changed;
    c.igSetItemTooltip("How much speed follows plate type: oceanic plates 5-10 cm/yr, continental 1-3 cm/yr.\n0: speeds ignore plate type.");
    changed = c.igSliderFloat("Myr / iteration", &cfg.myr_per_iteration, 0.1, 5, "%.2f", 0) or changed;
    c.igTextDisabled("Keyframes: %llu (every %.2f Myr)", @as(c_ulonglong, sim.keyframes), sim.anchor_interval);

    c.igSeparatorText("Mountain building");
    changed = c.igSliderFloat("Collision", &cfg.collision, 0, 1, "%.2f", 0) or changed;
    c.igSetItemTooltip("Share of a subducting continent's crust that thickens the overriding plate, per keyframe.");
    changed = c.igSliderFloat("Arc volcanism", &cfg.arc, 0, 0.5, "%.2f", 0) or changed;
    c.igSetItemTooltip("Share of a subducting ocean's crust added to the overriding plate, per keyframe.");
    changed = c.igSliderFloat("Belt spreading", &cfg.relax, 0, 0.24, "%.2f", 0) or changed;
    changed = c.igSliderFloat("Max crust (km)", &cfg.max_thickness, 40, 90, "%.0f", 0) or changed;
    if (changed) pu.regenerate = true;

    // Display: never changes the simulation.
    c.igSeparatorText("Layer");
    var layer: c_int = @intCast(@backingInt(pu.display.layer));
    _ = c.igRadioButton_IntPtr("Plates", &layer, @backingInt(plates_mod.Layer.plates));
    c.igSameLine(0, -1);
    _ = c.igRadioButton_IntPtr("Crust", &layer, @backingInt(plates_mod.Layer.crust));
    c.igSameLine(0, -1);
    _ = c.igRadioButton_IntPtr("Age", &layer, @backingInt(plates_mod.Layer.age));
    c.igSameLine(0, -1);
    _ = c.igRadioButton_IntPtr("Speed", &layer, @backingInt(plates_mod.Layer.speed));
    c.igSameLine(0, -1);
    _ = c.igRadioButton_IntPtr("Height", &layer, @backingInt(plates_mod.Layer.height));
    pu.display.layer = @fromBackingInt(@intCast(layer));
    switch (pu.display.layer) {
        .plates => c.igTextDisabled("Light: continental crust. Dark: oceanic."),
        .crust => c.igTextDisabled("Tan: continental. Blue: oceanic, darker = older."),
        .age => c.igTextDisabled("Sea-floor age: red 0 -> yellow -> green -> blue 200 Myr."),
        .speed => c.igTextDisabled("Plate speed: 0 (dark) -> 10 cm/yr (yellow)."),
        .height => {
            c.igTextDisabled(if (terrainMode(pu) == .off) "Crust elevation (isostasy), black low -> white high." else "Eroded terrain (Hydrology tab), black low -> white high.");
            drawHeightOptions(pu, false);
        },
    }
    _ = c.igCheckbox("Boundaries", &pu.display.boundaries);
    if (pu.display.boundaries) {
        c.igSameLine(0, -1);
        c.igTextColored(.{ .x = 0.2, .y = 0.9, .z = 1.0, .w = 1 }, "divergent");
        c.igSameLine(0, -1);
        c.igTextColored(.{ .x = 1.0, .y = 0.2, .z = 0.15, .w = 1 }, "convergent");
        c.igSameLine(0, -1);
        c.igTextColored(.{ .x = 1.0, .y = 0.88, .z = 0.2, .w = 1 }, "transform");
    }
    _ = c.igCheckbox("Velocity arrows", &pu.display.arrows);
}

fn drawHeightOptions(pu: *PlateUi, rivers: bool) void {
    var mode: c_int = @intCast(@backingInt(pu.display.grey_mode));
    if (c.igCombo_Str("Grey scale", &mode, "Linear\x00Stretched\x00Equalised\x00\x00", -1))
        pu.display.grey_mode = @enumFromInt(@as(u32, @intCast(mode)));
    c.igSetItemTooltip("Linear: even steps. Stretched: most grey levels near sea level (asinh).\nEqualised: each height by its rank, sea and land separately.");
    switch (pu.display.grey_mode) {
        .linear => _ = c.igSliderFloat("White at (m)", &pu.display.grey_range, 500, 9000, "%.0f", 0),
        .stretched => {
            _ = c.igSliderFloat("White at (m)", &pu.display.grey_range, 500, 9000, "%.0f", 0);
            _ = c.igSliderFloat("Detail near sea level (m)", &pu.display.grey_knee, 20, 3000, "%.0f", c.ImGuiSliderFlags_Logarithmic);
            c.igSetItemTooltip("Heights within about this of sea level are spread evenly; beyond it the scale compresses.");
        },
        .equalised => {},
    }
    _ = c.igCheckbox("Land only (sea black)", &pu.display.land_only);
    if (rivers) {
        c.igSameLine(0, -1);
        _ = c.igCheckbox("Rivers and lakes", &pu.display.rivers);
    }
}

fn drawHydrologyTab(sim: *const Plates, pu: *PlateUi) void {
    const tc = &pu.terrain_config;

    c.igSeparatorText("Terrain");
    const before = pu.terrain_mode;
    _ = c.igRadioButton_IntPtr("Off", &pu.terrain_mode, @backingInt(terrain_mod.Mode.off));
    c.igSameLine(0, -1);
    _ = c.igRadioButton_IntPtr("With tectonics", &pu.terrain_mode, @backingInt(terrain_mod.Mode.coupled));
    c.igSameLine(0, -1);
    _ = c.igRadioButton_IntPtr("Erosion only", &pu.terrain_mode, @backingInt(terrain_mod.Mode.erosion_only));
    if (before == @backingInt(terrain_mod.Mode.off) and pu.terrain_mode != before) {
        // Turning it on: start from the current crust and show it.
        pu.reset_terrain = true;
        pu.display.layer = .height;
    }
    switch (terrainMode(pu)) {
        .off => c.igTextDisabled("Turn on to erode the crust's relief. Run / Step drive it."),
        .coupled => c.igTextDisabled("Each iteration: plates move, the terrain follows, then erodes."),
        .erosion_only => c.igTextDisabled("Plates frozen. Run / Step erode for %.2f Myr per iteration.", sim.config.myr_per_iteration),
    }
    if (c.igButton("Reset terrain from crust", .{ .x = 0, .y = 0 })) pu.reset_terrain = true;

    c.igSeparatorText("Erosion");
    var steps: c_int = @intCast(tc.steps_per_iteration);
    if (c.igSliderInt("Steps / iteration", &steps, 1, 16, "%d", 0)) tc.steps_per_iteration = @intCast(steps);
    c.igTextDisabled("%.0f kyr per step.", sim.config.myr_per_iteration * 1000 / @as(f32, @floatFromInt(tc.steps_per_iteration)));
    _ = c.igSliderFloat("Erodibility K", &tc.k_erosion, 1e-9, 1e-5, "%.2e", c.ImGuiSliderFlags_Logarithmic);
    _ = c.igSliderFloat("Lake evaporation", &tc.evaporation, 0, 20, "%.1f", 0);
    c.igSetItemTooltip("Stream power E = K A^m S. Higher cuts valleys faster.");
    _ = c.igSliderFloat("Area exponent m", &tc.m, 0.3, 0.7, "%.2f", 0);
    _ = c.igSliderFloat("Hillslope diffusion", &tc.kappa, 0, 1000, "%.0f m2/yr", c.ImGuiSliderFlags_Logarithmic);
    _ = c.igSliderFloat("Rain", &tc.rain, 0.05, 1, "%.2f", 0);
    _ = c.igSliderFloat("Flexure (km)", &tc.flexure_km, 0, 200, "%.0f", 0);
    c.igSetItemTooltip("Width over which the plate's stiffness holds up a load before the crust floats up\nunder it (isostasy). 0 is local Airy isostasy. Eroded rock thins the crust.");
    _ = c.igSliderFloat("Roughness (m)", &tc.roughness, 0, 600, "%.0f", 0);
    c.igSetItemTooltip("Fine relief added when the terrain is reset. Applies on release.");
    if (c.igIsItemDeactivatedAfterEdit()) pu.reset_terrain = true;

    c.igSeparatorText("Display");
    if (pu.display.layer != .height) {
        if (c.igButton("Show heightmap", .{ .x = 0, .y = 0 })) pu.display.layer = .height;
    }
    drawHeightOptions(pu, true);
}

fn drawRotationControls(gpu: *Gpu, sim: *RotationTest, ui: *Ui, frame_ms: f64) void {
    defer c.igEnd();
    if (!c.igBegin(controls_title, null, 0)) return;
    drawStats(gpu, .{ .kind = .sphere, .n = sim.n }, rotation_test.halo, sim.fieldBytes(), frame_ms);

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
    drawViewControls(ui, .sphere);
}

/// The globe (orbit, zoom) or the torus map (pan, zoom).
fn drawMainView(views: *Views, ui: *Ui, title: [*:0]const u8) void {
    defer c.igEnd();
    if (!c.igBegin(title, null, c.ImGuiWindowFlags_NoScrollbar | c.ImGuiWindowFlags_NoScrollWithMouse)) return;

    const avail = c.igGetContentRegionAvail();
    const side = @max(64, @min(avail.x, avail.y));
    centerItem(avail, .{ .x = side, .y = side });
    c.igImage(textureRef(views.main().view), .{ .x = side, .y = side }, .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 1 });

    const mouse = c.ui_backend_mouse();
    const hovered = c.igIsItemHovered(0);
    switch (views.*) {
        .sphere => {
            if (hovered) {
                if (c.igIsMouseClicked_Bool(0, false)) ui.orbiting = true;
                if (mouse.wheel != 0) ui.camera.zoom(mouse.wheel);
            }
            if (ui.orbiting) {
                if (c.igIsMouseDown_Nil(0)) ui.camera.orbit(mouse.dx, mouse.dy) else ui.orbiting = false;
            }
        },
        .torus => {
            if (hovered) {
                if (c.igIsMouseClicked_Bool(0, false)) ui.panning = true;
                if (mouse.wheel != 0) ui.map.zoom(mouse.wheel);
            }
            if (ui.panning) {
                if (c.igIsMouseDown_Nil(0)) ui.map.pan(mouse.dx, mouse.dy, side) else ui.panning = false;
            }
        },
    }
}

/// The unfolded net, or the whole torus with its chunk grid.
fn drawOverview(views: *Views, title: [*:0]const u8) void {
    defer c.igEnd();
    if (!c.igBegin(title, null, c.ImGuiWindowFlags_NoScrollbar)) return;

    const target = views.overview();
    const avail = c.igGetContentRegionAvail();
    const aspect = target.aspect();
    const w = @max(64, @min(avail.x, avail.y * aspect));
    centerItem(avail, .{ .x = w, .y = w / aspect });
    c.igImage(textureRef(target.view), .{ .x = w, .y = w / aspect }, .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 1 });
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
