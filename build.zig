const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const os = target.result.os.tag;
    const arch = target.result.cpu.arch;
    if (os != .macos or arch != .aarch64) {
        // Only the macOS/Apple Silicon wgpu-native binary is pinned so far. Adding
        // another platform means adding its release zip to build.zig.zon plus that
        // platform's GLFW sources and system libraries below.
        std.debug.panic("unsupported target {s}-{s}: only aarch64-macos is wired up so far", .{ @tagName(arch), @tagName(os) });
    }

    const wgpu_dep = b.dependency("wgpu_macos_aarch64", .{});
    const wgpu_include = wgpu_dep.path("include");

    const glfw = buildGlfw(b, target, optimize);
    const glfw_include = b.dependency("glfw", .{}).path("include");

    const imgui = buildImgui(b, target, optimize, wgpu_include, glfw_include);

    // ── C bindings visible to Zig as @import("c") ────────────────────────────
    const c_bindings = b.addTranslateC(.{
        .root_source_file = b.path("src/c/bindings.h"),
        .target = target,
        .optimize = optimize,
    });
    c_bindings.addIncludePath(wgpu_include);
    c_bindings.addIncludePath(glfw_include);
    c_bindings.addIncludePath(b.dependency("cimgui", .{}).path(""));
    c_bindings.addIncludePath(b.path("src/c"));
    const c_module = c_bindings.createModule();

    // ── App ──────────────────────────────────────────────────────────────────
    const exe = b.addExecutable(.{
        .name = "planet-simulator",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "c", .module = c_module }},
        }),
    });
    exe.root_module.linkLibrary(glfw);
    exe.root_module.linkLibrary(imgui);
    exe.root_module.addObjectFile(wgpu_dep.path("lib/libwgpu_native.a"));
    for ([_][]const u8{ "Metal", "QuartzCore", "Foundation", "CoreFoundation", "CoreGraphics", "Cocoa", "IOKit" }) |fw| {
        exe.root_module.linkFramework(fw, .{});
    }
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Launch the planet simulator").dependOn(&run_cmd.step);

    // ── Tests: pure-Zig simulation/topology code, no GPU or window needed ────
    const tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tests.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.step("test", "Run unit tests").dependOn(&b.addRunArtifact(tests).step);
}

fn buildGlfw(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.Optimize) *std.Build.Step.Compile {
    const dep = b.dependency("glfw", .{});
    const lib = b.addLibrary(.{
        .name = "glfw",
        .linkage = .static,
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const m = lib.root_module;
    m.addIncludePath(dep.path("include"));
    m.addCMacro("_GLFW_COCOA", "1");
    m.addCSourceFiles(.{
        .root = dep.path("src"),
        .files = &.{
            // shared
            "context.c",        "init.c",           "input.c",         "monitor.c",
            "platform.c",       "vulkan.c",         "window.c",        "egl_context.c",
            "osmesa_context.c", "null_init.c",      "null_monitor.c",  "null_window.c",
            "null_joystick.c",
            // macOS
             "macos_time.c",     "posix_module.c",  "posix_thread.c",
            "cocoa_init.m",     "cocoa_joystick.m", "cocoa_monitor.m", "cocoa_window.m",
            "nsgl_context.m",
        },
    });
    return lib;
}

fn buildImgui(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    wgpu_include: std.Build.LazyPath,
    glfw_include: std.Build.LazyPath,
) *std.Build.Step.Compile {
    const imgui_dep = b.dependency("imgui", .{});
    const cimgui_dep = b.dependency("cimgui", .{});

    // cimgui.cpp includes "./imgui/imgui.h", so stage imgui inside a directory
    // named `imgui` and put that directory's parent on the include path.
    const staged = b.addWriteFiles();
    _ = staged.addCopyDirectory(imgui_dep.path(""), "imgui", .{});

    const lib = b.addLibrary(.{
        .name = "imgui",
        .linkage = .static,
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libcpp = true,
        }),
    });
    const m = lib.root_module;
    m.addIncludePath(staged.getDirectory());
    m.addIncludePath(imgui_dep.path(""));
    m.addIncludePath(imgui_dep.path("backends"));
    m.addIncludePath(cimgui_dep.path(""));
    m.addIncludePath(wgpu_include);
    m.addIncludePath(glfw_include);
    m.addIncludePath(b.path("src/c"));
    m.addCMacro("IMGUI_IMPL_WEBGPU_BACKEND_WGPU", "1");
    m.addCMacro("IMGUI_DISABLE_OBSOLETE_FUNCTIONS", "1");

    const flags: []const []const u8 = &.{ "-std=c++17", "-fno-exceptions", "-fno-rtti" };
    m.addCSourceFiles(.{
        .root = imgui_dep.path(""),
        .files = &.{
            "imgui.cpp",         "imgui_draw.cpp", "imgui_tables.cpp",
            "imgui_widgets.cpp", "imgui_demo.cpp", "backends/imgui_impl_glfw.cpp",
        },
        .flags = flags,
    });
    // The WebGPU backend's surface helper uses Cocoa/CAMetalLayer on macOS.
    m.addCSourceFiles(.{
        .root = imgui_dep.path(""),
        .files = &.{"backends/imgui_impl_wgpu.cpp"},
        .flags = &.{ "-std=c++17", "-fno-exceptions", "-fno-rtti" },
        .language = .objective_cpp,
    });
    m.addCSourceFiles(.{ .root = cimgui_dep.path(""), .files = &.{"cimgui.cpp"}, .flags = flags });
    m.addCSourceFiles(.{ .root = b.path("src/c"), .files = &.{"ui_backend.cpp"}, .flags = flags });
    return lib;
}
