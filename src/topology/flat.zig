//! Flat torus world topology: a square world, x and y in [0, 1), that wraps on
//! both axes. It is stored as a T×T grid of square chunks (tiles) of n×n
//! texels, each padded by a halo like the icosphere's tiles, so the same
//! storage, kernels and (later) tile paging work on both worlds.
//!
//! Tile `i` covers the cell (i mod T, i div T); tile coordinates (s, t) run over
//! [0, 1]² within it. Points are (x, y, 0). `src/shaders/flat_topology.wgsl`
//! mirrors this file for the GPU.

const std = @import("std");

pub const Vec3 = @Vector(3, f64);

/// sqrt(4π): a torus of area 1 scaled by this has the area of the unit sphere.
/// Shape parameters (Voronoi weights, warp, noise frequency) use it so the two
/// worlds look alike for the same settings.
pub const sphere_scale: f64 = 3.5449077018110318;

pub const TileCoord = struct { tile: u32, s: f64, t: f64 };

pub fn tileCount(tiles_per_side: u32) u32 {
    return tiles_per_side * tiles_per_side;
}

pub fn wrap(p: Vec3) Vec3 {
    return .{ p[0] - @floor(p[0]), p[1] - @floor(p[1]), 0 };
}

/// Tile coordinates → world point. Coordinates outside [0, 1]² continue into
/// the neighbouring tiles, wrapping at the world's edge.
pub fn forward(tiles_per_side: u32, tile: u32, s: f64, t: f64) Vec3 {
    const n: f64 = @floatFromInt(tiles_per_side);
    const ox: f64 = @floatFromInt(tile % tiles_per_side);
    const oy: f64 = @floatFromInt(tile / tiles_per_side);
    return wrap(.{ (ox + s) / n, (oy + t) / n, 0 });
}

pub fn inverse(tiles_per_side: u32, p: Vec3) TileCoord {
    const n: f64 = @floatFromInt(tiles_per_side);
    const q = wrap(p);
    const cx: u32 = @min(@as(u32, @intFromFloat(@floor(q[0] * n))), tiles_per_side - 1);
    const cy: u32 = @min(@as(u32, @intFromFloat(@floor(q[1] * n))), tiles_per_side - 1);
    return .{ .tile = cy * tiles_per_side + cx, .s = q[0] * n - @as(f64, @floatFromInt(cx)), .t = q[1] * n - @as(f64, @floatFromInt(cy)) };
}

/// Shortest displacement from a to b on the torus.
pub fn delta(a: Vec3, b: Vec3) Vec3 {
    const d = b - a;
    return .{ d[0] - @round(d[0]), d[1] - @round(d[1]), 0 };
}

/// Mirrors `topo_similarity` in flat_topology.wgsl: 1 − |Δ|²/2 at sphere scale.
pub fn similarity(a: Vec3, b: Vec3) f64 {
    const d = delta(a, b) * @as(Vec3, @splat(sphere_scale));
    return 1 - 0.5 * @reduce(.Add, d * d);
}

/// Layout must match `Topology` in flat_topology.wgsl.
pub const GpuTopology = extern struct {
    grid: [4]u32, // n, halo, pitch = n + 2·halo, tile stride = pitch²
    chunks: [4]u32, // tiles per side, 0, 0, 0
};

pub fn gpuTopology(tiles_per_side: u32, n: u32, halo: u32) GpuTopology {
    const pitch = n + 2 * halo;
    return .{ .grid = .{ n, halo, pitch, pitch * pitch }, .chunks = .{ tiles_per_side, 0, 0, 0 } };
}

// ── Tests ───────────────────────────────────────────────────────────────────

const testing = std.testing;

test "forward and inverse round-trip on every tile" {
    const t: u32 = 4;
    for (0..tileCount(t)) |i| {
        const tile: u32 = @intCast(i);
        for ([_][2]f64{ .{ 0.1, 0.2 }, .{ 0.5, 0.5 }, .{ 0.99, 0.01 } }) |st| {
            const back = inverse(t, forward(t, tile, st[0], st[1]));
            try testing.expectEqual(tile, back.tile);
            try testing.expectApproxEqAbs(st[0], back.s, 1e-12);
            try testing.expectApproxEqAbs(st[1], back.t, 1e-12);
        }
    }
}

test "coordinates past a tile edge land in the neighbour, wrapping at the world edge" {
    const t: u32 = 3;
    // Right of tile 1 (cell 1,0) is tile 2; right of tile 2 wraps to tile 0.
    try testing.expectEqual(@as(u32, 2), inverse(t, forward(t, 1, 1.25, 0.5)).tile);
    const wrapped = inverse(t, forward(t, 2, 1.25, 0.5));
    try testing.expectEqual(@as(u32, 0), wrapped.tile);
    try testing.expectApproxEqAbs(@as(f64, 0.25), wrapped.s, 1e-12);
    // Above tile 0 (t < 0) wraps to the bottom row: tile 6 (cell 0,2).
    try testing.expectEqual(@as(u32, 6), inverse(t, forward(t, 0, 0.5, -0.5)).tile);
}

test "delta takes the short way round" {
    const d = delta(.{ 0.95, 0.5, 0 }, .{ 0.05, 0.4, 0 });
    try testing.expectApproxEqAbs(@as(f64, 0.1), d[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, -0.1), d[1], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1), similarity(.{ 0.3, 0.3, 0 }, .{ 0.3, 0.3, 0 }), 1e-12);
    try testing.expect(similarity(.{ 0.02, 0, 0 }, .{ 0.98, 0, 0 }) > similarity(.{ 0.02, 0, 0 }, .{ 0.2, 0, 0 }));
}
