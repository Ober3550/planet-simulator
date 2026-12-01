//! Icosphere world topology: the sphere as 10 square tiles of texels.
//!
//! Each tile is a rhombus of two icosahedron faces sharing an edge. Tile
//! coordinates (s, t) run over [0, 1]²; its four corners are icosahedron
//! vertices c00 (s=0,t=0), c10 (1,0), c01 (0,1) and c11 (1,1). The diagonal
//! s + t = 1 is the shared edge (c10–c01):
//!
//!   lower triangle (s + t ≤ 1):  q = c00 + s·(c10 − c00) + t·(c01 − c00)
//!   upper triangle (s + t > 1):  q = c11 + (1 − t)·(c10 − c11) + (1 − s)·(c01 − c11)
//!
//! q lies on the flat face. The sphere point is p = q / |q| (gnomonic projection).
//! Both formulas accept s, t outside [0, 1], which extrapolates the nearer face's
//! plane beyond the tile. Halo texels use this.
//!
//! Vectors (velocity, wind, slope) are stored as 3D vectors tangent to the sphere.
//! `Frame` converts between those and tile-space displacements where needed.
//! `src/shaders/icosphere.wgsl` mirrors this file for the GPU.

const std = @import("std");
const ico = @import("icosahedron.zig");

pub const Vec3 = ico.Vec3;
pub const tile_count = ico.tile_count;

/// Icosahedron vertex index of each tile corner: c00, c10, c01, c11.
/// Tiles 0–4 are northern (c00 = north pole), tiles 5–9 southern (c11 = south pole).
pub const tile_corner_vertices: [tile_count][4]u8 = blk: {
    var t: [tile_count][4]u8 = undefined;
    for (0..5) |i| {
        t[i] = .{ ico.north, ico.upper(i), ico.upper(i + 1), ico.lower(i) };
        t[5 + i] = .{ ico.upper(i + 1), ico.lower(i), ico.lower(i + 1), ico.south };
    }
    break :blk t;
};

pub const Triangle = enum(u1) { lower, upper };

pub fn triangleAt(s: f64, t: f64) Triangle {
    return if (s + t <= 1.0) .lower else .upper;
}

pub fn corners(tile: usize) [4]Vec3 {
    const idx = tile_corner_vertices[tile];
    return .{ ico.vertices[idx[0]], ico.vertices[idx[1]], ico.vertices[idx[2]], ico.vertices[idx[3]] };
}

/// Point on the flat icosahedron surface (extrapolates outside [0, 1]²).
pub fn planar(tile: usize, s: f64, t: f64) Vec3 {
    const c = corners(tile);
    return switch (triangleAt(s, t)) {
        .lower => c[0] + splat(s) * (c[1] - c[0]) + splat(t) * (c[2] - c[0]),
        .upper => c[3] + splat(1 - t) * (c[1] - c[3]) + splat(1 - s) * (c[2] - c[3]),
    };
}

/// Tile coordinates → point on the unit sphere.
pub fn forward(tile: usize, s: f64, t: f64) Vec3 {
    return normalize(planar(tile, s, t));
}

/// The local geometry at a point: the 3D directions produced by moving along s
/// and along t. Both are tangent to the sphere at `p` and are per unit of tile
/// coordinate. Divide by the tile size N to get per-texel directions.
pub const Frame = struct {
    p: Vec3,
    e_s: Vec3,
    e_t: Vec3,

    /// Sphere area covered per unit of s·t. Texel area = area() / N².
    pub fn area(f: Frame) f64 {
        return length(cross(f.e_s, f.e_t));
    }

    /// 3D tangent vector → tile-space displacement (ds, dt), by solving the 2×2 system
    /// [e_s·e_s  e_s·e_t] [ds]   [e_s·w]
    /// [e_t·e_s  e_t·e_t] [dt] = [e_t·w]
    pub fn toTile(f: Frame, w: Vec3) [2]f64 {
        const g11 = dot(f.e_s, f.e_s);
        const g12 = dot(f.e_s, f.e_t);
        const g22 = dot(f.e_t, f.e_t);
        const r1 = dot(f.e_s, w);
        const r2 = dot(f.e_t, w);
        const det = g11 * g22 - g12 * g12;
        return .{ (g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det };
    }

    /// Tile-space displacement → 3D tangent vector.
    pub fn toTangent(f: Frame, d: [2]f64) Vec3 {
        return splat(d[0]) * f.e_s + splat(d[1]) * f.e_t;
    }
};

pub fn frame(tile: usize, s: f64, t: f64) Frame {
    const c = corners(tile);
    const q = planar(tile, s, t);
    const len = length(q);
    const p = q / splat(len);
    const dq_ds, const dq_dt = switch (triangleAt(s, t)) {
        .lower => .{ c[1] - c[0], c[2] - c[0] },
        .upper => .{ c[3] - c[2], c[3] - c[1] },
    };
    // d(q/|q|) = (I − p pᵀ) dq / |q|
    return .{
        .p = p,
        .e_s = (dq_ds - p * splat(dot(p, dq_ds))) / splat(len),
        .e_t = (dq_dt - p * splat(dot(p, dq_dt))) / splat(len),
    };
}

// ── Inverse map ────────────────────────────────────────────────────────────

pub const TileCoord = struct { tile: u8, s: f64, t: f64 };

/// Everything needed to invert one face: its plane, and the affine maps from a
/// point q on that plane to s and t.
pub const FaceInverse = struct {
    normal: Vec3,
    offset: f64,
    ms: Vec3,
    ks: f64,
    mt: Vec3,
    kt: f64,
    tile: u8,
    triangle: Triangle,
};

/// Indexed by tile * 2 + triangle.
pub const faces: [2 * tile_count]FaceInverse = blk: {
    @setEvalBranchQuota(100_000);
    var out: [2 * tile_count]FaceInverse = undefined;
    for (0..tile_count) |tile| {
        const c = corners(tile);
        // lower: q = c00 + s·a + t·b
        out[tile * 2] = faceInverse(@intCast(tile), .lower, c[0], c[1] - c[0], c[2] - c[0]);
        // upper: q = c11 + (1−t)·a + (1−s)·b
        out[tile * 2 + 1] = faceInverse(@intCast(tile), .upper, c[3], c[1] - c[3], c[2] - c[3]);
    }
    break :blk out;
};

fn faceInverse(tile: u8, triangle: Triangle, o: Vec3, a: Vec3, b: Vec3) FaceInverse {
    var n = normalize(cross(a, b));
    if (dot(n, o) < 0) n = -n;
    // Dual basis: dot(a_dual, a) = 1, dot(a_dual, b) = 0, and vice versa.
    const a_dual = cross(b, n) / splat(dot(a, cross(b, n)));
    const b_dual = cross(n, a) / splat(dot(b, cross(n, a)));
    var f: FaceInverse = .{ .normal = n, .offset = dot(o, n), .ms = undefined, .ks = undefined, .mt = undefined, .kt = undefined, .tile = tile, .triangle = triangle };
    switch (triangle) {
        .lower => { // s = (q − o)·a*, t = (q − o)·b*
            f.ms = a_dual;
            f.ks = -dot(o, a_dual);
            f.mt = b_dual;
            f.kt = -dot(o, b_dual);
        },
        .upper => { // 1 − t = (q − o)·a*, 1 − s = (q − o)·b*
            f.ms = -b_dual;
            f.ks = 1 + dot(o, b_dual);
            f.mt = -a_dual;
            f.kt = 1 + dot(o, a_dual);
        },
    }
    return f;
}

/// The face containing p: the one whose plane the ray from the centre reaches
/// first, i.e. the largest dot(p, normal). Full search over all 20 faces.
pub fn faceOf(p: Vec3) usize {
    var best: usize = 0;
    var best_d: f64 = -2;
    for (faces, 0..) |f, i| {
        const d = dot(p, f.normal);
        if (d > best_d) {
            best_d = d;
            best = i;
        }
    }
    return best;
}

/// Same as `faceOf`, testing 4 candidates. Every face spans 72° of longitude,
/// so the northern tile floor(lon / 72°) and the southern tile
/// floor(lon / 72° − ½) hold the only faces that can contain p. Within `edge`
/// of a sector edge it falls back to the full search. Mirrors
/// `ico_face_of_fast` in icosphere.wgsl.
pub fn faceOfFast(p: Vec3) usize {
    const u = std.math.atan2(p[1], p[0]) * (5.0 / (2 * std.math.pi));
    const edge = 1e-4;
    const fa = u - @floor(u);
    const fb = (u - 0.5) - @floor(u - 0.5);
    if (@min(fa, 1 - fa) < edge or @min(fb, 1 - fb) < edge) return faceOf(p);
    const a: usize = @intCast(@mod(@as(i64, @intFromFloat(@floor(u))), 5));
    const b: usize = @intCast(@mod(@as(i64, @intFromFloat(@floor(u - 0.5))), 5));
    const cands = [4]usize{ 2 * a, 2 * a + 1, 10 + 2 * b, 11 + 2 * b };
    var best = cands[0];
    var best_d = dot(p, faces[best].normal);
    for (cands[1..]) |f| {
        const d = dot(p, faces[f].normal);
        if (d > best_d) {
            best_d = d;
            best = f;
        }
    }
    return best;
}

/// Unit sphere point → tile coordinates.
pub fn inverse(p: Vec3) TileCoord {
    const f = faces[faceOf(p)];
    const best_d = dot(p, f.normal);
    const q = p * splat(f.offset / best_d);
    return .{ .tile = f.tile, .s = dot(q, f.ms) + f.ks, .t = dot(q, f.mt) + f.kt };
}

// ── GPU tables (layout must match `Topology` in icosphere.wgsl) ─────────────

pub const GpuFace = extern struct {
    plane: [4]f32, // normal.xyz, offset
    ms: [4]f32, // s = dot(q, ms.xyz) + ms.w
    mt: [4]f32, // t = dot(q, mt.xyz) + mt.w
    info: [4]u32, // tile, triangle, 0, 0
};

pub const GpuTopology = extern struct {
    corners: [tile_count * 4][4]f32,
    faces: [2 * tile_count]GpuFace,
    grid: [4]u32, // n (texels per tile edge), halo, pitch = n + 2·halo, tile stride = pitch²
};

pub fn gpuTopology(n: u32, halo: u32) GpuTopology {
    var g: GpuTopology = undefined;
    for (0..tile_count) |tile| {
        for (corners(tile), 0..) |v, k| g.corners[tile * 4 + k] = vec4(v, 0);
    }
    for (faces, 0..) |f, i| {
        g.faces[i] = .{
            .plane = vec4(f.normal, f.offset),
            .ms = vec4(f.ms, f.ks),
            .mt = vec4(f.mt, f.kt),
            .info = .{ f.tile, @intFromEnum(f.triangle), 0, 0 },
        };
    }
    const pitch = n + 2 * halo;
    g.grid = .{ n, halo, pitch, pitch * pitch };
    return g;
}

// ── Unfolded net (20 triangles laid flat) ───────────────────────────────────
//
// The classic strip layout with unit edge length: upper-ring vertices on y = 0,
// north caps above, the lower ring at y = −h and south caps below it.

pub const net_h: f64 = @sqrt(3.0) / 2.0;
pub const net_min = [2]f64{ 0, -2 * net_h };
pub const net_max = [2]f64{ 5.5, net_h };

pub const NetVertex = extern struct {
    pos: [2]f32,
    st: [2]f32,
    tile: u32,
};

/// 2D net position of each tile corner (c00, c10, c01, c11).
pub fn netCorners(tile: usize) [4][2]f64 {
    const i: f64 = @floatFromInt(tile % 5);
    const h = net_h;
    return if (tile < 5)
        .{ .{ i + 0.5, h }, .{ i, 0 }, .{ i + 1, 0 }, .{ i + 0.5, -h } }
    else
        .{ .{ i + 1, 0 }, .{ i + 0.5, -h }, .{ i + 1.5, -h }, .{ i + 1, -2 * h } };
}

const corner_st = [4][2]f32{ .{ 0, 0 }, .{ 1, 0 }, .{ 0, 1 }, .{ 1, 1 } };
/// Corner indices of the lower and upper triangle.
const triangle_corners = [2][3]u8{ .{ 0, 1, 2 }, .{ 3, 1, 2 } };

pub fn netVertices() [6 * tile_count]NetVertex {
    var out: [6 * tile_count]NetVertex = undefined;
    for (0..tile_count) |tile| {
        const nc = netCorners(tile);
        for (triangle_corners, 0..) |tri, ti| for (tri, 0..) |k, vi| {
            out[tile * 6 + ti * 3 + vi] = .{
                .pos = .{ @floatCast(nc[k][0]), @floatCast(nc[k][1]) },
                .st = corner_st[k],
                .tile = @intCast(tile),
            };
        };
    }
    return out;
}

// ── Small vector helpers ────────────────────────────────────────────────────

fn splat(x: f64) Vec3 {
    return @splat(x);
}
pub fn dot(a: Vec3, b: Vec3) f64 {
    return @reduce(.Add, a * b);
}
pub fn cross(a: Vec3, b: Vec3) Vec3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
pub fn length(a: Vec3) f64 {
    return @sqrt(dot(a, a));
}
pub fn normalize(a: Vec3) Vec3 {
    return a / splat(length(a));
}
fn vec4(v: Vec3, w: f64) [4]f32 {
    return .{ @floatCast(v[0]), @floatCast(v[1]), @floatCast(v[2]), @floatCast(w) };
}

// ── Tests ───────────────────────────────────────────────────────────────────

const testing = std.testing;
const eps = 1e-9;

fn expectVecApprox(expected: Vec3, actual: Vec3, tol: f64) !void {
    inline for (0..3) |i| try testing.expectApproxEqAbs(expected[i], actual[i], tol);
}

fn randomUnit(rand: std.Random) Vec3 {
    while (true) {
        const v = Vec3{ rand.float(f64) * 2 - 1, rand.float(f64) * 2 - 1, rand.float(f64) * 2 - 1 };
        const l = length(v);
        if (l > 0.1 and l <= 1) return v / splat(l);
    }
}

test "tile corners map to icosahedron vertices" {
    for (0..tile_count) |tile| {
        for (corner_st, 0..) |st, k| {
            try expectVecApprox(ico.vertices[tile_corner_vertices[tile][k]], forward(tile, st[0], st[1]), eps);
        }
    }
}

test "tile triangles are exactly the icosahedron tile faces" {
    for (0..tile_count) |tile| {
        for (triangle_corners, 0..) |tri, ti| {
            const face = ico.faces[ico.tiles[tile][ti]];
            for (tri) |k| try testing.expect(std.mem.indexOfScalar(u8, &face, tile_corner_vertices[tile][k]) != null);
        }
    }
}

test "both triangle formulas agree on the diagonal" {
    for (0..tile_count) |tile| {
        const c = corners(tile);
        for (0..11) |k| {
            const s = @as(f64, @floatFromInt(k)) / 10.0;
            const lower = c[0] + splat(s) * (c[1] - c[0]) + splat(1 - s) * (c[2] - c[0]);
            const upper = c[3] + splat(s) * (c[1] - c[3]) + splat(1 - s) * (c[2] - c[3]);
            try expectVecApprox(lower, upper, eps);
        }
    }
}

test "inverse then forward returns the same sphere point" {
    var prng = std.Random.DefaultPrng.init(1);
    for (0..20_000) |_| {
        const p = randomUnit(prng.random());
        const tc = inverse(p);
        try testing.expect(tc.s >= -1e-9 and tc.s <= 1 + 1e-9 and tc.t >= -1e-9 and tc.t <= 1 + 1e-9);
        try expectVecApprox(p, forward(tc.tile, tc.s, tc.t), 1e-9);
    }
}

test "forward then inverse returns the same tile coordinates" {
    var prng = std.Random.DefaultPrng.init(2);
    const rand = prng.random();
    for (0..20_000) |_| {
        const tile = rand.uintLessThan(usize, tile_count);
        const s = 1e-6 + rand.float(f64) * (1 - 2e-6);
        const t = 1e-6 + rand.float(f64) * (1 - 2e-6);
        const tc = inverse(forward(tile, s, t));
        try testing.expectEqual(tile, tc.tile);
        try testing.expectApproxEqAbs(s, tc.s, 1e-9);
        try testing.expectApproxEqAbs(t, tc.t, 1e-9);
    }
}

test "frame matches finite differences of the forward map" {
    var prng = std.Random.DefaultPrng.init(3);
    const rand = prng.random();
    const h = 1e-6;
    for (0..2_000) |_| {
        const tile = rand.uintLessThan(usize, tile_count);
        const s = 0.01 + rand.float(f64) * 0.98;
        const t = 0.01 + rand.float(f64) * 0.98;
        if (@abs(s + t - 1) < 2 * h) continue; // derivative jumps across the diagonal
        const f = frame(tile, s, t);
        try expectVecApprox((forward(tile, s + h, t) - forward(tile, s - h, t)) / splat(2 * h), f.e_s, 1e-6);
        try expectVecApprox((forward(tile, s, t + h) - forward(tile, s, t - h)) / splat(2 * h), f.e_t, 1e-6);
        try testing.expectApproxEqAbs(0, dot(f.e_s, f.p), 1e-12);
        try testing.expectApproxEqAbs(0, dot(f.e_t, f.p), 1e-12);
    }
}

test "tangent vectors round-trip through tile space" {
    var prng = std.Random.DefaultPrng.init(4);
    const rand = prng.random();
    for (0..2_000) |_| {
        const tile = rand.uintLessThan(usize, tile_count);
        const f = frame(tile, rand.float(f64), rand.float(f64));
        var w = randomUnit(rand);
        w -= f.p * splat(dot(w, f.p)); // make it tangent
        try expectVecApprox(w, f.toTangent(f.toTile(w)), 1e-12);
    }
}

test "texel areas sum to the sphere's area" {
    const n = 256;
    var total: f64 = 0;
    for (0..tile_count) |tile| for (0..n) |y| for (0..n) |x| {
        const s = (@as(f64, @floatFromInt(x)) + 0.5) / n;
        const t = (@as(f64, @floatFromInt(y)) + 0.5) / n;
        total += frame(tile, s, t).area() / (n * n);
    };
    try testing.expectApproxEqRel(4 * std.math.pi, total, 1e-4);
}

test "every tile edge is shared with exactly one other tile" {
    // Tile edges as corner pairs: t=0 (c00,c10), s=0 (c00,c01), s=1 (c10,c11), t=1 (c01,c11).
    const edge_corners = [4][2]u8{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 3 }, .{ 2, 3 } };
    for (0..tile_count) |tile| for (edge_corners) |e| {
        const a = tile_corner_vertices[tile][e[0]];
        const b = tile_corner_vertices[tile][e[1]];
        var matches: usize = 0;
        for (0..tile_count) |other| {
            if (other == tile) continue;
            for (edge_corners) |oe| {
                const oa = tile_corner_vertices[other][oe[0]];
                const ob = tile_corner_vertices[other][oe[1]];
                if ((oa == a and ob == b) or (oa == b and ob == a)) matches += 1;
            }
        }
        try testing.expectEqual(1, matches);
    };
}

test "the 4-candidate face search agrees with the full search" {
    var prng = std.Random.DefaultPrng.init(5);
    for (0..200_000) |_| {
        const p = randomUnit(prng.random());
        try testing.expectEqual(faceOf(p), faceOfFast(p));
    }
    // Points on and just beside every sector edge (multiples of 36°), at all
    // latitudes, including the poles.
    for (0..10) |k| for (0..41) |j| for ([_]f64{ -1e-3, -1e-5, 0, 1e-5, 1e-3 }) |dl| {
        const lon = @as(f64, @floatFromInt(k)) * std.math.pi / 5.0 + dl;
        const lat = (@as(f64, @floatFromInt(j)) / 40.0 - 0.5) * std.math.pi;
        const p = Vec3{ @cos(lat) * @cos(lon), @cos(lat) * @sin(lon), @sin(lat) };
        const full = faceOf(p);
        const fast = faceOfFast(p);
        // At the poles several faces tie exactly; any of them is correct.
        if (full != fast) try testing.expectApproxEqAbs(dot(p, faces[full].normal), dot(p, faces[fast].normal), 1e-12);
    };
}

test "extrapolated halo points land in a neighbouring tile next to the edge" {
    const n = 64.0;
    for (0..tile_count) |tile| {
        // One texel outside each edge, halfway along it.
        const outside = [_][2]f64{ .{ 0.5, -0.5 / n }, .{ -0.5 / n, 0.5 }, .{ 1 + 0.5 / n, 0.5 }, .{ 0.5, 1 + 0.5 / n } };
        for (outside) |st| {
            const tc = inverse(forward(tile, st[0], st[1]));
            try testing.expect(tc.tile != tile);
            const near_edge = @min(@min(tc.s, tc.t), @min(1 - tc.s, 1 - tc.t));
            try testing.expect(near_edge < 1.0 / n);
        }
    }
}

test "the net is a valid unfolding" {
    const verts = netVertices();
    // Every net triangle is equilateral with unit sides.
    var i: usize = 0;
    while (i < verts.len) : (i += 3) {
        for (0..3) |k| {
            const a = verts[i + k].pos;
            const b = verts[i + (k + 1) % 3].pos;
            try testing.expectApproxEqAbs(1.0, std.math.hypot(a[0] - b[0], a[1] - b[1]), 1e-6);
        }
    }
    // Wherever two tiles put a corner at the same net position, it is the same 3D vertex.
    for (0..tile_count) |ta| for (0..tile_count) |tb| {
        const na = netCorners(ta);
        const nb = netCorners(tb);
        for (0..4) |ka| for (0..4) |kb| {
            if (@abs(na[ka][0] - nb[kb][0]) < 1e-9 and @abs(na[ka][1] - nb[kb][1]) < 1e-9)
                try testing.expectEqual(tile_corner_vertices[ta][ka], tile_corner_vertices[tb][kb]);
        };
    };
}
