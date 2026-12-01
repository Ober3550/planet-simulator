//! The base icosahedron for the icosphere world topology.
//!
//! Oriented with vertices at the poles (+z north): a north pole, an upper ring of
//! five vertices at latitude +atan(1/2), a lower ring rotated 36° at -atan(1/2),
//! and a south pole. The 20 faces pair up into the 10 rhombic tiles that each map
//! to one square texture (5 northern tiles, 5 southern tiles).

const std = @import("std");

pub const Vec3 = @Vector(3, f64);

pub const vertex_count = 12;
pub const face_count = 20;
pub const tile_count = 10;

pub const north: u8 = 0;
pub const south: u8 = 11;
pub fn upper(i: usize) u8 {
    return @intCast(1 + i % 5);
}
pub fn lower(i: usize) u8 {
    return @intCast(6 + i % 5);
}

/// Unit-length vertex positions.
pub const vertices: [vertex_count]Vec3 = blk: {
    @setEvalBranchQuota(10_000);
    const ring_lat = std.math.atan(@as(f64, 0.5));
    var v: [vertex_count]Vec3 = undefined;
    v[north] = .{ 0, 0, 1 };
    v[south] = .{ 0, 0, -1 };
    for (0..5) |i| {
        const fi: f64 = @floatFromInt(i);
        const lon_u = fi * 2.0 * std.math.pi / 5.0;
        const lon_l = lon_u + std.math.pi / 5.0;
        v[upper(i)] = .{ @cos(ring_lat) * @cos(lon_u), @cos(ring_lat) * @sin(lon_u), @sin(ring_lat) };
        v[lower(i)] = .{ @cos(ring_lat) * @cos(lon_l), @cos(ring_lat) * @sin(lon_l), -@sin(ring_lat) };
    }
    break :blk v;
};

/// Triangles as vertex indices, wound counter-clockwise when seen from outside.
/// Order: 5 north cap, 5 upper band, 5 lower band, 5 south cap.
pub const faces: [face_count][3]u8 = blk: {
    var f: [face_count][3]u8 = undefined;
    for (0..5) |i| {
        f[i] = .{ north, upper(i), upper(i + 1) };
        f[5 + i] = .{ upper(i), lower(i), upper(i + 1) };
        f[10 + i] = .{ upper(i + 1), lower(i), lower(i + 1) };
        f[15 + i] = .{ south, lower(i + 1), lower(i) };
    }
    break :blk f;
};

/// Each tile is a pair of faces sharing one edge. Northern tile i joins north cap
/// face i with upper band face i (shared edge upper(i)–upper(i+1)); southern tile
/// i joins lower band face i with south cap face i (shared edge lower(i)–lower(i+1)).
pub const tiles: [tile_count][2]u8 = blk: {
    var t: [tile_count][2]u8 = undefined;
    for (0..5) |i| {
        t[i] = .{ @intCast(i), @intCast(5 + i) };
        t[5 + i] = .{ @intCast(10 + i), @intCast(15 + i) };
    }
    break :blk t;
};

fn cross(a: Vec3, b: Vec3) Vec3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

fn dot(a: Vec3, b: Vec3) f64 {
    return @reduce(.Add, a * b);
}

fn sharedVertexCount(a: [3]u8, b: [3]u8) usize {
    var n: usize = 0;
    for (a) |x| for (b) |y| {
        if (x == y) n += 1;
    };
    return n;
}

const testing = std.testing;

test "vertices lie on the unit sphere" {
    for (vertices) |v| try testing.expectApproxEqAbs(1.0, @sqrt(dot(v, v)), 1e-12);
}

test "all edges have equal length" {
    const a = faces[0];
    const ref = @sqrt(dot(vertices[a[0]] - vertices[a[1]], vertices[a[0]] - vertices[a[1]]));
    for (faces) |f| for (0..3) |k| {
        const d = vertices[f[k]] - vertices[f[(k + 1) % 3]];
        try testing.expectApproxEqAbs(ref, @sqrt(dot(d, d)), 1e-12);
    };
}

test "faces are wound outward" {
    for (faces) |f| {
        const a = vertices[f[0]];
        const b = vertices[f[1]];
        const cc = vertices[f[2]];
        const normal = cross(b - a, cc - a);
        try testing.expect(dot(normal, a + b + cc) > 0);
    }
}

test "every vertex has five neighbours and there are 30 edges" {
    var adjacent: [vertex_count][vertex_count]bool = @splat(@splat(false));
    for (faces) |f| for (0..3) |k| {
        adjacent[f[k]][f[(k + 1) % 3]] = true;
        adjacent[f[(k + 1) % 3]][f[k]] = true;
    };
    var edges: usize = 0;
    for (adjacent) |row| {
        var degree: usize = 0;
        for (row) |x| degree += @intFromBool(x);
        try testing.expectEqual(5, degree);
        edges += degree;
    }
    try testing.expectEqual(30, edges / 2);
}

test "tiles use every face once and pair faces that share an edge" {
    var used: [face_count]bool = @splat(false);
    for (tiles) |t| {
        try testing.expectEqual(2, sharedVertexCount(faces[t[0]], faces[t[1]]));
        for (t) |f| {
            try testing.expect(!used[f]);
            used[f] = true;
        }
    }
    for (used) |u| try testing.expect(u);
}
