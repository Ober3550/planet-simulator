//! Which world a simulation runs on, and its resolution. Kernels are written
//! against the `topo_*` WGSL interface; this picks the implementation and the
//! sizes that go with it.

const std = @import("std");
const icosphere = @import("icosphere.zig");
const flat = @import("flat.zig");

pub const Kind = enum(c_int) { sphere = 0, torus = 1 };

pub const Grid = struct {
    kind: Kind,
    /// Texels per tile side.
    n: u32,
    /// Torus only: chunks per world side.
    tiles_per_side: u32 = 1,

    pub fn tileCount(self: Grid) u32 {
        return switch (self.kind) {
            .sphere => icosphere.tile_count,
            .torus => flat.tileCount(self.tiles_per_side),
        };
    }

    /// Length of a tile side in world units (planet radii, or torus widths).
    pub fn tileExtent(self: Grid) f64 {
        return switch (self.kind) {
            .sphere => tile_arc,
            .torus => 1.0 / @as(f64, @floatFromInt(self.tiles_per_side)),
        };
    }

    /// Approximate texel spacing in world units.
    pub fn texelUnits(self: Grid) f64 {
        return self.tileExtent() / @as(f64, @floatFromInt(self.n));
    }

    /// Texels per tile including the halo.
    pub fn tileStride(self: Grid, halo: u32) u64 {
        const pitch: u64 = self.n + 2 * halo;
        return pitch * pitch;
    }

    pub fn totalTexels(self: Grid, halo: u32) u64 {
        return self.tileStride(halo) * self.tileCount();
    }
};

/// Arc length of one icosphere tile side (an icosahedron edge), in radians.
pub const tile_arc = 1.1071487177940904;

test "grid sizes" {
    const sphere: Grid = .{ .kind = .sphere, .n = 512 };
    try std.testing.expectEqual(@as(u32, 10), sphere.tileCount());
    const torus: Grid = .{ .kind = .torus, .n = 256, .tiles_per_side = 4 };
    try std.testing.expectEqual(@as(u32, 16), torus.tileCount());
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 1024.0), torus.texelUnits(), 1e-15);
    try std.testing.expectEqual(@as(u64, 260 * 260 * 16), torus.totalTexels(2));
}
