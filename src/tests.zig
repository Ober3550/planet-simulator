//! Root for `zig build test`: pure-Zig code that needs no GPU or window.

test {
    _ = @import("topology/icosahedron.zig");
    _ = @import("topology/icosphere.zig");
    _ = @import("sim/plates.zig");
    _ = @import("sim/terrain.zig");
    _ = @import("topology/flat.zig");
    _ = @import("topology/grid.zig");
}
