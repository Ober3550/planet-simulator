//! Root for `zig build test`: pure-Zig code that needs no GPU or window.

test {
    _ = @import("topology/icosahedron.zig");
    _ = @import("topology/icosphere.zig");
    _ = @import("sim/plates.zig");
}
