// Uniforms for the rotation test. Layout must match `Params` in src/sim/rotation_test.zig.

struct Params {
    omega: vec3f,       // angular velocity (rad/s); surface velocity is cross(omega, p)
    dt: f32,
    stripe_axis: vec3f,
    stripe_count: f32,
    cubic: u32,         // 1 = Catmull-Rom sampling, 0 = bilinear
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
