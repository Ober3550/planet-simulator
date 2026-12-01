// Colours the rotation test's scalar field into the display buffer. The field's
// halo is already filled, so this is a per-texel map over the whole buffer.

@group(0) @binding(1) var<storage, read> field: array<f32>;
@group(0) @binding(2) var<storage, read_write> display: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let pitch = topo.grid.z;
    if (id.x >= pitch || id.y >= pitch) {
        return;
    }
    let i = id.z * topo.grid.w + id.y * pitch + id.x;
    let low = vec3f(0.06, 0.22, 0.34);
    let high = vec3f(0.94, 0.78, 0.46);
    display[i] = pack4x8unorm(vec4f(mix(low, high, field[i]), 1.0));
}
