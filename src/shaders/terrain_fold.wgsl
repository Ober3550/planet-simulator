// At a plate keyframe (the current crust was just copied to the keyframe),
// folds the erosion since the last keyframe into the offset the crust carries,
// so it moves with the plates from now on. The height is unchanged.

@group(0) @binding(2) var<storage, read_write> crust: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> key_crust: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> delta: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let i = field_index(id.z, vec2i(id.xy));
    let w = crust[i].w + delta[i];
    crust[i].w = w;
    key_crust[i].w = w;
    delta[i] = 0.0;
}
