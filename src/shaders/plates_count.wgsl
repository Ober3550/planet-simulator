// Counts each plate's texels and continental texels in the keyframe, so plate
// speeds can depend on how continental a plate is (Plates.regenerate).
// counts[2k] = texels of plate k, counts[2k + 1] = its continental texels.

@group(0) @binding(3) var<storage, read> key_plate: array<u32>;
@group(0) @binding(4) var<storage, read> key_crust: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> counts: array<atomic<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let i = field_index(id.z, vec2i(id.xy));
    let k = key_plate[i];
    if (k == no_plate) {
        return;
    }
    atomicAdd(&counts[2u * k], 1u);
    if (key_crust[i].x > 0.5) {
        atomicAdd(&counts[2u * k + 1u], 1u);
    }
}
