// Plate culling, step 1 (at each keyframe): marks which plates own at least one keyframe texel in each
// block. `presence` must be cleared first.

@group(0) @binding(3) var<storage, read> key_plate: array<u32>;
@group(0) @binding(4) var<storage, read_write> presence: array<atomic<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let k = key_plate[field_index(id.z, xy)];
    if (k == no_plate) {
        return;
    }
    let b = block_index(id.z, xy);
    atomicOr(&presence[2u * b + (k >> 5u)], 1u << (k & 31u));
}
