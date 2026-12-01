// Histogram of the biased continent noise (continent_value) over the starting
// surface, so the threshold for a given continental fraction can be solved for
// (Plates.regenerate). Needs the starting plate partition in key_plate.

@group(0) @binding(3) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> key_plate: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let k = key_plate[field_index(id.z, xy)];
    atomicAdd(&hist[continent_bin(continent_value(topo_forward(id.z, texel_st(xy)), k))], 1u);
}
