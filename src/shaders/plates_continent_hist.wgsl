// Histogram of the continent noise over the starting surface, so the noise
// threshold for a given continental fraction can be solved for (Plates.regenerate).

@group(0) @binding(3) var<storage, read_write> hist: array<atomic<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    atomicAdd(&hist[continent_bin(continent_noise(topo_forward(id.z, texel_st(vec2i(id.xy)))))], 1u);
}
