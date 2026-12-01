// Histogram of the terrain height, for the equalised grey scale.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read_write> hist: array<atomic<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    atomicAdd(&hist[hist_bin(height[field_index(id.z, vec2i(id.xy))])], 1u);
}
