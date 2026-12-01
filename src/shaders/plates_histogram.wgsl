// Histogram of the crust's surface elevation, for the equalised grey scale.

@group(0) @binding(3) var<storage, read> crust: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> sediment: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let i = field_index(id.z, vec2i(id.xy));
    atomicAdd(&hist[hist_bin(surface_elevation(crust[i], sediment[i]))], 1u);
}
