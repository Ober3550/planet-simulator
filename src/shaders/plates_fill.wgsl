// Closes rifts at a keyframe: each unowned texel (`no_plate`) takes the plate of
// its first owned neighbour, checked in a fixed order so the result is
// deterministic. Repeated passes (ping-ponging between two buffers) grow the
// plates either side into the rift until they meet in the middle, like crust
// accreting on both flanks of a mid-ocean ridge.

@group(0) @binding(3) var<storage, read> src: array<u32>;
@group(0) @binding(4) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let out = field_index(id.z, xy);
    let k = src[out];
    if (k != no_plate) {
        dst[out] = k;
        return;
    }
    let f = topo_frame(id.z, texel_st(xy));
    let h = 1.0 / f32(n);
    let dirs = array<vec3f, 4>(f.e_s, -f.e_s, f.e_t, -f.e_t);
    var fill = no_plate;
    for (var d = 0; d < 4; d++) {
        let j = src[nearest_index(topo_inverse(topo_step(f.p, dirs[d] * h)))];
        if (j != no_plate) {
            fill = j;
            break;
        }
    }
    dst[out] = fill;
}
