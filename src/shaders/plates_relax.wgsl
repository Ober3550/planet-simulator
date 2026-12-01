// Spreads thickened crust at each keyframe: thickness diffuses towards the
// mean of its same-plate neighbours (±s, ±t), standing in for gravitational
// collapse and flexure. Without it, all thickening would pile up in the
// single band that was overlapped at each keyframe. Ping-pongs between two
// crust buffers; only thickness changes.

@group(0) @binding(3) var<storage, read> plate_ids: array<u32>;
@group(0) @binding(4) var<storage, read> src: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> dst: array<vec4f>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let out = field_index(id.z, xy);
    var crust = src[out];
    let k = plate_ids[out];
    if (k != no_plate) {
        let nb = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));
        var sum = 0.0;
        for (var d = 0; d < 4; d++) {
            let q = xy + nb[d];
            var j = 0u;
            if (all(q >= vec2i(0)) && all(q < vec2i(i32(n)))) {
                j = field_index(id.z, q);
            } else {
                j = nearest_index(topo_inverse(topo_forward(id.z, texel_st(q))));
            }
            if (plate_ids[j] == k) {
                sum += src[j].z - crust.z;
            }
        }
        crust.z += params.relax * sum;
    }
    dst[out] = crust;
}
