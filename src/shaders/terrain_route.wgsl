// Flow routing: each land texel drains to the neighbour with the steepest
// descent of the water surface (single flow direction). Strictly downhill, so
// there are no cycles. Sea texels, and land whose depression is not filled
// yet, have no receiver.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> water: array<f32>;
@group(0) @binding(4) var<storage, read_write> receiver: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let i = field_index(id.z, xy);
    var best = no_receiver;
    if (!is_sea(height[i])) {
        let f = topo_frame(id.z, texel_st(xy));
        let w = water[i];
        var best_slope = 0.0;
        for (var d = 0; d < 8; d++) {
            let j = neighbour(id.z, xy, offsets[d]);
            let slope = (w - water[j]) / neighbour_distance(f, offsets[d]);
            if (slope > best_slope) {
                best_slope = slope;
                best = u32(d);
            }
        }
    }
    receiver[i] = best;
}
