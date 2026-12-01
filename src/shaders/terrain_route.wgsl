// Flow routing on the water surface. Strictly downhill, so there are no
// cycles. Sea texels, and land whose depression is not filled yet, have no
// receiver.
//
// Erosion cuts towards the steepest descent (D8). Discharge is shared among
// all downhill neighbours, in proportion to slope^p (multiple flow
// directions; Freeman 1991), with p rising with the texel's drainage: on
// gentle, unchannelled ground (p = 1.1) water spreads and gathers into the
// lowest lines across the slope instead of running in parallel D8 lines;
// once a channel carries ~`river_texels` of drainage, p → 8 and it is
// effectively single-direction again (as in flow-dependent MFD, e.g. Qin et
// al. 2007, which varies p with slope). Weights are quantised to 3 bits,
// the steepest getting 7.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> water: array<f32>;
@group(0) @binding(4) var<storage, read_write> receiver: array<u32>;
@group(0) @binding(5) var<storage, read> flow: array<u32>;

const p_spread = 1.1;
const p_channel = 8.0;
const spread_texels = 4.0;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let i = field_index(id.z, xy);
    var best = no_receiver;
    var packed = 0u;
    if (!is_sea(height[i])) {
        let f = topo_frame(id.z, texel_st(xy));
        let w = water[i];
        var slopes: array<f32, 8>;
        var best_slope = 0.0;
        for (var d = 0; d < 8; d++) {
            let j = neighbour(id.z, xy, offsets[d]);
            slopes[d] = (w - water[j]) / neighbour_distance(f, offsets[d]);
            if (slopes[d] > best_slope) {
                best_slope = slopes[d];
                best = u32(d);
            }
        }
        if (best != no_receiver) {
            let texels = max(f32(flow[i]) / params.flow_scale, 1.0);
            let t = smoothstep(log2(spread_texels), log2(max(params.river_texels, 2.0 * spread_texels)), log2(texels));
            let p = mix(p_spread, p_channel, t);
            for (var d = 0; d < 8; d++) {
                if (slopes[d] > 0.0) {
                    let wt = u32(round(7.0 * pow(slopes[d] / best_slope, p)));
                    packed |= min(wt, 7u) << (8u + 3u * u32(d));
                }
            }
        }
    }
    receiver[i] = best | packed;
}
