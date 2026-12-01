// Colours the terrain into the display buffer: black (low) to white (high),
// optionally with rivers (by drainage area) and lakes in blue. Covers halo
// texels by mapping them to the interior texel that owns their point.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> water: array<f32>;
@group(0) @binding(4) var<storage, read> flow: array<u32>;
@group(0) @binding(5) var<storage, read_write> display: array<u32>;
@group(0) @binding(6) var<storage, read> cdf: array<f32>; // equalised grey scale (height_cdf.wgsl)
@group(0) @binding(7) var<storage, read> lake: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = grid_n();
    let h = grid_halo();
    let xy = vec2i(id.xy) - vec2i(h);
    if (xy.x >= n + h || xy.y >= n + h) {
        return;
    }
    var src = 0u;
    if (all(xy >= vec2i(0)) && all(xy < vec2i(n))) {
        src = field_index(id.z, xy);
    } else {
        src = nearest_index(topo_inverse(topo_forward(id.z, texel_st(xy))));
    }

    let z = height[src];
    let hc = hist_coord(z);
    let b = u32(hc.x);
    let equalised = mix(cdf[b], cdf[b + 1u], hc.y);
    let mode = (params.flags >> 2u) & 3u;
    var colour = vec3f(relief_grey(z, params.grey_range, params.grey_knee, mode, (params.flags & 1u) != 0u, equalised));
    if ((params.flags & 2u) != 0u && !is_sea(z)) {
        let blue = vec3f(0.20, 0.50, 1.00);
        let w = water[src];
        if (lake[src] >= z + lake_depth_m) {
            colour = mix(colour, blue, 0.75);
        } else if (w > z + 0.01 && w < unknown_water) {
            // The dry floor of a basin whose lake stands below its spill
            // point: no river is drawn across it.
        } else {
            let texels = f32(flow[src]) / params.flow_scale;
            if (texels >= params.river_texels) {
                // Bigger rivers are bolder: log of drainage above the threshold.
                let t = clamp(0.35 + 0.15 * log2(texels / params.river_texels), 0.0, 0.9);
                colour = mix(colour, blue, t);
            }
        }
    }
    display[field_index(id.z, xy)] = pack4x8unorm(vec4f(colour, 1.0));
}
