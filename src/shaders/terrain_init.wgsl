// Starts the terrain from the tectonic state. The crust's terrain offset
// (crust.w, in both the keyframe and the current crust) is set to fine-scale
// fractal roughness on land, more of it on higher ground, for erosion to work
// on; `delta` and `delta_thick` are cleared and the height composed. The water surface starts at
// sea level over the sea and "unknown" on land, so terrain_fill.wgsl can lower
// it to each depression's spill point. Discharge starts at zero.

@group(0) @binding(2) var<storage, read_write> crust: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> key_crust: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> height: array<f32>;
@group(0) @binding(5) var<storage, read_write> water: array<f32>;
@group(0) @binding(6) var<storage, read_write> flow: array<u32>;
@group(0) @binding(7) var<storage, read_write> delta: array<f32>;
@group(0) @binding(8) var<storage, read_write> delta_thick: array<f32>;
@group(0) @binding(9) var<storage, read> sediment: array<f32>;

fn roughness(p: vec3f, base: f32) -> f32 {
    if (is_sea(base)) {
        return 0.0;
    }
    let amplitude = params.roughness * (1.0 + base / 1500.0);
    return max(base + amplitude * topo_fbm(p, 40.0, params.seed ^ 0x3a1f9c27u), 1.0) - base;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let i = field_index(id.z, xy);
    let p = topo_forward(id.z, texel_st(xy));

    var k = key_crust[i];
    k.w = roughness(p, crust_elevation(k));
    key_crust[i] = k;
    var c = crust[i];
    c.w = roughness(p, crust_elevation(c));
    crust[i] = c;

    let h = surface_elevation(c, sediment[i]);
    height[i] = h;
    delta[i] = 0.0;
    delta_thick[i] = 0.0;
    water[i] = select(unknown_water, sea_level_m, is_sea(h));
    flow[i] = 0u;
}
