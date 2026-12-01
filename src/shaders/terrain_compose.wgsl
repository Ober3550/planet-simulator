// Re-composes the height after the plates move: crust elevation + the offset
// the crust carries + erosion since the keyframe. The water surface moves
// with the land; land that just rose from the sea starts "unknown" and is
// drained by terrain_fill.wgsl.

@group(0) @binding(2) var<storage, read> crust: array<vec4f>;
@group(0) @binding(3) var<storage, read> delta: array<f32>;
@group(0) @binding(4) var<storage, read_write> height: array<f32>;
@group(0) @binding(5) var<storage, read_write> water: array<f32>;
@group(0) @binding(6) var<storage, read> sediment: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let i = field_index(id.z, vec2i(id.xy));
    let old = height[i];
    let h = surface_elevation(crust[i], sediment[i]) + delta[i];
    height[i] = h;
    if (is_sea(h)) {
        water[i] = sea_level_m;
    } else if (is_sea(old)) {
        water[i] = unknown_water;
    } else {
        water[i] = max(water[i] + (h - old), h);
    }
}
