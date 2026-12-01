// At a plate keyframe (the current crust was just copied to the keyframe),
// folds the terrain change since the last keyframe into the crust, so it
// moves with the plates from now on: the compensated load change thins (or
// thickens) the crust, and the rest goes into the offset the crust carries.
// The height is unchanged: thickness raises the surface by `isostasy` per
// metre (relief.wgsl), so the offset takes the remainder.

@group(0) @binding(2) var<storage, read_write> crust: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> key_crust: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> delta: array<f32>;
@group(0) @binding(5) var<storage, read_write> delta_thick: array<f32>;

// Thinnest crust erosion can leave (km).
const min_thickness_km = 1.0;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let i = field_index(id.z, vec2i(id.xy));
    var c = crust[i];
    let z = max(c.z + delta_thick[i] / 1000.0, min_thickness_km);
    c.w += delta[i] - (z - c.z) * 1000.0 * isostasy;
    c.z = z;
    crust[i] = c;
    key_crust[i] = vec4f(key_crust[i].xy, c.zw);
    delta[i] = 0.0;
    delta_thick[i] = 0.0;
}
