// Fills every tile's interior with diagonal stripes defined in 3D. They are
// continuous across seams by construction, so any seam error shows up once they move.

@group(0) @binding(1) var<storage, read_write> field: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let st = (vec2f(id.xy) + 0.5) / f32(n);
    let p = ico_forward(id.z, st);
    let phase = dot(p, params.stripe_axis) * params.stripe_count * 3.14159265;
    field[field_index(id.z, vec2i(id.xy))] = smoothstep(-0.25, 0.25, sin(phase));
}
