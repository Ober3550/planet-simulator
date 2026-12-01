// Semi-Lagrangian advection of a scalar field by a velocity field on the sphere.
//
// For each texel: find its 3D point p, look up the 3D tangent velocity v there,
// trace back to the departure point (midpoint method), and sample the old field
// there. The departure point is found in 3D and located with the inverse map, so
// a step that crosses a seam needs no special handling. Velocities never get
// converted into a tile's axes.

@group(0) @binding(1) var<storage, read> field: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

fn velocity(p: vec3f) -> vec3f {
    return cross(params.omega, p); // rigid rotation; later this is a stored wind field
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let st = (vec2f(id.xy) + 0.5) / f32(n);
    let p = ico_forward(id.z, st);
    let mid = normalize(p - 0.5 * params.dt * velocity(p));
    let departure = normalize(p - params.dt * velocity(mid));
    let tc = ico_inverse(departure);

    var value: f32;
    if (params.cubic != 0u) {
        value = field_bicubic(tc);
    } else {
        value = field_bilinear(tc, true);
    }
    dst[field_index(id.z, vec2i(id.xy))] = value;
}
