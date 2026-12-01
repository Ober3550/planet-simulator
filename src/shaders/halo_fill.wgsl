// Refreshes each tile's halo (the border texels outside [0, n)) from its neighbours.
//
// A halo texel extends the tile's own flat face beyond the edge. Its point is
// projected onto the sphere, located with the inverse map, and sampled from
// whichever tile actually owns it. Texel grids of neighbouring tiles do not line
// up (some seams meet at 60°), so this interpolates rather than copying.
// Fields are scalars or 3D vectors, so no rotation is needed.

@group(0) @binding(1) var<storage, read_write> field: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = grid_n();
    let h = grid_halo();
    let xy = vec2i(id.xy) - vec2i(h);
    if (xy.x >= n + h || xy.y >= n + h) {
        return;
    }
    if (all(xy >= vec2i(0)) && all(xy < vec2i(n))) {
        return; // interior
    }
    let st = (vec2f(xy) + 0.5) / f32(n);
    let tc = ico_inverse(normalize(ico_planar(id.z, st)));
    field[field_index(id.z, xy)] = field_bilinear(tc, false);
}
