// Plate culling, step 2 (at each keyframe): for each block, the plates whose keyframe texels lie within
// `reach_radius` of it, so the only ones that can move onto it before the next
// keyframe. Samples presence on a grid fine enough to hit every nearby block.

@group(0) @binding(3) var<storage, read> presence: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> reach: array<vec2u>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let nb = blocks_per_side();
    if (id.x >= nb || id.y >= nb) {
        return;
    }
    let n = f32(topo.grid.x);
    let bt = f32(block_texels);
    let f = topo_frame(id.z, (vec2f(id.xy) + 0.5) * bt / n);
    // Sample every half block in tile space. The skewed grid covers a disc of
    // radius steps · spacing · height, where height = |e_s × e_t| / max|e|.
    let h = 0.5 * bt / n;
    let height = length(cross(f.e_s, f.e_t)) / max(length(f.e_s), length(f.e_t));
    // Block half-diagonal plus reach, plus one block of slack for distortion.
    let radius = params.reach_radius + 2.0 * bt / n * max(length(f.e_s), length(f.e_t));
    let steps = i32(ceil(radius / (h * height))) + 1;
    var m = vec2u(0u);
    for (var j = -steps; j <= steps; j++) {
        for (var i = -steps; i <= steps; i++) {
            let q = topo_step(f.p, (f.e_s * f32(i) + f.e_t * f32(j)) * h);
            let tc = topo_inverse(q);
            let xy = clamp(vec2i(floor(tc.st * n)), vec2i(0), vec2i(i32(n) - 1));
            m |= presence[block_index(tc.tile, xy)];
        }
    }
    reach[(id.z * nb + id.y) * nb + id.x] = m;
}
