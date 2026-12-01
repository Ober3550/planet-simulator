// Initial plates: a domain-warped, additively weighted spherical Voronoi
// partition (nearest seed by the largest dot(p, centre) + weight), plus a
// starting crust: continental where seeded noise exceeds `continent_level`,
// oceanic elsewhere, with a smoothly varying sea-floor age.
//
// Writes the keyframe. The first move pass (t_anchor = 0) copies it to the
// current state.

@group(0) @binding(3) var<storage, read_write> key_plate: array<u32>;
@group(0) @binding(4) var<storage, read_write> key_crust: array<vec2f>; // x: continental (0/1), y: age (Myr)

fn warped(p: vec3f) -> vec3f {
    let q = p * params.warp_frequency;
    let w = vec3f(
        fbm(q, params.seed ^ 0x68bc21ebu),
        fbm(q + vec3f(19.1, 7.3, 3.7), params.seed ^ 0x02e5be93u),
        fbm(q + vec3f(-5.2, 13.9, 11.1), params.seed ^ 0x967a889bu),
    );
    return normalize(p + params.warp * w);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let p = ico_forward(id.z, texel_st(xy));
    let pw = warped(p);

    var best = 0u;
    var best_score = -1e30;
    for (var k = 0u; k < params.plate_count; k++) {
        let score = dot(pw, plates[k].centre.xyz) + plates[k].centre.w;
        if (score > best_score) {
            best_score = score;
            best = k;
        }
    }

    let continental = select(0.0, 1.0, fbm(p * 1.8 + vec3f(31.0, -7.0, 2.0), params.seed ^ 0xc0ffee11u) > params.continent_level);
    let age = 30.0 + 150.0 * clamp(0.5 + fbm(p * 2.2, params.seed ^ 0x5eed5eedu), 0.0, 1.0);

    let i = field_index(id.z, xy);
    key_plate[i] = best;
    key_crust[i] = vec2f(continental, age);
}
