// Initial plates: a domain-warped, additively weighted Voronoi partition
// (nearest seed by the largest topo_similarity(p, centre) + weight), plus a
// starting crust: continental where seeded noise exceeds `continent_level`,
// oceanic elsewhere, with a smoothly varying sea-floor age.
//
// Writes the keyframe. The first move pass (t_anchor = 0) copies it to the
// current state.

@group(0) @binding(3) var<storage, read_write> key_plate: array<u32>;
@group(0) @binding(4) var<storage, read_write> key_crust: array<vec4f>; // see plates_common.wgsl

fn warped(p: vec3f) -> vec3f {
    let f = params.warp_frequency;
    let w = vec3f(
        topo_fbm(p, f, params.seed ^ 0x68bc21ebu),
        topo_fbm(p, f, params.seed ^ 0x02e5be93u),
        topo_fbm(p, f, params.seed ^ 0x967a889bu),
    );
    return topo_warp(p, params.warp * w);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let p = topo_forward(id.z, texel_st(xy));
    let pw = warped(p);

    var best = 0u;
    var best_score = -1e30;
    for (var k = 0u; k < params.plate_count; k++) {
        let score = topo_similarity(pw, plates[k].centre.xyz) + plates[k].centre.w;
        if (score > best_score) {
            best_score = score;
            best = k;
        }
    }

    let continental = select(0.0, 1.0, topo_fbm(p, 1.8, params.seed ^ 0xc0ffee11u) > params.continent_level);
    let age = 30.0 + 150.0 * clamp(0.5 + topo_fbm(p, 2.2, params.seed ^ 0x5eed5eedu), 0.0, 1.0);

    // Continents start 35 ± 6 km thick, so some sit below sea level as shelves
    // and some rise as uplands. Oceanic crust is a uniform 7 km.
    var thickness = oceanic_ref_km;
    if (continental > 0.5) {
        thickness = continental_ref_km + 6.0 * clamp(2.0 * topo_fbm(p, 3.1, params.seed ^ 0x7417c4e5u), -1.0, 1.0);
    }

    let i = field_index(id.z, xy);
    key_plate[i] = best;
    key_crust[i] = vec4f(continental, age, thickness, 0.0);
}
