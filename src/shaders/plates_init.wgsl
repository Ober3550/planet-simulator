// Initial plates: a domain-warped, additively weighted Voronoi partition
// (nearest seed by the largest topo_similarity(p, centre) + weight), plus a
// starting crust: continental where seeded noise, biased towards each
// continental plate's continent (continent_value), exceeds `continent_level`
// (solved for the configured continental fraction), oceanic elsewhere, with a
// smoothly varying sea-floor age.
//
// Writes the keyframe. The first move pass (t_anchor = 0) copies it to the
// current state.

@group(0) @binding(3) var<storage, read_write> key_plate: array<u32>;
@group(0) @binding(4) var<storage, read_write> key_crust: array<vec4f>; // see plates_common.wgsl
@group(0) @binding(5) var<storage, read_write> key_sediment: array<f32>; // m (relief.wgsl)

const margin_edge_km = 24.0;
const margin_width_km = 150.0;

// Distance in km between two nearby points.
fn distance_km(a: vec3f, b: vec3f) -> f32 {
    return sqrt(max(2.0 * (1.0 - topo_similarity(a, b)), 0.0)) * params.km_per_radian;
}

fn warped(p: vec3f) -> vec3f {
    let f = params.warp_frequency;
    let w = vec3f(
        topo_fbm(p, f, params.seed ^ 0x68bc21ebu),
        topo_fbm(p, f, params.seed ^ 0x02e5be93u),
        topo_fbm(p, f, params.seed ^ 0x967a889bu),
    );
    return topo_warp(p, params.warp * w);
}

// Continental crust thickness (km) away from the margins, with inherited
// structure (plan-tectonics.md, T5):
//   - broad swells and sags (±5 km; the deepest flood, like Hudson Bay);
//   - cratons: stable cores (a low-frequency mask) that are flat and of
//     reference thickness, where the structure below fades out;
//   - old orogens: worn-down belts of thickened crust (+8 km, ~+1.2 km of
//     relief), sinuous and thousands of km long: ridged noise, peaked along
//     the zero contours of an fBm;
//   - rifts: narrower, rarer belts of thinned crust (−9 km, below sea level
//     where they are deep), in some regions only;
//   - relief at ~100 km (±1.5 km of thickness).
// The structure adds relief, not volume: `structure_offset_km` keeps the mean
// at ~34.6 km, as before it was added. Thicknesses stay under 45 km, so
// relaxation (plates_relax.wgsl) keeps them.
const structure_offset_km = -2.2;

fn continental_interior_km(p: vec3f) -> f32 {
    var t = continental_ref_km + structure_offset_km + 5.0 * clamp(2.0 * topo_fbm(p, 2.0, params.seed ^ 0x7417c4e5u), -1.0, 1.0);
    let craton = smoothstep(0.05, 0.25, topo_fbm(p, 1.4, params.seed ^ 0x51c0a7f3u));
    let mobile = 1.0 - craton;
    let orogen = pow(clamp(1.0 - abs(2.0 * topo_fbm(p, 3.5, params.seed ^ 0x0e09e5a1u)), 0.0, 1.0), 6.0);
    t += 8.0 * orogen * mobile;
    let rift_region = smoothstep(0.0, 0.2, topo_fbm(p, 1.7, params.seed ^ 0x2f1a6c3du));
    let rift = pow(clamp(1.0 - abs(2.0 * topo_fbm(p, 5.0, params.seed ^ 0x6b3e19c7u)), 0.0, 1.0), 12.0);
    t -= 9.0 * rift * rift_region * mobile;
    t += 1.5 * topo_fbm(p, 25.0, params.seed ^ 0x3d7b2e95u) * (0.4 + 0.6 * mobile);
    // Cratons: flat, low shields.
    t = mix(t, continental_ref_km - 1.0 + 0.5 * topo_fbm(p, 6.0, params.seed ^ 0x13579bdfu), craton);
    return min(t, 44.0);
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

    let noise = continent_value(p, best);
    let continental = select(0.0, 1.0, noise > params.continent_level);
    // Sea-floor age: Earth's ocean area falls off roughly linearly with age
    // to ~180 Myr (mean ~60 Myr), so map smooth noise u in [0, 1] through
    // the inverse of that distribution.
    let u = clamp(0.5 + 1.5 * topo_fbm(p, 2.2, params.seed ^ 0x5eed5eedu), 0.0, 1.0);
    let age = 180.0 * (1.0 - sqrt(1.0 - u));

    // Continents start 35 ± 6 km thick, so some sit below sea level and some
    // rise as uplands. Towards their edges they thin to `margin_edge_km`
    // (stretched, passive-margin crust about −1.2 km deep) over
    // `margin_width_km`, which makes shelves and continental slopes instead
    // of a cliff from the coast to the ocean floor. The distance to the edge
    // is estimated from the value's local gradient (central differences over
    // one texel), so the width is in km whatever the per-plate bias does to
    // the gradient. Oceanic crust is a uniform 7 km.
    var thickness = oceanic_ref_km;
    if (continental > 0.5) {
        let interior = continental_interior_km(p);
        let px0 = topo_forward(id.z, texel_st(xy - vec2i(1, 0)));
        let px1 = topo_forward(id.z, texel_st(xy + vec2i(1, 0)));
        let py0 = topo_forward(id.z, texel_st(xy - vec2i(0, 1)));
        let py1 = topo_forward(id.z, texel_st(xy + vec2i(0, 1)));
        let gx = (continent_value(px1, best) - continent_value(px0, best)) / max(distance_km(px0, px1), 1e-3);
        let gy = (continent_value(py1, best) - continent_value(py0, best)) / max(distance_km(py0, py1), 1e-3);
        let edge_km = (noise - params.continent_level) / max(length(vec2f(gx, gy)), 1e-9);
        thickness = mix(margin_edge_km, interior, smoothstep(0.0, margin_width_km, edge_km));
    }

    let i = field_index(id.z, xy);
    key_plate[i] = best;
    key_crust[i] = vec4f(continental, age, thickness, 0.0);
    // Sea floor starts with the pelagic sediment its age has collected;
    // continents start bare (their sediment comes with river deposition).
    key_sediment[i] = select(pelagic_sediment(age), 0.0, continental > 0.5);
}
