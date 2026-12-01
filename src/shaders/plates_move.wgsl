// Moves every plate rigidly from the keyframe to the current time.
//
// Gather form: for texel p and each plate k, move p back by k's motion since
// the keyframe and look up who owned that departure point then. Plate k claims
// p if it owned its own departure point. Then:
//   - no claimant: the plates pulled apart here. New oceanic crust (age 0) forms.
//     It stays unowned (`no_plate`, an open rift) until the next keyframe, when
//     plates_fill.wgsl splits it between the plates either side.
//   - several claimants: the plates converge. Continental crust is too
//     buoyant to subduct, so it always overrides oceanic crust. Between two
//     oceans the older, colder, denser sea floor subducts: the younger
//     overrides. The plate's buoyancy rank (in [0, 1)) is worth `age_tie_myr`
//     of age, so ages closer than that keep one polarity along a boundary
//     instead of flipping texel by texel. Between continents the rank decides.
//   - converging crust thickens the overriding plate: a share (`collision`,
//     default 1: continental crust is conserved) of a continent's crust that
//     meets it, or (`arc`) of a subducting ocean's as arc volcanism. The overlap only persists at the keyframe, so each
//     keyframe interval adds one band of thickening along the boundary;
//     plates_relax.wgsl spreads it into a mountain belt.
//
// Plates move by exact rigid motions from the keyframe, so sub-texel motion
// accumulates correctly. Re-sampling only happens when the keyframe is renewed
// (once the slowest plate has moved several texels; see Plates.advance).

@group(0) @binding(3) var<storage, read> key_plate: array<u32>;
@group(0) @binding(4) var<storage, read> key_crust: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> cur_plate: array<u32>;
@group(0) @binding(6) var<storage, read_write> cur_crust: array<vec4f>;
// Per block, a bitmask of the plates that can reach it before the next keyframe
// (plates_reach.wgsl). Other plates are skipped: their departure point cannot
// be one they owned. Exact, and 4–8× faster than testing every plate.
@group(0) @binding(7) var<storage, read> reach: array<vec2u>;
// Sediment thickness (m), carried like the crust. New sea floor starts bare;
// the sediment on subducting sea floor goes down with it (accretionary
// wedges are below the grid's resolution).
@group(0) @binding(8) var<storage, read> key_sediment: array<f32>;
@group(0) @binding(9) var<storage, read_write> cur_sediment: array<f32>;

// Bilinear sample of the keyframe's terrain offset (crust.w). Unlike the plate
// ids it is continuous, and nearest sampling would make it jump by a whole
// texel's relief whenever the departure point crosses a texel edge. Clamped at
// tile edges (the keyframe has no halos).
fn key_offset(tc: TileCoord) -> f32 {
    let n = grid_n();
    let f = tc.st * f32(n) - 0.5;
    let a = clamp(vec2i(floor(f)), vec2i(0), vec2i(n - 1));
    let b = min(a + 1, vec2i(n - 1));
    let t = clamp(f - vec2f(a), vec2f(0.0), vec2f(1.0));
    let w00 = key_crust[field_index(tc.tile, a)].w;
    let w10 = key_crust[field_index(tc.tile, vec2i(b.x, a.y))].w;
    let w01 = key_crust[field_index(tc.tile, vec2i(a.x, b.y))].w;
    let w11 = key_crust[field_index(tc.tile, b)].w;
    return mix(mix(w00, w10, t.x), mix(w01, w11, t.x), t.y);
}

// Sea-floor age difference worth the whole buoyancy rank range (Myr).
const age_tie_myr = 10.0;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let p = topo_forward(id.z, texel_st(xy));
    let out = field_index(id.z, xy);

    var winner = no_plate;
    var best_score = -1e30;
    var winner_age = 0.0;
    var winner_thickness = 0.0;
    var winner_offset = 0.0;
    var winner_gain = 0.0;
    var winner_sediment = 0.0;
    var gain = 0.0;
    var continental = 0.0;
    let mask = reach[block_index(id.z, xy)];
    for (var k = 0u; k < params.plate_count; k++) {
        if ((mask[k >> 5u] & (1u << (k & 31u))) == 0u) {
            continue;
        }
        let tc = topo_inverse(plate_departure(k, p));
        let i = nearest_index(tc);
        if (key_plate[i] != k) {
            continue;
        }
        let crust = key_crust[i];
        continental = max(continental, crust.x);
        let share = crust.z * select(params.arc, params.collision, crust.x > 0.5);
        gain += share;
        // Continental: 2 + rank. Oceanic: rank − age / age_tie_myr (≤ 1).
        let score = select(plates[k].colour.a - crust.y / age_tie_myr, 2.0 + plates[k].colour.a, crust.x > 0.5);
        if (score > best_score) {
            best_score = score;
            winner = k;
            winner_age = crust.y;
            winner_thickness = crust.z;
            winner_offset = key_offset(tc);
            winner_gain = share;
            winner_sediment = key_sediment[i];
        }
    }

    if (winner == no_plate) {
        // New sea floor in an open rift: oceanic, age 0, 7 km thick.
        cur_plate[out] = no_plate;
        cur_crust[out] = vec4f(0.0, 0.0, oceanic_ref_km, 0.0);
        cur_sediment[out] = 0.0;
    } else {
        // Everything but the overriding plate's own share is thickening.
        let thickness = min(winner_thickness + gain - winner_gain, params.max_thickness);
        cur_plate[out] = winner;
        cur_crust[out] = vec4f(continental, winner_age + params.t_anchor, thickness, winner_offset);
        // Pelagic settling since the keyframe, on sea floor only.
        var settled = 0.0;
        if (continental < 0.5) {
            settled = pelagic_sediment(winner_age + params.t_anchor) - pelagic_sediment(winner_age);
        }
        cur_sediment[out] = winner_sediment + settled;
    }
}
