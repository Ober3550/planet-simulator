// Moves every plate rigidly from the keyframe to the current time.
//
// Gather form: for texel p and each plate k, move p back by k's motion since
// the keyframe and look up who owned that departure point then. Plate k claims
// p if it owned its own departure point. Then:
//   - no claimant: the plates pulled apart here. New oceanic crust (age 0) forms.
//     It stays unowned (`no_plate`, an open rift) until the next keyframe, when
//     plates_fill.wgsl splits it between the plates either side.
//   - several claimants: the plates converge. The plate with the higher
//     buoyancy rank overrides and the other subducts. The rank is per plate, so
//     a boundary subducts the same way along its whole length. Continental
//     crust is too buoyant to subduct: if any claimant brings it, it is scraped
//     off onto the overriding plate (an accreted terrane).
//
// Plates move by exact rigid motions from the keyframe, so sub-texel motion
// accumulates correctly. Re-sampling only happens when the keyframe is renewed
// (once the slowest plate has moved several texels; see Plates.advance).

@group(0) @binding(3) var<storage, read> key_plate: array<u32>;
@group(0) @binding(4) var<storage, read> key_crust: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> cur_plate: array<u32>;
@group(0) @binding(6) var<storage, read_write> cur_crust: array<vec2f>;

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
    var continental = 0.0;
    for (var k = 0u; k < params.plate_count; k++) {
        let i = nearest_index(topo_inverse(plate_departure(k, p)));
        if (key_plate[i] != k) {
            continue;
        }
        let crust = key_crust[i];
        continental = max(continental, crust.x);
        let score = plates[k].colour.a;
        if (score > best_score) {
            best_score = score;
            winner = k;
            winner_age = crust.y;
        }
    }

    if (winner == no_plate) {
        cur_plate[out] = no_plate;
        cur_crust[out] = vec2f(0.0, 0.0);
    } else {
        cur_plate[out] = winner;
        cur_crust[out] = vec2f(continental, winner_age + params.t_anchor);
    }
}
