// Shared declarations for the terrain (hydrology and erosion) kernels.
// Topology-independent: append after a topology, noise.wgsl and relief.wgsl.
// Layout must match `Params` in src/sim/terrain.zig.
//
// Fields, one per texel (halos unused except by the display):
//   height   the surface, metres: crust elevation + the offset the crust
//            carries (crust.w) + `delta`
//   delta    surface change since the last plate keyframe, fixed in space;
//            folded into the crust at each keyframe so it then moves with
//            the plates
//   delta_thick  the isostatically compensated part of the load change
//            since the keyframe (metres of rock, negative where eroded),
//            folded into the crust's thickness at each keyframe
//   load     the change in surface load (metres of rock) made by the
//            current erosion step, and its flexural smoothing
//   water    water surface: the height with depressions filled to their spill
//            point (Planchon & Darboux 2001). water > height means a lake;
//            `unknown_water` means not drained yet (just reset).
//   receiver bits 0–3: direction (0..7) of the steepest descent on the water
//            surface, or no_receiver (sea, or a pit that is not filled
//            yet); erosion cuts towards it. Bits 8–31: 3-bit weights for
//            each of the 8 directions, how discharge is shared (see
//            terrain_route.wgsl).
//   flow     discharge in fixed point: `flow_scale` units per texel of rain
//   lake     the lake surface where a lake stands at its water balance, else
//            `no_lake` (terrain_lake.wgsl); `water` stays the filled surface
//            water is routed over

struct TerrainParams {
    dt_years: f32,       // time per erosion iteration
    k_erosion: f32,      // stream-power K (m^(1−2m)/yr)
    m: f32,              // drainage-area exponent (n = 1)
    kappa: f32,          // hillslope diffusivity (m²/yr)
    rain: f32,           // runoff per texel of flat coastal land; scales the rain field (E3)
    flow_scale: f32,     // fixed-point units of flow per texel of runoff
    texel_area: f32,     // mean texel area (m²)
    km_per_unit: f32,    // world unit in km
    min_slope: f32,      // gradient imposed across filled depressions so they drain
    grey_range: f32,     // height layer: metres mapped to full white
    flags: u32,          // display: bit 0 land only, bit 1 rivers and lakes, bits 2–3 grey scale
    river_texels: f32,   // rivers overlay: drainage (in texels) where a river starts
    seed: u32,
    grey_knee: f32,      // stretched grey scale: metres of near-linear range
    roughness: f32,      // metres of fine-scale relief added at reset
    evaporation: f32,    // lake evaporation per texel, in units of runoff per texel
    deposition: f32,     // Davy & Lague deposition coefficient G
    shelf_m: f32,        // marine sediment fills up to this depth below sea level
    marine_slope: f32,   // steepest gradient marine sediment builds (continental slope)
    rain_base: f32,      // share of moisture rained out per texel of flat land
    vapour_m: f32,       // rise that rains out 1 − 1/e of the moisture
    wind_angle: f32,     // torus wind direction (radians from +x)
    climate_bands: f32,  // 0..1: sphere rain scaled by latitude
    lift_relax: f32,     // share of the lift level above ground lost per texel
    eddy: f32,           // share of air arriving from all neighbours, not upwind
    background_moisture: f32, // moisture floor (air from aloft)
    pet_ratio: f32,      // potential evaporation at the equator ÷ mean land rain
    budyko_w: f32,       // Fu's Budyko parameter (runoff share of rain vs aridity)
}

@group(0) @binding(1) var<uniform> params: TerrainParams;

const no_receiver = 8u;
const receiver_mask = 15u;
const unknown_water = 1e9;
const lake_depth_m = 5.0;
const no_lake = -1e9;

// 8-neighbourhood in tile coordinates.
const offsets = array<vec2i, 8>(
    vec2i(1, 0), vec2i(1, 1), vec2i(0, 1), vec2i(-1, 1),
    vec2i(-1, 0), vec2i(-1, -1), vec2i(0, -1), vec2i(1, -1),
);

fn texel_st(xy: vec2i) -> vec2f {
    return (vec2f(xy) + 0.5) / f32(grid_n());
}

fn nearest_index(tc: TileCoord) -> u32 {
    let n = grid_n();
    let xy = clamp(vec2i(floor(tc.st * f32(n))), vec2i(0), vec2i(n - 1));
    return field_index(tc.tile, xy);
}

// Index of the neighbour of (tile, xy) at offset o. Inside the tile it is a
// direct lookup; across a tile edge the point is extrapolated into the
// neighbouring tile and mapped back, so seams need no special tables.
fn neighbour(tile: u32, xy: vec2i, o: vec2i) -> u32 {
    let q = xy + o;
    let n = grid_n();
    if (all(q >= vec2i(0)) && all(q < vec2i(n))) {
        return field_index(tile, q);
    }
    return nearest_index(topo_inverse(topo_forward(tile, texel_st(q))));
}

// Distance in metres to the neighbour at offset o, from the local frame.
fn neighbour_distance(f: Frame, o: vec2i) -> f32 {
    let d = (f.e_s * f32(o.x) + f.e_t * f32(o.y)) / f32(grid_n());
    return length(d) * params.km_per_unit * 1000.0;
}

fn is_sea(h: f32) -> bool {
    return h <= sea_level_m;
}

// Rain and runoff (terrain_rain.wgsl) are relative; runoff at a texel in
// flow units is scaled so the land mean is params.rain. The rain total
// buffer holds the land sums of rain and of runoff in fixed point
// (rain_total_scale) and the land texel count: [rain, count, runoff].
const rain_total_scale = 256.0;

fn mean_runoff(sum: u32, count: u32) -> f32 {
    return select(1.0, f32(sum) / rain_total_scale / f32(count), count > 0u && sum > 0u);
}

fn runoff(q: f32, sum: u32, count: u32) -> f32 {
    return params.rain * q / mean_runoff(sum, count) * params.flow_scale;
}

// Evaporation from a lake texel in flow units: open water evaporates at the
// potential rate `pet` (× params.evaporation), in the same units as runoff.
fn lake_evaporation(pet: f32, sum: u32, count: u32) -> f32 {
    return params.evaporation * params.rain * pet / mean_runoff(sum, count) * params.flow_scale;
}

// Sediment flux is fixed point: metres of rock over one texel, per step.
const sediment_scale = 1000.0;

// Sediment deposited (m) at a texel from the flux arriving there, `qs`
// (m over a texel), plan-erosion.md E2:
//   - no receiver (a pit not drained yet, or a sea-floor low): all of it;
//   - sea: fills up to `shelf_m` below sea level, but no higher than
//     `marine_slope` above its downslope neighbour, so shelves build out
//     and end in a continental slope;
//   - a depression (filled water above the bed: lake or dry basin floor):
//     traps all of it, up to the filled surface, so lakes fill from their
//     deltas;
//   - a river: Davy & Lague (2009), deposition rate G·Qs/A, i.e. a share
//     G / (drainage in texels) per texel.
// Must give the same answer in terrain_sediment.wgsl (which carries the
// rest downstream) and terrain_erode.wgsl (which applies it).
fn deposition(qs: f32, h: f32, w: f32, texels: f32, has_down: bool, h_down: f32, dist: f32) -> f32 {
    if (qs <= 0.0) {
        return 0.0;
    }
    if (!has_down) {
        return qs;
    }
    if (is_sea(h)) {
        let cap = min(sea_level_m - params.shelf_m, h_down + params.marine_slope * dist);
        return clamp(cap - h, 0.0, qs);
    }
    if (w < unknown_water && w > h + 0.01) {
        return min(qs, w - h);
    }
    return qs * min(1.0, params.deposition / max(texels, 1.0));
}
