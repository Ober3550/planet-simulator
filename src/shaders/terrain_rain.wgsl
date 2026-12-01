// Orographic rain (plan-erosion.md, E3). Moisture blows with a fixed wind and
// rains out as it goes:
//   - over the sea it is recharged (moisture 1);
//   - over flat land a share `rain_base` falls per texel, so rain fades
//     inland over ~rain_length_km;
//   - air lifted above the highest level it has already been lifted to
//     rains out 1 − exp(−rise / vapour_m) of what it carries (water vapour
//     falls off with height, scale ~2.5 km), so windward flanks are wet.
//     Air that has crossed a range is dry until lifted above that height
//     again; the level relaxes back to the ground over `lift_relax` (air
//     mixes), so a plateau rains again downwind, but small bumps
//     downwind of a ridge do not;
//   - air sinking down a lee slope warms and rains less (× exp(drop /
//     vapour_m)), and arrives depleted: a rain shadow.
// Rain at a texel is the moisture that falls there divided by rain_base,
// so flat coastal land gets 1 (in units of `params.rain`), then scaled by
// latitude on the sphere (wet tropics, dry subtropics, wet mid-latitudes,
// dry poles: the Hadley, Ferrel and polar cells that the winds below
// stand for).
//
// Wind: the sphere spins about +z; trade winds blow west and towards the
// equator below ~30°, westerlies east and poleward to ~60°, polar easterlies
// beyond. The torus has one wind, at `wind_angle` from +x.
//
// A fixed wind starves everything behind a range and carries moisture along
// single rows of texels, so part of the air each pass comes from all
// neighbours (`eddy`).
//
// `wind_init` stores, once, each texel's two upwind neighbours (the 8-
// neighbour offsets either side of the upwind direction) with weights, and
// its latitude factor. Each `moisture` pass then moves moisture one texel
// downwind (a Jacobi pass, ping-pong); moisture persists between steps, so
// a few passes per step keep up with the slowly changing terrain.

@group(0) @binding(2) var<storage, read> height: array<f32>;
// Per texel: upwind neighbour a, b, weight of a (f32 bits), latitude factor
// (f32 bits).
@group(0) @binding(3) var<storage, read_write> wind: array<vec4u>;
// Per texel: moisture (1 = saturated sea air), and the level (m) the air
// has been lifted to.
@group(0) @binding(4) var<storage, read> moisture_src: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> moisture_dst: array<vec2f>;
// Runoff per texel, relative; terrain_common.wgsl `runoff` scales it to a
// land mean of params.rain.
@group(0) @binding(6) var<storage, read_write> rain: array<f32>;
// Land totals (terrain_common.wgsl): rain, land texels, runoff.
@group(0) @binding(7) var<storage, read_write> total: array<atomic<u32>>;
// Per texel: runoff (relative to mean land rain) and potential evaporation.
@group(0) @binding(8) var<storage, read_write> runoff_out: array<vec2f>;

const pi = 3.14159265;

fn texel_of(id: vec3u) -> u32 {
    return field_index(id.z, vec2i(id.xy));
}

// Zonal wind sign by latitude (degrees): −1 easterly, +1 westerly.
fn zonal(lat: f32) -> f32 {
    let a = abs(lat);
    let s1 = smoothstep(25.0, 35.0, a);
    let s2 = smoothstep(55.0, 65.0, a);
    return mix(mix(-1.0, 1.0, s1), -1.0, s2);
}

// Rain by latitude, relative: ~1.9 at the equator, ~0.3 in the subtropics
// (25°), ~1.15 at 50°, ~0.25 at the poles.
fn latitude_factor(lat: f32) -> f32 {
    let a = abs(lat);
    let f = 0.25 + 1.6 * exp(-(a / 12.0) * (a / 12.0)) + 0.9 * exp(-((a - 50.0) / 14.0) * ((a - 50.0) / 14.0));
    return mix(1.0, f, params.climate_bands);
}

@compute @workgroup_size(8, 8, 1)
fn wind_init(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let i = texel_of(id);
    let f = topo_frame(id.z, texel_st(xy));
    var w: vec3f;
    var factor = 1.0;
    if (topo_is_sphere) {
        let p = normalize(f.p);
        let lat = degrees(asin(clamp(p.z, -1.0, 1.0)));
        var east = cross(vec3f(0.0, 0.0, 1.0), p);
        if (length(east) < 1e-4) {
            east = cross(vec3f(1.0, 0.0, 0.0), p);
        }
        east = normalize(east);
        let north = cross(p, east);
        let u = zonal(lat);
        w = u * east + 0.4 * u * sign(lat) * north;
        factor = latitude_factor(lat);
    } else {
        w = cos(params.wind_angle) * vec3f(1.0, 0.0, 0.0) + sin(params.wind_angle) * vec3f(0.0, 1.0, 0.0);
    }
    // Upwind: the neighbour whose direction (in the world, so tile skew
    // and orientation do not matter) is closest to upwind, and the better
    // of the two beside it, weighted by angle. Calm air (where the wind
    // bands meet) is marked with weight −1: it arrives from all around.
    let speed = length(w - dot(w, f.p) * f.p / dot(f.p, f.p));
    if (speed < 0.15) {
        wind[i] = vec4u(i, i, bitcast<u32>(-1.0), bitcast<u32>(factor));
        return;
    }
    let upwind = -normalize(w);
    var cosines: array<f32, 8>;
    var best = 0u;
    for (var k = 0u; k < 8u; k++) {
        let q = topo_forward(id.z, texel_st(xy + offsets[k]));
        cosines[k] = dot(normalize(topo_delta(f.p, q)), upwind);
        if (cosines[k] > cosines[best]) {
            best = k;
        }
    }
    let left = (best + 7u) % 8u;
    let right = (best + 1u) % 8u;
    let other = select(right, left, cosines[left] > cosines[right]);
    let a1 = acos(clamp(cosines[best], -1.0, 1.0));
    let a2 = acos(clamp(cosines[other], -1.0, 1.0));
    let wa = select(a2 / (a1 + a2), 1.0, a1 + a2 < 1e-6);
    wind[i] = vec4u(neighbour(id.z, xy, offsets[best]), neighbour(id.z, xy, offsets[other]), bitcast<u32>(wa), bitcast<u32>(factor));
}

@compute @workgroup_size(8, 8, 1)
fn moisture(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let i = texel_of(id);
    let h = height[i];
    if (is_sea(h)) {
        moisture_dst[i] = vec2f(1.0, 0.0);
        rain[i] = 0.0;
        return;
    }
    let up = wind[i];
    let wa = bitcast<f32>(up.z);
    // Air arrives mostly from upwind, and a share `eddy` from all around
    // (weather systems and shifting winds): moisture also reaches round
    // ranges and in from other coasts.
    let xy = vec2i(id.xy);
    var around = vec2f(0.0);
    for (var d = 0; d < 8; d++) {
        around += moisture_src[neighbour(id.z, xy, offsets[d])];
    }
    let eddy = select(params.eddy, 1.0, wa < 0.0);
    let air = mix(wa * moisture_src[up.x] + (1.0 - wa) * moisture_src[up.y], around / 8.0, eddy);
    // Air sinking from aloft (where the winds diverge: the subtropical
    // highs and the poles) and the moisture of the free troposphere keep a
    // floor under it: far deserts get a little rain, not none.
    let m_in = max(air.x, params.background_moisture);
    let h_up = select(wa * max(height[up.x], 0.0) + (1.0 - wa) * max(height[up.y], 0.0), max(h, 0.0), wa < 0.0);
    // The lift level relaxes towards the ground as the air moves on.
    let ground = max(h, 0.0);
    let level = select(air.y, ground + (air.y - ground) * (1.0 - params.lift_relax), air.y > ground);
    // Share of the moisture that falls here: the flat-land share, less in
    // descending air, plus what lifting above the level condenses.
    let base = params.rain_base * exp(min(h - h_up, 0.0) / params.vapour_m);
    let lift = 1.0 - exp(-max(ground - level, 0.0) / params.vapour_m);
    let r = 1.0 - (1.0 - base) * (1.0 - lift);
    moisture_dst[i] = vec2f(m_in * (1.0 - r), max(level, ground));
    // Runoff is capped so discharge stays within its fixed point range.
    rain[i] = min(m_in * r / params.rain_base * bitcast<f32>(up.w), 8.0);
}

// After the moisture passes: the land total, so runoff can be normalised.
// `total` must be cleared.
@compute @workgroup_size(8, 8, 1)
fn rain_total(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let i = texel_of(id);
    if (is_sea(height[i])) {
        return;
    }
    atomicAdd(&total[0], u32(rain[i] * rain_total_scale));
    atomicAdd(&total[1], 1u);
}

// Runoff from rain by the Budyko relation (Fu's form): where potential
// evaporation (PET) is small against rain, most rain runs off; where it is
// large, nearly all of it evaporates. With φ = PET / P,
//   runoff / P = (1 + φ^w)^(1/w) − φ.
// So deserts yield almost no runoff and wet regions most of their rain:
// Earth's runoff is far more uneven than its rain. Rain is taken relative
// to the land mean; PET is `pet_ratio` at the equator, falling with
// temperature towards the poles (the torus: a mid-latitude 0.6 of it).
// Needs `rain_total` first; adds the land total of runoff.
fn potential_evaporation(tile: u32, xy: vec2i) -> f32 {
    if (!topo_is_sphere) {
        return params.pet_ratio * 0.6;
    }
    let p = normalize(topo_frame(tile, texel_st(xy)).p);
    let c = 1.0 - p.z * p.z; // cos² latitude
    return params.pet_ratio * (0.15 + 0.85 * c);
}

@compute @workgroup_size(8, 8, 1)
fn runoff_pass(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let i = texel_of(id);
    let pet = potential_evaporation(id.z, vec2i(id.xy));
    if (is_sea(height[i])) {
        runoff_out[i] = vec2f(0.0, pet);
        return;
    }
    let sum = atomicLoad(&total[0]);
    let count = atomicLoad(&total[1]);
    let mean = select(1.0, f32(sum) / rain_total_scale / f32(count), count > 0u && sum > 0u);
    let p = rain[i] / mean;
    var q = 0.0;
    if (p > 1e-4) {
        let phi = pet / p;
        let w = params.budyko_w;
        q = p * max(pow(1.0 + pow(phi, w), 1.0 / w) - phi, 0.0);
    }
    q = min(q, 8.0);
    runoff_out[i] = vec2f(q, pet);
    atomicAdd(&total[2], u32(q * rain_total_scale));
}
