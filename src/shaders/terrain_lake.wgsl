// Lake water balance (plan-erosion.md, E6). The filled water surface
// (terrain_fill.wgsl) is every depression full to its spill point, which is
// where water is routed. A real lake stands lower unless its inflow can
// supply the evaporation from its surface: its level settles where
//   evaporation × wet area = inflow,
// never above the spill point. If that level is below the spill point the
// basin is closed (endorheic) and passes nothing downstream. Lakes respond
// in years to millennia, far faster than an erosion step, so each lake is
// kept at that balance rather than tracking its volume.
//
// Per step:
//   label_init, label_step  label connected filled texels (water above the
//            bed) with the smallest texel index in their lake: min-label
//            propagation with pointer jumping, ping-pong
//   stats    per lake (atomics, at the label's slot): lowest bed, spill
//            level (lowest water surface), texel count, and inflow: the
//            runoff on the lake's own texels plus every share of discharge
//            sent into it from outside (as terrain_accumulate.wgsl shares
//            it, after any upstream lake's evaporation), from the previous
//            step's discharge
//   wet      per lake: texels below the current level
//   finalize at each lake's root texel: move the level towards the balance
//            area; store the share of the inflow evaporated, which the
//            accumulation removes where water leaves the lake
//   surface  per texel: the lake surface where wet, else `no_lake`
//
// The level is kept as a fraction φ of the way from the lowest bed to the
// spill point; each step multiplies it by √(target area / wet area), within
// ×0.5..×2, so it converges over a few steps and follows the terrain.

@group(0) @binding(2) var<storage, read> height: array<f32>;
@group(0) @binding(3) var<storage, read> water: array<f32>;
@group(0) @binding(4) var<storage, read> flow: array<u32>;
@group(0) @binding(5) var<storage, read> receiver: array<u32>;
@group(0) @binding(6) var<storage, read> label_src: array<u32>;
@group(0) @binding(7) var<storage, read_write> label: array<u32>;
// 5 per texel, used at lake roots: ~bits(lowest bed), ~bits(spill level),
// inflow, wet texels, texels. Cleared before `stats`; minima are kept as
// maxima of the inverted bits (heights on land are positive).
@group(0) @binding(8) var<storage, read_write> stats: array<atomic<u32>>;
// Per texel, used at lake roots: φ, level (m), share of inflow evaporated,
// 1 once set.
@group(0) @binding(9) var<storage, read_write> state: array<vec4f>;
// (inflow_pass reads `state` of the previous step: labels are the lowest
// texel of each lake, so they are stable while the lake is.)
@group(0) @binding(10) var<storage, read_write> surface: array<f32>;
// Runoff and potential evaporation per texel (terrain_rain.wgsl).
@group(0) @binding(11) var<storage, read> runoff_field: array<vec2f>;
@group(0) @binding(12) var<storage, read> rain_total: array<u32>;

const no_label = 0xffffffffu;

fn in_lake(i: u32) -> bool {
    let h = height[i];
    let w = water[i];
    return !is_sea(h) && w < unknown_water && w > h + 0.01;
}

fn texel(id: vec3u) -> u32 {
    return field_index(id.z, vec2i(id.xy));
}

fn inside(id: vec3u) -> bool {
    return id.x < topo.grid.x && id.y < topo.grid.x;
}

@compute @workgroup_size(8, 8, 1)
fn label_init(@builtin(global_invocation_id) id: vec3u) {
    if (!inside(id)) {
        return;
    }
    let i = texel(id);
    label[i] = select(no_label, i, in_lake(i));
}

@compute @workgroup_size(8, 8, 1)
fn label_step(@builtin(global_invocation_id) id: vec3u) {
    if (!inside(id)) {
        return;
    }
    let i = texel(id);
    var m = label_src[i];
    if (m != no_label) {
        let xy = vec2i(id.xy);
        for (var d = 0; d < 8; d++) {
            m = min(m, label_src[neighbour(id.z, xy, offsets[d])]);
        }
        // Pointer jumping: a label is a texel of the same lake, so its label
        // is at least as small.
        m = min(m, label_src[m]);
        m = min(m, label_src[label_src[m]]);
    }
    label[i] = m;
}

@compute @workgroup_size(8, 8, 1)
fn stats_pass(@builtin(global_invocation_id) id: vec3u) {
    if (!inside(id)) {
        return;
    }
    let i = texel(id);
    let l = label[i];
    if (l == no_label) {
        return;
    }
    atomicMax(&stats[5u * l], ~bitcast<u32>(max(height[i], 0.0)));
    atomicMax(&stats[5u * l + 1u], ~bitcast<u32>(max(water[i], 0.0)));
    atomicAdd(&stats[5u * l + 4u], 1u);
}

// Adds what texel i sends into a lake other than its own to that lake's
// inflow, sharing as terrain_accumulate.wgsl does.
@compute @workgroup_size(8, 8, 1)
fn inflow_pass(@builtin(global_invocation_id) id: vec3u) {
    if (!inside(id)) {
        return;
    }
    let i = texel(id);
    let l = label[i];
    if (l != no_label) {
        atomicAdd(&stats[5u * l + 2u], u32(runoff(runoff_field[i].x, rain_total[2], rain_total[1])));
    }
    if (is_sea(height[i])) {
        return;
    }
    let packed = receiver[i];
    let r = packed & receiver_mask;
    if (r == no_receiver) {
        return;
    }
    let xy = vec2i(id.xy);
    var q = flow[i];
    if (l != no_label && label[neighbour(id.z, xy, offsets[r])] != l) {
        q -= min(q, u32(round(f32(q) * state[l].z)));
    }
    var total = 0u;
    for (var d = 0u; d < 8u; d++) {
        total += (packed >> (8u + 3u * d)) & 7u;
    }
    var given = 0u;
    for (var d = 0u; d < 8u; d++) {
        let wt = (packed >> (8u + 3u * d)) & 7u;
        if (wt > 0u && d != r) {
            let share = q * wt / total;
            given += share;
            let ld = label[neighbour(id.z, xy, offsets[d])];
            if (ld != no_label && ld != l) {
                atomicAdd(&stats[5u * ld + 2u], share);
            }
        }
    }
    let ld = label[neighbour(id.z, xy, offsets[r])];
    if (ld != no_label && ld != l) {
        atomicAdd(&stats[5u * ld + 2u], q - given);
    }
}

fn lowest_bed(l: u32) -> f32 {
    return bitcast<f32>(~atomicLoad(&stats[5u * l]));
}

fn spill_level(l: u32) -> f32 {
    return bitcast<f32>(~atomicLoad(&stats[5u * l + 1u]));
}

fn phi_of(l: u32) -> f32 {
    let s = state[l];
    return select(1.0, s.x, s.w > 0.5);
}

@compute @workgroup_size(8, 8, 1)
fn wet_pass(@builtin(global_invocation_id) id: vec3u) {
    if (!inside(id)) {
        return;
    }
    let i = texel(id);
    let l = label[i];
    if (l == no_label) {
        return;
    }
    let bed = lowest_bed(l);
    let level = bed + phi_of(l) * (spill_level(l) - bed);
    if (height[i] < level) {
        atomicAdd(&stats[5u * l + 3u], 1u);
    }
}

@compute @workgroup_size(8, 8, 1)
fn finalize(@builtin(global_invocation_id) id: vec3u) {
    if (!inside(id)) {
        return;
    }
    let i = texel(id);
    if (label[i] != i) {
        // Not a lake root: a lake that later takes this slot starts full.
        state[i] = vec4f(1.0, 0.0, 0.0, 0.0);
        return;
    }
    let inflow = f32(atomicLoad(&stats[5u * i + 2u]));
    let wet = f32(atomicLoad(&stats[5u * i + 3u]));
    let count = f32(atomicLoad(&stats[5u * i + 4u]));
    // Evaporation per wet texel, in flow units, at the potential rate where
    // the lake's root texel lies (it varies only with latitude).
    let per_texel = lake_evaporation(runoff_field[i].y, rain_total[2], rain_total[1]);
    var phi = phi_of(i);
    if (per_texel <= 0.0 || inflow >= per_texel * count) {
        phi = 1.0;
    } else {
        // Texels between the spill level and the filled surface (its slight
        // gradient) never wet, so a lake that can supply its full area
        // reaches φ = 1 through the update as well.
        let target_area = inflow / per_texel;
        phi = clamp(phi * clamp(sqrt(target_area / max(wet, 0.5)), 0.5, 2.0), 0.001, 1.0);
    }
    let bed = lowest_bed(i);
    let level = bed + phi * (spill_level(i) - bed);
    var evaporated = 0.0;
    if (inflow > 0.0) {
        evaporated = clamp(per_texel * wet / inflow, 0.0, 1.0);
    }
    state[i] = vec4f(phi, level, evaporated, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn surface_pass(@builtin(global_invocation_id) id: vec3u) {
    if (!inside(id)) {
        return;
    }
    let i = texel(id);
    let l = label[i];
    var s = no_lake;
    if (l != no_label) {
        let level = state[l].y;
        if (height[i] < level) {
            s = level;
        }
    }
    surface[i] = s;
}
