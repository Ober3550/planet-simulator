// Elevation and heightmap colouring shared by the tectonic and terrain kernels.
// No bindings. Heights are metres above sea level.

const sea_level_m = 0.0;
const continental_ref_km = 35.0; // continental crust thickness that sits at +500 m
const oceanic_ref_km = 7.0;
// Airy isostasy: 1 km of extra crust raises the surface by 1 − ρc/ρm ≈ 0.15 km
// (ρc = 2.8, ρm = 3.3 g/cm³).
const isostasy = 0.15;

// Crust attributes: x continental (0/1), y age (Myr), z thickness (km),
// w terrain offset (m): erosion and fine relief, carried with the plate.
fn crust_elevation(crust: vec4f) -> f32 {
    if (crust.x > 0.5) {
        return 500.0 + (crust.z - continental_ref_km) * 1000.0 * isostasy;
    }
    // Sea floor deepens as it cools (GDH1, Stein & Stein 1992): 2.6 km at
    // the ridge, + 0.365 km·√age to 20 Myr, then levelling off towards
    // 5.65 km. Thickened oceanic crust (volcanic arcs, plateaus) rises
    // isostatically.
    return -basement_depth(crust.y) + (crust.z - oceanic_ref_km) * 1000.0 * isostasy;
}

// GDH1 depth (m) of sediment-free sea floor of the given age (Myr).
fn basement_depth(age_myr: f32) -> f32 {
    let age = max(age_myr, 0.0);
    if (age > 20.0) {
        return 5651.0 - 2473.0 * exp(-0.0278 * age);
    }
    return 2600.0 + 365.0 * sqrt(age);
}

// ── Sediment ─────────────────────────────────────────────────────────────────
// Sediment thickness (m) is a field of its own, carried with the plates
// (Plates: key_sediment, cur_sediment). For now its only source is pelagic
// settling on oceanic crust: carbonate ooze at ~10 m/Myr where the sea floor is
// above the carbonate compensation depth (CCD, ~4.5 km; below it carbonate
// dissolves), red clay at ~1 m/Myr below it. Old abyssal floor so collects a
// few hundred metres, as on Earth. River (E2) and coastal (E2b) sediment will
// feed the same field.
const ccd_m = 4500.0;
const carbonate_m_per_myr = 10.0;
const clay_m_per_myr = 1.0;
// Sediment (ρ ≈ 2.0) replacing water over mantle (ρ 3.3) raises the surface by
// (ρm − ρs) / (ρm − ρw) ≈ 0.55 of its thickness once isostasy settles.
const sediment_uplift = 0.55;

fn pelagic_rate(depth_m: f32) -> f32 {
    return mix(carbonate_m_per_myr, clay_m_per_myr, smoothstep(ccd_m - 250.0, ccd_m + 250.0, depth_m));
}

// Pelagic sediment (m) collected by sea floor of the given age: the rate
// integrated along the floor's subsidence (midpoint rule, 16 steps).
fn pelagic_sediment(age_myr: f32) -> f32 {
    let age = max(age_myr, 0.0);
    let da = age / 16.0;
    var s = 0.0;
    for (var j = 0; j < 16; j++) {
        let a = (f32(j) + 0.5) * da;
        s += pelagic_rate(basement_depth(a) - sediment_uplift * s) * da;
    }
    return s;
}

// The surface: the crust's isostatic elevation, the terrain offset it
// carries, and the sediment on it.
fn surface_elevation(crust: vec4f, sediment_m: f32) -> f32 {
    return crust_elevation(crust) + crust.w + sediment_uplift * sediment_m;
}

// ── Heightmap grey scales ────────────────────────────────────────────────────
// Black (low) to white (high), sea level at mid-grey (or, land only, the sea
// black and the land spread over the whole ramp). Three mappings:
//   linear     [−range, +range] → [0, 1]
//   stretched  asinh: linear within ~knee of sea level, logarithmic beyond,
//              so low plains and shelves get most of the grey levels; the sea
//              stretches down to relief_deep_m
//   equalised  each height's rank (histogram equalisation), sea and land
//              separately so sea level stays mid-grey; from a CDF over
//              hist_bins bins (height_cdf.wgsl)
const grey_linear = 0u;
const grey_stretched = 1u;
const grey_equalised = 2u;
const relief_deep_m = 10000.0;

const hist_bins = 2048u;
const hist_min_m = -10240.0;
const hist_bin_m = 10.0; // so sea level is the edge between bins 1023 and 1024
const hist_sea_bins = 1024u;

fn hist_bin(h: f32) -> u32 {
    return u32(clamp((h - hist_min_m) / hist_bin_m, 0.0, f32(hist_bins) - 0.5));
}

// Bin edge position (integer part: bin, fraction: within it) for CDF lookups.
fn hist_coord(h: f32) -> vec2f {
    let x = clamp((h - hist_min_m) / hist_bin_m, 0.0, f32(hist_bins) - 1e-3);
    return vec2f(floor(x), fract(x));
}

// `equalised` is the CDF at h (only used by the equalised mapping).
fn relief_grey(h: f32, range_m: f32, knee_m: f32, mode: u32, land_only: bool, equalised: f32) -> f32 {
    var g = 0.0; // −1 (deepest) … 0 (sea level) … +1 (highest)
    switch mode {
        case 1u: { // stretched
            if (h > sea_level_m) {
                g = asinh(h / knee_m) / asinh(range_m / knee_m);
            } else {
                g = -asinh(-h / knee_m) / asinh(relief_deep_m / knee_m);
            }
        }
        case 2u: {
            g = 2.0 * equalised - 1.0;
        }
        default: {
            g = h / range_m;
        }
    }
    if (land_only) {
        return select(clamp(g, 0.0, 1.0), 0.0, h <= sea_level_m);
    }
    return clamp(0.5 + 0.5 * g, 0.0, 1.0);
}
