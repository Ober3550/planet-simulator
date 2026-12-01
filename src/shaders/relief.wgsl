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
    let age = max(crust.y, 0.0);
    var depth = 2600.0 + 365.0 * sqrt(age);
    if (age > 20.0) {
        depth = 5651.0 - 2473.0 * exp(-0.0278 * age);
    }
    return -depth + (crust.z - oceanic_ref_km) * 1000.0 * isostasy;
}

// The surface: the crust's isostatic elevation plus the terrain offset it carries.
fn surface_elevation(crust: vec4f) -> f32 {
    return crust_elevation(crust) + crust.w;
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
