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
    // Sea floor deepens as it cools: ~2.6 km at the ridge, −0.345 km·√age
    // (Parsons & Sclater), flattening out after ~120 Myr. Thickened oceanic
    // crust (volcanic arcs, plateaus) rises isostatically.
    let depth = 2600.0 + 345.0 * sqrt(clamp(crust.y, 0.0, 120.0));
    return -depth + (crust.z - oceanic_ref_km) * 1000.0 * isostasy;
}

// The surface: the crust's isostatic elevation plus the terrain offset it carries.
fn surface_elevation(crust: vec4f) -> f32 {
    return crust_elevation(crust) + crust.w;
}

// Black (low) to white (high). Full relief maps [−range, +range] to [0, 1];
// land only maps the sea to black and [0, range] to [0, 1].
fn relief_grey(h: f32, range_m: f32, land_only: bool) -> f32 {
    if (land_only) {
        if (h <= sea_level_m) {
            return 0.0;
        }
        return clamp(h / range_m, 0.0, 1.0);
    }
    return clamp(0.5 + 0.5 * h / range_m, 0.0, 1.0);
}
