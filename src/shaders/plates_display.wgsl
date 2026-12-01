// Colours the plate state into the display buffer that the globe and net views
// draw. Runs over every texel including halos: a halo texel is mapped to the
// interior texel that owns its point on the sphere, so the views can filter
// across seams.

@group(0) @binding(3) var<storage, read> cur_plate: array<u32>;
@group(0) @binding(4) var<storage, read> cur_crust: array<vec4f>;
@group(0) @binding(5) var<storage, read> boundary: array<u32>;
@group(0) @binding(6) var<storage, read_write> display: array<u32>;
@group(0) @binding(7) var<storage, read> cdf: array<f32>; // equalised grey scale (height_cdf.wgsl)
@group(0) @binding(8) var<storage, read> cur_sediment: array<f32>;

// Plate speed in cm/yr (1 km/Myr = 1 mm/yr).
fn speed_cm_per_yr(v: vec3f) -> f32 {
    return length(v) * params.km_per_unit / 10.0;
}

// Piecewise-linear ramp through four colours, t in [0, 1].
fn ramp4(t: f32, a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> vec3f {
    let x = clamp(t, 0.0, 1.0) * 3.0;
    if (x < 1.0) {
        return mix(a, b, x);
    }
    if (x < 2.0) {
        return mix(b, c, x - 1.0);
    }
    return mix(c, d, x - 2.0);
}

fn segment_distance(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let ab = b - a;
    let h = clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0);
    return length(p - a - ab * h);
}

// Coverage (0..1) of the velocity arrow drawn in this texel's arrow cell. Arrows
// are laid out on a grid in tile space but drawn in the local tangent plane, so
// they look the same on every tile.
fn arrow_mask(tile: u32, st: vec2f, q: vec3f) -> f32 {
    let centre_st = (floor(st * topo_arrow_cells) + 0.5) / topo_arrow_cells;
    let centre = topo_forward(tile, centre_st);
    let k = cur_plate[nearest_index(TileCoord(tile, centre_st))];
    if (k == no_plate) {
        return 0.0;
    }
    let v = plate_velocity(k, centre);
    let speed = length(v);
    if (speed < 1e-9) {
        return 0.0;
    }
    let u = v / speed;
    let w = cross(topo_normal(centre), u);
    let d = topo_delta(centre, q);
    let local = vec2f(dot(d, u), dot(d, w));

    let cell = topo_tile_extent() / topo_arrow_cells;
    let half_len = 0.4 * cell * clamp(speed_cm_per_yr(v) / 8.0, 0.3, 1.0);
    let tip = vec2f(half_len, 0.0);
    let head = 0.45 * half_len;
    var dist = segment_distance(local, vec2f(-half_len, 0.0), tip);
    dist = min(dist, segment_distance(local, tip, tip + vec2f(-head, 0.6 * head)));
    dist = min(dist, segment_distance(local, tip, tip + vec2f(-head, -0.6 * head)));
    let width = 0.035 * cell;
    return 1.0 - smoothstep(0.5 * width, width, dist);
}

fn layer_colour(k: u32, crust: vec4f, sediment: f32, p: vec3f) -> vec3f {
    let continental = crust.x > 0.5;
    if (params.layer == 4u) { // height: black (low) to white (high)
        let z = surface_elevation(crust, sediment);
        let hc = hist_coord(z);
        let b = u32(hc.x);
        let equalised = mix(cdf[b], cdf[b + 1u], hc.y);
        let mode = (params.flags >> 3u) & 3u;
        return vec3f(relief_grey(z, params.grey_range, params.grey_knee, mode, (params.flags & 4u) != 0u, equalised));
    }
    if (k == no_plate && (params.layer == 0u || params.layer == 3u)) {
        return vec3f(0.16, 0.16, 0.20); // open rift: new crust not yet on a plate
    }
    switch params.layer {
        case 1u: { // crust type
            if (continental) {
                return vec3f(0.62, 0.55, 0.38);
            }
            return mix(vec3f(0.12, 0.34, 0.60), vec3f(0.03, 0.08, 0.22), clamp(crust.y / 200.0, 0.0, 1.0));
        }
        case 2u: { // sea-floor age, 0–200 Myr
            if (continental) {
                return vec3f(0.45);
            }
            return ramp4(crust.y / 200.0, vec3f(0.85, 0.15, 0.10), vec3f(0.95, 0.80, 0.20), vec3f(0.25, 0.70, 0.40), vec3f(0.15, 0.25, 0.65));
        }
        case 3u: { // plate speed, 0–10 cm/yr
            let t = speed_cm_per_yr(plate_velocity(k, p)) / 10.0;
            return ramp4(t, vec3f(0.05, 0.03, 0.15), vec3f(0.45, 0.10, 0.50), vec3f(0.95, 0.40, 0.20), vec3f(0.99, 0.95, 0.55));
        }
        default: { // plates
            let base = plates[k].colour.rgb;
            if (continental) {
                return mix(base, vec3f(0.95, 0.92, 0.85), 0.45);
            }
            return base * 0.55;
        }
    }
}

fn boundary_colour(b: u32) -> vec3f {
    switch b {
        case 1u: { return vec3f(0.20, 0.90, 1.00); } // divergent
        case 2u: { return vec3f(1.00, 0.20, 0.15); } // convergent
        default: { return vec3f(1.00, 0.88, 0.20); } // transform
    }
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = grid_n();
    let h = grid_halo();
    let xy = vec2i(id.xy) - vec2i(h);
    if (xy.x >= n + h || xy.y >= n + h) {
        return;
    }

    // Owning interior texel and the sphere point of this (possibly halo) texel.
    var tile = id.z;
    var st = texel_st(xy);
    let q = topo_forward(id.z, st);
    var src = 0u;
    if (all(xy >= vec2i(0)) && all(xy < vec2i(n))) {
        src = field_index(tile, xy);
    } else {
        let tc = topo_inverse(q);
        tile = tc.tile;
        st = tc.st;
        src = nearest_index(tc);
    }

    let k = cur_plate[src];
    var colour = layer_colour(k, cur_crust[src], cur_sediment[src], q);
    let b = boundary[src];
    if ((params.flags & 1u) != 0u && b != boundary_none) {
        colour = boundary_colour(b);
    }
    if ((params.flags & 2u) != 0u) {
        colour = mix(colour, vec3f(1.0), 0.9 * arrow_mask(tile, st, q));
    }
    display[field_index(id.z, xy)] = pack4x8unorm(vec4f(colour, 1.0));
}
