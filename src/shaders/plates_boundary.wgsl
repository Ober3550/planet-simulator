// Finds plate boundaries and classifies them from the relative motion of the
// two plates. A texel is on a boundary if a texel `boundary_width` texels away
// (along ±s, ±t) belongs to another plate. The boundary normal points towards
// the other plate; the classification is in `classify` (plates_common.wgsl).
// Open rifts (unowned texels) and plate edges facing them are divergent.

@group(0) @binding(3) var<storage, read> cur_plate: array<u32>;
@group(0) @binding(4) var<storage, read_write> boundary: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let f = topo_frame(id.z, texel_st(xy));
    let out = field_index(id.z, xy);
    let k = cur_plate[out];
    if (k == no_plate) {
        boundary[out] = boundary_divergent; // an open rift
        return;
    }
    let h = params.boundary_width / f32(n);
    var touches_rift = false;

    var normal = vec3f(0.0);
    var other = no_plate;
    var first_dir = vec3f(0.0);
    let dirs = array<vec3f, 4>(f.e_s, -f.e_s, f.e_t, -f.e_t);
    for (var d = 0; d < 4; d++) {
        let q = topo_step(f.p, dirs[d] * h);
        let j = cur_plate[nearest_index(topo_inverse(q))];
        if (j == no_plate) {
            touches_rift = true;
        } else if (j != k) {
            normal += normalize(dirs[d]);
            if (other == no_plate) {
                other = j;
                first_dir = normalize(dirs[d]);
            }
        }
    }

    if (other == no_plate) {
        boundary[out] = select(boundary_none, boundary_divergent, touches_rift);
        return;
    }
    if (dot(normal, normal) < 1e-12) {
        normal = first_dir; // other plates on opposite sides: a thin sliver
    }
    let v_rel = plate_velocity(other, f.p) - plate_velocity(k, f.p);
    boundary[out] = classify(v_rel, normalize(normal), params.transform_ratio);
}
