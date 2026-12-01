// Interpolated sampling of a scalar icosphere field. Append after icosphere.wgsl.
// The including shader must declare `field` (an array<f32> holding all tiles,
// with halos).

// Loads a texel, clamping into [lo, hi] (inclusive, in interior texel coordinates).
fn field_load(tile: u32, xy: vec2i, lo: i32, hi: i32) -> f32 {
    return field[field_index(tile, clamp(xy, vec2i(lo), vec2i(hi)))];
}

// Bilinear sample. With `use_halo` false it only reads interior texels, which is
// what the halo fill itself must do.
fn field_bilinear(tc: TileCoord, use_halo: bool) -> f32 {
    let n = grid_n();
    var lo = 0;
    var hi = n - 1;
    if (use_halo) {
        lo = -grid_halo();
        hi = n - 1 + grid_halo();
    }
    let x = tc.st * f32(n) - 0.5;
    let base = vec2i(floor(x));
    let f = x - floor(x);
    let a = field_load(tc.tile, base, lo, hi);
    let b = field_load(tc.tile, base + vec2i(1, 0), lo, hi);
    let c = field_load(tc.tile, base + vec2i(0, 1), lo, hi);
    let d = field_load(tc.tile, base + vec2i(1, 1), lo, hi);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn catmull_rom_weights(f: f32) -> vec4f {
    let f2 = f * f;
    let f3 = f2 * f;
    return vec4f(
        -0.5 * f3 + f2 - 0.5 * f,
        1.5 * f3 - 2.5 * f2 + 1.0,
        -1.5 * f3 + 2.0 * f2 + 0.5 * f,
        0.5 * f3 - 0.5 * f2,
    );
}

// Bicubic (Catmull-Rom) sample over a 4×4 footprint, clamped to the range of the
// central 2×2 texels so it cannot overshoot. Needs a halo of at least 2.
fn field_bicubic(tc: TileCoord) -> f32 {
    let n = grid_n();
    let lo = -grid_halo();
    let hi = n - 1 + grid_halo();
    let x = tc.st * f32(n) - 0.5;
    let base = vec2i(floor(x));
    let f = x - floor(x);
    let wx = catmull_rom_weights(f.x);
    let wy = catmull_rom_weights(f.y);
    var sum = 0.0;
    var vmin = 1e30;
    var vmax = -1e30;
    for (var j = 0; j < 4; j++) {
        var row = 0.0;
        for (var i = 0; i < 4; i++) {
            let v = field_load(tc.tile, base + vec2i(i - 1, j - 1), lo, hi);
            row += wx[i] * v;
            if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                vmin = min(vmin, v);
                vmax = max(vmax, v);
            }
        }
        sum += wy[j] * row;
    }
    return clamp(sum, vmin, vmax);
}
