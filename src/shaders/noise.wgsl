// Seeded gradient noise and fBm. With `period` > 0 the lattice wraps in x and y
// every `period` cells, so the noise tiles seamlessly (used on the flat torus).

fn hash_u32(x: u32) -> u32 {
    // PCG output permutation
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

fn hash3(i: vec3i, seed: u32) -> u32 {
    return hash_u32(bitcast<u32>(i.x) ^ hash_u32(bitcast<u32>(i.y) ^ hash_u32(bitcast<u32>(i.z) ^ hash_u32(seed))));
}

fn lattice_gradient(i: vec3i, seed: u32) -> vec3f {
    let h = hash3(i, seed);
    return vec3f(f32(h & 1023u), f32((h >> 10u) & 1023u), f32((h >> 20u) & 1023u)) / 511.5 - 1.0;
}

fn wrap_lattice(i: vec3i, period: i32) -> vec3i {
    if (period <= 0) {
        return i;
    }
    return vec3i(((i.x % period) + period) % period, ((i.y % period) + period) % period, i.z);
}

// 3D gradient noise, roughly in [-1, 1].
fn gradient_noise(x: vec3f, seed: u32, period: i32) -> f32 {
    let i = vec3i(floor(x));
    let f = x - floor(x);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var corners: array<f32, 8>;
    for (var c = 0; c < 8; c++) {
        let o = vec3i(c & 1, (c >> 1) & 1, (c >> 2) & 1);
        corners[c] = dot(lattice_gradient(wrap_lattice(i + o, period), seed), f - vec3f(o));
    }
    let x00 = mix(corners[0], corners[1], u.x);
    let x10 = mix(corners[2], corners[3], u.x);
    let x01 = mix(corners[4], corners[5], u.x);
    let x11 = mix(corners[6], corners[7], u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// Five octaves. Each octave doubles the frequency (and the period), so periodic
// noise stays periodic.
fn fbm(x: vec3f, seed: u32, period: i32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = x;
    var per = period;
    for (var o = 0u; o < 5u; o++) {
        sum += amp * gradient_noise(q, seed + o * 1013u, per);
        q = q * 2.0 + vec3f(1.7, 9.2, 4.1);
        per *= 2;
        amp *= 0.5;
    }
    return sum;
}
