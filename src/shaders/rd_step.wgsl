// Placeholder iterative kernel: one Gray-Scott reaction-diffusion step.
// Reads state from `src`, writes the next state to `dst` (ping-pong).
// The grid wraps at the edges (torus), like the planned flat-world topology.

struct Params {
    feed: f32,
    kill: f32,
    diff_a: f32,
    diff_b: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn ab(p: vec2<i32>, size: vec2<i32>) -> vec2<f32> {
    return textureLoad(src, (p + size) % size, 0).xy;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(src));
    let p = vec2<i32>(id.xy);
    if (p.x >= size.x || p.y >= size.y) {
        return;
    }

    let here = ab(p, size);
    let edges = ab(p + vec2(1, 0), size) + ab(p - vec2(1, 0), size) + ab(p + vec2(0, 1), size) + ab(p - vec2(0, 1), size);
    let corners = ab(p + vec2(1, 1), size) + ab(p + vec2(-1, 1), size) + ab(p + vec2(1, -1), size) + ab(p + vec2(-1, -1), size);
    let laplacian = 0.2 * edges + 0.05 * corners - here;

    let reaction = here.x * here.y * here.y;
    let a = here.x + params.diff_a * laplacian.x - reaction + params.feed * (1.0 - here.x);
    let b = here.y + params.diff_b * laplacian.y + reaction - (params.kill + params.feed) * here.y;

    textureStore(dst, p, vec4(clamp(a, 0.0, 1.0), clamp(b, 0.0, 1.0), 0.0, 1.0));
}
