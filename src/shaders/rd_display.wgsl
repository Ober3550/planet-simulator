// Maps the float32 simulation state to an 8-bit colour texture for the UI.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(src);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let b = textureLoad(src, vec2<i32>(id.xy), 0).y;
    let ocean = vec3(0.04, 0.10, 0.24);
    let shore = vec3(0.85, 0.78, 0.50);
    let peak = vec3(0.95, 0.95, 0.92);
    let t = smoothstep(0.08, 0.30, b);
    let colour = mix(mix(ocean, shore, t), peak, smoothstep(0.30, 0.45, b));
    textureStore(dst, vec2<i32>(id.xy), vec4(colour, 1.0));
}
