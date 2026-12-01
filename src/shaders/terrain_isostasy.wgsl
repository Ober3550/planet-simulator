// The crust's response to the step's load change L (rock eroded, < 0, or
// deposited, > 0). With G(L) its flexural smoothing (terrain_flex.wgsl), the
// crust floats up or sinks by (1 − isostasy)·G(L): a broad load is compensated
// like Airy isostasy (the surface moves by isostasy·L), while a narrow valley
// is cut at nearly full depth and the regional unloading lifts the peaks
// beside it (Molnar & England 1990). The compensated part, G(L), is recorded
// as crust thickness change; terrain_fold.wgsl moves it into the crust.
// Also replaces the height with the eroded one (height_next).

@group(0) @binding(2) var<storage, read> height_next: array<f32>;
@group(0) @binding(3) var<storage, read> smoothed: array<f32>;
@group(0) @binding(4) var<storage, read_write> height: array<f32>;
@group(0) @binding(5) var<storage, read_write> delta: array<f32>;
@group(0) @binding(6) var<storage, read_write> delta_thick: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let i = field_index(id.z, vec2i(id.xy));
    let g = smoothed[i];
    let h = height_next[i] - (1.0 - isostasy) * g;
    delta[i] += h - height[i];
    delta_thick[i] += g;
    height[i] = h;
}
