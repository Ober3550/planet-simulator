// One pass of a dilated ("à trous") 3×3 binomial blur of the step's load
// change: taps `stride` texels apart. A pass adds a variance of stride² / 2
// texels² per axis; doubling the stride each pass reaches a Gaussian of
// sigma r texels in about log4(3r²) passes (see Terrain.flexurePlan). This
// stands in for the lithosphere's flexural response: a load narrower than the
// flexural wavelength is held up by the plate's stiffness, a broader one is
// compensated by the crust floating up or sinking (terrain_isostasy.wgsl).

@group(0) @binding(2) var<storage, read> src: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@group(0) @binding(4) var<uniform> stride: vec4i;

const weights = array<f32, 8>(2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0); // matches `offsets`

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let n = topo.grid.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let xy = vec2i(id.xy);
    let i = field_index(id.z, xy);
    var sum = 4.0 * src[i];
    for (var d = 0; d < 8; d++) {
        sum += weights[d] * src[neighbour(id.z, xy, offsets[d] * stride.x)];
    }
    dst[i] = sum / 16.0;
}
