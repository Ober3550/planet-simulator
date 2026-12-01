// Turns the height histogram into the CDF the equalised grey scale reads:
// cdf[b] is the grey (0..1) at the lower edge of bin b, with the sea ranked
// over [0, 0.5] and the land over [0.5, 1], so sea level stays mid-grey.
// One workgroup: each thread sums 8 bins, thread 0 scans the 256 partial sums.

@group(0) @binding(0) var<storage, read> hist: array<u32>;
@group(0) @binding(1) var<storage, read_write> cdf: array<f32>;

var<workgroup> partial: array<u32, 256>;
var<workgroup> total: u32;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_index) t: u32) {
    let per = hist_bins / 256u;
    var sum = 0u;
    for (var k = 0u; k < per; k++) {
        sum += hist[t * per + k];
    }
    partial[t] = sum;
    workgroupBarrier();
    if (t == 0u) {
        var run = 0u;
        for (var k = 0u; k < 256u; k++) {
            let v = partial[k];
            partial[k] = run;
            run += v;
        }
        total = run;
    }
    workgroupBarrier();
    let sea_count = partial[hist_sea_bins / per];
    let sea = f32(max(sea_count, 1u));
    let land = f32(max(total - sea_count, 1u));
    var run = partial[t];
    for (var k = 0u; k < per; k++) {
        let b = t * per + k;
        if (b <= hist_sea_bins) {
            cdf[b] = 0.5 * min(f32(run) / sea, 1.0);
        } else {
            cdf[b] = 0.5 + 0.5 * f32(run - sea_count) / land;
        }
        run += hist[b];
    }
    if (t == 255u) {
        cdf[hist_bins] = 1.0;
    }
}
