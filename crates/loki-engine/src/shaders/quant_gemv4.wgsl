// Dense quantized matrix-vector products, four rows per workgroup.
//
// Requirements: rows a multiple of 4, columns of 64 (or the block size, if
// larger), activation offsets of 4. One 32-value activation segment is loaded as
// eight vec4s and applied to four rows, because activation fetches limit a
// kernel that computes a single row.
//
// The Rust side (`quant_gemv4_source`) prepends `quant_segments.wgsl` and
// instantiates the LANES section per weight type and workgroup width. Backends
// bind the parameters, weights and activations at 0, 1 and 2. `z` counts tokens,
// whose inputs and outputs are `x_step` and `y_step` (multiples of 4) apart.

struct Gemv4Params {
    rows: u32,
    cols: u32,
    w_word_off: u32,
    x_off: u32,
    y_off: u32,
    x_step: u32,
    y_step: u32,
    first_token: u32,
};

@group(0) @binding(0) var<uniform> P: Gemv4Params;
@group(0) @binding(1) var<storage, read_write> B0: array<u32>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;

var<workgroup> red: array<vec4<f32>, 128>;

// ==== LANES kernels ====

@compute @workgroup_size(LANES)
fn gemv4_KIND_LANES(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let group = wg.x + wg.y * 65535u;
    if (group * 4u >= P.rows) {
        return;
    }
    let segs = P.cols >> 5u;
    let rows = vec4<u32>(group * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
    let rb = vec4<u32>(P.w_word_off) + rows * row_words_KIND(P.cols);
    let token = P.first_token + wg.z;
    let xb = (P.x_off + token * P.x_step) >> 2u;
    var sum = vec4<f32>(0.0);
    for (var s: u32 = lane; s < segs; s = s + LANESu) {
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            xs[k] = X[xb + s * 8u + k];
        }
        xsum_lo = dot(xs[0] + xs[1] + xs[2] + xs[3], vec4<f32>(1.0));
        xsum_hi = dot(xs[4] + xs[5] + xs[6] + xs[7], vec4<f32>(1.0));
        sum = sum + vec4<f32>(
            dot32_KIND(rb.x, s), dot32_KIND(rb.y, s),
            dot32_KIND(rb.z, s), dot32_KIND(rb.w, s));
    }
    red[lane] = sum;
    workgroupBarrier();
    for (var stride: u32 = LANESu >> 1u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        X[((P.y_off + token * P.y_step) >> 2u) + group] = red[0];
    }
}
