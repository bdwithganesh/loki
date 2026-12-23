// Raw GGML Q8_0 matrix products for mimo2, four rows per workgroup.
//
// Activation fetches limit a kernel that computes one row per workgroup, so one
// 32-value activation segment is loaded as eight vec4s and applied to four rows.
// The same entry point serves decode (n_tokens = 0) and prefill chunks: tokens
// run one after the other, which makes both paths bit-identical.
//
// The Rust side prepends `quant_segments.wgsl`, instantiates LANES (the
// workgroup size) and only selects this
// kernel when rows are a multiple of 4 and columns a multiple of 64; activation
// offsets are multiples of 4 by construction of the scratch layouts.

struct GemvParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    res_off: u32,
    row_start: u32,
    n_tokens: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> B0: array<u32>;
@group(0) @binding(2) var<uniform> p: GemvParams;

var<workgroup> red: array<vec4<f32>, LANES>;

@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let group = wg.x + wg.y * 65535u;
    if (group * 4u >= p.rows) {
        return;
    }
    let segs = p.cols >> 5u;
    let rb = (vec4<u32>(p.row_start + group * 4u) + vec4<u32>(0u, 1u, 2u, 3u))
        * row_words_q8_0(p.cols);
    for (var t: u32 = 0u; t < max(p.n_tokens, 1u); t = t + 1u) {
        let xb = (p.in_off + t * p.cols) >> 2u;
        var sum = vec4<f32>(0.0);
        for (var s: u32 = lane; s < segs; s = s + LANESu) {
            let at = xb + s * 8u;
            for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                xs[k] = act[at + k];
            }
            xsum_lo = dot(xs[0] + xs[1] + xs[2] + xs[3], vec4<f32>(1.0));
            xsum_hi = dot(xs[4] + xs[5] + xs[6] + xs[7], vec4<f32>(1.0));
            sum = sum + vec4<f32>(
                dot32_q8_0(rb.x, s), dot32_q8_0(rb.y, s),
                dot32_q8_0(rb.z, s), dot32_q8_0(rb.w, s));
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
            var out = red[0];
            let at = (t * p.rows) / 4u + group;
            if (p.res_off != 0xffffffffu) {
                out = out + act[(p.res_off >> 2u) + at];
            }
            act[(p.out_off >> 2u) + at] = out;
        }
        workgroupBarrier();
    }
}
