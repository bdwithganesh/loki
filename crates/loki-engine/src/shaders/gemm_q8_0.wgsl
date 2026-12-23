// Product of a raw GGML Q8_0 matrix with the activations of many tokens, plus
// an optional residual.
//
// One token at a time, every token reads all the weights from video memory
// again, which is what limits it. Here a workgroup handles 64 rows and 16
// tokens at once: each weight is loaded once for 16 tokens, and the activations,
// staged in workgroup memory, are loaded once for all rows. Sums run in another
// order than in the kernels for single tokens, so results differ by rounding.
//
// Rows are a multiple of 4, columns a multiple of 64, offsets and `out_step`, the
// distance between the results of two tokens, of 4.
//
// `gemm_q8_source` puts other bindings in front of the kernel.

struct GemvParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    res_off: u32,
    row_start: u32,
    n_tokens: u32,
    out_step: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> weight: array<u32>;
@group(0) @binding(2) var<uniform> p: GemvParams;

// ==== kernel ====

// Groups of four rows, column blocks (of 32) and tokens per workgroup. An
// invocation takes one group of rows and one block.
const QUADS: u32 = 16u;
const BLOCKS: u32 = 2u;
const TOKENS: u32 = 16u;
const LANES: u32 = 32u;

var<workgroup> xs: array<vec4<f32>, 256>;  // BLOCKS * 8 * TOKENS
var<workgroup> sums: array<vec4<f32>, 512>;  // LANES * TOKENS

// Four signed bytes, divided by 256.
fn bytes(v: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(
        (vec4<u32>(v << 15u, v << 7u, v >> 1u, v >> 9u) & vec4<u32>(0x7f8000u))
            ^ vec4<u32>(0x3fc00000u)) - vec4<f32>(1.5);
}

@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    // Neighbouring workgroups share their weights.
    let first = wg.y * QUADS;
    if (first * 4u >= p.rows) {
        return;
    }
    let token = wg.x * TOKENS;
    let quad = first + lane / BLOCKS;
    let block = lane % BLOCKS;
    let blocks = p.cols / 32u;
    let input = (p.in_off + token * p.cols) / 4u;
    // Blocks take 34 bytes: a half float and 32 signed bytes.
    let rows = (vec4<u32>(p.row_start + quad * 4u) + vec4<u32>(0u, 1u, 2u, 3u)) * (blocks * 17u / 2u);
    var total: array<vec4<f32>, TOKENS>;
    for (var base: u32 = 0u; base < blocks; base = base + BLOCKS) {
        for (var i: u32 = lane; i < BLOCKS * 8u * TOKENS; i = i + LANES) {
            xs[i] = act[input + base * 8u + i / TOKENS + (i % TOKENS) * (p.cols / 4u)];
        }
        workgroupBarrier();
        let s = base + block;
        let odd = (s & 1u) == 1u;
        let at = rows + s * 17u / 2u;
        var last = vec4<u32>(weight[at.x], weight[at.y], weight[at.z], weight[at.w]);
        let halves = select(last & vec4<u32>(0xffffu), last >> vec4<u32>(16u), odd);
        let scale = 256.0 * vec4<f32>(
            unpack2x16float(halves.x).x, unpack2x16float(halves.y).x,
            unpack2x16float(halves.z).x, unpack2x16float(halves.w).x);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let next = vec4<u32>(
                weight[at.x + 1u + k], weight[at.y + 1u + k],
                weight[at.z + 1u + k], weight[at.w + 1u + k]);
            let v = select((last >> vec4<u32>(16u)) | (next << vec4<u32>(16u)), next, odd);
            last = next;
            let w0 = bytes(v.x) * scale.x;
            let w1 = bytes(v.y) * scale.y;
            let w2 = bytes(v.z) * scale.z;
            let w3 = bytes(v.w) * scale.w;
            for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
                let x = xs[(block * 8u + k) * TOKENS + t];
                total[t] += vec4<f32>(dot(w0, x), dot(w1, x), dot(w2, x), dot(w3, x));
            }
        }
        workgroupBarrier();
    }
    for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
        sums[lane * TOKENS + t] = total[t];
    }
    workgroupBarrier();
    for (var i: u32 = lane; i < QUADS * TOKENS; i = i + LANES) {
        let t = token + i % TOKENS;
        let q = i / TOKENS;
        if (t < p.n_tokens && (first + q) * 4u < p.rows) {
            var sum = vec4<f32>(0.0);
            for (var b: u32 = 0u; b < BLOCKS; b = b + 1u) {
                sum += sums[(q * BLOCKS + b) * TOKENS + i % TOKENS];
            }
            let at = t * (p.out_step / 4u) + first + q;
            if (p.res_off != 0xffffffffu) {
                sum += act[p.res_off / 4u + at];
            }
            act[p.out_off / 4u + at] = sum;
        }
    }
}
