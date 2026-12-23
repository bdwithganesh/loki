// A quantized matrix times many vectors ("tokens").
//
// A workgroup handles 64 rows and 16 tokens: each weight is loaded and decoded
// once for 16 tokens, and the activations, staged in workgroup memory, are loaded
// once for all rows. It needs 12 KiB of workgroup memory.
//
// `gpu_gemm.rs` replaces NAME, KIND and SOURCE in the part after the marker, once for
// each matrix. The kernels define `input_SOURCE(t)`, the index in `X` of the first
// activations of token `t`, and `P.tokens`. Rows are a multiple of 4 and columns a
// multiple of 64 and of the block size.

// Groups of four rows, column blocks (of 32) and tokens per workgroup. An
// invocation takes one group of rows and one block.
const QUADS: u32 = 16u;
const BLOCKS: u32 = 2u;
const TOKENS: u32 = 16u;
const LANES: u32 = 32u;

var<workgroup> xs: array<vec4<f32>, 256>;  // BLOCKS * 8 * TOKENS
var<workgroup> parts: array<vec4<f32>, 512>;  // LANES * TOKENS

// ==== product ====

// Multiply the rows from `4 * first_quad` on of the matrix at word `at` with the
// tokens from `first_token` on. Leaves the results of rows `4 q .. 4 q + 4` and
// token `t` in `parts[q * BLOCKS * TOKENS + t]`.
fn product_NAME(lane: u32, first_quad: u32, first_token: u32, at: u32, cols: u32) {
    let quad = first_quad + lane / BLOCKS;
    let block = lane % BLOCKS;
    let words = row_words_KIND(cols);
    let rb = vec4<u32>(at) + (vec4<u32>(quad * 4u) + vec4<u32>(0u, 1u, 2u, 3u)) * words;
    // Every invocation stages the activations of up to two tokens in turn.
    var starts: array<u32, TOKENS>;
    for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
        starts[t] = input_SOURCE(min(first_token + t, P.tokens - 1u));
    }
    let segments = cols / 32u;
    var total: array<vec4<f32>, TOKENS>;
    for (var base: u32 = 0u; base < segments; base = base + BLOCKS) {
        for (var i: u32 = lane; i < BLOCKS * 8u * TOKENS; i = i + LANES) {
            xs[i] = X[starts[i % TOKENS] + base * 8u + i / TOKENS];
        }
        workgroupBarrier();
        let s = base + block;
        let h0 = head_KIND(rb.x, s);
        let h1 = head_KIND(rb.y, s);
        let h2 = head_KIND(rb.z, s);
        let h3 = head_KIND(rb.w, s);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let w0 = four_KIND(h0, k);
            let w1 = four_KIND(h1, k);
            let w2 = four_KIND(h2, k);
            let w3 = four_KIND(h3, k);
            for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
                let x = xs[(block * 8u + k) * TOKENS + t];
                total[t] += vec4<f32>(dot(w0, x), dot(w1, x), dot(w2, x), dot(w3, x));
            }
        }
        workgroupBarrier();
    }
    for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
        parts[lane * TOKENS + t] = total[t];
    }
    workgroupBarrier();
    for (var i: u32 = lane; i < QUADS * TOKENS; i = i + LANES) {
        let first = i / TOKENS * BLOCKS * TOKENS + i % TOKENS;
        parts[first] += parts[first + TOKENS];
    }
    workgroupBarrier();
}
