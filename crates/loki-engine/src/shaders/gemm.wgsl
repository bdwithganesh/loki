// A quantized matrix times many vectors ("tokens").
//
// A workgroup loads and decodes each weight once for 16 tokens, and stages the
// activations in workgroup memory once for all of its rows. An invocation takes four
// rows. `gpu_gemm.rs` adds the constants, which divide the work:
//
//   LANES   invocations.
//   BLOCKS  1, or 2 if each one of two invocations with the same rows takes half of
//           the columns. They add up their results at the end.
//   QUADS   LANES / BLOCKS, groups of four rows.
//
// It also replaces NAME, KIND and SOURCE in the part after the marker, once for
// each matrix. The kernels define `input_SOURCE(t)`, the index in `X` of the first
// activations of token `t`, and `P.tokens`. Rows are a multiple of 4 and columns a
// multiple of 64 and of the block size.

const TOKENS: u32 = 16u;

var<workgroup> xs: array<vec4<f32>, STAGED>;  // 8 * SPAN_KIND * TOKENS
var<workgroup> parts: array<vec4<f32>, PARTS>;  // results of the second block

// The product of the last matrix with token `t` in invocations below QUADS.
var<private> total: array<vec4<f32>, TOKENS>;

// ==== product ====

// Multiply the rows from `4 * first_quad` on of the matrix at word `at` with the
// tokens from `first_token` on. Invocation `q < QUADS` gets the rows
// `4 (first_quad + q) ..` of the results in `total`.
fn product_NAME(lane: u32, first_quad: u32, first_token: u32, at: u32, cols: u32) {
    let block = lane / QUADS;
    let quad = first_quad + lane % QUADS;
    let rb = rows_KIND(at, vec4<u32>(quad * 4u) + vec4<u32>(0u, 1u, 2u, 3u), cols);
    var starts: array<u32, TOKENS>;
    for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
        starts[t] = input_SOURCE(min(first_token + t, P.tokens - 1u));
    }
    let steps = 2u * SPAN_KIND / BLOCKS;
    // In `total`, drivers would keep the sums in memory.
    var sums: array<vec4<f32>, TOKENS>;
    for (var s: u32 = 0u; s < cols / 32u; s = s + SPAN_KIND) {
        for (var i: u32 = lane; i < 8u * SPAN_KIND * TOKENS; i = i + LANES) {
            xs[i] = X[starts[i % TOKENS] + s * 8u + i / TOKENS];
        }
        workgroupBarrier();
        var h0 = head_KIND(rb.x, s, block * steps);
        var h1 = head_KIND(rb.y, s, block * steps);
        var h2 = head_KIND(rb.z, s, block * steps);
        var h3 = head_KIND(rb.w, s, block * steps);
        for (var i: u32 = 0u; i < steps; i = i + 1u) {
            let step = block * steps + i;
            load_KIND(&h0, step);
            load_KIND(&h1, step);
            load_KIND(&h2, step);
            load_KIND(&h3, step);
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                let columns = transpose(mat4x4<f32>(
                    four_KIND(h0, c), four_KIND(h1, c), four_KIND(h2, c), four_KIND(h3, c)));
                for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
                    let x = xs[(part_KIND(step) * 4u + c) * TOKENS + t];
                    sums[t] = fma(columns[3], x.wwww, fma(columns[2], x.zzzz,
                        fma(columns[1], x.yyyy, fma(columns[0], x.xxxx, sums[t]))));
                }
            }
        }
        workgroupBarrier();
    }
    total = sums;
    if (BLOCKS == 1u) {
        return;
    }
    if (block == 1u) {
        for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
            parts[(lane - QUADS) * TOKENS + t] = sums[t];
        }
    }
    workgroupBarrier();
    if (block == 0u) {
        for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
            total[t] += parts[lane * TOKENS + t];
        }
    }
    workgroupBarrier();
}
