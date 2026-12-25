// A quantized matrix times many vectors ("tokens").
//
// A workgroup loads and decodes each weight once for 16 tokens, and stages the
// activations in workgroup memory once for all of its rows. An invocation takes four
// rows. `gpu_gemm.rs` adds the constants, which divide the work:
//
//   LANES   invocations.
//   BLOCKS  how many of them have the same rows, each with a part of the columns. They
//           add up their results at the end.
//   QUADS   LANES / BLOCKS, groups of four rows.
//   CHUNKS  chunks of columns that are staged at a time.
//   HALVES  BLOCKS / CHUNKS, 1 or 2 invocations that share one.
//   WAVE    tokens for which the results of the blocks are added up at a time.
//
// How many workgroups run at a time depends on the memory that they take, and with few of
// them a GPU mostly waits for loads. So many invocations share the staged activations,
// and the sums take the same memory.
//
// It also replaces NAME, KIND and SOURCE in the part after the marker, once for
// each matrix. The kernels define `input_SOURCE(t)`, the index in `X` of the first
// activations of token `t`, and `P.tokens`. Rows are a multiple of 4 and columns a
// multiple of 64 and of the block size.

const TOKENS: u32 = 16u;

var<workgroup> xs: array<vec4<f32>, STAGED>;  // 8 * SPAN_KIND * CHUNKS * TOKENS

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
    // Vec4s of columns that are staged at a time.
    let columns = 8u * SPAN_KIND * CHUNKS;
    let steps = 2u * SPAN_KIND / HALVES;
    let first = block % HALVES * steps;
    // In `total`, drivers would keep the sums in memory.
    var sums: array<vec4<f32>, TOKENS>;
    for (var s: u32 = 0u; s < cols / 32u; s = s + SPAN_KIND * CHUNKS) {
        // Neighbours load neighbouring columns, so a load touches few cache lines.
        for (var i: u32 = lane; i < columns * TOKENS; i = i + LANES) {
            let c = i % columns;
            if (s * 8u + c < cols / 4u) {
                xs[c * TOKENS + i / columns] = X[starts[i / columns] + s * 8u + c];
            }
        }
        workgroupBarrier();
        let chunk = block / HALVES;
        let own = s + chunk * SPAN_KIND;
        if (own < cols / 32u) {
            var h0 = head_KIND(rb.x, own, first);
            var h1 = head_KIND(rb.y, own, first);
            var h2 = head_KIND(rb.z, own, first);
            var h3 = head_KIND(rb.w, own, first);
            for (var i: u32 = 0u; i < steps; i = i + 1u) {
                let step = first + i;
                load_KIND(&h0, step);
                load_KIND(&h1, step);
                load_KIND(&h2, step);
                load_KIND(&h3, step);
                let staged = (chunk * 2u * SPAN_KIND + part_KIND(step)) * 4u;
                for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                    let four = transpose(mat4x4<f32>(
                        four_KIND(h0, c), four_KIND(h1, c), four_KIND(h2, c), four_KIND(h3, c)));
                    for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
                        let x = xs[(staged + c) * TOKENS + t];
                        sums[t] = fma(four[3], x.wwww, fma(four[2], x.zzzz,
                            fma(four[1], x.yyyy, fma(four[0], x.xxxx, sums[t]))));
                    }
                }
            }
        }
        workgroupBarrier();
    }
    total = sums;
    if (BLOCKS == 1u) {
        return;
    }
    for (var t: u32 = 0u; t < TOKENS; t = t + WAVE) {
        for (var i: u32 = 0u; i < WAVE; i = i + 1u) {
            xs[i * LANES + lane] = total[t + i];
        }
        workgroupBarrier();
        if (lane < QUADS) {
            for (var i: u32 = 0u; i < WAVE; i = i + 1u) {
                for (var b: u32 = 1u; b < BLOCKS; b = b + 1u) {
                    total[t + i] += xs[i * LANES + b * QUADS + lane];
                }
            }
        }
        workgroupBarrier();
    }
}
