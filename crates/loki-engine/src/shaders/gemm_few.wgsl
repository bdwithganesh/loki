// Kernel `dense` of `gemm_dense.wgsl` for up to eight tokens.
//
// There is too little work per weight here to stage the activations or to leave the
// rows of a matrix to few invocations. Those of a workgroup share the columns of
// `4 QUADS` rows instead, so that every matrix fills the GPU, and each activation serves
// all of these rows. Reading activations costs more than the products.
//
// `gpu_gemm.rs` replaces KIND, adds TOKENS, QUADS and STEPS, the steps of 16 weights that
// an invocation takes in one go, and repeats the lines that say so with a number for
// `_Q` or `_T`. A sum takes the same steps for any number of tokens and is the same to
// the last bit.

const LANES: u32 = 32u;
const PER_CHUNK: u32 = 2u * SPAN_KIND / STEPS;

var<workgroup> parts: array<vec4<f32>, LANES>;

// Grid: (rows / 4 QUADS, tokens / TOKENS, heads).
@compute @workgroup_size(LANES)
fn dense(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first_row = wg.x * QUADS * 4u;
    let first_token = wg.y * TOKENS;
    let matrix = P.weights + wg.z * P.head_words;
    let four_rows = vec4<u32>(first_row) + vec4<u32>(0u, 1u, 2u, 3u);
    let rows_Q = rows_KIND(matrix, four_rows + vec4<u32>(4u * _Qu), P.cols); // per quad
    let start_T = (P.x + min(first_token + _Tu, P.tokens - 1u) * P.x_step + wg.z * P.cols) / 4u; // per token
    var sum_Q_T = vec4<f32>(0.0); // per quad and token
    for (var i: u32 = lane; i < P.cols / (16u * STEPS); i = i + LANES) {
        let s = i / PER_CHUNK * SPAN_KIND;
        let first = i % PER_CHUNK * STEPS;
        var a_Q = head_KIND(rows_Q.x, s, first); // per quad
        var b_Q = head_KIND(rows_Q.y, s, first); // per quad
        var c_Q = head_KIND(rows_Q.z, s, first); // per quad
        var d_Q = head_KIND(rows_Q.w, s, first); // per quad
        for (var step: u32 = first; step < first + STEPS; step = step + 1u) {
            load_KIND(&a_Q, step); // per quad
            load_KIND(&b_Q, step); // per quad
            load_KIND(&c_Q, step); // per quad
            load_KIND(&d_Q, step); // per quad
            let at = s * 8u + part_KIND(step) * 4u;
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                let x_T = X[start_T + at + c]; // per token
                let w_Q = transpose(mat4x4<f32>(four_KIND(a_Q, c), four_KIND(b_Q, c), four_KIND(c_Q, c), four_KIND(d_Q, c))); // per quad
                sum_Q_T = fma(w_Q[3], x_T.wwww, fma(w_Q[2], x_T.zzzz, fma(w_Q[1], x_T.yyyy, fma(w_Q[0], x_T.xxxx, sum_Q_T)))); // per quad and token
            }
        }
    }
    // Workgroup memory takes room from the cache, so the results share it one by one.
    for (var i: u32 = 0u; i < QUADS * TOKENS; i = i + 1u) {
        var part = vec4<f32>(0.0);
        switch (i) {
            case _Qu * TOKENS + _Tu: { part = sum_Q_T; } // per quad and token
            default: {}
        }
        parts[lane] = part;
        workgroupBarrier();
        if (lane < 8u) {
            parts[lane] = parts[lane] + parts[lane + 8u] + parts[lane + 16u] + parts[lane + 24u];
        }
        workgroupBarrier();
        let token = first_token + i % TOKENS;
        if (lane == 0u && token < P.tokens) {
            let at = P.y + token * P.y_step + wg.z * P.rows + first_row + i / TOKENS * 4u;
            Y[at / 4u] = parts[0] + parts[1] + parts[2] + parts[3]
                + parts[4] + parts[5] + parts[6] + parts[7];
        }
        workgroupBarrier();
    }
}
