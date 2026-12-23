// One matrix, or the matrices of all heads one after the other, for all tokens.
// The kernels that include it declare `P`, `B0`, `X` and `Y`.

var<private> head: u32;

fn input_vector(t: u32) -> u32 {
    return (P.x + t * P.x_step + head * P.cols) / 4u;
}

// Grid: (tokens / 16, rows / 64, heads).
@compute @workgroup_size(LANES)
fn dense(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    head = wg.z;
    let first_token = wg.x * TOKENS;
    let first_quad = wg.y * QUADS;
    product_dense(lane, first_quad, first_token, P.weights + head * P.head_words, P.cols);
    for (var i: u32 = lane; i < QUADS * TOKENS; i = i + LANES) {
        let t = first_token + i % TOKENS;
        let q = first_quad + i / TOKENS;
        if (t < P.tokens && q * 4u < P.rows) {
            Y[(P.y + t * P.y_step + head * P.rows) / 4u + q] =
                parts[i / TOKENS * BLOCKS * TOKENS + i % TOKENS];
        }
    }
}
