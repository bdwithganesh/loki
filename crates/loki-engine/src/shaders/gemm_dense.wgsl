// One matrix, or the matrices of all heads one after the other, for all tokens.
// The kernels that include it declare `P`, `B0`, `X` and `Y`.

var<private> head: u32;

fn input_vector(t: u32) -> u32 {
    return (P.x + t * P.x_step + head * P.cols) / 4u;
}

// Grid: (tokens / 16, rows / (4 QUADS), heads).
@compute @workgroup_size(LANES)
fn dense(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    head = wg.z;
    let first_token = wg.x * TOKENS;
    let first_quad = wg.y * QUADS;
    product_dense(lane, first_quad, first_token, P.weights + head * P.head_words, P.cols);
    let q = first_quad + lane;
    if (lane >= QUADS || q * 4u >= P.rows) {
        return;
    }
    for (var i: u32 = 0u; i < min(TOKENS, P.tokens - first_token); i = i + 1u) {
        Y[(P.y + (first_token + i) * P.y_step + head * P.rows) / 4u + q] = total[i];
    }
}
