// Matrices of `mimo2/gpu.rs` times the activations of many tokens, plus an optional
// residual, with the bindings of its kernels for one token.
//
// Offsets count floats. They and `out_step`, the distance between the results of two
// tokens, are multiples of 4.

struct GemvParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    res_off: u32,
    row_start: u32,
    tokens: u32,
    out_step: u32,
};

@group(0) @binding(0) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> B0: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> P: GemvParams;

// Only for types with grids.
var<private> TABLES: array<u32, 2>;

fn input_vector(t: u32) -> u32 {
    return (P.in_off + t * P.cols) / 4u;
}

// Grid: (tokens / 16, rows / (4 QUADS)).
@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first_token = wg.x * TOKENS;
    let first_quad = wg.y * QUADS;
    // Blocks of 32 weights take 34 bytes.
    let weights = P.row_start * (P.cols / 64u * 17u);
    product_matrix(lane, first_quad, first_token, weights, P.cols);
    let q = first_quad + lane;
    if (lane >= QUADS || q * 4u >= P.rows) {
        return;
    }
    for (var i: u32 = 0u; i < min(TOKENS, P.tokens - first_token); i = i + 1u) {
        let at = ((first_token + i) * P.out_step) / 4u + q;
        var sum = total[i];
        if (P.res_off != 0xffffffffu) {
            sum += X[P.res_off / 4u + at];
        }
        X[P.out_off / 4u + at] = sum;
    }
}
