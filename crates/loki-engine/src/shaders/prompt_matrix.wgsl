// Matrices of the standard models times the vectors of many tokens, with the bindings
// of the batch kernels of `gpu.rs`. Offsets count floats and are multiples of 4.

struct Params {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    bias_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

struct State {
    start: u32,
    tokens: u32,
    kv_off: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> X: array<vec4<f32>>;
// The small vectors, which start with the tables of the IQ types.
@group(0) @binding(1) var<storage, read> TABLES: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> P: State;
@group(0) @binding(4) var<storage, read> B0: array<u32>;

const NO_BIAS: u32 = 0xffffffffu;

fn input_vector(t: u32) -> u32 {
    return (p.in_off + t * p.cols) / 4u;
}

// Grid: (tokens / 16, rows / 64).
@compute @workgroup_size(LANES)
fn matrix(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first_token = wg.x * TOKENS;
    let first_quad = wg.y * QUADS;
    product_matrix(lane, first_quad, first_token, 0u, p.cols);
    for (var i: u32 = lane; i < QUADS * TOKENS; i = i + LANES) {
        let t = first_token + i % TOKENS;
        let q = first_quad + i / TOKENS;
        if (t < P.tokens && q * 4u < p.rows) {
            var value = parts[i / TOKENS * BLOCKS * TOKENS + i % TOKENS];
            if (p.bias_off != NO_BIAS) {
                let b = p.bias_off + q * 4u;
                value += bitcast<vec4<f32>>(
                    vec4<u32>(TABLES[b], TABLES[b + 1u], TABLES[b + 2u], TABLES[b + 3u]));
            }
            X[(p.out_off + t * p.rows) / 4u + q] = value;
        }
    }
}

// `out = silu(out) * in`. Grid: (rows / 256, tokens).
@compute @workgroup_size(64)
fn gate(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = wg.x * 64u + lane;
    if (i * 4u < p.rows) {
        let at = wg.y * p.rows / 4u + i;
        let g = X[p.out_off / 4u + at];
        X[p.out_off / 4u + at] =
            g / (vec4<f32>(1.0) + exp(-g)) * X[p.in_off / 4u + at];
    }
}
