// Matrices of the standard models in the format of the file times the vectors of one
// to eight tokens. A workgroup takes four rows and divides the columns.
//
// `gpu/stored.rs` declares the parameters `p`, the weights and `TOKENS`, repeats the
// part after the first marker for every matrix with its NAME and KIND and appends the
// entry point it needs. `X` holds the activations, whose offsets count floats: `x` and
// the columns are multiples of 4 and of 64. `TABLES` is the buffer of the small
// vectors, which starts with the tables of the IQ types.

struct State {
    start: u32,
    tokens: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> TABLES: array<u32>;
@group(0) @binding(3) var<uniform> state: State;

const LANES: u32 = 32u;
const NO_BIAS: u32 = 0xffffffffu;

var<private> total: array<vec4<f32>, TOKENS>;
var<workgroup> parts: array<vec4<f32>, PARTS>;

// Tokens from `first` on that this workgroup handles. The state of a single token
// has no count.
fn token_count(first: u32) -> u32 {
    if (TOKENS == 1u) {
        return 1u;
    }
    return min(max(state.tokens, first) - first, TOKENS);
}

// Leave the totals of this lane in the part `at` of `parts`.
fn share(at: u32, lane: u32, count: u32) {
    for (var t: u32 = 0u; t < count; t = t + 1u) {
        parts[(at * TOKENS + t) * LANES + lane] = total[t];
    }
}

// The product with token `t`.
fn collect(at: u32, t: u32) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var lane: u32 = 0u; lane < LANES; lane = lane + 1u) {
        sum += parts[(at * TOKENS + t) * LANES + lane];
    }
    return sum;
}

// Rows `4 quad .. 4 quad + 4` of a result of `rows` rows at `out`.
fn store(out: u32, quad: u32, rows: u32, value: vec4<f32>) {
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
        let row = quad * 4u + r;
        if (row < rows) {
            let at = out + row;
            X[at >> 2u][at & 3u] = value[r];
        }
    }
}

fn bias(offset: u32, quad: u32, rows: u32) -> vec4<f32> {
    var value = vec4<f32>(0.0);
    if (offset != NO_BIAS) {
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            let row = min(quad * 4u + r, rows - 1u);
            value[r] = bitcast<f32>(TABLES[offset + row]);
        }
    }
    return value;
}

// ==== matrix ====

// Add up the products of this lane for the tokens at `x`, `cols` apart.
fn multiply_NAME(lane: u32, quad: u32, cols: u32, x: u32, count: u32) {
    let rb = rows_KIND(0u, vec4<u32>(quad * 4u) + vec4<u32>(0u, 1u, 2u, 3u), cols);
    for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
        total[t] = vec4<f32>(0.0);
    }
    for (var s: u32 = lane; s < cols / 32u; s = s + LANES) {
        let h0 = NAME_head_KIND(rb.x, s);
        let h1 = NAME_head_KIND(rb.y, s);
        let h2 = NAME_head_KIND(rb.z, s);
        let h3 = NAME_head_KIND(rb.w, s);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let w0 = NAME_four_KIND(h0, k);
            let w1 = NAME_four_KIND(h1, k);
            let w2 = NAME_four_KIND(h2, k);
            let w3 = NAME_four_KIND(h3, k);
            for (var t: u32 = 0u; t < count; t = t + 1u) {
                let v = X[(x + t * cols) / 4u + s * 8u + k];
                total[t] += vec4<f32>(dot(w0, v), dot(w1, v), dot(w2, v), dot(w3, v));
            }
        }
    }
}

// ==== matvec ====

@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let quad = wg.x + wg.y * 65535u;
    let first = wg.z * TOKENS;
    let count = token_count(first);
    if (quad * 4u >= p.rows || count == 0u) {
        return;
    }
    multiply_a(lane, quad, p.cols, p.in_off + first * p.cols, count);
    share(0u, lane, count);
    workgroupBarrier();
    if (lane < count) {
        let value = collect(0u, lane) + bias(p.bias_off, quad, p.rows);
        store(p.out_off + (first + lane) * p.rows, quad, p.rows, value);
    }
}

// ==== qkv ====

// The groups of four rows of the three matrices one after the other.
@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first = wg.z * TOKENS;
    let count = token_count(first);
    if (count == 0u) {
        return;
    }
    let x = p.in_off + first * p.cols;
    var quad = wg.x + wg.y * 65535u;
    var rows = p.rows_q;
    var out = p.q_out;
    var bias_off = p.q_bias;
    if (quad < rows / 4u) {
        multiply_a(lane, quad, p.cols, x, count);
    } else {
        quad = quad - rows / 4u;
        rows = p.rows_k;
        if (quad < rows / 4u) {
            out = p.k_out;
            bias_off = p.k_bias;
            multiply_b(lane, quad, p.cols, x, count);
        } else {
            quad = quad - rows / 4u;
            rows = p.rows_v;
            if (quad >= rows / 4u) {
                return;
            }
            out = p.v_out;
            bias_off = p.v_bias;
            multiply_c(lane, quad, p.cols, x, count);
        }
    }
    share(0u, lane, count);
    workgroupBarrier();
    if (lane < count) {
        let value = collect(0u, lane) + bias(bias_off, quad, rows);
        store(out + (first + lane) * rows, quad, rows, value);
    }
}

// ==== gate_up ====

// `silu(a x) * b x`
@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let quad = wg.x + wg.y * 65535u;
    let first = wg.z * TOKENS;
    let count = token_count(first);
    if (quad * 4u >= p.rows || count == 0u) {
        return;
    }
    let x = p.in_off + first * p.cols;
    multiply_a(lane, quad, p.cols, x, count);
    share(0u, lane, count);
    multiply_b(lane, quad, p.cols, x, count);
    share(1u, lane, count);
    workgroupBarrier();
    if (lane < count) {
        let gate = collect(0u, lane);
        let value = gate / (vec4<f32>(1.0) + exp(-gate)) * collect(1u, lane);
        store(p.out_off + (first + lane) * p.rows, quad, p.rows, value);
    }
}

// ==== embed ====

// Row `token_id(t)` of the matrix for token `t`. Grid: (columns / 1024, tokens).
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = wg.x * 256u + lane;
    if (i * 4u < p.n_embd) {
        let rb = rows_KIND(0u, vec4<u32>(token_id(wg.y)), p.n_embd).x;
        X[(p.out_off + wg.y * p.n_embd) / 4u + i] = a_four_KIND(a_head_KIND(rb, i / 8u), i % 8u);
    }
}
