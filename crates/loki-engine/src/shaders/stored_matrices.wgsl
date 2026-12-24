// Matrices of the standard models in the format of the file times the vectors of a few
// tokens, of one sequence or of several.
//
// A workgroup takes `4 QUADS` rows. The invocations with the same rows, `BLOCKS` of
// them, divide the columns and add up their sums at the end. Neighbours have the same
// columns: the activations that they load are the same as well, and that is what
// limits a kernel for several tokens. For a prompt of hundreds of tokens there is
// `gemm.wgsl`, whose workgroups would leave most of the GPU without work here.
//
// `gpu/stored.rs` declares the parameters `p`, the weights and the constants, repeats
// the part after the first marker for every matrix with its NAME and KIND and appends
// the entry point it needs. `X` holds the activations, whose offsets count floats: `x`
// and the columns are multiples of 4 and of 64. `TABLES` is the buffer of the small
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

const LANES: u32 = QUADS * BLOCKS;
const NO_BIAS: u32 = 0xffffffffu;

// Sums of an invocation for each token.
var<private> total: array<vec4<f32>, TOKENS>;
var<private> gates: array<vec4<f32>, TOKENS>;
var<workgroup> parts: array<vec4<f32>, PARTS>;

// Tokens from `first` on that this workgroup handles.
fn token_count(first: u32) -> u32 {
    return min(max(state.tokens, first) - first, TOKENS);
}

// The sum of all blocks from `at` on, for the rows of this lane.
fn collect(at: u32, lane: u32) -> vec4<f32> {
    var sum = parts[at + lane];
    for (var block: u32 = 1u; block < BLOCKS; block = block + 1u) {
        sum += parts[at + block * QUADS + lane];
    }
    return sum;
}

// Rows `4 quad .. 4 quad + 4` of the result at `out`, a multiple of 4. After the last
// row there may be padding: to write a single component is no way out, since a GPU may
// write all four then, and undo what another workgroup does.
fn store(out: u32, quad: u32, value: vec4<f32>) {
    X[out / 4u + quad] = value;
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

// Workgroups for a matrix.
fn groups_of(rows: u32) -> u32 {
    return (rows + 4u * QUADS - 1u) / (4u * QUADS);
}

// Add up the blocks and store the result for all tokens.
fn finish(lane: u32, first_quad: u32, first: u32, rows: u32, out: u32, bias_off: u32) {
    let quad = first_quad + lane;
    // Only the vocabulary may have an odd size.
    let step = (rows + 3u) / 4u * 4u;
    for (var t: u32 = 0u; t < token_count(first); t = t + 1u) {
        parts[lane] = total[t];
        workgroupBarrier();
        if (lane < QUADS && quad * 4u < rows) {
            let value = collect(0u, lane) + bias(bias_off, quad, rows);
            store(out + (first + t) * step, quad, value);
        }
        workgroupBarrier();
    }
}

// ==== matrix ====

// Add up the products of this lane for the tokens at `x`, `cols` apart. All of them, also
// if there are fewer than `TOKENS`: with a variable number the compiler keeps the sums in
// memory, which makes the kernel several times slower.
fn multiply_NAME(lane: u32, first_quad: u32, cols: u32, x: u32) {
    let quad = first_quad + lane % QUADS;
    let rb = rows_KIND(0u, vec4<u32>(quad * 4u) + vec4<u32>(0u, 1u, 2u, 3u), cols);
    var sums: array<vec4<f32>, TOKENS>;
    let steps = NAME_SPAN_KIND;
    // Halves of chunks.
    for (var i: u32 = lane / QUADS; i < cols / (16u * steps); i = i + BLOCKS) {
        let s = i / 2u * NAME_SPAN_KIND;
        let start = i % 2u * steps;
        var h0 = NAME_head_KIND(rb.x, s, start);
        var h1 = NAME_head_KIND(rb.y, s, start);
        var h2 = NAME_head_KIND(rb.z, s, start);
        var h3 = NAME_head_KIND(rb.w, s, start);
        for (var step: u32 = start; step < start + steps; step = step + 1u) {
            NAME_load_KIND(&h0, step);
            NAME_load_KIND(&h1, step);
            NAME_load_KIND(&h2, step);
            NAME_load_KIND(&h3, step);
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                let columns = transpose(mat4x4<f32>(
                    NAME_four_KIND(h0, c), NAME_four_KIND(h1, c),
                    NAME_four_KIND(h2, c), NAME_four_KIND(h3, c)));
                let at = x / 4u + s * 8u + NAME_part_KIND(step) * 4u + c;
                for (var t: u32 = 0u; t < TOKENS; t = t + 1u) {
                    let v = X[at + t * cols / 4u];
                    sums[t] = fma(columns[3], v.wwww, fma(columns[2], v.zzzz,
                        fma(columns[1], v.yyyy, fma(columns[0], v.xxxx, sums[t]))));
                }
            }
        }
    }
    total = sums;
}

// ==== matvec ====

// Grid: (groups of rows, 1, tiles of tokens).
@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let quad = (wg.x + wg.y * 65535u) * QUADS;
    let first = wg.z * TOKENS;
    if (quad * 4u >= p.rows || token_count(first) == 0u) {
        return;
    }
    multiply_a(lane, quad, p.cols, p.in_off + first * p.cols);
    finish(lane, quad, first, p.rows, p.out_off, p.bias_off);
}

// ==== qkv ====

// The groups of rows of the three matrices one after the other.
@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first = wg.z * TOKENS;
    if (token_count(first) == 0u) {
        return;
    }
    let x = p.in_off + first * p.cols;
    var group = wg.x + wg.y * 65535u;
    var rows = p.rows_q;
    var out = p.q_out;
    var bias_off = p.q_bias;
    if (group < groups_of(rows)) {
        multiply_a(lane, group * QUADS, p.cols, x);
    } else {
        group = group - groups_of(rows);
        rows = p.rows_k;
        if (group < groups_of(rows)) {
            out = p.k_out;
            bias_off = p.k_bias;
            multiply_b(lane, group * QUADS, p.cols, x);
        } else {
            group = group - groups_of(rows);
            rows = p.rows_v;
            if (group >= groups_of(rows)) {
                return;
            }
            out = p.v_out;
            bias_off = p.v_bias;
            multiply_c(lane, group * QUADS, p.cols, x);
        }
    }
    finish(lane, group * QUADS, first, rows, out, bias_off);
}

// ==== gate_up ====

// `silu(a x) * b x`
@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let first_quad = (wg.x + wg.y * 65535u) * QUADS;
    let first = wg.z * TOKENS;
    if (first_quad * 4u >= p.rows || token_count(first) == 0u) {
        return;
    }
    let x = p.in_off + first * p.cols;
    multiply_a(lane, first_quad, p.cols, x);
    gates = total;
    multiply_b(lane, first_quad, p.cols, x);
    let quad = first_quad + lane;
    for (var t: u32 = 0u; t < token_count(first); t = t + 1u) {
        parts[lane] = gates[t];
        parts[LANES + lane] = total[t];
        workgroupBarrier();
        if (lane < QUADS && quad * 4u < p.rows) {
            let gate = collect(0u, lane);
            let value = gate / (vec4<f32>(1.0) + exp(-gate)) * collect(LANES, lane);
            store(p.out_off + (first + t) * p.rows, quad, value);
        }
        workgroupBarrier();
    }
}
