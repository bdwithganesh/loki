// Qwen4 (`qwen4exp`) kernels for raw quantized weights.
//
// The Rust side appends copies of the template sections after this common part:
// "LANES kernels" once per workgroup width and token count, "HEAD kernels" and
// "TOKENS kernels" once per token count, "KIND kernels" once per quantized type (q8_0, q4k, q5k, q6k).
//
// Design: activation fetches, not weight bandwidth or decode arithmetic, limit a
// kernel that computes one output row per warp. Every kernel here therefore
// loads one 32-value activation segment as eight vec4s and applies it to several
// weight rows (four to eight) before moving on.
//
// Routed experts keep the storage format of the model file; their segment
// decoders come from `quant_segments.wgsl`, which the Rust side prepends. Other
// Q8_0 weights are repacked at load (`pack_q8_0`): four rows are interleaved, so
// a segment of a row group is 128 contiguous bytes, 32 columns of four weights,
// and the scales (four f16 per segment) follow all weights from vec4 `scales`.
//
// Bindings: B0 = weights, X = activations (vec4 view, so input offsets are
// multiples of four), Y = output words and the expert slot table, Z = second
// output (`hc_up_mix`), S0 = packed Q8_0 weights of the shared expert, HOST = all
// experts of the layer in system RAM.

struct GemvParams {
    rows: u32,
    cols: u32,
    // Word offset of the weights; first vec4 for packed Q8_0 weights in B0.
    w_word_off: u32,
    x_off: u32,
    y_off: u32,
    epilogue: u32,
    fval: u32,
    w2_off: u32,
    rank_words: u32,
    x_rank_stride: u32,
    y_rank_stride: u32,
    epi_rows: u32,
    n_tokens: u32,
    x_inner_stride: u32,
    y_inner_stride: u32,
    // 0, or 1 + word offset in Y of the per-rank expert slot table.
    slot_table: u32,
    // 1 when the last rank of each token is the shared expert in S0, whose up
    // projection starts at row group `shared_up`.
    shared_rank: u32,
    shared_up: u32,
    // First vec4 of the scales of packed Q8_0 weights, and of the weights in S0.
    scales: u32,
    shared_off: u32,
    // Output head: first vec4 of the bounds of the rows in B0, and word offset in
    // Y of the limit and the norm of each token, see `head_limits`.
    bounds: u32,
    limits: u32,
    _p11: u32,
    _p12: u32,
};

@group(0) @binding(0) var<uniform> P: GemvParams;
@group(0) @binding(1) var<storage, read_write> B0: array<u32>;
@group(0) @binding(1) var<storage, read_write> W4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> Q8: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<u32>;
@group(0) @binding(3) var<storage, read_write> Y_MAX: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> Z: array<u32>;
@group(0) @binding(5) var<storage, read_write> S0: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> HOST: array<vec4<u32>>;

var<workgroup> red_a: array<vec4<f32>, 256>;
var<workgroup> red_b: array<vec4<f32>, 32>;

fn load_x(at: u32) {
    xs[0] = X[at];
    xs[1] = X[at + 1u];
    xs[2] = X[at + 2u];
    xs[3] = X[at + 3u];
    xs[4] = X[at + 4u];
    xs[5] = X[at + 5u];
    xs[6] = X[at + 6u];
    xs[7] = X[at + 7u];
    xsum_lo = dot(xs[0] + xs[1] + xs[2] + xs[3], vec4<f32>(1.0));
    xsum_hi = dot(xs[4] + xs[5] + xs[6] + xs[7], vec4<f32>(1.0));
}

// Four Q8_0 weights / 256: 1 + (q + 128) / 256, minus the centre.
fn q8_values(v: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(
        (vec4<u32>(v << 15u, v << 7u, v >> 1u, v >> 9u) & vec4<u32>(0x7f8000u))
            ^ vec4<u32>(0x3fc00000u)) - CENTRE;
}

// Vec4 `k` of BF16 weights, from the vec4 of words that holds it.
fn bf16_values(v: vec4<u32>, k: u32) -> vec4<f32> {
    let half = select(v.xy, v.zw, (k & 1u) == 1u);
    return bitcast<vec4<f32>>(
        vec4<u32>(half.x << 16u, half.x, half.y << 16u, half.y) & vec4<u32>(0xffff0000u));
}

// Scales * 256 of the four rows of packed segment `at`, from its vec4 of scales.
fn q8_scales(pair: vec4<u32>, at: u32) -> vec4<f32> {
    let half = select(pair.xy, pair.zw, (at & 1u) == 1u);
    return 256.0 * vec4<f32>(unpack2x16float(half.x), unpack2x16float(half.y));
}

// `acc` plus four columns of four rows of packed weights times `x`.
fn q8_columns(acc: vec4<f32>, v: vec4<u32>, x: vec4<f32>) -> vec4<f32> {
    return acc + q8_values(v.x) * x.x + q8_values(v.y) * x.y
        + q8_values(v.z) * x.z + q8_values(v.w) * x.w;
}

// Two vec4s of packed Q8_0 weights from their upper and lower four bits.
fn q8_join(hi: vec2<u32>, lo: vec2<u32>) -> vec4<u32> {
    return (vec4<u32>(hi.x, hi.x << 4u, hi.y, hi.y << 4u) & vec4<u32>(0xf0f0f0f0u))
        | (vec4<u32>(lo.x, lo.x >> 4u, lo.y, lo.y >> 4u) & vec4<u32>(0x0f0f0f0fu));
}

// Segment `s` of the four shared expert rows in `group`, times `xs`. Unrolled
// by hand: a loop here would keep `xs` out of registers in the whole kernel.
fn shared_rows(group: u32, s: u32) -> vec4<f32> {
    let at = group * (P.cols >> 5u) + s;
    let w = P.shared_off + at * 8u;
    var acc = q8_columns(vec4<f32>(0.0), S0[w], xs[0]);
    acc = q8_columns(acc, S0[w + 1u], xs[1]);
    acc = q8_columns(acc, S0[w + 2u], xs[2]);
    acc = q8_columns(acc, S0[w + 3u], xs[3]);
    acc = q8_columns(acc, S0[w + 4u], xs[4]);
    acc = q8_columns(acc, S0[w + 5u], xs[5]);
    acc = q8_columns(acc, S0[w + 6u], xs[6]);
    acc = q8_columns(acc, S0[w + 7u], xs[7]);
    return q8_scales(S0[P.scales + (at >> 1u)], at) * acc;
}

fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn silu(x: f32) -> f32 { return x * sigmoid(x); }

fn epilogue(sum: f32, row: u32) -> f32 {
    if (P.epilogue == 1u || (P.epilogue == 3u && row < P.epi_rows)) {
        return silu(sum * bitcast<f32>(P.fval));
    }
    if (P.epilogue == 2u) {
        return sigmoid(sum);
    }
    return sum;
}

// Sum `red_a[first .. first + n]` (n a power of two, lanes `first + 0..n`).
fn reduce_a(lane: u32, n: u32) {
    workgroupBarrier();
    for (var stride: u32 = n >> 1u; stride > 0u; stride = stride >> 1u) {
        if ((lane & (n - 1u)) < stride) {
            red_a[lane] = red_a[lane] + red_a[lane + stride];
        }
        workgroupBarrier();
    }
}

fn reduce_ab(lane: u32, n: u32) {
    workgroupBarrier();
    for (var stride: u32 = n >> 1u; stride > 0u; stride = stride >> 1u) {
        if ((lane & (n - 1u)) < stride) {
            red_a[lane] = red_a[lane] + red_a[lane + stride];
            red_b[lane] = red_b[lane] + red_b[lane + stride];
        }
        workgroupBarrier();
    }
}

// Four consecutive rows from `row0`; rows past the end repeat the last one and
// are never stored.
fn four_rows(row0: u32) -> vec4<u32> {
    return min(vec4<u32>(row0) + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(P.rows - 1u));
}

fn is_shared(rank: u32) -> bool {
    return P.shared_rank != 0u && rank % P.n_tokens == P.n_tokens - 1u;
}

// Slot of a rank's expert; the upper half is not zero if it is absent, see
// `expert_resolve` in `qwen4_expert_cache.wgsl`.
fn expert_slot(rank: u32) -> u32 {
    var routed = rank;
    if (P.shared_rank != 0u) {
        routed = rank - rank / P.n_tokens;
    }
    if (P.slot_table == 0u) {
        return routed;
    }
    return Y[P.slot_table - 1u + routed];
}

fn store_weights(at: u32, v: vec4<u32>) {
    B0[at] = v.x;
    B0[at + 1u] = v.y;
    B0[at + 2u] = v.z;
    B0[at + 3u] = v.w;
}

// Copy four rows of `row_words` words from word `at_a` of an absent expert, and
// four from `at_b`, from system RAM to its slot. `lane` is one of `lanes`; a
// barrier has to follow. The latency of a read is long, so a lane has four in
// flight; the last ones may repeat.
fn copy_rows(slot: u32, at_a: u32, at_b: u32, row_words: u32, lane: u32, lanes: u32) {
    let src = ((slot >> 16u) - 1u) * (P.rank_words >> 2u);
    let src_a = src + (at_a >> 2u);
    let src_b = src + (at_b >> 2u);
    let dst = (slot & 0xffffu) * P.rank_words;
    for (var i: u32 = lane; i < row_words; i = i + 2u * lanes) {
        let j = min(i + lanes, row_words - 1u);
        let a0 = HOST[src_a + i];
        let a1 = HOST[src_a + j];
        let b0 = HOST[src_b + i];
        let b1 = HOST[src_b + j];
        store_weights(dst + at_a + i * 4u, a0);
        store_weights(dst + at_a + j * 4u, a1);
        store_weights(dst + at_b + i * 4u, b0);
        store_weights(dst + at_b + j * 4u, b1);
    }
}

// With P.n_tokens == 0 ranks map linearly; otherwise P.n_tokens is the number
// of ranks per token and each token has its own input and output slice.
fn rank_x_off(rank: u32) -> u32 {
    if (P.n_tokens == 0u) {
        return P.x_off + rank * P.x_rank_stride;
    }
    return P.x_off + (rank / P.n_tokens) * P.x_rank_stride + (rank % P.n_tokens) * P.x_inner_stride;
}

fn rank_y_off(rank: u32) -> u32 {
    if (P.n_tokens == 0u) {
        return P.y_off + rank * P.y_rank_stride;
    }
    return P.y_off + (rank / P.n_tokens) * P.y_rank_stride + (rank % P.n_tokens) * P.y_inner_stride;
}

// ---- Output head ----
//
// The head is the largest matrix, and a greedy choice needs only its best row.
// Its weights are stored as two planes, first the upper four bits of all, then the
// lower ones, and three kernels find that row from little more than the first:
//
// - `head_upper` computes estimates of the logits, with 8 as the lower bits.
// - `head_limits` finds a value that the best logit of a token reaches for sure.
//   By the Cauchy-Schwarz inequality, an estimate is off by at most the norm of
//   the neglected bits of the row (`bounds`, with a margin for rounding) times
//   the norm of the activations.
// - `head_refine` replaces the estimates of all rows that may reach the limit by
//   exact logits. The largest logit is then exact, others may be estimates.

// Order-preserving map of finite floats to integers, for `atomicMax`.
fn to_ordered(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    return select(bits | 0x80000000u, ~bits, (bits >> 31u) == 1u);
}

fn from_ordered(v: u32) -> f32 {
    return bitcast<f32>(select(~v, v & 0x7fffffffu, (v >> 31u) == 1u));
}

fn row_estimates(row0: u32, token: u32) -> vec4<f32> {
    let y = P.y_off + token * P.y_rank_stride + row0;
    return bitcast<vec4<f32>>(vec4<u32>(Y[y], Y[y + 1u], Y[y + 2u], Y[y + 3u]));
}

// Whether one of four rows may have the best logit of a token.
fn may_be_best(row0: u32, tokens: u32) -> bool {
    let bounds = bitcast<vec4<f32>>(Q8[P.bounds + (row0 >> 2u)]);
    for (var t: u32 = 0u; t < tokens; t = t + 1u) {
        let limits = P.limits + t * P.y_rank_stride;
        let norm = bitcast<f32>(Y[limits + 1u]);
        // Negated, so that NaN counts as a candidate.
        if (!all(row_estimates(row0, t) + bounds * norm < vec4<f32>(from_ordered(Y[limits])))) {
            return true;
        }
    }
    return false;
}

const LIMIT_ROWS: u32 = 4096u;

// Grid = (rows / LIMIT_ROWS, tokens).
@compute @workgroup_size(256)
fn head_limits(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    var squares: f32 = 0.0;
    let x = (P.x_off + wg.y * P.x_rank_stride) >> 2u;
    for (var i: u32 = lane; i < P.cols >> 2u; i = i + 256u) {
        squares = squares + dot(X[x + i], X[x + i]);
    }
    red_a[lane].x = squares;
    reduce_a(lane, 256u);
    let norm = sqrt(red_a[0].x) * 1.0001;
    workgroupBarrier();
    var best = bitcast<f32>(0xff800000u);
    let y = P.y_off + wg.y * P.y_rank_stride;
    let end = min((wg.x + 1u) * LIMIT_ROWS, P.rows);
    for (var row: u32 = wg.x * LIMIT_ROWS + lane; row < end; row = row + 256u) {
        let bound = bitcast<f32>(Q8[P.bounds + (row >> 2u)][row & 3u]);
        best = max(best, bitcast<f32>(atomicLoad(&Y_MAX[y + row])) - bound * norm);
    }
    red_a[lane].x = best;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red_a[lane].x = max(red_a[lane].x, red_a[lane + stride].x);
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let limits = P.limits + wg.y * P.y_rank_stride;
        atomicMax(&Y_MAX[limits], to_ordered(red_a[0].x));
        if (wg.x == 0u) {
            atomicStore(&Y_MAX[limits + 1u], bitcast<u32>(norm));
        }
    }
}

// ==== Q8 load ====

// The next three sections replace Q8_SEGMENT in the templates below: one
// 32-value segment `s` of QUADS row groups `g@` of packed Q8_0 weights, added to
// `sums[token * QUADS + @]` for every token. They are repeated per group @, the
// step section inside the loop over the eight vec4s of a segment (drivers keep
// unrolled scalars in registers, but not indexed arrays).
let at@ = g@ * segs + s;
var acc@: array<vec4<f32>, TOKENS>;

// ==== Q8 step ====
let v@ = Q8[P.w_word_off + at@ * 8u + k];
let a@ = q8_values(v@.x);
let b@ = q8_values(v@.y);
let c@ = q8_values(v@.z);
let d@ = q8_values(v@.w);
for (var t: u32 = 0u; t < TOKENSu; t = t + 1u) {
    acc@[t] = acc@[t] + a@ * x[t].x + b@ * x[t].y + c@ * x[t].z + d@ * x[t].w;
}

// ==== Q8 finish ====
let scale@ = q8_scales(Q8[P.scales + (at@ >> 1u)], at@);
for (var t: u32 = 0u; t < TOKENSu; t = t + 1u) {
    sums[t * QUADSu + @u] = sums[t * QUADSu + @u] + scale@ * acc@[t];
}

// ==== LANES kernels ====

// Dense projections of TOKENS tokens, grid = rows / ROWS. Each weight is read
// and decoded once and applied to every token, so extra tokens cost arithmetic,
// not bandwidth. The accumulation order of a result depends on LANES only, so
// chunked and single-token results are identical. LANES is the workgroup size:
// wide groups finish projections with few, long rows sooner. ROWS is 4 or 8:
// activations of several tokens overflow the L1 cache when rows are long, and
// more rows per pass halve their traffic. A column is one group of four rows of
// one token; up to WAVE columns are reduced at a time to bound the workgroup
// memory.
var<workgroup> red_NAME: array<vec4<f32>, SLOTS>;

fn store_NAME(sums: ptr<function, array<vec4<f32>, COLUMNS>>, lane: u32, row0: u32) {
    for (var w: u32 = 0u; w < COLUMNSu; w = w + WAVEu) {
        for (var i: u32 = 0u; i < WAVEu; i = i + 1u) {
            if (w + i < COLUMNSu) {
                red_NAME[i * LANESu + lane] = (*sums)[w + i];
            }
        }
        workgroupBarrier();
        // Two rounds: GROUPS partial sums per column, then their total.
        if (lane < WAVEu * GROUPSu) {
            let first = (lane / GROUPSu) * LANESu + (lane % GROUPSu) * SPANu;
            var part = red_NAME[first];
            for (var j: u32 = 1u; j < SPANu; j = j + 1u) {
                part = part + red_NAME[first + j];
            }
            red_NAME[first] = part;
        }
        workgroupBarrier();
        let column = w + lane;
        if (lane < WAVEu && column < COLUMNSu) {
            var sum = red_NAME[lane * LANESu];
            for (var g: u32 = 1u; g < GROUPSu; g = g + 1u) {
                sum = sum + red_NAME[lane * LANESu + g * SPANu];
            }
            let row = row0 + (column % QUADSu) * 4u;
            let yb = P.y_off + (column / QUADSu) * P.y_rank_stride;
            for (var r: u32 = 0u; r < 4u; r = r + 1u) {
                if (row + r < P.rows) {
                    Y[yb + row + r] = bitcast<u32>(epilogue(sum[r], row + r));
                }
            }
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(LANES)
fn denseROWS_q8_0_LANESxTOKENS(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row0 = (wg.x + wg.y * 65535u) * ROWSu;
    if (row0 >= P.rows) {
        return;
    }
    let segs = P.cols >> 5u;
    let g0 = row0 >> 2u;
    // The second group of eight rows may lie past the end.
    let g1 = min(g0 + 1u, (P.rows - 1u) >> 2u);
    let xb = P.x_off >> 2u;
    let xt = P.x_rank_stride >> 2u;
    var sums: array<vec4<f32>, COLUMNS>;
    for (var s: u32 = lane; s < segs; s = s + LANESu) {
        Q8_SEGMENT
    }
    store_NAME(&sums, lane, row0);
}

@compute @workgroup_size(LANES)
fn denseROWS_f32_LANESxTOKENS(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row0 = (wg.x + wg.y * 65535u) * ROWSu;
    if (row0 >= P.rows) {
        return;
    }
    let vecs = P.cols >> 2u;
    let xb = P.x_off >> 2u;
    let xt = P.x_rank_stride >> 2u;
    var sums: array<vec4<f32>, COLUMNS>;
    for (var k: u32 = lane; k < vecs; k = k + LANESu) {
        var x = array<vec4<f32>, TOKENS>();
        for (var t: u32 = 0u; t < TOKENSu; t = t + 1u) {
            x[t] = X[xb + t * xt + k];
        }
        for (var q: u32 = 0u; q < QUADSu; q = q + 1u) {
            let rb = vec4<u32>((P.w_word_off >> 2u) + k) + four_rows(row0 + q * 4u) * vecs;
            let f0 = W4[rb.x];
            let f1 = W4[rb.y];
            let f2 = W4[rb.z];
            let f3 = W4[rb.w];
            for (var t: u32 = 0u; t < TOKENSu; t = t + 1u) {
                let i = t * QUADSu + q;
                sums[i] = sums[i]
                    + vec4<f32>(dot(f0, x[t]), dot(f1, x[t]), dot(f2, x[t]), dot(f3, x[t]));
            }
        }
    }
    store_NAME(&sums, lane, row0);
}

// Same sums as for F32 weights from half as many bytes.
@compute @workgroup_size(LANES)
fn denseROWS_bf16_LANESxTOKENS(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row0 = (wg.x + wg.y * 65535u) * ROWSu;
    if (row0 >= P.rows) {
        return;
    }
    let vecs = P.cols >> 2u;
    let xb = P.x_off >> 2u;
    let xt = P.x_rank_stride >> 2u;
    var sums: array<vec4<f32>, COLUMNS>;
    for (var k: u32 = lane; k < vecs; k = k + LANESu) {
        var x = array<vec4<f32>, TOKENS>();
        for (var t: u32 = 0u; t < TOKENSu; t = t + 1u) {
            x[t] = X[xb + t * xt + k];
        }
        for (var q: u32 = 0u; q < QUADSu; q = q + 1u) {
            let rb = vec4<u32>(P.w_word_off + (k >> 1u))
                + four_rows(row0 + q * 4u) * (vecs >> 1u);
            let f0 = bf16_values(Q8[rb.x], k);
            let f1 = bf16_values(Q8[rb.y], k);
            let f2 = bf16_values(Q8[rb.z], k);
            let f3 = bf16_values(Q8[rb.w], k);
            for (var t: u32 = 0u; t < TOKENSu; t = t + 1u) {
                let i = t * QUADSu + q;
                sums[i] = sums[i]
                    + vec4<f32>(dot(f0, x[t]), dot(f1, x[t]), dot(f2, x[t]), dot(f3, x[t]));
            }
        }
    }
    store_NAME(&sums, lane, row0);
}

// ==== HEAD kernels ====

// Output head of TOKENS tokens, grid = rows / 4: `head_exact` (all logits),
// `head_upper` and `head_refine`, see "Output head" above.
@compute @workgroup_size(32)
fn head_MODE_xTOKENS(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row0 = (wg.x + wg.y * 65535u) * 4u;
    if (row0 >= P.rows) {
        return;
    }
    PRELUDE
    let segs = P.cols >> 5u;
    let xb = P.x_off >> 2u;
    let xt = P.x_rank_stride >> 2u;
    var sums: array<vec4<f32>, TOKENS>;
    for (var s: u32 = lane; s < segs; s = s + 32u) {
        let at = (row0 >> 2u) * segs + s;
        // The compiler sets the implied zeros of a variable only once, not per round.
        var acc = array<vec4<f32>, TOKENS>();
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let hi = Q8[P.w_word_off + at * 4u + k];
            let lo = LOWER;
            let v0 = q8_join(hi.xy, lo.xy);
            let v1 = q8_join(hi.zw, lo.zw);
            let a0 = q8_values(v0.x);
            let b0 = q8_values(v0.y);
            let c0 = q8_values(v0.z);
            let d0 = q8_values(v0.w);
            let a1 = q8_values(v1.x);
            let b1 = q8_values(v1.y);
            let c1 = q8_values(v1.z);
            let d1 = q8_values(v1.w);
            for (var t: u32 = 0u; t < TOKENSu; t = t + 1u) {
                let x0 = X[xb + t * xt + s * 8u + 2u * k];
                let x1 = X[xb + t * xt + s * 8u + 2u * k + 1u];
                acc[t] = acc[t] + a0 * x0.x + b0 * x0.y + c0 * x0.z + d0 * x0.w;
                acc[t] = acc[t] + a1 * x1.x + b1 * x1.y + c1 * x1.z + d1 * x1.w;
            }
        }
        let scale = q8_scales(Q8[P.scales + (at >> 1u)], at);
        for (var t: u32 = 0u; t < TOKENSu; t = t + 1u) {
            sums[t] = sums[t] + scale * acc[t];
        }
    }
    store_NAME(&sums, lane, row0);
}

// ==== TOKENS kernels ====

// Hyper-connection up projection + sigmoid + stream mix for TOKENS tokens, grid =
// hidden / 4: out[d] = sum_s sigmoid(dot(W[s * hidden + d], low)) * xnorm[s, d]
// / streams. X = low-rank input, Y = xnorm, Z = mixed output; eight lanes per
// stream (at most four streams).
@compute @workgroup_size(32)
fn hc_up_mix4_q8_0_xTOKENS(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let d0 = wg.x * 4u;
    if (d0 >= P.rows) {
        return;
    }
    let streams = P.rank_words;
    let stream = lane >> 3u;
    let segs = P.cols >> 5u;
    let xb = P.x_off >> 2u;
    let xt = P.x_rank_stride >> 2u;
    var sums: array<vec4<f32>, TOKENS>;
    if (stream < streams) {
        let g0 = (stream * P.rows + d0) >> 2u;
        for (var s: u32 = lane & 7u; s < segs; s = s + 8u) {
            Q8_SEGMENT
        }
    }
    for (var t: u32 = 0u; t < TOKENSu; t = t + 1u) {
        red_a[t * 32u + lane] = sums[t];
    }
    workgroupBarrier();
    let t = lane >> 2u;
    let st = lane & 3u;
    let td = t * P.x_rank_stride;
    if (t < TOKENSu && st < streams) {
        let first = t * 32u + st * 8u;
        var sum = red_a[first];
        for (var j: u32 = 1u; j < 8u; j = j + 1u) {
            sum = sum + red_a[first + j];
        }
        let at = P.w2_off + td + st * P.rows + d0;
        let norm = vec4<f32>(
            bitcast<f32>(Y[at]), bitcast<f32>(Y[at + 1u]),
            bitcast<f32>(Y[at + 2u]), bitcast<f32>(Y[at + 3u]));
        red_a[first] = vec4<f32>(
            sigmoid(sum.x), sigmoid(sum.y), sigmoid(sum.z), sigmoid(sum.w)) * norm;
    }
    workgroupBarrier();
    if (t < TOKENSu && d0 + st < P.rows) {
        var acc: f32 = 0.0;
        for (var i: u32 = 0u; i < streams; i = i + 1u) {
            acc = acc + red_a[t * 32u + i * 8u][st];
        }
        Z[P.y_off + td + d0 + st] = bitcast<u32>(acc / f32(streams));
    }
}

// ==== KIND kernels ====

// Expert gate and up projections with fused SiLU(gate) * up, grid = (rows / 4,
// ranks). Gate and up share the activation segment as well.
@compute @workgroup_size(32)
fn experts_gate_up4_KIND(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row0 = wg.x * 4u;
    let rank = wg.y;
    if (row0 >= P.rows) {
        return;
    }
    let segs = P.cols >> 5u;
    let xb = rank_x_off(rank) >> 2u;
    let shared_expert = is_shared(rank);
    let row_words = row_words_KIND(P.cols);
    var slot: u32 = 0u;
    if (!shared_expert) {
        slot = expert_slot(rank);
        if (slot > 0xffffu) {
            let at = row0 * row_words;
            copy_rows(slot, P.w_word_off + at, P.w2_off + at, row_words, lane, 32u);
        }
    }
    storageBarrier();
    let base = vec4<u32>((slot & 0xffffu) * P.rank_words) + four_rows(row0) * row_words;
    let gb = base + vec4<u32>(P.w_word_off);
    let ub = base + vec4<u32>(P.w2_off);
    var g = vec4<f32>(0.0);
    var u = vec4<f32>(0.0);
    if (shared_expert) {
        for (var s: u32 = lane; s < segs; s = s + 32u) {
            load_x(xb + s * 8u);
            g = g + shared_rows(wg.x, s);
            u = u + shared_rows(P.shared_up + wg.x, s);
        }
    } else {
        for (var s: u32 = lane; s < segs; s = s + 32u) {
            load_x(xb + s * 8u);
            g = g + vec4<f32>(
                dot32_KIND(gb.x, s), dot32_KIND(gb.y, s),
                dot32_KIND(gb.z, s), dot32_KIND(gb.w, s));
            u = u + vec4<f32>(
                dot32_KIND(ub.x, s), dot32_KIND(ub.y, s),
                dot32_KIND(ub.z, s), dot32_KIND(ub.w, s));
        }
    }
    red_a[lane] = g;
    red_b[lane] = u;
    reduce_ab(lane, 32u);
    if (lane == 0u) {
        let yb = rank_y_off(rank) + row0;
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            if (row0 + r < P.rows) {
                Y[yb + r] = bitcast<u32>(silu(red_a[0][r]) * red_b[0][r]);
            }
        }
    }
}

// Expert down projection, grid = (rows / 8, ranks): two groups of 16 lanes,
// four rows each (a 512-column row has only 16 segments).
@compute @workgroup_size(32)
fn experts_down8_KIND(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row0 = wg.x * 8u + (lane >> 4u) * 4u;
    let rank = wg.y;
    let segs = P.cols >> 5u;
    let xb = rank_x_off(rank) >> 2u;
    let shared_expert = is_shared(rank);
    let row_words = row_words_KIND(P.cols);
    var slot: u32 = 0u;
    if (!shared_expert) {
        slot = expert_slot(rank);
        if (slot > 0xffffu) {
            // Both groups of four rows.
            let at = P.w_word_off + wg.x * 8u * row_words;
            copy_rows(slot, at, min(at + 4u * row_words, P.w_word_off + (P.rows - 4u) * row_words), row_words, lane, 32u);
        }
    }
    storageBarrier();
    var sum = vec4<f32>(0.0);
    if (row0 < P.rows && shared_expert) {
        for (var s: u32 = lane & 15u; s < segs; s = s + 16u) {
            load_x(xb + s * 8u);
            sum = sum + shared_rows(row0 >> 2u, s);
        }
    } else if (row0 < P.rows) {
        let rb = vec4<u32>((slot & 0xffffu) * P.rank_words + P.w_word_off)
            + four_rows(row0) * row_words;
        for (var s: u32 = lane & 15u; s < segs; s = s + 16u) {
            load_x(xb + s * 8u);
            sum = sum + vec4<f32>(
                dot32_KIND(rb.x, s), dot32_KIND(rb.y, s),
                dot32_KIND(rb.z, s), dot32_KIND(rb.w, s));
        }
    }
    red_a[lane] = sum;
    reduce_a(lane, 16u);
    if ((lane & 15u) == 0u) {
        let yb = rank_y_off(rank) + row0;
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            if (row0 + r < P.rows) {
                Y[yb + r] = bitcast<u32>(red_a[lane][r]);
            }
        }
    }
}
