// Qwen4 (`qwen4exp`) scalar F32 weight kernels, for tensors stored as F32/BF16
// whose shape or offsets rule out the vec4 kernels of `qwen4_quant.wgsl`.
//
// Shared bind-group layout of the Qwen4 GPU backend (all kernels share it):
//   binding 0: uniform parameters (GemvParams, 24 u32 words, for weight kernels;
//              OpsParams, 32 u32 words, for elementwise and state kernels)
//   bindings 1..8: eight storage buffers whose roles are per-kernel; unused
//              bindings are bound to a dummy buffer.
//
// One warp computes one output row. Expert kernels use `grid = (rows, ranks)`,
// where a rank selects an expert directly or through the slot table.

struct GemvParams {
    rows: u32,
    cols: u32,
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
    // 0, or 1 + word offset in B2 of the per-rank expert slot table.
    slot_table: u32,
    _p5: u32,
    _p6: u32,
    _p7: u32,
    _p8: u32,
    _p9: u32,
    _p10: u32,
    _p11: u32,
    _p12: u32,
};

@group(0) @binding(0) var<uniform> P: GemvParams;
@group(0) @binding(1) var<storage, read_write> B0: array<u32>;
@group(0) @binding(2) var<storage, read_write> B1: array<u32>;
@group(0) @binding(3) var<storage, read_write> B2: array<u32>;
@group(0) @binding(4) var<storage, read_write> B3: array<u32>;

var<workgroup> red: array<f32, 32>;
var<workgroup> red2: array<f32, 32>;
var<workgroup> red_b: array<f32, 256>;

fn fp(v: u32) -> f32 { return bitcast<f32>(v); }
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn silu(x: f32) -> f32 { return x * sigmoid(x); }
fn xf(idx: u32) -> f32 { return bitcast<f32>(B1[idx]); }

fn warp_reduce_store(sum: f32, lane: u32, dst: u32, row: u32) {
    red[lane] = sum;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        var v = red[0];
        if (P.epilogue == 1u || (P.epilogue == 3u && row < P.epi_rows)) {
            v = silu(v * fp(P.fval));
        } else if (P.epilogue == 2u) {
            v = sigmoid(v);
        }
        B2[dst] = bitcast<u32>(v);
    }
}

fn warp_reduce_pair_store(g: f32, u: f32, lane: u32, dst: u32) {
    red[lane] = g;
    red2[lane] = u;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride];
            red2[lane] = red2[lane] + red2[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        B2[dst] = bitcast<u32>(silu(red[0]) * red2[0]);
    }
}

// ---- F32 weights (BF16 dense tensors are converted to f32 at upload) ----
fn f32_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    var sum: f32 = 0.0;
    for (var k: u32 = lane; k < cols; k = k + 32u) {
        sum = sum + bitcast<f32>(B0[rb + k]) * xf(xb + k);
    }
    return sum;
}

fn xnorm_at(idx: u32) -> f32 { return bitcast<f32>(B2[idx]); }

// Fused hyper-connection up GEMV + sigmoid + stream mix: for every hidden
// index `d`, compute sum_s sigmoid(dot(W[s*hidden+d], low)) * xnorm[s*hidden+d]
// divided by `streams`. B0 = up weight, B1 = low input, B2 = xnorm,
// B3 = out mixed. P.rows = hidden, P.cols = lowrank, P.x_off = low offset,
// P.w2_off = xnorm offset, P.y_off = mixed offset, P.rank_words = streams.
// Each warp handles one hidden index with 8 lanes per stream segment (all 32
// lanes active for the 4-stream architecture) and the same 4/2/1 reduction
// tree order as `warp_reduce_store`.
@compute @workgroup_size(32)
fn hc_up_mix_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let d = wg.x;
    if (d >= P.rows) { return; }
    let td = wg.y * P.x_rank_stride;
    let streams = P.rank_words;
    let hidden = P.rows;
    let s = lane >> 3u;
    let sub = lane & 7u;
    var sum: f32 = 0.0;
    if (s < streams) {
        let row = s * hidden + d;
        let rb = P.w_word_off + row * P.cols;
        for (var k: u32 = sub; k < P.cols; k = k + 8u) {
            sum = sum + bitcast<f32>(B0[rb + k]) * xf(P.x_off + td + k);
        }
    }
    red[lane] = sum;
    workgroupBarrier();
    if (sub < 4u) { red[lane] = red[lane] + red[lane + 4u]; }
    workgroupBarrier();
    if (sub < 2u) { red[lane] = red[lane] + red[lane + 2u]; }
    workgroupBarrier();
    if (sub < 1u) { red[lane] = red[lane] + red[lane + 1u]; }
    workgroupBarrier();
    if (lane == 0u) {
        var acc: f32 = 0.0;
        for (var st: u32 = 0u; st < streams; st = st + 1u) {
            acc = acc + sigmoid(red[st * 8u]) * xnorm_at(P.w2_off + td + st * hidden + d);
        }
        B3[P.y_off + td + d] = bitcast<u32>(acc / f32(streams));
    }
}

// ---- Batched dense GEMM (one row loaded once, applied to up to 8 tokens) ----
// B0 = weights, B1 = input [tokens, stride], B2 = output [tokens, stride].
// P.rows/P.cols/P.w_word_off as in GEMV; P.x_off/P.y_off = token-0 offsets;
// P.x_rank_stride/P.y_rank_stride = per-token word strides; P.n_tokens = M.
// Also used for single tokens, so chunked and single-token results match.
@compute @workgroup_size(32)
fn gemm_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + row * P.cols;
    let m = P.n_tokens;
    var acc: array<f32, 8>;
    for (var t: u32 = 0u; t < m; t = t + 1u) {
        acc[t] = 0.0;
    }
    for (var k: u32 = lane; k < P.cols; k = k + 32u) {
        let w = bitcast<f32>(B0[rb + k]);
        for (var t: u32 = 0u; t < m; t = t + 1u) {
            acc[t] = acc[t] + w * xf(P.x_off + t * P.x_rank_stride + k);
        }
    }
    for (var t: u32 = 0u; t < m; t = t + 1u) {
        red_b[t * 32u + lane] = acc[t];
    }
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            for (var t: u32 = 0u; t < m; t = t + 1u) {
                red_b[t * 32u + lane] = red_b[t * 32u + lane] + red_b[t * 32u + lane + stride];
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        for (var t: u32 = 0u; t < m; t = t + 1u) {
            var v = red_b[t * 32u];
            if (P.epilogue == 1u || (P.epilogue == 3u && row < P.epi_rows)) {
                v = silu(v * fp(P.fval));
            } else if (P.epilogue == 2u) {
                v = sigmoid(v);
            }
            B2[P.y_off + t * P.y_rank_stride + row] = bitcast<u32>(v);
        }
    }
}

fn expert_base(rank: u32) -> u32 {
    if (P.slot_table == 0u) {
        return rank * P.rank_words;
    }
    return B2[P.slot_table - 1u + rank] * P.rank_words;
}

// Expert rank offsets: with P.n_tokens == 0 the rank maps linearly
// (single-token routed ranks and shared-expert token ranks); with P.n_tokens
// == top_k the rank is a (token, rank-in-token) pair and each token gets its
// own input/output slice via the token and inner strides.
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

// ---- Rank-batched expert kernels (grid = (rows, ranks)) ----
// Gate+up product with fused SiLU(gate)*up output, one dispatch for all ranks.

@compute @workgroup_size(32)
fn experts_gate_up_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = expert_base(rank) + row * P.cols;
    let xb = rank_x_off(rank);
    let g = f32_row(rb + P.w_word_off, P.cols, xb, lane);
    let u = f32_row(rb + P.w2_off, P.cols, xb, lane);
    warp_reduce_pair_store(g, u, lane, rank_y_off(rank) + row);
}

// Down projection for all ranks, writing an unweighted per-rank slice.

@compute @workgroup_size(32)
fn experts_down_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = expert_base(rank) + P.w_word_off + row * P.cols;
    let xb = rank_x_off(rank);
    let sum = f32_row(rb, P.cols, xb, lane);
    warp_reduce_store(sum, lane, rank_y_off(rank) + row, row);
}
