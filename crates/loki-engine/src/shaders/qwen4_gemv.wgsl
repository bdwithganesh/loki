// Qwen4 (`qwen4exp`) raw-quantized GEMV kernels.
//
// Shared bind-group layout of the Qwen4 GPU backend:
//   binding 0: uniform GemvParams (24 u32 words)
//   binding 1 (B0): weights (raw GGUF quant bytes or f32 words)
//   binding 2 (B1): input activation vector (f32 words)
//   binding 3 (B2): output vector (f32 words)
//   bindings 4..8: unused placeholders bound to a dummy buffer.
//
// Generic `gemv_<kind>` kernels (Q8_0 and F32 dense weights only) use one warp
// per output row with a 2-D row grid (`row = wg.x + wg.y * 65535`). K-quant
// decoders are exposed only through the rank-batched expert kernels. The routed/shared expert kernels
// (`experts_gate_up_<kind>`, `experts_down_<kind>`) use `grid = (rows, ranks)`:
// `rank = wg.y` selects an expert slot via `rank * rank_words`, so one
// dispatch processes all top-k experts and fills the GPU.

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
    _p4: u32,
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
@group(0) @binding(5) var<storage, read_write> B4: array<u32>;
@group(0) @binding(6) var<storage, read_write> B5: array<u32>;
@group(0) @binding(7) var<storage, read_write> B6: array<u32>;
@group(0) @binding(8) var<storage, read_write> B7: array<u32>;

var<workgroup> red: array<f32, 32>;
var<workgroup> red2: array<f32, 32>;
var<workgroup> red_b: array<f32, 256>;

fn fp(v: u32) -> f32 { return bitcast<f32>(v); }
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn silu(x: f32) -> f32 { return x * sigmoid(x); }
fn xf(idx: u32) -> f32 { return bitcast<f32>(B1[idx]); }

fn byte_at(base: u32, off: u32) -> u32 {
    return (B0[base + (off >> 2u)] >> ((off & 3u) * 8u)) & 0xffu;
}

fn u16_at(base: u32, off: u32) -> u32 {
    let w = base + (off >> 2u);
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return B0[w] & 0xffffu;
    }
    if (sh == 16u) {
        return (B0[w] >> 16u) & 0xffffu;
    }
    let lo = B0[w] >> sh;
    let hi = B0[w + 1u] << (32u - sh);
    return (lo | hi) & 0xffffu;
}

fn u32_at(base: u32, off: u32) -> u32 {
    let w = base + (off >> 2u);
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return B0[w];
    }
    return (B0[w] >> sh) | (B0[w + 1u] << (32u - sh));
}

fn f16_at(base: u32, off: u32) -> f32 {
    return unpack2x16float(u16_at(base, off)).x;
}

fn signed_i8(b: u32) -> i32 {
    let v = i32(b);
    if (b >= 128u) {
        return v - 256;
    }
    return v;
}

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

// Broadcast-reducing warp sum (same 16..1 tree order as warp_reduce_store)
// for kernels that need the reduced value on every lane.
fn warp_reduce_bcast(sum: f32, lane: u32) -> f32 {
    red[lane] = sum;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride];
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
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

// ---- Q8_0 (34-byte blocks: f16 scale + 32 signed i8) ----
fn q8_0_dot_block(rb: u32, bo: u32, xb: u32) -> f32 {
    let d = f16_at(rb, bo);
    var acc: f32 = 0.0;
    for (var g: u32 = 0u; g < 8u; g = g + 1u) {
        let w = u32_at(rb, bo + 2u + g * 4u);
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let q = signed_i8((w >> (k * 8u)) & 0xffu);
            acc = acc + f32(q) * xf(xb + g * 4u + k);
        }
    }
    return acc * d;
}

fn q8_0_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let nblocks = cols >> 5u;
    var sum: f32 = 0.0;
    for (var b: u32 = lane; b < nblocks; b = b + 32u) {
        sum = sum + q8_0_dot_block(rb, b * 34u, xb + b * 32u);
    }
    return sum;
}

@compute @workgroup_size(32)
fn gemv_q8_0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let nblocks = P.cols >> 5u;
    let rb = P.w_word_off + (row * nblocks * 34u) / 4u;
    let sum = q8_0_row(rb, P.cols, P.x_off, lane);
    warp_reduce_store(sum, lane, P.y_off + row, row);
}

// ---- F32 weights (BF16 dense tensors are converted to f32 at upload) ----
fn f32_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    var sum: f32 = 0.0;
    for (var k: u32 = lane; k < cols; k = k + 32u) {
        sum = sum + bitcast<f32>(B0[rb + k]) * xf(xb + k);
    }
    return sum;
}

@compute @workgroup_size(32)
fn gemv_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + row * P.cols;
    let sum = f32_row(rb, P.cols, P.x_off, lane);
    warp_reduce_store(sum, lane, P.y_off + row, row);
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
fn hc_up_mix_q8_0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let d = wg.x;
    if (d >= P.rows) { return; }
    let td = wg.y * P.x_rank_stride;
    let streams = P.rank_words;
    let hidden = P.rows;
    let nblocks = P.cols >> 5u;
    let s = lane >> 3u;
    let sub = lane & 7u;
    var sum: f32 = 0.0;
    if (s < streams) {
        let row = s * hidden + d;
        let rb = P.w_word_off + (row * nblocks * 34u) / 4u;
        for (var b: u32 = sub; b < nblocks; b = b + 8u) {
            sum = sum + q8_0_dot_block(rb, b * 34u, P.x_off + td + b * 32u);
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

// ---- Q4_K (144-byte super-block = 36 words) ----
fn scale_min_k4(bb: u32, j: u32) -> vec2<f32> {
    var sc: u32 = 0u;
    var mn: u32 = 0u;
    if (j < 4u) {
        sc = byte_at(bb, 4u + j) & 63u;
        mn = byte_at(bb, 8u + j) & 63u;
    } else {
        sc = (byte_at(bb, 8u + j) & 0xfu) | ((byte_at(bb, j) >> 6u) << 4u);
        mn = (byte_at(bb, 8u + j) >> 4u) | ((byte_at(bb, 4u + j) >> 6u) << 4u);
    }
    return vec2<f32>(f32(sc), f32(mn));
}

fn q4k_dot8(rb: u32, b: u32, lane: u32, xb: u32) -> f32 {
    let j = lane >> 2u;
    let lpos = (lane & 3u) * 8u;
    let bb = rb + b * 36u;
    let dm = unpack2x16float(B0[bb]);
    let sc = scale_min_k4(bb, j);
    let dsc = dm.x * sc.x;
    let dmn = dm.y * sc.y;
    let off = 16u + (j >> 1u) * 32u + lpos;
    let w0 = B0[bb + (off >> 2u)];
    let w1 = B0[bb + (off >> 2u) + 1u];
    let shift = (j & 1u) * 4u;
    var sum: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let sel = select(w1, w0, k < 4u);
        let qbyte = (sel >> ((k & 3u) * 8u)) & 0xffu;
        let nib = (qbyte >> shift) & 0xfu;
        let w = dsc * f32(nib) - dmn;
        sum = sum + w * xf(xb + k);
    }
    return sum;
}

fn q4k_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let chunks = cols >> 8u;
    var sum: f32 = 0.0;
    for (var b: u32 = 0u; b < chunks; b = b + 1u) {
        sum = sum + q4k_dot8(rb, b, lane, xb + b * 256u + lane * 8u);
    }
    return sum;
}


// ---- Q5_K (176-byte super-block = 44 words) ----
fn q5k_dot8(rb: u32, b: u32, lane: u32, xb: u32) -> f32 {
    let j = lane >> 2u;
    let lpos = (lane & 3u) * 8u;
    let bb = rb + b * 44u;
    let dm = unpack2x16float(B0[bb]);
    let sc = scale_min_k4(bb, j);
    let dsc = dm.x * sc.x;
    let dmn = dm.y * sc.y;
    let qh_off = 16u + lpos;
    let qs_off = 48u + (j >> 1u) * 32u + lpos;
    let q0 = B0[bb + (qh_off >> 2u)];
    let q1 = B0[bb + (qh_off >> 2u) + 1u];
    let w0 = B0[bb + (qs_off >> 2u)];
    let w1 = B0[bb + (qs_off >> 2u) + 1u];
    let shift = (j & 1u) * 4u;
    var sum: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let q_sel = select(q1, q0, k < 4u);
        let w_sel = select(w1, w0, k < 4u);
        let qbyte = (q_sel >> ((k & 3u) * 8u)) & 0xffu;
        let wbyte = (w_sel >> ((k & 3u) * 8u)) & 0xffu;
        let nib = (wbyte >> shift) & 0xfu;
        let hi = (qbyte >> j) & 1u;
        let w = dsc * f32(nib | (hi << 4u)) - dmn;
        sum = sum + w * xf(xb + k);
    }
    return sum;
}

fn q5k_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let chunks = cols >> 8u;
    var sum: f32 = 0.0;
    for (var b: u32 = 0u; b < chunks; b = b + 1u) {
        sum = sum + q5k_dot8(rb, b, lane, xb + b * 256u + lane * 8u);
    }
    return sum;
}


// ---- Q6_K (210-byte super-block) ----
fn q6k_dot8(rb: u32, b: u32, lane: u32, xb: u32) -> f32 {
    let j = lane >> 2u;
    let lpos = (lane & 3u) * 8u;
    let bo = b * 210u;
    let half = j >> 2u;
    let quarter = j & 3u;
    let is_idx = lpos >> 4u;
    var ql_add: u32 = 0u;
    if ((quarter & 1u) == 1u) {
        ql_add = 32u;
    }
    var ql_shift: u32 = 0u;
    if (quarter >= 2u) {
        ql_shift = 4u;
    }
    let ql_off = bo + half * 64u + lpos + ql_add;
    let qh_off = bo + 128u + half * 32u + lpos;
    let sc_off = bo + 192u + half * 8u + is_idx + quarter * 2u;
    let qhi_shift = quarter * 2u;
    let ql0 = u32_at(rb, ql_off);
    let ql1 = u32_at(rb, ql_off + 4u);
    let qh0 = u32_at(rb, qh_off);
    let qh1 = u32_at(rb, qh_off + 4u);
    let d = f16_at(rb, bo + 208u);
    let sc = signed_i8(byte_at(rb, sc_off));
    let dscale = d * f32(sc);
    var sum: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let qlw = select(ql1, ql0, k < 4u);
        let qhw = select(qh1, qh0, k < 4u);
        let qlb = (qlw >> ((k & 3u) * 8u)) & 0xffu;
        let qhb = (qhw >> ((k & 3u) * 8u)) & 0xffu;
        let qv = i32(((qlb >> ql_shift) & 0xfu) | (((qhb >> qhi_shift) & 3u) << 4u)) - 32;
        sum = sum + dscale * f32(qv) * xf(xb + k);
    }
    return sum;
}

fn q6k_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let chunks = cols >> 8u;
    var sum: f32 = 0.0;
    for (var b: u32 = 0u; b < chunks; b = b + 1u) {
        sum = sum + q6k_dot8(rb, b, lane, xb + b * 256u + lane * 8u);
    }
    return sum;
}


// ---- Batched dense GEMM (one row loaded once, applied to up to 8 tokens) ----
// B0 = weights, B1 = input [tokens, stride], B2 = output [tokens, stride].
// P.rows/P.cols/P.w_word_off as in GEMV; P.x_off/P.y_off = token-0 offsets;
// P.x_rank_stride/P.y_rank_stride = per-token word strides; P.n_tokens = M.
// Each row is processed by one warp and reduced with the same 16..1 tree as
// `warp_reduce_store`, so every token's result matches the single-token GEMV
// bit-for-bit.
@compute @workgroup_size(32)
fn gemm_q8_0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let nblocks = P.cols >> 5u;
    let rb = P.w_word_off + (row * nblocks * 34u) / 4u;
    let m = P.n_tokens;
    var acc: array<f32, 8>;
    var blk: array<f32, 8>;
    for (var t: u32 = 0u; t < m; t = t + 1u) {
        acc[t] = 0.0;
    }
    for (var b: u32 = lane; b < nblocks; b = b + 32u) {
        let d = f16_at(rb, b * 34u);
        for (var t: u32 = 0u; t < m; t = t + 1u) {
            blk[t] = 0.0;
        }
        for (var g: u32 = 0u; g < 8u; g = g + 1u) {
            let w = u32_at(rb, b * 34u + 2u + g * 4u);
            for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                let q = f32(signed_i8((w >> (k * 8u)) & 0xffu));
                let col = b * 32u + g * 4u + k;
                for (var t: u32 = 0u; t < m; t = t + 1u) {
                    blk[t] = blk[t] + q * xf(P.x_off + t * P.x_rank_stride + col);
                }
            }
        }
        for (var t: u32 = 0u; t < m; t = t + 1u) {
            acc[t] = acc[t] + blk[t] * d;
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
fn experts_gate_up_q8_0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = rank * P.rank_words;
    let stride = (row * (P.cols >> 5u) * 34u) / 4u;
    let xb = rank_x_off(rank);
    let g = q8_0_row(rb + P.w_word_off + stride, P.cols, xb, lane);
    let u = q8_0_row(rb + P.w2_off + stride, P.cols, xb, lane);
    warp_reduce_pair_store(g, u, lane, rank_y_off(rank) + row);
}

@compute @workgroup_size(32)
fn experts_gate_up_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = rank * P.rank_words + row * P.cols;
    let xb = rank_x_off(rank);
    let g = f32_row(rb + P.w_word_off, P.cols, xb, lane);
    let u = f32_row(rb + P.w2_off, P.cols, xb, lane);
    warp_reduce_pair_store(g, u, lane, rank_y_off(rank) + row);
}

@compute @workgroup_size(32)
fn experts_gate_up_q4k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = rank * P.rank_words + row * (P.cols >> 8u) * 36u;
    let xb = rank_x_off(rank);
    let g = q4k_row(rb + P.w_word_off, P.cols, xb, lane);
    let u = q4k_row(rb + P.w2_off, P.cols, xb, lane);
    warp_reduce_pair_store(g, u, lane, rank_y_off(rank) + row);
}

@compute @workgroup_size(32)
fn experts_gate_up_q5k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = rank * P.rank_words + row * (P.cols >> 8u) * 44u;
    let xb = rank_x_off(rank);
    let g = q5k_row(rb + P.w_word_off, P.cols, xb, lane);
    let u = q5k_row(rb + P.w2_off, P.cols, xb, lane);
    warp_reduce_pair_store(g, u, lane, rank_y_off(rank) + row);
}

@compute @workgroup_size(32)
fn experts_gate_up_q6k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = rank * P.rank_words + row * ((P.cols >> 8u) * 210u / 4u);
    let xb = rank_x_off(rank);
    let g = q6k_row(rb + P.w_word_off, P.cols, xb, lane);
    let u = q6k_row(rb + P.w2_off, P.cols, xb, lane);
    warp_reduce_pair_store(g, u, lane, rank_y_off(rank) + row);
}

// Down projection for all ranks, writing an unweighted per-rank slice.

@compute @workgroup_size(32)
fn experts_down_q8_0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = rank * P.rank_words + P.w_word_off + (row * (P.cols >> 5u) * 34u) / 4u;
    let xb = rank_x_off(rank);
    let sum = q8_0_row(rb, P.cols, xb, lane);
    warp_reduce_store(sum, lane, rank_y_off(rank) + row, row);
}

@compute @workgroup_size(32)
fn experts_down_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = rank * P.rank_words + P.w_word_off + row * P.cols;
    let xb = rank_x_off(rank);
    let sum = f32_row(rb, P.cols, xb, lane);
    warp_reduce_store(sum, lane, rank_y_off(rank) + row, row);
}

@compute @workgroup_size(32)
fn experts_down_q4k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = rank * P.rank_words + P.w_word_off + row * (P.cols >> 8u) * 36u;
    let xb = rank_x_off(rank);
    let sum = q4k_row(rb, P.cols, xb, lane);
    warp_reduce_store(sum, lane, rank_y_off(rank) + row, row);
}

@compute @workgroup_size(32)
fn experts_down_q5k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = rank * P.rank_words + P.w_word_off + row * (P.cols >> 8u) * 44u;
    let xb = rank_x_off(rank);
    let sum = q5k_row(rb, P.cols, xb, lane);
    warp_reduce_store(sum, lane, rank_y_off(rank) + row, row);
}

@compute @workgroup_size(32)
fn experts_down_q6k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) { return; }
    let rb = rank * P.rank_words + P.w_word_off + row * ((P.cols >> 8u) * 210u / 4u);
    let xb = rank_x_off(rank);
    let sum = q6k_row(rb, P.cols, xb, lane);
    warp_reduce_store(sum, lane, rank_y_off(rank) + row, row);
}
