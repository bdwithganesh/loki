// GLM-5.3-Flash (`glm5-next`) raw-quantized GEMV / head-projection and
// rank-batched routed-expert kernels.
//
// Shared bind group layout (the GLM5 ops/gemv universal layout):
//   binding 0: uniform GemvParams (24 u32 words, dynamic offset)
//   binding 1 (B0): weight buffer (raw GGUF bytes for the tensor)
//   binding 2 (B1): input activations (f32 words)
//   binding 3 (B2): output buffer (f32 words)
//   binding 4 (B3): IQ lookup table words (0..32 sign-table words, 32..288
//                   IQ3_XXS grid words; bound to a dummy for other kinds)
//   bindings 5..8: dummy storage buffers
//
// Entry points:
//   gemv_<kind>              one warp per output row (dense projections/head)
//   head_gemv_<kind>         per-head GEMV over `heads` contiguous blocks of
//                            `rows x cols` weights (MLA k_b / v_b)
//   experts_gate_up_<kind>   rank-batched gate+up over `top_k` active expert
//                            slots with fused clamped SwiGLU
//   experts_down_<kind>      rank-batched down projection over active slots
//
// Supported kinds: q8_0, f32, q3k, q4k, q6k, iq3_xxs, iq4_xs (the seven
// storage types present in the reference UD-Q3_K_XL checkpoint plus F32 for
// synthetic fixtures).

struct GemvParams {
    rows: u32,
    cols: u32,
    w_word_off: u32,
    x_off: u32,
    y_off: u32,
    clamp_bits: u32,
    w2_off: u32,
    rank_words: u32,
    x_rank_stride: u32,
    y_rank_stride: u32,
    head_words: u32,
    x_step: u32,
    y_step: u32,
    first_token: u32,
    _p3: u32,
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

// The token of this invocation: `z` of the dense kernels counts tokens, whose
// inputs and outputs are `x_step` and `y_step` apart.
var<private> token: u32;

fn fp(v: u32) -> f32 {
    return bitcast<f32>(v);
}
fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}
fn silu(x: f32) -> f32 {
    return x * sigmoid(x);
}
fn xf(idx: u32) -> f32 {
    return bitcast<f32>(B1[idx + token * P.x_step]);
}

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

fn warp_reduce_store(sum: f32, lane: u32, dst: u32) {
    red[lane] = sum;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        B2[dst + token * P.y_step] = bitcast<u32>(red[0]);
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

// ---- F32 weights (stored raw as f32 bits in words) ----
fn f32_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    var sum: f32 = 0.0;
    for (var k: u32 = lane; k < cols; k = k + 32u) {
        sum = sum + bitcast<f32>(B0[rb + k]) * xf(xb + k);
    }
    return sum;
}

// ---- Q4_K (144-byte super-block = 36 words; 256 values) ----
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

// ---- Q6_K (210-byte super-block; 256 values) ----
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

// ---- Q3_K (110-byte super-block; 256 values) ----
fn q3k_scale(word0: u32, word1: u32, tmp: u32, g: u32) -> f32 {
    let w0 = (word0 & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4u);
    let w1 = (word1 & 0x0f0f0f0fu) | (((tmp >> 2u) & 0x03030303u) << 4u);
    let w2 = ((word0 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 4u) & 0x03030303u) << 4u);
    let w3 = ((word1 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 6u) & 0x03030303u) << 4u);
    var w: u32 = w0;
    if (g >= 4u) {
        w = w1;
    }
    if (g >= 8u) {
        w = w2;
    }
    if (g >= 12u) {
        w = w3;
    }
    let byte = (w >> ((g & 3u) * 8u)) & 0xffu;
    return f32(signed_i8(byte) - 32);
}

fn q3k_dot8(row: u32, x_base: u32, gidx: u32, lane: u32) -> f32 {
    let b = gidx >> 8u;
    let bo = b * 110u;
    let g = lane >> 1u;
    let l = (lane & 1u) * 8u;
    let n = g >> 3u;
    let k = g & 7u;
    let half = k & 1u;
    let shift = (k >> 1u) * 2u;
    let mask = 1u << (g >> 1u);
    let hm_off = bo + half * 16u + l;
    let q_off = bo + 32u + n * 32u + half * 16u + l;
    let dl = f16_at(row, bo + 108u)
        * q3k_scale(
            u32_at(row, bo + 96u),
            u32_at(row, bo + 100u),
            u32_at(row, bo + 104u),
            g,
        );
    let h0 = u32_at(row, hm_off);
    let h1 = u32_at(row, hm_off + 4u);
    let q0 = u32_at(row, q_off);
    let q1 = u32_at(row, q_off + 4u);
    var sum: f32 = 0.0;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let hs = select(h1, h0, t < 4u);
        let qs = select(q1, q0, t < 4u);
        let hb = (hs >> ((t & 3u) * 8u)) & 0xffu;
        let qb = (qs >> ((t & 3u) * 8u)) & 0xffu;
        let hv = select(4, 0, (hb & mask) != 0u);
        let val = dl * f32(i32((qb >> shift) & 3u) - hv);
        sum = sum + val * xf(x_base + t);
    }
    return sum;
}

fn q3k_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let chunks = cols >> 8u;
    var sum: f32 = 0.0;
    for (var b: u32 = 0u; b < chunks; b = b + 1u) {
        let gidx = b * 256u + lane * 8u;
        sum = sum + q3k_dot8(rb, xb + gidx, gidx, lane);
    }
    return sum;
}

// ---- IQ4_XS (136-byte block; 256 values) ----
fn iq4nl_value(i: u32) -> f32 {
    let n = i & 15u;
    var v: f32 = 0.0;
    if (n == 0u) {
        v = -127.0;
    } else if (n == 1u) {
        v = -104.0;
    } else if (n == 2u) {
        v = -83.0;
    } else if (n == 3u) {
        v = -65.0;
    } else if (n == 4u) {
        v = -49.0;
    } else if (n == 5u) {
        v = -35.0;
    } else if (n == 6u) {
        v = -22.0;
    } else if (n == 7u) {
        v = -10.0;
    } else if (n == 8u) {
        v = 1.0;
    } else if (n == 9u) {
        v = 13.0;
    } else if (n == 10u) {
        v = 25.0;
    } else if (n == 11u) {
        v = 38.0;
    } else if (n == 12u) {
        v = 53.0;
    } else if (n == 13u) {
        v = 69.0;
    } else if (n == 14u) {
        v = 89.0;
    } else {
        v = 113.0;
    }
    return v;
}

fn iq4_xs_dot8(row: u32, x_base: u32, gidx: u32, lane: u32) -> f32 {
    let b = gidx >> 8u;
    let bo = b * 136u;
    let ib = lane >> 2u;
    let l = (lane & 3u) * 8u;
    let shift = select(0u, 4u, l >= 16u);
    let qoff = bo + 8u + ib * 16u + (l & 15u);
    let sh = u16_at(row, bo + 2u);
    let sl = byte_at(row, bo + 4u + (ib >> 1u));
    let ls = select(sl & 0xfu, sl >> 4u, (ib & 1u) != 0u) | (((sh >> (2u * ib)) & 3u) << 4u);
    let dl = f16_at(row, bo) * f32(i32(ls) - 32);
    let q0 = u32_at(row, qoff);
    let q1 = u32_at(row, qoff + 4u);
    var sum: f32 = 0.0;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let qw = select(q1, q0, t < 4u);
        let qb = (qw >> ((t & 3u) * 8u)) & 0xffu;
        let val = dl * iq4nl_value((qb >> shift) & 0xfu);
        sum = sum + val * xf(x_base + t);
    }
    return sum;
}

fn iq4_xs_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let chunks = cols >> 8u;
    var sum: f32 = 0.0;
    for (var b: u32 = 0u; b < chunks; b = b + 1u) {
        let gidx = b * 256u + lane * 8u;
        sum = sum + iq4_xs_dot8(rb, xb + gidx, gidx, lane);
    }
    return sum;
}

// ---- IQ3_XXS (98-byte block; 256 values; table words in B3) ----
const IQ3_SIGNS_OFF: u32 = 0u;
const IQ3XXS_OFF: u32 = 32u;

fn iq_signs(idx: u32) -> u32 {
    let w = B3[IQ3_SIGNS_OFF + (idx >> 2u)];
    return (w >> ((idx & 3u) * 8u)) & 0xffu;
}

fn iq3_xxs_dot8(row: u32, x_base: u32, gidx: u32) -> f32 {
    let b = gidx >> 8u;
    let bo = b * 98u;
    let ib32 = (gidx >> 5u) & 7u;
    let l = (gidx >> 3u) & 3u;
    let qbase = bo + 2u + ib32 * 8u + 2u * l;
    let q1 = byte_at(row, qbase);
    let q2 = byte_at(row, qbase + 1u);
    let aux = u32_at(row, bo + 66u + 4u * ib32);
    let signs = iq_signs((aux >> (7u * l)) & 127u);
    let db = f16_at(row, bo) * (0.5 + f32(aux >> 28u)) * 0.5;
    let g1 = B3[IQ3XXS_OFF + q1];
    let g2 = B3[IQ3XXS_OFF + q2];
    var sum: f32 = 0.0;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        let sgn = select(1.0, -1.0, (signs & (1u << j)) != 0u);
        let w = select(g2, g1, j < 4u);
        let byte = (w >> ((j & 3u) * 8u)) & 0xffu;
        let val = (db * f32(byte)) * sgn;
        sum = sum + val * xf(x_base + j);
    }
    return sum;
}

fn iq3_xxs_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let chunks = cols >> 8u;
    var sum: f32 = 0.0;
    for (var b: u32 = 0u; b < chunks; b = b + 1u) {
        let gidx = b * 256u + lane * 8u;
        sum = sum + iq3_xxs_dot8(rb, xb + gidx, gidx);
    }
    return sum;
}

// ---- generic GEMV entry points ----
@compute @workgroup_size(32)
fn gemv_q8_0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + (row * (P.cols >> 5u) * 34u) / 4u;
    let sum = q8_0_row(rb, P.cols, P.x_off, lane);
    warp_reduce_store(sum, lane, P.y_off + row);
}

@compute @workgroup_size(32)
fn gemv_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + row * P.cols;
    let sum = f32_row(rb, P.cols, P.x_off, lane);
    warp_reduce_store(sum, lane, P.y_off + row);
}

@compute @workgroup_size(32)
fn gemv_q4k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + row * (P.cols >> 8u) * 36u;
    let sum = q4k_row(rb, P.cols, P.x_off, lane);
    warp_reduce_store(sum, lane, P.y_off + row);
}

@compute @workgroup_size(32)
fn gemv_q6k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + row * ((P.cols >> 8u) * 210u / 4u);
    let sum = q6k_row(rb, P.cols, P.x_off, lane);
    warp_reduce_store(sum, lane, P.y_off + row);
}

@compute @workgroup_size(32)
fn gemv_q3k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + row * ((P.cols >> 8u) * 110u / 4u);
    let sum = q3k_row(rb, P.cols, P.x_off, lane);
    warp_reduce_store(sum, lane, P.y_off + row);
}

@compute @workgroup_size(32)
fn gemv_iq4_xs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + row * (P.cols >> 8u) * 34u;
    let sum = iq4_xs_row(rb, P.cols, P.x_off, lane);
    warp_reduce_store(sum, lane, P.y_off + row);
}

@compute @workgroup_size(32)
fn gemv_iq3_xxs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + row * ((P.cols >> 8u) * 98u / 4u);
    let sum = iq3_xxs_row(rb, P.cols, P.x_off, lane);
    warp_reduce_store(sum, lane, P.y_off + row);
}

// ---- per-head GEMV (grid = (rows_per_head, heads)) ----
@compute @workgroup_size(32)
fn head_gemv_q8_0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x;
    let h = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + h * P.head_words + (row * (P.cols >> 5u) * 34u) / 4u;
    let sum = q8_0_row(rb, P.cols, P.x_off + h * P.cols, lane);
    warp_reduce_store(sum, lane, P.y_off + h * P.rows + row);
}

@compute @workgroup_size(32)
fn head_gemv_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x;
    let h = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + h * P.head_words + row * P.cols;
    let sum = f32_row(rb, P.cols, P.x_off + h * P.cols, lane);
    warp_reduce_store(sum, lane, P.y_off + h * P.rows + row);
}

@compute @workgroup_size(32)
fn head_gemv_q4k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x;
    let h = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + h * P.head_words + row * (P.cols >> 8u) * 36u;
    let sum = q4k_row(rb, P.cols, P.x_off + h * P.cols, lane);
    warp_reduce_store(sum, lane, P.y_off + h * P.rows + row);
}

@compute @workgroup_size(32)
fn head_gemv_q6k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x;
    let h = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + h * P.head_words + row * ((P.cols >> 8u) * 210u / 4u);
    let sum = q6k_row(rb, P.cols, P.x_off + h * P.cols, lane);
    warp_reduce_store(sum, lane, P.y_off + h * P.rows + row);
}

@compute @workgroup_size(32)
fn head_gemv_q3k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x;
    let h = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + h * P.head_words + row * ((P.cols >> 8u) * 110u / 4u);
    let sum = q3k_row(rb, P.cols, P.x_off + h * P.cols, lane);
    warp_reduce_store(sum, lane, P.y_off + h * P.rows + row);
}

@compute @workgroup_size(32)
fn head_gemv_iq4_xs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x;
    let h = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + h * P.head_words + row * (P.cols >> 8u) * 34u;
    let sum = iq4_xs_row(rb, P.cols, P.x_off + h * P.cols, lane);
    warp_reduce_store(sum, lane, P.y_off + h * P.rows + row);
}

@compute @workgroup_size(32)
fn head_gemv_iq3_xxs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    token = P.first_token + wg.z;
    let row = wg.x;
    let h = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + h * P.head_words + row * ((P.cols >> 8u) * 98u / 4u);
    let sum = iq3_xxs_row(rb, P.cols, P.x_off + h * P.cols, lane);
    warp_reduce_store(sum, lane, P.y_off + h * P.rows + row);
}

// ---- rank-batched routed experts (grid = (rows, top_k)) ----
var<workgroup> red_u: array<f32, 32>;

fn gate_up_store(g: f32, u: f32, lane: u32, rank: u32, row: u32) {
    red[lane] = g;
    red_u[lane] = u;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride];
            red_u[lane] = red_u[lane] + red_u[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let lim = bitcast<f32>(P.clamp_bits);
        var gv = red[0];
        var uv = red_u[0];
        if (P.clamp_bits != 0u) {
            gv = min(gv, lim);
            uv = clamp(uv, -lim, lim);
        }
        let v = silu(gv) * uv;
        B2[P.y_off + rank * P.y_rank_stride + row] = bitcast<u32>(v);
    }
}

// Gate+up row dot pair for each kind (both matmul share input x at P.x_off).
@compute @workgroup_size(32)
fn experts_gate_up_q8_0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let base_row = P.w_word_off + rank * P.rank_words;
    let rw = (P.cols >> 5u) * 34u / 4u;
    let g = q8_0_row(base_row + row * rw, P.cols, P.x_off, lane);
    let u = q8_0_row(base_row + row * rw + P.w2_off, P.cols, P.x_off, lane);
    gate_up_store(g, u, lane, rank, row);
}

@compute @workgroup_size(32)
fn experts_gate_up_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let base_row = P.w_word_off + rank * P.rank_words;
    let g = f32_row(base_row + row * P.cols, P.cols, P.x_off, lane);
    let u = f32_row(base_row + row * P.cols + P.w2_off, P.cols, P.x_off, lane);
    gate_up_store(g, u, lane, rank, row);
}

@compute @workgroup_size(32)
fn experts_gate_up_q4k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let base_row = P.w_word_off + rank * P.rank_words;
    let rw = (P.cols >> 8u) * 36u;
    let g = q4k_row(base_row + row * rw, P.cols, P.x_off, lane);
    let u = q4k_row(base_row + row * rw + P.w2_off, P.cols, P.x_off, lane);
    gate_up_store(g, u, lane, rank, row);
}

@compute @workgroup_size(32)
fn experts_gate_up_q6k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let base_row = P.w_word_off + rank * P.rank_words;
    let rw = (P.cols >> 8u) * 210u / 4u;
    let g = q6k_row(base_row + row * rw, P.cols, P.x_off, lane);
    let u = q6k_row(base_row + row * rw + P.w2_off, P.cols, P.x_off, lane);
    gate_up_store(g, u, lane, rank, row);
}

@compute @workgroup_size(32)
fn experts_gate_up_q3k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let base_row = P.w_word_off + rank * P.rank_words;
    let rw = (P.cols >> 8u) * 110u / 4u;
    let g = q3k_row(base_row + row * rw, P.cols, P.x_off, lane);
    let u = q3k_row(base_row + row * rw + P.w2_off, P.cols, P.x_off, lane);
    gate_up_store(g, u, lane, rank, row);
}

@compute @workgroup_size(32)
fn experts_gate_up_iq4_xs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let base_row = P.w_word_off + rank * P.rank_words;
    let rw = (P.cols >> 8u) * 34u;
    let g = iq4_xs_row(base_row + row * rw, P.cols, P.x_off, lane);
    let u = iq4_xs_row(base_row + row * rw + P.w2_off, P.cols, P.x_off, lane);
    gate_up_store(g, u, lane, rank, row);
}

@compute @workgroup_size(32)
fn experts_gate_up_iq3_xxs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let base_row = P.w_word_off + rank * P.rank_words;
    let rw = (P.cols >> 8u) * 98u / 4u;
    let g = iq3_xxs_row(base_row + row * rw, P.cols, P.x_off, lane);
    let u = iq3_xxs_row(base_row + row * rw + P.w2_off, P.cols, P.x_off, lane);
    gate_up_store(g, u, lane, rank, row);
}

@compute @workgroup_size(32)
fn experts_down_q8_0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + rank * P.rank_words + (row * (P.cols >> 5u) * 34u) / 4u;
    let sum = q8_0_row(rb, P.cols, P.x_off + rank * P.x_rank_stride, lane);
    warp_reduce_store(sum, lane, P.y_off + rank * P.y_rank_stride + row);
}

@compute @workgroup_size(32)
fn experts_down_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + rank * P.rank_words + row * P.cols;
    let sum = f32_row(rb, P.cols, P.x_off + rank * P.x_rank_stride, lane);
    warp_reduce_store(sum, lane, P.y_off + rank * P.y_rank_stride + row);
}

@compute @workgroup_size(32)
fn experts_down_q4k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + rank * P.rank_words + row * (P.cols >> 8u) * 36u;
    let sum = q4k_row(rb, P.cols, P.x_off + rank * P.x_rank_stride, lane);
    warp_reduce_store(sum, lane, P.y_off + rank * P.y_rank_stride + row);
}

@compute @workgroup_size(32)
fn experts_down_q6k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + rank * P.rank_words + row * ((P.cols >> 8u) * 210u / 4u);
    let sum = q6k_row(rb, P.cols, P.x_off + rank * P.x_rank_stride, lane);
    warp_reduce_store(sum, lane, P.y_off + rank * P.y_rank_stride + row);
}

@compute @workgroup_size(32)
fn experts_down_q3k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + rank * P.rank_words + row * ((P.cols >> 8u) * 110u / 4u);
    let sum = q3k_row(rb, P.cols, P.x_off + rank * P.x_rank_stride, lane);
    warp_reduce_store(sum, lane, P.y_off + rank * P.y_rank_stride + row);
}

@compute @workgroup_size(32)
fn experts_down_iq4_xs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + rank * P.rank_words + row * (P.cols >> 8u) * 34u;
    let sum = iq4_xs_row(rb, P.cols, P.x_off + rank * P.x_rank_stride, lane);
    warp_reduce_store(sum, lane, P.y_off + rank * P.y_rank_stride + row);
}

@compute @workgroup_size(32)
fn experts_down_iq3_xxs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows) {
        return;
    }
    let rb = P.w_word_off + rank * P.rank_words + row * ((P.cols >> 8u) * 98u / 4u);
    let sum = iq3_xxs_row(rb, P.cols, P.x_off + rank * P.x_rank_stride, lane);
    warp_reduce_store(sum, lane, P.y_off + rank * P.y_rank_stride + row);
}
