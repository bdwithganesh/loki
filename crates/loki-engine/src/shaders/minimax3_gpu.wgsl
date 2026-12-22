// GPU kernels for MiniMax-M3.1-Flash (`minimaxm31_sakura`).
//
// Shared bind-group layout for every entry point:
//   binding 0: uniform Params (32 u32/f32 words, 256-byte arena stride)
//   bindings 1..8: S0..S7 storage buffers (`array<u32>`), roles per entry:
//     matvec/embed/experts: S0 = raw GGUF weights or active-expert slots,
//       S1 = f32 input, S2 = f32 output.
//     rmsnorm: S1 = x, S2 = y, S3 = aux f32 (weights).
//     rope: S1 = in-place f32 data, S3 = aux f32 (inv_freq).
//     swiglu: S1 = gate, S2 = up, S3 = out.
//     add_inplace: S0 = dst, S1 = src.
//     copy_words: S0 = dst, S1 = src.
//     kv_store: S0 = state (K f16 region, V f16 region), S1 = K f32, S2 = V f32.
//     indexer_scores: S0 = state (idx_k f32), S1 = iq f32, S2 = block scores f32.
//     indexer_select: S0 = block scores f32, S1 = selection u32, S2 = scratch f32.
//     msa_attention: S0 = state, S1 = q f32, S2 = selection u32, S3 = score
//       scratch f32, S4 = output f32.
//     moe_route: S0 = router logits f32, S1 = bias f32, S2 = ids/weights out,
//       S3 = selected prob/score scratch.
//     combine_moe: S0 = per-rank down f32, S1 = weights f32, S2 = shared out
//       f32, S3 = residual x f32 (in place).
//
// All byte offsets are raw byte offsets inside the bound buffer; helpers
// handle unaligned raw GGML blocks so synthetic word-unaligned rows work.

struct Params {
    rows: u32,
    cols: u32,
    pos: u32,
    layer: u32,
    n_a: u32,
    n_b: u32,
    n_c: u32,
    n_d: u32,
    off_a: u32,
    off_b: u32,
    off_c: u32,
    off_d: u32,
    off_e: u32,
    off_f: u32,
    off_g: u32,
    off_h: u32,
    f_a: f32,
    f_b: f32,
    f_c: f32,
    f_d: f32,
    k_a: u32,
    k_b: u32,
    k_c: u32,
    k_d: u32,
    k_e: u32,
    k_f: u32,
    k_g: u32,
    k_h: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> S0: array<u32>;
@group(0) @binding(2) var<storage, read_write> S1: array<u32>;
@group(0) @binding(3) var<storage, read_write> S2: array<u32>;
@group(0) @binding(4) var<storage, read_write> S3: array<u32>;
@group(0) @binding(5) var<storage, read_write> S4: array<u32>;
@group(0) @binding(6) var<storage, read_write> S5: array<u32>;
@group(0) @binding(7) var<storage, read_write> S6: array<u32>;
@group(0) @binding(8) var<storage, read_write> S7: array<u32>;

var<workgroup> red256: array<f32, 256>;
var<workgroup> red32: array<f32, 32>;

fn neg_inf() -> f32 {
    return bitcast<f32>(0xff800000u);
}

fn pos_inf() -> f32 {
    return bitcast<f32>(0x7f800000u);
}

fn is_finite_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn sigmoid_m3(x: f32) -> f32 {
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    }
    let e = exp(x);
    return e / (1.0 + e);
}

fn swiglu_oai_m3(gate: f32, up: f32) -> f32 {
    let g = min(gate, 7.0);
    let u = clamp(up, -7.0, 7.0);
    return (u + 1.0) * g * sigmoid_m3(1.702 * g);
}

fn sat_f16(v: f32) -> f32 {
    if (v > 65504.0) {
        return 65504.0;
    }
    if (v < -65504.0) {
        return -65504.0;
    }
    return v;
}

// ---- raw byte access into S0 (weights / state) ----

fn w_byte(off: u32) -> u32 {
    return (S0[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}

fn w_u16(off: u32) -> u32 {
    let w = off >> 2u;
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return S0[w] & 0xffffu;
    }
    if (sh == 16u) {
        return (S0[w] >> 16u) & 0xffffu;
    }
    let lo = S0[w] >> sh;
    let hi = S0[w + 1u] << (32u - sh);
    return (lo | hi) & 0xffffu;
}

fn w_u32(off: u32) -> u32 {
    let w = off >> 2u;
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return S0[w];
    }
    return (S0[w] >> sh) | (S0[w + 1u] << (32u - sh));
}

fn w_f16(off: u32) -> f32 {
    return unpack2x16float(w_u16(off)).x;
}

fn signed_i8(b: u32) -> i32 {
    let v = i32(b);
    if (b >= 128u) {
        return v - 256;
    }
    return v;
}

fn block_sum_32(v: f32, lane: u32) -> f32 {
    red32[lane] = v;
    workgroupBarrier();
    var stride: u32 = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            red32[lane] = red32[lane] + red32[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let out = red32[0];
    workgroupBarrier();
    return out;
}

fn block_max_32(v: f32, lane: u32) -> f32 {
    red32[lane] = v;
    workgroupBarrier();
    var stride: u32 = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            red32[lane] = max(red32[lane], red32[lane + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let out = red32[0];
    workgroupBarrier();
    return out;
}

// ---- raw GGML block decoders (S0 = weights, S1 = f32 x) ----
// Every 32-lane warp: lane handles 8 consecutive values of each 256-value
// block (block index b, columns b*256 + lane*8 .. +7).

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
    let b = (w >> ((g & 3u) * 8u)) & 0xffu;
    return f32(signed_i8(b) - 32);
}

fn r32(base: u32, sh: u32, rel_word: u32) -> u32 {
    let w = base + rel_word;
    if (sh == 0u) {
        return S0[w];
    }
    return (S0[w] >> sh) | (S0[w + 1u] << (32u - sh));
}

fn q3k_dot8(rb: u32, b: u32, lane: u32, xw: u32) -> f32 {
    let bo = rb + b * 110u;
    let base = bo >> 2u;
    let sh = (bo & 3u) * 8u;
    let g = lane >> 1u;
    let l = (lane & 1u) * 8u;
    let n = g >> 3u;
    let k = g & 7u;
    let half = k & 1u;
    let shift = (k >> 1u) * 2u;
    let mask = 1u << (g >> 1u);
    let dl = unpack2x16float(r32(base, sh, 27u)).x
        * q3k_scale(
            r32(base, sh, 24u),
            r32(base, sh, 25u),
            r32(base, sh, 26u),
            g,
        );
    let hmw = half * 4u + (l >> 2u);
    let qw = 8u + n * 8u + half * 4u + (l >> 2u);
    let h0 = r32(base, sh, hmw);
    let h1 = r32(base, sh, hmw + 1u);
    let q0 = r32(base, sh, qw);
    let q1 = r32(base, sh, qw + 1u);
    var sum: f32 = 0.0;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let hs = select(h1, h0, t < 4u);
        let qs = select(q1, q0, t < 4u);
        let hb = (hs >> ((t & 3u) * 8u)) & 0xffu;
        let qb = (qs >> ((t & 3u) * 8u)) & 0xffu;
        let hv = select(4, 0, (hb & mask) != 0u);
        let qv = i32((qb >> shift) & 3u) - hv;
        sum = sum + f32(qv) * bitcast<f32>(S1[xw + t]);
    }
    return dl * sum;
}

fn q4k_scale_min(bb: u32, j: u32) -> vec2<f32> {
    var sc: u32 = 0u;
    var mn: u32 = 0u;
    if (j < 4u) {
        sc = w_byte(bb + 4u + j) & 63u;
        mn = w_byte(bb + 8u + j) & 63u;
    } else {
        sc = (w_byte(bb + 8u + j) & 0xfu) | ((w_byte(bb + j) >> 6u) << 4u);
        mn = (w_byte(bb + 8u + j) >> 4u) | ((w_byte(bb + 4u + j) >> 6u) << 4u);
    }
    return vec2<f32>(f32(sc), f32(mn));
}

fn q4k_dot8(rb: u32, b: u32, lane: u32, xw: u32) -> f32 {
    let j = lane >> 2u;
    let lpos = (lane & 3u) * 8u;
    let w = (rb + b * 144u) >> 2u;
    let dm = unpack2x16float(S0[w]);
    let s1 = S0[w + 1u];
    let s2 = S0[w + 2u];
    let s3 = S0[w + 3u];
    var sc: u32 = 0u;
    var mn: u32 = 0u;
    if (j < 4u) {
        let sj = j * 8u;
        sc = (s1 >> sj) & 63u;
        mn = (s2 >> sj) & 63u;
    } else {
        let sj = (j - 4u) * 8u;
        sc = ((s3 >> sj) & 0xfu) | (((s1 >> (sj + 6u)) & 3u) << 4u);
        mn = (((s3 >> sj) >> 4u) & 0xfu) | (((s2 >> (sj + 6u)) & 3u) << 4u);
    }
    let dsc = dm.x * f32(sc);
    let dmn = dm.y * f32(mn);
    let qw = w + 4u + (j >> 1u) * 8u + (lane & 3u) * 2u;
    let q0 = S0[qw];
    let q1 = S0[qw + 1u];
    let shift = (j & 1u) * 4u;
    let n0 = q0 >> shift;
    let n1 = q1 >> shift;
    var sumq: f32 = 0.0;
    var sumx: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let word = select(n1, n0, k < 4u);
        let q = (word >> ((k & 3u) * 8u)) & 0xfu;
        let x = bitcast<f32>(S1[xw + k]);
        sumq = sumq + f32(q) * x;
        sumx = sumx + x;
    }
    return dsc * sumq - dmn * sumx;
}

fn q5k_dot8(rb: u32, b: u32, lane: u32, xw: u32) -> f32 {
    let j = lane >> 2u;
    let lpos = (lane & 3u) * 8u;
    let w = (rb + b * 176u) >> 2u;
    let dm = unpack2x16float(S0[w]);
    let s1 = S0[w + 1u];
    let s2 = S0[w + 2u];
    let s3 = S0[w + 3u];
    var sc: u32 = 0u;
    var mn: u32 = 0u;
    if (j < 4u) {
        let sj = j * 8u;
        sc = (s1 >> sj) & 63u;
        mn = (s2 >> sj) & 63u;
    } else {
        let sj = (j - 4u) * 8u;
        sc = ((s3 >> sj) & 0xfu) | (((s1 >> (sj + 6u)) & 3u) << 4u);
        mn = (((s3 >> sj) >> 4u) & 0xfu) | (((s2 >> (sj + 6u)) & 3u) << 4u);
    }
    let dsc = dm.x * f32(sc);
    let dmn = dm.y * f32(mn);
    let qhw = w + 4u + (lpos >> 2u);
    let qsw = w + 12u + (j >> 1u) * 8u + (lpos >> 2u);
    let qh0 = S0[qhw];
    let qh1 = S0[qhw + 1u];
    let q0 = S0[qsw];
    let q1 = S0[qsw + 1u];
    let shift = (j & 1u) * 4u;
    let n0 = q0 >> shift;
    let n1 = q1 >> shift;
    var sumq: f32 = 0.0;
    var sumx: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let wq = select(n1, n0, k < 4u);
        let hq = select(qh1, qh0, k < 4u);
        let bx = (k & 3u) * 8u;
        let nib = (wq >> bx) & 0xfu;
        let hi = ((hq >> bx) >> j) & 1u;
        let q = nib | (hi << 4u);
        let x = bitcast<f32>(S1[xw + k]);
        sumq = sumq + f32(q) * x;
        sumx = sumx + x;
    }
    return dsc * sumq - dmn * sumx;
}

fn q6k_dot8(rb: u32, b: u32, lane: u32, xw: u32) -> f32 {
    let j = lane >> 2u;
    let lpos = (lane & 3u) * 8u;
    let bo = rb + b * 210u;
    let base = bo >> 2u;
    let sh = (bo & 3u) * 8u;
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
    let qlw = (half * 64u + lpos + ql_add) >> 2u;
    let qhw = (128u + half * 32u + lpos) >> 2u;
    let sc_byte = 192u + half * 8u + is_idx + quarter * 2u;
    let qhi_shift = quarter * 2u;
    let ql0 = r32(base, sh, qlw);
    let ql1 = r32(base, sh, qlw + 1u);
    let qh0 = r32(base, sh, qhw);
    let qh1 = r32(base, sh, qhw + 1u);
    let d = unpack2x16float(r32(base, sh, 52u)).x;
    let scw = r32(base, sh, sc_byte >> 2u);
    let sc = signed_i8((scw >> ((sc_byte & 3u) * 8u)) & 0xffu);
    let dscale = d * f32(sc);
    var sum: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let qlwv = select(ql1, ql0, k < 4u);
        let qhwv = select(qh1, qh0, k < 4u);
        let bx = (k & 3u) * 8u;
        let qlb = (qlwv >> bx) & 0xffu;
        let qhb = (qhwv >> bx) & 0xffu;
        let qv = i32(((qlb >> ql_shift) & 0xfu) | (((qhb >> qhi_shift) & 3u) << 4u)) - 32;
        sum = sum + f32(qv) * bitcast<f32>(S1[xw + k]);
    }
    return dscale * sum;
}

fn q3k_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let nblocks = cols >> 8u;
    var sum: f32 = 0.0;
    for (var b: u32 = 0u; b < nblocks; b = b + 1u) {
        sum = sum + q3k_dot8(rb, b, lane, xb + b * 256u + lane * 8u);
    }
    return sum;
}

fn q4k_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let nblocks = cols >> 8u;
    var sum: f32 = 0.0;
    for (var b: u32 = 0u; b < nblocks; b = b + 1u) {
        sum = sum + q4k_dot8(rb, b, lane, xb + b * 256u + lane * 8u);
    }
    return sum;
}

fn q5k_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let nblocks = cols >> 8u;
    var sum: f32 = 0.0;
    for (var b: u32 = 0u; b < nblocks; b = b + 1u) {
        sum = sum + q5k_dot8(rb, b, lane, xb + b * 256u + lane * 8u);
    }
    return sum;
}

fn q6k_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    let nblocks = cols >> 8u;
    var sum: f32 = 0.0;
    for (var b: u32 = 0u; b < nblocks; b = b + 1u) {
        sum = sum + q6k_dot8(rb, b, lane, xb + b * 256u + lane * 8u);
    }
    return sum;
}

fn f32_row(rb: u32, cols: u32, xb: u32, lane: u32) -> f32 {
    var sum: f32 = 0.0;
    var k: u32 = lane;
    loop {
        if (k >= cols) {
            break;
        }
        sum = sum + bitcast<f32>(S0[(rb >> 2u) + k]) * bitcast<f32>(S1[xb + k]);
        k = k + 32u;
    }
    return sum;
}

// ---- dense GEMV: one warp per output row ----

@compute @workgroup_size(32)
fn gemv_q3k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let nblocks = P.cols >> 8u;
    let rb = P.off_a + row * (nblocks * 110u);
    let s = q3k_row(rb, P.cols, P.off_b >> 2u, lane);
    let r = block_sum_32(s, lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + row] = bitcast<u32>(r);
    }
}

@compute @workgroup_size(32)
fn gemv_q4k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let nblocks = P.cols >> 8u;
    let rb = P.off_a + row * (nblocks * 144u);
    let s = q4k_row(rb, P.cols, P.off_b >> 2u, lane);
    let r = block_sum_32(s, lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + row] = bitcast<u32>(r);
    }
}

@compute @workgroup_size(32)
fn gemv_q5k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let nblocks = P.cols >> 8u;
    let rb = P.off_a + row * (nblocks * 176u);
    let s = q5k_row(rb, P.cols, P.off_b >> 2u, lane);
    let r = block_sum_32(s, lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + row] = bitcast<u32>(r);
    }
}

@compute @workgroup_size(32)
fn gemv_q6k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let nblocks = P.cols >> 8u;
    let rb = P.off_a + row * (nblocks * 210u);
    let s = q6k_row(rb, P.cols, P.off_b >> 2u, lane);
    let r = block_sum_32(s, lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + row] = bitcast<u32>(r);
    }
}

@compute @workgroup_size(32)
fn gemv_f32(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x + wg.y * 65535u;
    if (row >= P.rows) {
        return;
    }
    let rb = P.off_a + row * (P.cols * 4u);
    let s = f32_row(rb, P.cols, P.off_b >> 2u, lane);
    let r = block_sum_32(s, lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + row] = bitcast<u32>(r);
    }
}

// ---- token embedding: one warp per 256-value block ----

@compute @workgroup_size(32)
fn embed_q3k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let b = wg.x;
    if (b >= (P.cols >> 8u)) {
        return;
    }
    let token = P.k_a;
    let rb = P.off_a + token * ((P.cols >> 8u) * 110u) + b * 110u;
    let g = lane >> 1u;
    let l = (lane & 1u) * 8u;
    let n = g >> 3u;
    let k = g & 7u;
    let half = k & 1u;
    let shift = (k >> 1u) * 2u;
    let mask = 1u << (g >> 1u);
    let hm_off = rb + half * 16u + l;
    let q_off = rb + 32u + n * 32u + half * 16u + l;
    let dl = w_f16(rb + 108u)
        * q3k_scale(w_u32(rb + 96u), w_u32(rb + 100u), w_u32(rb + 104u), g);
    let h0 = w_u32(hm_off);
    let h1 = w_u32(hm_off + 4u);
    let q0 = w_u32(q_off);
    let q1 = w_u32(q_off + 4u);
    let outw = (P.off_b >> 2u) + b * 256u + lane * 8u;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let hs = select(h1, h0, t < 4u);
        let qs = select(q1, q0, t < 4u);
        let hb = (hs >> ((t & 3u) * 8u)) & 0xffu;
        let qb = (qs >> ((t & 3u) * 8u)) & 0xffu;
        let hv = select(4, 0, (hb & mask) != 0u);
        let val = dl * f32(i32((qb >> shift) & 3u) - hv);
        S1[outw + t] = bitcast<u32>(val);
    }
}

@compute @workgroup_size(32)
fn embed_q4k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let b = wg.x;
    if (b >= (P.cols >> 8u)) {
        return;
    }
    let token = P.k_a;
    let bb = P.off_a + token * ((P.cols >> 8u) * 144u) + b * 144u;
    let j = lane >> 2u;
    let lpos = (lane & 3u) * 8u;
    let dm = unpack2x16float(w_u32(bb));
    let sc = q4k_scale_min(bb, j);
    let dsc = dm.x * sc.x;
    let dmn = dm.y * sc.y;
    let off = 16u + (j >> 1u) * 32u + lpos;
    let w0 = w_u32(bb + off);
    let w1 = w_u32(bb + off + 4u);
    let shift = (j & 1u) * 4u;
    let outw = (P.off_b >> 2u) + b * 256u + lane * 8u;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let sel = select(w1, w0, k < 4u);
        let qbyte = (sel >> ((k & 3u) * 8u)) & 0xffu;
        let nib = (qbyte >> shift) & 0xfu;
        S1[outw + k] = bitcast<u32>(dsc * f32(nib) - dmn);
    }
}

@compute @workgroup_size(32)
fn embed_q5k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let b = wg.x;
    if (b >= (P.cols >> 8u)) {
        return;
    }
    let token = P.k_a;
    let bb = P.off_a + token * ((P.cols >> 8u) * 176u) + b * 176u;
    let j = lane >> 2u;
    let lpos = (lane & 3u) * 8u;
    let dm = unpack2x16float(w_u32(bb));
    let sc = q4k_scale_min(bb, j);
    let dsc = dm.x * sc.x;
    let dmn = dm.y * sc.y;
    let qh_off = 16u + lpos;
    let qs_off = 48u + (j >> 1u) * 32u + lpos;
    let q0 = w_u32(bb + qh_off);
    let q1 = w_u32(bb + qh_off + 4u);
    let w0 = w_u32(bb + qs_off);
    let w1 = w_u32(bb + qs_off + 4u);
    let shift = (j & 1u) * 4u;
    let outw = (P.off_b >> 2u) + b * 256u + lane * 8u;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let q_sel = select(q1, q0, k < 4u);
        let w_sel = select(w1, w0, k < 4u);
        let qbyte = (q_sel >> ((k & 3u) * 8u)) & 0xffu;
        let wbyte = (w_sel >> ((k & 3u) * 8u)) & 0xffu;
        let nib = (wbyte >> shift) & 0xfu;
        let hi = (qbyte >> j) & 1u;
        S1[outw + k] = bitcast<u32>(dsc * f32(nib | (hi << 4u)) - dmn);
    }
}

@compute @workgroup_size(32)
fn embed_q6k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let b = wg.x;
    if (b >= (P.cols >> 8u)) {
        return;
    }
    let token = P.k_a;
    let rb = P.off_a + token * ((P.cols >> 8u) * 210u);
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
    let ql_off = rb + bo + half * 64u + lpos + ql_add;
    let qh_off = rb + bo + 128u + half * 32u + lpos;
    let sc_off = rb + bo + 192u + half * 8u + is_idx + quarter * 2u;
    let qhi_shift = quarter * 2u;
    let ql0 = w_u32(ql_off);
    let ql1 = w_u32(ql_off + 4u);
    let qh0 = w_u32(qh_off);
    let qh1 = w_u32(qh_off + 4u);
    let d = w_f16(rb + bo + 208u);
    let sc = signed_i8(w_byte(sc_off));
    let dscale = d * f32(sc);
    let outw = (P.off_b >> 2u) + b * 256u + lane * 8u;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let qlw = select(ql1, ql0, k < 4u);
        let qhw = select(qh1, qh0, k < 4u);
        let qlb = (qlw >> ((k & 3u) * 8u)) & 0xffu;
        let qhb = (qhw >> ((k & 3u) * 8u)) & 0xffu;
        let qv = i32(((qlb >> ql_shift) & 0xfu) | (((qhb >> qhi_shift) & 3u) << 4u)) - 32;
        S1[outw + k] = bitcast<u32>(dscale * f32(qv));
    }
}

@compute @workgroup_size(256)
fn embed_f32(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = wg.x * 256u + lid.x;
    if (i >= P.cols) {
        return;
    }
    let token = P.k_a;
    S1[(P.off_b >> 2u) + i] = S0[(P.off_a >> 2u) + token * P.cols + i];
}

// ---- expert kernels (rank-batched over the active-expert slots) ----
// S0 = active expert slots [rank * slot_bytes], S1 = f32 input, S2 = f32 out.

fn gemm_gate_up_q3k(row: u32, rank: u32, lane: u32) -> f32 {
    let cols = P.cols;
    let nblocks = cols >> 8u;
    let rb_g = rank * P.n_b + P.off_a + row * (nblocks * 110u);
    let rb_u = rank * P.n_b + P.off_b + row * (nblocks * 110u);
    let xb = P.off_c >> 2u;
    let g = q3k_row(rb_g, cols, xb, lane);
    let u = q3k_row(rb_u, cols, xb, lane);
    let gv = block_sum_32(g, lane);
    let uv = block_sum_32(u, lane);
    return swiglu_oai_m3(gv, uv);
}

@compute @workgroup_size(32)
fn experts_gate_up_q3k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows || rank >= P.k_a) {
        return;
    }
    let out = gemm_gate_up_q3k(row, rank, lane);
    if (lane == 0u) {
        S2[(P.off_d >> 2u) + rank * P.rows + row] = bitcast<u32>(out);
    }
}

@compute @workgroup_size(32)
fn experts_gate_up_q4k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows || rank >= P.k_a) {
        return;
    }
    let cols = P.cols;
    let nblocks = cols >> 8u;
    let rb_g = rank * P.n_b + P.off_a + row * (nblocks * 144u);
    let rb_u = rank * P.n_b + P.off_b + row * (nblocks * 144u);
    let xb = P.off_c >> 2u;
    let g = block_sum_32(q4k_row(rb_g, cols, xb, lane), lane);
    let u = block_sum_32(q4k_row(rb_u, cols, xb, lane), lane);
    if (lane == 0u) {
        S2[(P.off_d >> 2u) + rank * P.rows + row] = bitcast<u32>(swiglu_oai_m3(g, u));
    }
}

@compute @workgroup_size(32)
fn experts_gate_up_q5k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows || rank >= P.k_a) {
        return;
    }
    let cols = P.cols;
    let nblocks = cols >> 8u;
    let rb_g = rank * P.n_b + P.off_a + row * (nblocks * 176u);
    let rb_u = rank * P.n_b + P.off_b + row * (nblocks * 176u);
    let xb = P.off_c >> 2u;
    let g = block_sum_32(q5k_row(rb_g, cols, xb, lane), lane);
    let u = block_sum_32(q5k_row(rb_u, cols, xb, lane), lane);
    if (lane == 0u) {
        S2[(P.off_d >> 2u) + rank * P.rows + row] = bitcast<u32>(swiglu_oai_m3(g, u));
    }
}

@compute @workgroup_size(32)
fn experts_gate_up_q6k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows || rank >= P.k_a) {
        return;
    }
    let cols = P.cols;
    let nblocks = cols >> 8u;
    let rb_g = rank * P.n_b + P.off_a + row * (nblocks * 210u);
    let rb_u = rank * P.n_b + P.off_b + row * (nblocks * 210u);
    let xb = P.off_c >> 2u;
    let g = block_sum_32(q6k_row(rb_g, cols, xb, lane), lane);
    let u = block_sum_32(q6k_row(rb_u, cols, xb, lane), lane);
    if (lane == 0u) {
        S2[(P.off_d >> 2u) + rank * P.rows + row] = bitcast<u32>(swiglu_oai_m3(g, u));
    }
}

@compute @workgroup_size(32)
fn experts_gate_up_f32(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows || rank >= P.k_a) {
        return;
    }
    let cols = P.cols;
    let rb_g = rank * P.n_b + P.off_a + row * (cols * 4u);
    let rb_u = rank * P.n_b + P.off_b + row * (cols * 4u);
    let g = block_sum_32(f32_row(rb_g, cols, P.off_c >> 2u, lane), lane);
    let u = block_sum_32(f32_row(rb_u, cols, P.off_c >> 2u, lane), lane);
    if (lane == 0u) {
        S2[(P.off_d >> 2u) + rank * P.rows + row] = bitcast<u32>(swiglu_oai_m3(g, u));
    }
}

fn experts_down_common_q3k(row: u32, rank: u32, lane: u32) -> f32 {
    let nblocks = P.cols >> 8u;
    let rb = rank * P.n_b + P.off_a + row * (nblocks * 110u);
    let xw = (P.off_b >> 2u) + rank * P.cols;
    let s = q3k_row(rb, P.cols, xw, lane);
    return block_sum_32(s, lane);
}

@compute @workgroup_size(32)
fn experts_down_q3k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows || rank >= P.k_a) {
        return;
    }
    let r = experts_down_common_q3k(row, rank, lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + rank * P.rows + row] = bitcast<u32>(r);
    }
}

@compute @workgroup_size(32)
fn experts_down_q4k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows || rank >= P.k_a) {
        return;
    }
    let nblocks = P.cols >> 8u;
    let rb = rank * P.n_b + P.off_a + row * (nblocks * 144u);
    let xw = (P.off_b >> 2u) + rank * P.cols;
    let r = block_sum_32(q4k_row(rb, P.cols, xw, lane), lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + rank * P.rows + row] = bitcast<u32>(r);
    }
}

@compute @workgroup_size(32)
fn experts_down_q5k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows || rank >= P.k_a) {
        return;
    }
    let nblocks = P.cols >> 8u;
    let rb = rank * P.n_b + P.off_a + row * (nblocks * 176u);
    let xw = (P.off_b >> 2u) + rank * P.cols;
    let r = block_sum_32(q5k_row(rb, P.cols, xw, lane), lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + rank * P.rows + row] = bitcast<u32>(r);
    }
}

@compute @workgroup_size(32)
fn experts_down_q6k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows || rank >= P.k_a) {
        return;
    }
    let nblocks = P.cols >> 8u;
    let rb = rank * P.n_b + P.off_a + row * (nblocks * 210u);
    let xw = (P.off_b >> 2u) + rank * P.cols;
    let r = block_sum_32(q6k_row(rb, P.cols, xw, lane), lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + rank * P.rows + row] = bitcast<u32>(r);
    }
}

@compute @workgroup_size(32)
fn experts_down_f32(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let rank = wg.y;
    if (row >= P.rows || rank >= P.k_a) {
        return;
    }
    let rb = rank * P.n_b + P.off_a + row * (P.cols * 4u);
    let xw = (P.off_b >> 2u) + rank * P.cols;
    let r = block_sum_32(f32_row(rb, P.cols, xw, lane), lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + rank * P.rows + row] = bitcast<u32>(r);
    }
}

// ---- elementwise ops ----

@compute @workgroup_size(256)
fn rmsnorm_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    if (row >= P.rows) {
        return;
    }
    let tid = lid.x;
    let n = P.cols;
    let xw = (P.off_a >> 2u) + row * n;
    var sum: f32 = 0.0;
    var i: u32 = tid;
    loop {
        if (i >= n) {
            break;
        }
        let v = bitcast<f32>(S1[xw + i]);
        sum = sum + v * v;
        i = i + 256u;
    }
    red256[tid] = sum;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            red256[tid] = red256[tid] + red256[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let scale = 1.0 / sqrt(red256[0] / f32(n) + P.f_a);
    let ww = P.off_b >> 2u;
    let ow = (P.off_c >> 2u) + row * n;
    var j: u32 = tid;
    loop {
        if (j >= n) {
            break;
        }
        let v = bitcast<f32>(S1[xw + j]);
        let w = bitcast<f32>(S3[ww + j]);
        S2[ow + j] = bitcast<u32>(v * scale * w);
        j = j + 256u;
    }
}

@compute @workgroup_size(256)
fn swiglu_oai(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = wg.x * 256u + lid.x;
    if (i >= P.cols) {
        return;
    }
    let g = bitcast<f32>(S1[(P.off_a >> 2u) + i]);
    let u = bitcast<f32>(S2[(P.off_b >> 2u) + i]);
    S3[(P.off_c >> 2u) + i] = bitcast<u32>(swiglu_oai_m3(g, u));
}

@compute @workgroup_size(256)
fn add_inplace(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = wg.x * 256u + lid.x;
    if (i >= P.cols) {
        return;
    }
    let dst = (P.off_a >> 2u) + i;
    let src = (P.off_b >> 2u) + i;
    let a = bitcast<f32>(S0[dst]);
    let b = bitcast<f32>(S1[src]);
    S0[dst] = bitcast<u32>(a + b);
}

@compute @workgroup_size(256)
fn copy_words(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = wg.x * 256u + lid.x;
    if (i >= P.cols) {
        return;
    }
    S0[(P.off_a >> 2u) + i] = S1[(P.off_b >> 2u) + i];
}

// ---- partial NeoX RoPE on f32 [rows][cols] in place (S1), S3 = aux inv_freq ----

@compute @workgroup_size(64)
fn rope_f32(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = wg.x * 64u + lid.x;
    let half = P.k_a >> 1u;
    let total = P.rows * half;
    if (idx >= total) {
        return;
    }
    let head = idx / half;
    let j = idx % half;
    let inv = bitcast<f32>(S3[(P.off_b >> 2u) + j]);
    let angle = f32(P.pos) * inv;
    let s = sin(angle);
    let c = cos(angle);
    let base = (P.off_a >> 2u) + head * P.cols;
    let a = bitcast<f32>(S1[base + j]);
    let b = bitcast<f32>(S1[base + j + half]);
    S1[base + j] = bitcast<u32>(a * c - b * s);
    S1[base + j + half] = bitcast<u32>(b * c + a * s);
}

// ---- KV store: K/V f32 -> f16 (saturated) into state S0 at current pos ----
// S0 = state buffer, S1 = K f32, S2 = V f32.
// Params: cols = kv_dim, pos; off_a = K region byte base, off_b = V region
// byte base, off_c = K input byte offset, off_d = V input byte offset.

@compute @workgroup_size(256)
fn kv_store_f16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = wg.x * 256u + lid.x;
    let words = P.cols >> 1u;
    if (idx >= words) {
        return;
    }
    let kin = (P.off_c >> 2u) + idx * 2u;
    let vin = (P.off_d >> 2u) + idx * 2u;
    let k0 = sat_f16(bitcast<f32>(S1[kin]));
    let k1 = sat_f16(bitcast<f32>(S1[kin + 1u]));
    let v0 = sat_f16(bitcast<f32>(S2[vin]));
    let v1 = sat_f16(bitcast<f32>(S2[vin + 1u]));
    let kb = P.off_a + P.pos * P.cols * 2u;
    let vb = P.off_b + P.pos * P.cols * 2u;
    S0[(kb >> 2u) + idx] = pack2x16float(vec2<f32>(k0, k1));
    S0[(vb >> 2u) + idx] = pack2x16float(vec2<f32>(v0, v1));
}

// ---- MSA indexer block scoring ----
// S0 = state (idx_k f32 from off_a), S1 = iq f32 (off_b), S2 = block scores
// (off_c). rows = indexer heads, cols = indexer head dim, k_a = max blocks
// (score stride), k_b = block size, n_a = num blocks, pos.

@compute @workgroup_size(32)
fn indexer_scores(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let block = wg.x;
    let head = wg.y;
    if (block >= P.n_a || head >= P.rows) {
        return;
    }
    let start = block * P.k_b;
    let end = min(start + P.k_b, P.pos + 1u);
    let qw = (P.off_b >> 2u) + head * P.cols;
    let iw = P.off_a >> 2u;
    var best = neg_inf();
    var t = start + lane;
    loop {
        if (t >= end) {
            break;
        }
        var s: f32 = 0.0;
        let kw = iw + t * P.cols;
        for (var d: u32 = 0u; d < P.cols; d = d + 1u) {
            s = s + bitcast<f32>(S1[qw + d]) * bitcast<f32>(S0[kw + d]);
        }
        if (!(s != s) && s > best) {
            best = s;
        }
        t = t + 32u;
    }
    let mx = block_max_32(best, lane);
    if (lane == 0u) {
        S2[(P.off_c >> 2u) + head * P.k_a + block] = bitcast<u32>(mx);
    }
}

// ---- MSA indexer top-k block selection (single lane per head) ----
// S0 = block scores f32 (off_a), S1 = selection u32 (off_b: [counts: heads]
// then [blocks: heads * top_k]), S2 = scratch f32 (off_c: [scores: heads *
// top_k]). rows = heads, n_a = num_blocks, k_a = top_k, k_b = score stride,
// n_b = local_blocks, k_c = q_block.

@compute @workgroup_size(32)
fn indexer_select(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let head = wg.x;
    if (head >= P.rows || lane != 0u) {
        return;
    }
    let topk = P.k_a;
    let num_blocks = P.n_a;
    let num_sel = min(topk, num_blocks);
    let score_base = (P.off_a >> 2u) + head * P.k_b;
    let selw = P.off_b >> 2u;
    let cnt_base = selw + head;
    let blk_base = selw + P.rows + head * topk;
    let scr_base = (P.off_c >> 2u) + head * topk;
    let qb = P.k_c;
    var count: u32 = 0u;
    for (var b: u32 = 0u; b < num_blocks; b = b + 1u) {
        var score = bitcast<f32>(S0[score_base + b]);
        var forced = false;
        for (var l: u32 = 0u; l < P.n_b; l = l + 1u) {
            if (qb >= l && b == qb - l) {
                forced = true;
            }
        }
        if (forced) {
            score = pos_inf();
        }
        var pos = count;
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let cs = bitcast<f32>(S2[scr_base + i]);
            let cb = S1[blk_base + i];
            let better = (score > cs) || (score == cs && b > cb);
            if (better) {
                pos = i;
                break;
            }
        }
        if (pos < num_sel) {
            var i = min(count, num_sel - 1u);
            loop {
                if (i <= pos) {
                    break;
                }
                S2[scr_base + i] = S2[scr_base + i - 1u];
                S1[blk_base + i] = S1[blk_base + i - 1u];
                i = i - 1u;
            }
            S2[scr_base + pos] = bitcast<u32>(score);
            S1[blk_base + pos] = b;
            if (count < num_sel) {
                count = count + 1u;
            }
        }
    }
    // Sort selected block indices ascending (they are unique).
    for (var i: u32 = 1u; i < count; i = i + 1u) {
        let key = S1[blk_base + i];
        var j: u32 = i;
        loop {
            if (j == 0u) {
                break;
            }
            let prev = S1[blk_base + j - 1u];
            if (prev <= key) {
                break;
            }
            S1[blk_base + j] = prev;
            j = j - 1u;
        }
        S1[blk_base + j] = key;
    }
    S1[cnt_base] = count;
}

// ---- MSA sparse GQA attention (two dispatches) ----
// Split into a scoring/softmax kernel and a weighted-V kernel so the
// normalized score buffer is synchronized by the compute-pass boundary
// instead of relying on intra-workgroup storage-buffer visibility.
//
// Scores and values use the same parameter block:
// S0 = state (K/V f16), S1 = q f32, S2 = selection u32, S3 = score scratch,
// S4 = output f32.
// rows = n_head, cols = head_dim, k_a = n_kv, k_b = block_size, k_c = top_k,
// k_d = max attended keys, pos, f_a = 1/sqrt(head_dim).
// off_a = K base byte, off_b = V base byte, off_c = selection layout byte,
// off_d = q byte, off_e = score scratch byte, off_f = out byte.

@compute @workgroup_size(32)
fn msa_attention_scores(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let head = wg.x;
    if (head >= P.rows) {
        return;
    }
    let n_kv = P.k_a;
    let group = P.rows / n_kv;
    let hkv = head / group;
    let selw = P.off_c >> 2u;
    let cnt = S2[selw + hkv];
    let block_base = selw + n_kv + hkv * P.k_c;
    let hd = P.cols;
    let qw = (P.off_d >> 2u) + head * hd;
    let sw = (P.off_e >> 2u) + head * P.k_d;
    var nkeys: u32 = 0u;
    for (var bi: u32 = 0u; bi < cnt; bi = bi + 1u) {
        let blk = S2[block_base + bi];
        let start = blk * P.k_b;
        if (start <= P.pos) {
            let end = min(start + P.k_b, P.pos + 1u);
            for (var t: u32 = start; t < end; t = t + 1u) {
                let kbyte = P.off_a + ((t * n_kv + hkv) * hd) * 2u;
                var part: f32 = 0.0;
                var d: u32 = lane;
                loop {
                    if (d >= hd) {
                        break;
                    }
                    part = part + bitcast<f32>(S1[qw + d]) * w_f16(kbyte + d * 2u);
                    d = d + 32u;
                }
                let dotv = block_sum_32(part, lane);
                if (lane == 0u) {
                    S3[sw + nkeys] = bitcast<u32>(dotv * P.f_a);
                }
                nkeys = nkeys + 1u;
            }
        }
    }
    if (lane == 0u && nkeys > 0u) {
        var maxv = neg_inf();
        for (var i: u32 = 0u; i < nkeys; i = i + 1u) {
            let s = bitcast<f32>(S3[sw + i]);
            if (is_finite_f32(s) && s > maxv) {
                maxv = s;
            }
        }
        if (!is_finite_f32(maxv)) {
            for (var i: u32 = 0u; i < nkeys; i = i + 1u) {
                S3[sw + i] = 0u;
            }
        } else {
            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < nkeys; i = i + 1u) {
                let s = bitcast<f32>(S3[sw + i]);
                if (is_finite_f32(s)) {
                    let e = exp(s - maxv);
                    S3[sw + i] = bitcast<u32>(e);
                    sum = sum + e;
                } else {
                    S3[sw + i] = 0u;
                }
            }
            if (sum > 0.0 && is_finite_f32(sum)) {
                let inv = 1.0 / sum;
                for (var i: u32 = 0u; i < nkeys; i = i + 1u) {
                    let e = bitcast<f32>(S3[sw + i]);
                    S3[sw + i] = bitcast<u32>(e * inv);
                }
            } else {
                for (var i: u32 = 0u; i < nkeys; i = i + 1u) {
                    S3[sw + i] = 0u;
                }
            }
        }
    }
}

@compute @workgroup_size(32)
fn msa_attention_values(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let head = wg.x;
    if (head >= P.rows) {
        return;
    }
    let n_kv = P.k_a;
    let group = P.rows / n_kv;
    let hkv = head / group;
    let selw = P.off_c >> 2u;
    let cnt = S2[selw + hkv];
    let block_base = selw + n_kv + hkv * P.k_c;
    let hd = P.cols;
    let sw = (P.off_e >> 2u) + head * P.k_d;
    let outw = (P.off_f >> 2u) + head * hd;
    var d: u32 = lane;
    loop {
        if (d >= hd) {
            break;
        }
        var acc: f32 = 0.0;
        var ki: u32 = 0u;
        for (var bi: u32 = 0u; bi < cnt; bi = bi + 1u) {
            let blk = S2[block_base + bi];
            let start = blk * P.k_b;
            if (start <= P.pos) {
                let end = min(start + P.k_b, P.pos + 1u);
                for (var t: u32 = start; t < end; t = t + 1u) {
                    let w = bitcast<f32>(S3[sw + ki]);
                    if (w != 0.0) {
                        let vbyte = P.off_b + ((t * n_kv + hkv) * hd + d) * 2u;
                        acc = acc + w * w_f16(vbyte);
                    }
                    ki = ki + 1u;
                }
            }
        }
        S4[outw + d] = bitcast<u32>(acc);
        d = d + 32u;
    }
}

// ---- MoE router selection (single lane) ----
// S0 = logits f32 (off_a), S1 = bias f32 (off_b), S2 = ids u32 (off_c) and
// weights f32 (off_d), S3 = selected probs f32 (off_e) and scores f32 (off_f).
// cols = n_expert, k_a = top_k, f_a = weights scale.

@compute @workgroup_size(32)
fn moe_route(@builtin(local_invocation_index) lane: u32) {
    if (lane != 0u) {
        return;
    }
    let n = P.cols;
    let topk = P.k_a;
    let lw = P.off_a >> 2u;
    let bw = P.off_b >> 2u;
    let ids_w = P.off_c >> 2u;
    let wts_w = P.off_d >> 2u;
    let probs_w = P.off_e >> 2u;
    let scores_w = P.off_f >> 2u;
    var count: u32 = 0u;
    for (var e: u32 = 0u; e < n; e = e + 1u) {
        let p = sigmoid_m3(bitcast<f32>(S0[lw + e]));
        var score = p + bitcast<f32>(S1[bw + e]);
        if (score != score) {
            score = neg_inf();
        }
        var pos = count;
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let cs = bitcast<f32>(S3[scores_w + i]);
            let cid = S2[ids_w + i];
            let better = (score > cs) || (score == cs && e < cid);
            if (better) {
                pos = i;
                break;
            }
        }
        if (pos < topk) {
            var i = min(count, topk - 1u);
            loop {
                if (i <= pos) {
                    break;
                }
                S3[probs_w + i] = S3[probs_w + i - 1u];
                S3[scores_w + i] = S3[scores_w + i - 1u];
                S2[ids_w + i] = S2[ids_w + i - 1u];
                i = i - 1u;
            }
            S3[probs_w + pos] = bitcast<u32>(p);
            S3[scores_w + pos] = bitcast<u32>(score);
            S2[ids_w + pos] = e;
            if (count < topk) {
                count = count + 1u;
            }
        }
    }
    var sum: f32 = 0.0;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        sum = sum + bitcast<f32>(S3[probs_w + i]);
    }
    var denom: f32 = 0.00006103515625;
    if (is_finite_f32(sum)) {
        denom = max(sum, 0.00006103515625);
    }
    let factor = P.f_a / denom;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        S2[wts_w + i] = bitcast<u32>(bitcast<f32>(S3[probs_w + i]) * factor);
    }
}

// ---- MoE combine: x += sum_r w[r] * down[r] + shared ----
// S0 = down f32 [ranks][cols] (off_a), S1 = weights f32 [ranks] (off_b),
// S2 = shared f32 [cols] (off_c), S3 = x f32 [cols] (off_d in place).
// cols = hidden, k_a = ranks.

@compute @workgroup_size(256)
fn combine_moe(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = wg.x * 256u + lid.x;
    if (i >= P.cols) {
        return;
    }
    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < P.k_a; r = r + 1u) {
        let w = bitcast<f32>(S1[(P.off_b >> 2u) + r]);
        let v = bitcast<f32>(S0[(P.off_a >> 2u) + r * P.cols + i]);
        acc = acc + w * v;
    }
    let sh = bitcast<f32>(S2[(P.off_c >> 2u) + i]);
    let xw = (P.off_d >> 2u) + i;
    let xv = bitcast<f32>(S3[xw]);
    S3[xw] = bitcast<u32>(xv + (acc + sh));
}
