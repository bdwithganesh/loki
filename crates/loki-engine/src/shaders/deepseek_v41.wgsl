// DeepSeek-V4.1-Flash (`deepseek_v41`) hybrid GPU kernels.
//
// Shared bind-group layout of the DeepSeek-V4.1 GPU backend (all kernels here):
//   binding 0:  uniform Params (64 u32 words, dynamic offset into a uniform arena)
//   binding 1:  B1 weight buffer (raw Q8_0/Q5_K/F32 dense weights or staged expert pool)
//   binding 2:  B2 scratch activation buffer (f32 bits)
//   binding 3:  B3 per-slot state buffer (window rings, compressed/index caches)
//   binding 4:  B4 auxiliary f32 buffer (norms, bases, scales, sinks, inv_freq, gates)
//   binding 5:  B5 u32 ids buffer (attention row refs, expert route slots)
//   binding 6:  B6 staged expert weight pool (u32 bits)
//   binding 7:  B7 expert intermediate buffer (f32 moe_act + moe_tmp)
//   binding 8:  B8 unused/dummy
//
// All multi-word access is little-endian u32-word addressed; f32 values are
// bitcast via the B2/B3/B4/B7 helpers.

struct Params {
    p0: u32, p1: u32, p2: u32, p3: u32, p4: u32, p5: u32, p6: u32, p7: u32,
    p8: u32, p9: u32, p10: u32, p11: u32, p12: u32, p13: u32, p14: u32, p15: u32,
    p16: u32, p17: u32, p18: u32, p19: u32, p20: u32, p21: u32, p22: u32, p23: u32,
    p24: u32, p25: u32, p26: u32, p27: u32, p28: u32, p29: u32, p30: u32, p31: u32,
    p32: u32, p33: u32, p34: u32, p35: u32, p36: u32, p37: u32, p38: u32, p39: u32,
    p40: u32, p41: u32, p42: u32, p43: u32, p44: u32, p45: u32, p46: u32, p47: u32,
    p48: u32, p49: u32, p50: u32, p51: u32, p52: u32, p53: u32, p54: u32, p55: u32,
    p56: u32, p57: u32, p58: u32, p59: u32, p60: u32, p61: u32, p62: u32, p63: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> B1: array<u32>;
@group(0) @binding(2) var<storage, read_write> B2: array<u32>;
@group(0) @binding(3) var<storage, read_write> B3: array<u32>;
@group(0) @binding(4) var<storage, read_write> B4: array<u32>;
@group(0) @binding(5) var<storage, read_write> B5: array<u32>;
@group(0) @binding(6) var<storage, read_write> B6: array<u32>;
@group(0) @binding(7) var<storage, read_write> B7: array<u32>;
@group(0) @binding(8) var<storage, read_write> B8: array<u32>;

var<workgroup> red: array<f32, 256>;
var<workgroup> red2: array<f32, 256>;
var<workgroup> red3: array<f32, 256>;
var<workgroup> sh_q: array<f32, 1024>;
var<workgroup> sh_sc: array<f32, 1024>;

fn f1(i: u32) -> f32 { return bitcast<f32>(B1[i]); }
fn f2(i: u32) -> f32 { return bitcast<f32>(B2[i]); }
fn w2(i: u32, v: f32) { B2[i] = bitcast<u32>(v); }
fn f3(i: u32) -> f32 { return bitcast<f32>(B3[i]); }
fn w3(i: u32, v: f32) { B3[i] = bitcast<u32>(v); }
fn f4(i: u32) -> f32 { return bitcast<f32>(B4[i]); }
fn f6(i: u32) -> f32 { return bitcast<f32>(B6[i]); }
fn f7(i: u32) -> f32 { return bitcast<f32>(B7[i]); }
fn w7(i: u32, v: f32) { B7[i] = bitcast<u32>(v); }

fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

fn get_f32(sel: u32, idx: u32) -> f32 {
    if (sel == 1u) { return f3(idx); }
    if (sel == 2u) { return f4(idx); }
    if (sel == 3u) { return f7(idx); }
    return f2(idx);
}

fn set_f32(sel: u32, idx: u32, v: f32) {
    if (sel == 1u) { w3(idx, v); }
    else if (sel == 2u) { w2(idx, v); }
    else if (sel == 3u) { w7(idx, v); }
    else { w2(idx, v); }
}

// ---------------------------------------------------------------------------
// Atomic weight format helpers (B1 dense weights)
// ---------------------------------------------------------------------------

fn byte_at1(base: u32, off: u32) -> u32 {
    return (B1[base + (off >> 2u)] >> ((off & 3u) * 8u)) & 0xffu;
}

fn u16_at1(base: u32, off: u32) -> u32 {
    let w = base + (off >> 2u);
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return B1[w] & 0xffffu;
    }
    if (sh == 16u) {
        return (B1[w] >> 16u) & 0xffffu;
    }
    let lo = B1[w] >> sh;
    let hi = B1[w + 1u] << (32u - sh);
    return (lo | hi) & 0xffffu;
}

fn u32_at1(base: u32, off: u32) -> u32 {
    let w = base + (off >> 2u);
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return B1[w];
    }
    return (B1[w] >> sh) | (B1[w + 1u] << (32u - sh));
}

fn f16_at1(base: u32, off: u32) -> f32 {
    return unpack2x16float(u16_at1(base, off)).x;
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
        w2(dst, red[0]);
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
        w2(dst, (red[0] * sigmoid(red[0])) * red2[0]);
    }
}

// Batch-aware dense GEMV kernels: one 256-thread workgroup computes 8 rows
// (one warp per row). Params p0..p4 are rows, cols, weight word offset, x word
// offset, y word offset; p5/p6 are the x/y per-token strides and p7 is the
// batch size (1..=8, `1` with zero strides is the single-token decode path).
// Each weight block is decoded once and applied to all tokens in the batch;
// per-token accumulation keeps the single-token operation order.

// ---- F32 dense weights ----
@compute @workgroup_size(256)
fn gemv_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let rows = P.p0;
    let cols = P.p1;
    let nbatch = max(1u, min(P.p7, 8u));
    let r = lid >> 5u;
    let lane = lid & 31u;
    let row = (wg.x + wg.y * 65535u) * 8u + r;
    var sums: array<f32, 8>;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        sums[t] = 0.0;
    }
    if (row < rows) {
        let rb = P.p2 + row * cols;
        for (var k: u32 = lane; k < cols; k = k + 32u) {
            let w = f1(rb + k);
            for (var t: u32 = 0u; t < nbatch; t = t + 1u) {
                sums[t] = sums[t] + w * f2(P.p3 + t * P.p5 + k);
            }
        }
    }
    for (var t: u32 = 0u; t < nbatch; t = t + 1u) {
        red[lid] = sums[t];
        workgroupBarrier();
        for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
            if (lane < stride) {
                let idx = r * 32u + lane;
                red[idx] = red[idx] + red[idx + stride];
            }
            workgroupBarrier();
        }
        if (lane == 0u && row < rows) {
            w2(P.p4 + t * P.p6 + row, red[r * 32u]);
        }
        workgroupBarrier();
    }
}

// ---- Q8_0 (34-byte blocks: f16 scale + 32 signed i8) ----
@compute @workgroup_size(256)
fn gemv_q8_0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let rows = P.p0;
    let cols = P.p1;
    let nbatch = max(1u, min(P.p7, 8u));
    let r = lid >> 5u;
    let lane = lid & 31u;
    let row = (wg.x + wg.y * 65535u) * 8u + r;
    var sums: array<f32, 8>;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        sums[t] = 0.0;
    }
    if (row < rows) {
        let nblocks = cols >> 5u;
        let rb = P.p2 + (row * nblocks * 34u) / 4u;
        for (var b: u32 = lane; b < nblocks; b = b + 32u) {
            let bo = b * 34u;
            let d = f16_at1(rb, bo);
            var words: array<u32, 8>;
            for (var g: u32 = 0u; g < 8u; g = g + 1u) {
                words[g] = u32_at1(rb, bo + 2u + g * 4u);
            }
            for (var t: u32 = 0u; t < nbatch; t = t + 1u) {
                let xb = P.p3 + t * P.p5 + b * 32u;
                var acc: f32 = 0.0;
                for (var g: u32 = 0u; g < 8u; g = g + 1u) {
                    let w = words[g];
                    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                        let q = signed_i8((w >> (k * 8u)) & 0xffu);
                        acc = acc + f32(q) * f2(xb + g * 4u + k);
                    }
                }
                sums[t] = sums[t] + acc * d;
            }
        }
    }
    for (var t: u32 = 0u; t < nbatch; t = t + 1u) {
        red[lid] = sums[t];
        workgroupBarrier();
        for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
            if (lane < stride) {
                let idx = r * 32u + lane;
                red[idx] = red[idx] + red[idx + stride];
            }
            workgroupBarrier();
        }
        if (lane == 0u && row < rows) {
            w2(P.p4 + t * P.p6 + row, red[r * 32u]);
        }
        workgroupBarrier();
    }
}

// ---- Q5_K (176-byte super-block = 44 words) ----
fn scale_min_k4(bb: u32, j: u32) -> vec2<f32> {
    var sc: u32 = 0u;
    var mn: u32 = 0u;
    if (j < 4u) {
        sc = byte_at1(bb, 4u + j) & 63u;
        mn = byte_at1(bb, 8u + j) & 63u;
    } else {
        sc = (byte_at1(bb, 8u + j) & 0xfu) | ((byte_at1(bb, j) >> 6u) << 4u);
        mn = (byte_at1(bb, 8u + j) >> 4u) | ((byte_at1(bb, 4u + j) >> 6u) << 4u);
    }
    return vec2<f32>(f32(sc), f32(mn));
}

fn q5k_dot8(rb: u32, b: u32, lane: u32, xb: u32) -> f32 {
    let j = lane >> 2u;
    let lpos = (lane & 3u) * 8u;
    let bb = rb + b * 44u;
    let dm = unpack2x16float(B1[bb]);
    let sc = scale_min_k4(bb, j);
    let dsc = dm.x * sc.x;
    let dmn = dm.y * sc.y;
    let qh_off = 16u + lpos;
    let qs_off = 48u + (j >> 1u) * 32u + lpos;
    let q0 = B1[bb + (qh_off >> 2u)];
    let q1 = B1[bb + (qh_off >> 2u) + 1u];
    let w0 = B1[bb + (qs_off >> 2u)];
    let w1 = B1[bb + (qs_off >> 2u) + 1u];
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
        sum = sum + w * f2(xb + k);
    }
    return sum;
}

@compute @workgroup_size(256)
fn gemv_q5k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let rows = P.p0;
    let cols = P.p1;
    let nbatch = max(1u, min(P.p7, 8u));
    let r = lid >> 5u;
    let lane = lid & 31u;
    let row = (wg.x + wg.y * 65535u) * 8u + r;
    var sums: array<f32, 8>;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        sums[t] = 0.0;
    }
    if (row < rows) {
        let chunks = cols >> 8u;
        let rb = P.p2 + row * chunks * 44u;
        let j = lane >> 2u;
        let lpos = (lane & 3u) * 8u;
        let shift = (j & 1u) * 4u;
        let qh_off = 16u + lpos;
        let qs_off = 48u + (j >> 1u) * 32u + lpos;
        for (var b: u32 = 0u; b < chunks; b = b + 1u) {
            let bb = rb + b * 44u;
            let dm = unpack2x16float(B1[bb]);
            let sc = scale_min_k4(bb, j);
            let dsc = dm.x * sc.x;
            let dmn = dm.y * sc.y;
            let q0 = B1[bb + (qh_off >> 2u)];
            let q1 = B1[bb + (qh_off >> 2u) + 1u];
            let w0 = B1[bb + (qs_off >> 2u)];
            let w1 = B1[bb + (qs_off >> 2u) + 1u];
            var wv: array<f32, 8>;
            for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                let q_sel = select(q1, q0, k < 4u);
                let w_sel = select(w1, w0, k < 4u);
                let qbyte = (q_sel >> ((k & 3u) * 8u)) & 0xffu;
                let wbyte = (w_sel >> ((k & 3u) * 8u)) & 0xffu;
                let nib = (wbyte >> shift) & 0xfu;
                let hi = (qbyte >> j) & 1u;
                wv[k] = dsc * f32(nib | (hi << 4u)) - dmn;
            }
            for (var t: u32 = 0u; t < nbatch; t = t + 1u) {
                let xb = P.p3 + t * P.p5 + b * 256u + lane * 8u;
                var c: f32 = 0.0;
                for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                    c = c + wv[k] * f2(xb + k);
                }
                sums[t] = sums[t] + c;
            }
        }
    }
    for (var t: u32 = 0u; t < nbatch; t = t + 1u) {
        red[lid] = sums[t];
        workgroupBarrier();
        for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
            if (lane < stride) {
                let idx = r * 32u + lane;
                red[idx] = red[idx] + red[idx + stride];
            }
            workgroupBarrier();
        }
        if (lane == 0u && row < rows) {
            w2(P.p4 + t * P.p6 + row, red[r * 32u]);
        }
        workgroupBarrier();
    }
}

// ---------------------------------------------------------------------------
// Elementwise / layout kernels
// ---------------------------------------------------------------------------

@compute @workgroup_size(256)
fn embed_expand(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let total = P.p1 * P.p0;
    if (i >= total) {
        return;
    }
    let hidden = P.p0;
    let emb_off = P.p2;
    let stack_off = P.p3;
    w2(stack_off + i, f2(emb_off + (i % hidden)));
}

@compute @workgroup_size(256)
fn copy_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.p4) {
        return;
    }
    let v = get_f32(P.p0, P.p1 + i);
    set_f32(P.p2, P.p3 + i, v);
}

@compute @workgroup_size(256)
fn scale_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.p1) {
        return;
    }
    let off = P.p0;
    let s = bitcast<f32>(P.p2);
    w2(off + i, f2(off + i) * s);
}

@compute @workgroup_size(256)
fn rms_norm(
    @builtin(local_invocation_index) tid: u32,
) {
    let len = P.p0;
    let x_off = P.p1;
    let w_off = P.p2;
    let eps = bitcast<f32>(P.p3);
    let out_off = P.p4;
    var sq: f32 = 0.0;
    for (var i: u32 = tid; i < len; i = i + 256u) {
        let v = f2(x_off + i);
        sq = sq + v * v;
    }
    red[tid] = sq;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            red[tid] = red[tid] + red[tid + stride];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(len) + eps);
    for (var i: u32 = tid; i < len; i = i + 256u) {
        w2(out_off + i, f4(w_off + i) * f2(x_off + i) * inv);
    }
}

// mHC projection split + Sinkhorn normalization (one workgroup).
@compute @workgroup_size(256)
fn hc_mixes(
    @builtin(local_invocation_index) tid: u32,
) {
    let hc = P.p0;
    let hidden = P.p1;
    let stack_off = P.p2;
    let proj_off = P.p3;
    let base_off = P.p4;
    let scale_off = P.p5;
    let iters = P.p6;
    let hc_eps = bitcast<f32>(P.p7);
    let norm_eps = bitcast<f32>(P.p8);
    let pre_off = P.p9;
    let post_off = P.p10;
    let comb_off = P.p11;
    let total = hc * hidden;
    var sq: f32 = 0.0;
    for (var i: u32 = tid; i < total; i = i + 256u) {
        let v = f2(stack_off + i);
        sq = sq + v * v;
    }
    red[tid] = sq;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            red[tid] = red[tid] + red[tid + stride];
        }
        workgroupBarrier();
    }
    if (tid != 0u) {
        return;
    }
    let rstd = 1.0 / sqrt(red[0] / f32(total) + norm_eps);
    let mix_n = (2u + hc) * hc;
    var mixes: array<f32, 32>;
    for (var i: u32 = 0u; i < mix_n; i = i + 1u) {
        mixes[i] = f2(proj_off + i) * rstd;
    }
    let s0 = f4(scale_off);
    let s1 = f4(scale_off + 1u);
    let s2 = f4(scale_off + 2u);
    for (var s: u32 = 0u; s < hc; s = s + 1u) {
        let pre_v = sigmoid(mixes[s] * s0 + f4(base_off + s)) + hc_eps;
        let post_v = 2.0 * sigmoid(mixes[hc + s] * s1 + f4(base_off + hc + s));
        w2(pre_off + s, pre_v);
        w2(post_off + s, post_v);
    }
    let cb = 2u * hc;
    var comb: array<f32, 16>;
    for (var s: u32 = 0u; s < hc; s = s + 1u) {
        var row_max: f32 = -3.4028234e38;
        var row: array<f32, 4>;
        for (var k: u32 = 0u; k < hc; k = k + 1u) {
            let idx = cb + s * hc + k;
            let v = mixes[idx] * s2 + f4(base_off + idx);
            row[k] = v;
            row_max = max(row_max, v);
        }
        var sum: f32 = 0.0;
        for (var k: u32 = 0u; k < hc; k = k + 1u) {
            let e = exp(row[k] - row_max);
            row[k] = e;
            sum = sum + e;
        }
        for (var k: u32 = 0u; k < hc; k = k + 1u) {
            comb[s * hc + k] = row[k] / sum + hc_eps;
        }
    }
    for (var k: u32 = 0u; k < hc; k = k + 1u) {
        var cs: f32 = hc_eps;
        for (var s: u32 = 0u; s < hc; s = s + 1u) {
            cs = cs + comb[s * hc + k];
        }
        for (var s: u32 = 0u; s < hc; s = s + 1u) {
            comb[s * hc + k] = comb[s * hc + k] / cs;
        }
    }
    var it: u32 = 1u;
    loop {
        if (it >= iters) {
            break;
        }
        for (var s: u32 = 0u; s < hc; s = s + 1u) {
            var rs: f32 = hc_eps;
            for (var k: u32 = 0u; k < hc; k = k + 1u) {
                rs = rs + comb[s * hc + k];
            }
            for (var k: u32 = 0u; k < hc; k = k + 1u) {
                comb[s * hc + k] = comb[s * hc + k] / rs;
            }
        }
        for (var k: u32 = 0u; k < hc; k = k + 1u) {
            var cs: f32 = hc_eps;
            for (var s: u32 = 0u; s < hc; s = s + 1u) {
                cs = cs + comb[s * hc + k];
            }
            for (var s: u32 = 0u; s < hc; s = s + 1u) {
                comb[s * hc + k] = comb[s * hc + k] / cs;
            }
        }
        it = it + 1u;
    }
    for (var i: u32 = 0u; i < hc * hc; i = i + 1u) {
        w2(comb_off + i, comb[i]);
    }
}

// Fused hc_pre(stack, pre_mix) + RMSNorm(norm_w).
@compute @workgroup_size(256)
fn hc_pre_norm(@builtin(local_invocation_index) tid: u32) {
    let hidden = P.p0;
    let hc = P.p1;
    let stack_off = P.p2;
    let pre_off = P.p3;
    let w_off = P.p4;
    let eps = bitcast<f32>(P.p5);
    let out_off = P.p6;
    var sq: f32 = 0.0;
    for (var d: u32 = tid; d < hidden; d = d + 256u) {
        var raw: f32 = 0.0;
        for (var s: u32 = 0u; s < hc; s = s + 1u) {
            raw = raw + f2(pre_off + s) * f2(stack_off + s * hidden + d);
        }
        sq = sq + raw * raw;
    }
    red[tid] = sq;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            red[tid] = red[tid] + red[tid + stride];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(hidden) + eps);
    for (var d: u32 = tid; d < hidden; d = d + 256u) {
        var raw: f32 = 0.0;
        for (var s: u32 = 0u; s < hc; s = s + 1u) {
            raw = raw + f2(pre_off + s) * f2(stack_off + s * hidden + d);
        }
        w2(out_off + d, f4(w_off + d) * raw * inv);
    }
}

// hc_post: stack[s][d] = post[s]*v[d] + sum_k comb[s][k]*stack_old[k][d]
// (in-place safe: each invocation owns one hidden index d).
@compute @workgroup_size(256)
fn hc_post(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hidden = P.p0;
    let hc = P.p1;
    let stack_off = P.p2;
    let v_off = P.p3;
    let post_off = P.p4;
    let comb_off = P.p5;
    let d = gid.x;
    if (d >= hidden) {
        return;
    }
    let v = f2(v_off + d);
    var old: array<f32, 4>;
    for (var k: u32 = 0u; k < hc; k = k + 1u) {
        old[k] = f2(stack_off + k * hidden + d);
    }
    for (var s: u32 = 0u; s < hc; s = s + 1u) {
        var acc = f2(post_off + s) * v;
        for (var k: u32 = 0u; k < hc; k = k + 1u) {
            acc = acc + f2(comb_off + s * hc + k) * old[k];
        }
        w2(stack_off + s * hidden + d, acc);
    }
}

@compute @workgroup_size(64)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base_off = P.p0;
    let n_heads = P.p1;
    let head_dim = P.p2;
    let rope_dim = P.p3;
    let pos = P.p4;
    let inv_off = P.p5;
    let inverse = P.p6;
    let half = rope_dim >> 1u;
    let total = n_heads * half;
    let i = gid.x;
    if (i >= total) {
        return;
    }
    let h = i / half;
    let k = i % half;
    let base = base_off + h * head_dim + (head_dim - rope_dim);
    let idx = base + 2u * k;
    let angle = f32(pos) * f4(inv_off + k);
    let s = sin(angle);
    let c = cos(angle);
    let x = f2(idx);
    let y = f2(idx + 1u);
    if (inverse != 0u) {
        w2(idx, x * c + y * s);
        w2(idx + 1u, -x * s + y * c);
    } else {
        w2(idx, x * c - y * s);
        w2(idx + 1u, x * s + y * c);
    }
}

// ---------------------------------------------------------------------------
// Quant-dequant emulation (FP8 E4M3 / FP4 E2M1) matching ops.rs
// ---------------------------------------------------------------------------

fn pow2i(k: i32) -> f32 {
    return bitcast<f32>(u32(k + 127) << 23u);
}

fn e4m3_from_code(code: u32) -> f32 {
    let mag_code = code & 0x7fu;
    let sign = select(1.0, -1.0, (code & 0x80u) != 0u);
    let e = i32(mag_code >> 3u);
    let man = f32(mag_code & 7u);
    var mag: f32;
    if (e == 0) {
        mag = man * pow2i(-9);
    } else {
        mag = (1.0 + man / 8.0) * pow2i(e - 7);
    }
    return sign * mag;
}

fn e4m3_value(x: f32) -> f32 {
    let a = min(abs(x), 448.0);
    if (a == 0.0) {
        return 0.0;
    }
    var lo: u32 = 0u;
    var hi: u32 = 126u;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = lo + (hi - lo + 1u) / 2u;
        if (e4m3_from_code(mid) <= a) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    let lower = lo;
    let upper = min(lo + 1u, 126u);
    var pick = lower;
    if (upper != lower) {
        let vlo = e4m3_from_code(lower);
        let vhi = e4m3_from_code(upper);
        let dlo = a - vlo;
        let dhi = vhi - a;
        if (dlo < dhi) {
            pick = lower;
        } else if (dhi < dlo) {
            pick = upper;
        } else if ((lower & 1u) == 0u) {
            pick = lower;
        } else {
            pick = upper;
        }
    }
    let mag = e4m3_from_code(pick);
    let neg = (bitcast<u32>(x) & 0x80000000u) != 0u;
    if (neg) {
        return -mag;
    }
    return mag;
}

fn e2m1_value(x: f32) -> f32 {
    let a = min(abs(x), 6.0);
    var vals: array<f32, 8> = array<f32, 8>(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0);
    var best: u32 = 0u;
    var best_d: f32 = 3.4028234e38;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let d = abs(a - vals[i]);
        if (d < best_d || (d == best_d && (i % 2u) == 0u && (best % 2u) == 1u)) {
            best = i;
            best_d = d;
        }
    }
    let mag = vals[best];
    let neg = (bitcast<u32>(x) & 0x80000000u) != 0u;
    if (neg) {
        return -mag;
    }
    return mag;
}

fn pow2_ceil(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    let e = i32((bits >> 23u) & 0xffu);
    let man = bits & 0x007fffffu;
    let k = e - 127 + select(0, 1, man != 0u);
    return bitcast<f32>(u32(k + 127) << 23u);
}

@compute @workgroup_size(64)
fn qd_fp8_32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.x;
    if (block >= P.p1) {
        return;
    }
    let base = P.p0 + block * 32u;
    var amax: f32 = 1.0e-4;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let a = abs(f2(base + i));
        amax = max(amax, a);
    }
    let s = pow2_ceil(amax * (1.0 / 448.0));
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let q = clamp(f2(base + i) / s, -448.0, 448.0);
        w2(base + i, e4m3_value(q) * s);
    }
}

@compute @workgroup_size(64)
fn qd_fp4_32_e8m0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.x;
    if (block >= P.p1) {
        return;
    }
    let base = P.p0 + block * 32u;
    let floor_v = 6.0 * pow2i(-126);
    var amax: f32 = floor_v;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let a = abs(f2(base + i));
        amax = max(amax, a);
    }
    let s = pow2_ceil(amax * (1.0 / 6.0));
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
        let q = e2m1_value(clamp(f2(base + i) / s, -6.0, 6.0));
        w2(base + i, q * s);
    }
}

@compute @workgroup_size(64)
fn qd_fp4_16_e4m3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.x;
    if (block >= P.p1) {
        return;
    }
    let base = P.p0 + block * 16u;
    let floor_v = 6.0 * pow2i(-9);
    var amax: f32 = floor_v;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let a = abs(f2(base + i));
        amax = max(amax, a);
    }
    let s = e4m3_value(amax / 6.0);
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let q = e2m1_value(clamp(f2(base + i) / s, -6.0, 6.0));
        w2(base + i, q * s);
    }
}

// Compressor ratio>1 group pool: softmax over `ratio` scores per dimension,
// weighted kv average, RMSNorm -> latent.
@compute @workgroup_size(256)
fn compressor_pool_norm(@builtin(local_invocation_index) tid: u32) {
    let ratio = P.p0;
    let hd = P.p1;
    let kv_off = P.p2;
    let score_off = P.p3;
    let norm_w_off = P.p4;
    let eps = bitcast<f32>(P.p5);
    let out_off = P.p6;
    let tmp_off = P.p7;
    var sq: f32 = 0.0;
    for (var d: u32 = tid; d < hd; d = d + 256u) {
        var mx: f32 = -3.4028234e38;
        for (var s: u32 = 0u; s < ratio; s = s + 1u) {
            mx = max(mx, f3(score_off + s * hd + d));
        }
        var sum: f32 = 0.0;
        var acc: f32 = 0.0;
        for (var s: u32 = 0u; s < ratio; s = s + 1u) {
            let e = exp(f3(score_off + s * hd + d) - mx);
            sum = sum + e;
            acc = acc + e * f3(kv_off + s * hd + d);
        }
        let pooled = acc / sum;
        w2(tmp_off + d, pooled);
        sq = sq + pooled * pooled;
    }
    red[tid] = sq;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            red[tid] = red[tid] + red[tid + stride];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(hd) + eps);
    for (var d: u32 = tid; d < hd; d = d + 256u) {
        w2(out_off + d, f4(norm_w_off + d) * f2(tmp_off + d) * inv);
    }
}

// Indexer score: one warp per compressed position t;
// score[t] = sum_h relu(dot(q_h, k_t)) * (w[h] * scale).
@compute @workgroup_size(256)
fn indexer_scores(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let n_idx = P.p0;
    let ih = P.p1;
    let id = P.p2;
    let q_off = P.p3;
    let k_off = P.p4;
    let w_off = P.p5;
    let out_off = P.p6;
    let w_scale = bitcast<f32>(P.p7);
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let row = (wg.x + wg.y * 65535u) * 8u + warp;
    var total: f32 = 0.0;
    if (row < n_idx && lane < ih) {
        let qb = q_off + lane * id;
        let kb = k_off + row * id;
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < id; d = d + 1u) {
            dot = dot + f2(qb + d) * f3(kb + d);
        }
        if (dot > 0.0) {
            let ws = f2(w_off + lane) * w_scale;
            total = dot * ws;
        }
    }
    red[tid] = total;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            let idx = warp * 32u + lane;
            red[idx] = red[idx] + red[idx + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u && row < n_idx) {
        w2(out_off + row, red[warp * 32u]);
    }
}

// Sparse attention over window-ring and selected-compressed rows with sinks.
// One workgroup of 128 threads per head.
@compute @workgroup_size(256)
fn sparse_attn(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let n_heads = P.p0;
    let hd = P.p1;
    let n_refs = P.p2;
    let q_off = P.p3;
    let out_off = P.p4;
    let window_base = P.p5;
    let comp_base = P.p6;
    let sinks_off = P.p7;
    let scale = bitcast<f32>(P.p8);
    let refs_off = P.p9;
    let head = wg.x;
    if (head >= n_heads) {
        return;
    }
    let out_base = out_off + head * hd;
    if (n_refs == 0u) {
        for (var d: u32 = tid; d < hd; d = d + 256u) {
            w2(out_base + d, 0.0);
        }
        return;
    }
    for (var d: u32 = tid; d < hd; d = d + 256u) {
        sh_q[d] = f2(q_off + head * hd + d);
    }
    workgroupBarrier();
    for (var idx: u32 = tid; idx < n_refs; idx = idx + 256u) {
        let rref = B5[refs_off + idx];
        var addr: u32;
        if ((rref & 0x80000000u) != 0u) {
            addr = comp_base + (rref & 0x7fffffffu) * hd;
        } else {
            addr = window_base + rref * hd;
        }
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < hd; d = d + 1u) {
            dot = dot + sh_q[d] * f3(addr + d);
        }
        sh_sc[idx] = dot * scale;
    }
    workgroupBarrier();
    var lmax: f32 = -3.4028234e38;
    for (var idx: u32 = tid; idx < n_refs; idx = idx + 256u) {
        lmax = max(lmax, sh_sc[idx]);
    }
    red[tid] = lmax;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            red[tid] = max(red[tid], red[tid + stride]);
        }
        workgroupBarrier();
    }
    let mx = red[0];
    if ((mx - mx) != 0.0) {
        for (var d: u32 = tid; d < hd; d = d + 256u) {
            w2(out_base + d, 0.0);
        }
        return;
    }
    let sink_w = exp(f4(sinks_off + head) - mx);
    var lsum: f32 = 0.0;
    for (var idx: u32 = tid; idx < n_refs; idx = idx + 256u) {
        let e = exp(sh_sc[idx] - mx);
        sh_sc[idx] = e;
        lsum = lsum + e;
    }
    red[tid] = lsum;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            red[tid] = red[tid] + red[tid + stride];
        }
        workgroupBarrier();
    }
    let denom = red[0] + sink_w;
    if ((denom - denom) != 0.0 || denom <= 0.0) {
        for (var d: u32 = tid; d < hd; d = d + 256u) {
            w2(out_base + d, 0.0);
        }
        return;
    }
    let inv = 1.0 / denom;
    for (var idx: u32 = tid; idx < n_refs; idx = idx + 256u) {
        sh_sc[idx] = sh_sc[idx] * inv;
    }
    workgroupBarrier();
    for (var d: u32 = tid; d < hd; d = d + 256u) {
        var acc: f32 = 0.0;
        for (var idx: u32 = 0u; idx < n_refs; idx = idx + 1u) {
            let w = sh_sc[idx];
            if (w != 0.0) {
                let rref = B5[refs_off + idx];
                var addr: u32;
                if ((rref & 0x80000000u) != 0u) {
                    addr = comp_base + (rref & 0x7fffffffu) * hd;
                } else {
                    addr = window_base + rref * hd;
                }
                acc = acc + w * f3(addr + d);
            }
        }
        w2(out_base + d, acc);
    }
}

@compute @workgroup_size(256)
fn silu_clamp_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.p0) {
        return;
    }
    let gate = f2(P.p1 + i);
    let up = f2(P.p2 + i);
    let lim = bitcast<f32>(P.p4);
    let g = min(gate, lim);
    let u = clamp(up, -lim, lim);
    w2(P.p3 + i, (g * sigmoid(g)) * u);
}

fn moe_weight(r: u32) -> f32 {
    if (r == 0u) { return bitcast<f32>(P.p8); }
    if (r == 1u) { return bitcast<f32>(P.p9); }
    if (r == 2u) { return bitcast<f32>(P.p10); }
    if (r == 3u) { return bitcast<f32>(P.p11); }
    if (r == 4u) { return bitcast<f32>(P.p12); }
    if (r == 5u) { return bitcast<f32>(P.p13); }
    if (r == 6u) { return bitcast<f32>(P.p14); }
    if (r == 7u) { return bitcast<f32>(P.p15); }
    if (r == 8u) { return bitcast<f32>(P.p16); }
    if (r == 9u) { return bitcast<f32>(P.p17); }
    if (r == 10u) { return bitcast<f32>(P.p18); }
    if (r == 11u) { return bitcast<f32>(P.p19); }
    if (r == 12u) { return bitcast<f32>(P.p20); }
    if (r == 13u) { return bitcast<f32>(P.p21); }
    if (r == 14u) { return bitcast<f32>(P.p22); }
    return bitcast<f32>(P.p23);
}

// MoE combine: out[d] = shared[d] + sum_r w[r] * expert_tmp[r][d].
@compute @workgroup_size(256)
fn combine_moe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let hidden = P.p0;
    if (d >= hidden) {
        return;
    }
    let topk = P.p1;
    let tmp_off = P.p2;
    let shared_off = P.p3;
    let out_off = P.p4;
    var y = f2(shared_off + d);
    for (var r: u32 = 0u; r < topk; r = r + 1u) {
        let w = moe_weight(r);
        y = y + w * f7(tmp_off + r * hidden + d);
    }
    w2(out_off + d, y);
}

// Fused MoE combine + FFN mHC post-update:
// y = shared + sum_r w[r] * expert_tmp[r];
// stack[s] = post[s] * y + sum_k comb[s][k] * stack_old[k].
@compute @workgroup_size(256)
fn combine_moe_post(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let hidden = P.p0;
    if (d >= hidden) {
        return;
    }
    let topk = P.p1;
    let tmp_off = P.p2;
    let shared_off = P.p3;
    let stack_off = P.p4;
    let post_off = P.p5;
    let comb_off = P.p6;
    let hc = P.p7;
    var y = f2(shared_off + d);
    for (var r: u32 = 0u; r < topk; r = r + 1u) {
        let w = moe_weight(r);
        y = y + w * f7(tmp_off + r * hidden + d);
    }
    var old: array<f32, 4>;
    for (var k: u32 = 0u; k < hc; k = k + 1u) {
        old[k] = f2(stack_off + k * hidden + d);
    }
    for (var s: u32 = 0u; s < hc; s = s + 1u) {
        var acc = f2(post_off + s) * y;
        for (var k: u32 = 0u; k < hc; k = k + 1u) {
            acc = acc + f2(comb_off + s * hc + k) * old[k];
        }
        w2(stack_off + s * hidden + d, acc);
    }
}

// Batched prompt combine + FFN mHC post-update: one workgroup per output
// chunk, grid.y selects the token in the chunk. Weights live in the batch
// weights area (16 words per token) in the scratch buffer.
@compute @workgroup_size(256)
fn combine_moe_post_batch(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let hidden = P.p0;
    let d = wg.x * 256u + tid;
    let tok = wg.y;
    if (d >= hidden) {
        return;
    }
    let topk = P.p1;
    let tmp_off = P.p2;
    let shared_off = P.p3;
    let stack_off = P.p4;
    let post_off = P.p5;
    let comb_off = P.p6;
    let hc = P.p7;
    let weights_off = P.p8;
    let pair_base = tok * topk;
    let tmp_base = tmp_off + pair_base * hidden;
    var y = f2(shared_off + tok * hidden + d);
    for (var r: u32 = 0u; r < topk; r = r + 1u) {
        let w = f2(weights_off + tok * 16u + r);
        y = y + w * f7(tmp_base + r * hidden + d);
    }
    let stack_tok = stack_off + tok * hc * hidden;
    var old: array<f32, 4>;
    for (var k: u32 = 0u; k < hc; k = k + 1u) {
        old[k] = f2(stack_tok + k * hidden + d);
    }
    let post_tok = post_off + tok * hc;
    let comb_tok = comb_off + tok * hc * hc;
    for (var s: u32 = 0u; s < hc; s = s + 1u) {
        var acc = f2(post_tok + s) * y;
        for (var k: u32 = 0u; k < hc; k = k + 1u) {
            acc = acc + f2(comb_tok + s * hc + k) * old[k];
        }
        w2(stack_tok + s * hidden + d, acc);
    }
}

// F32 routed experts (synthetic fixtures): gate_up pairs then down.
@compute @workgroup_size(32)
fn experts_f32_gate_up(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let rows = P.p0;
    let cols = P.p1;
    let topk = P.p2;
    let slot_words = P.p3;
    let gate_off = P.p4;
    let up_off = P.p5;
    let in_off = P.p6;
    let out_off = P.p7;
    let lim = bitcast<f32>(P.p8);
    let route_off = P.p9;
    let row = wg.x;
    let rank = wg.y;
    var g: f32 = 0.0;
    var u: f32 = 0.0;
    if (row < rows && rank < topk) {
        let slot = B5[route_off + rank];
        let gbase = gate_off + slot * slot_words + row * cols;
        let ubase = up_off + slot * slot_words + row * cols;
        for (var k: u32 = lane; k < cols; k = k + 32u) {
            let x = f2(in_off + k);
            g = g + bitcast<f32>(B1[gbase + k]) * x;
            u = u + bitcast<f32>(B1[ubase + k]) * x;
        }
    }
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
    if (lane == 0u && row < rows && rank < topk) {
        let gg = min(red[0], lim);
        let uu = clamp(red2[0], -lim, lim);
        w7(out_off + rank * rows + row, (gg * sigmoid(gg)) * uu);
    }
}

@compute @workgroup_size(32)
fn experts_f32_down(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let rows = P.p0;
    let cols = P.p1;
    let topk = P.p2;
    let slot_words = P.p3;
    let down_off = P.p4;
    let in_off = P.p5;
    let out_off = P.p6;
    let route_off = P.p7;
    let row = wg.x;
    let rank = wg.y;
    var sum: f32 = 0.0;
    if (row < rows && rank < topk) {
        let slot = B5[route_off + rank];
        let base = down_off + slot * slot_words + row * cols;
        for (var k: u32 = lane; k < cols; k = k + 32u) {
            sum = sum + bitcast<f32>(B1[base + k]) * f7(in_off + rank * cols + k);
        }
    }
    red[lane] = sum;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red[lane] = red[lane] + red[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u && row < rows && rank < topk) {
        w7(out_off + rank * rows + row, red[0]);
    }
}

fn engram_signed_sqrt_gate(dot: f32) -> f32 {
    let mag = sqrt(max(abs(dot), 1.0e-6));
    let neg = (bitcast<u32>(dot) & 0x80000000u) != 0u;
    if (neg) {
        return sigmoid(-mag);
    }
    return sigmoid(mag);
}

// Engram stream gate + value injection: one workgroup per residual stream.
@compute @workgroup_size(256)
fn engram_gate(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let hidden = P.p0;
    let hc = P.p1;
    let stack_off = P.p2;
    let kv_off = P.p3;
    let gate_off = P.p4;
    let eps = bitcast<f32>(P.p5);
    let inv_sqrt = bitcast<f32>(P.p6);
    let s = wg.x;
    if (s >= hc) {
        return;
    }
    let hbase = stack_off + s * hidden;
    let kbase = kv_off + s * hidden;
    let gbase = gate_off + s * hidden;
    var sqh: f32 = 0.0;
    var sqk: f32 = 0.0;
    var dot: f32 = 0.0;
    for (var d: u32 = tid; d < hidden; d = d + 256u) {
        let hv = f2(hbase + d);
        let kv = f2(kbase + d);
        let gv = f4(gbase + d);
        sqh = sqh + hv * hv;
        sqk = sqk + kv * kv;
        dot = dot + hv * gv * kv;
    }
    red[tid] = sqh;
    red2[tid] = sqk;
    red3[tid] = dot;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            red[tid] = red[tid] + red[tid + stride];
            red2[tid] = red2[tid] + red2[tid + stride];
            red3[tid] = red3[tid] + red3[tid + stride];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let rstd_h = 1.0 / sqrt(red[0] / f32(hidden) + eps);
        let rstd_k = 1.0 / sqrt(red2[0] / f32(hidden) + eps);
        let dval = red3[0] * rstd_h * rstd_k * inv_sqrt;
        red[0] = engram_signed_sqrt_gate(dval);
    }
    workgroupBarrier();
    let g = red[0];
    let vbase = kv_off + hc * hidden;
    for (var d: u32 = tid; d < hidden; d = d + 256u) {
        w2(hbase + d, f2(hbase + d) + g * f2(vbase + d));
    }
}
