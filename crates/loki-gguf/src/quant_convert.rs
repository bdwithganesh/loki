//! Simple f32 → ggml block encoders used by synthetic fixtures and tooling.
//!
//! These encoders favour clarity over compression quality; they are not the
//! imatrix-style quantizers of llama.cpp, but they produce valid blocks for
//! every supported type. The bit packing mirrors `ggml-quants.c` so that every
//! produced block dequantizes to a close approximation of its input.

use crate::quant::{
    e8m0_half, f16_to_f32, f32_to_f16, ue4m3_to_fp32, GgmlType, QuantError, KVALUES_IQ4NL,
};
use crate::quant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_FP4,
};

#[inline]
fn push_f16(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
}

/// Clamp a non-negative scale to the finite f16 range and return `(f16 bits, f32 value)`.
#[inline]
fn f16_scale(d: f32) -> (u16, f32) {
    let d = if d.is_finite() {
        d.clamp(0.0, 65504.0)
    } else if d > 0.0 {
        65504.0
    } else {
        0.0
    };
    let bits = f32_to_f16(d);
    (bits, f16_to_f32(bits))
}

#[inline]
fn max_abs(values: &[f32]) -> f32 {
    values.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

fn encode_f32_raw(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_f16(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        push_f16(&mut out, v);
    }
    out
}

fn encode_bf16(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        // Round to nearest even on the discarded low 16 bits.
        let bits = v.to_bits();
        let rounding = 0x7FFF + ((bits >> 16) & 1);
        let bf = ((bits.wrapping_add(rounding)) >> 16) as u16;
        out.extend_from_slice(&bf.to_le_bytes());
    }
    out
}

fn encode_i8(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .map(|v| v.round().clamp(-128.0, 127.0) as i8 as u8)
        .collect()
}

fn encode_i16(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        let q = v.round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

fn encode_i32(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        let q = v.round().clamp(-2_147_483_648.0, 2_147_483_647.0) as i32;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

fn encode_i64(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for &v in values {
        let q = v.round() as i64;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

fn encode_f64(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for &v in values {
        out.extend_from_slice(&(v as f64).to_le_bytes());
    }
    out
}

fn encode_q8_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.chunks_exact(32) {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        push_f16(&mut out, d);
        for &v in block {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn encode_q8_1(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 36);
    for block in values.chunks_exact(32) {
        let amax = max_abs(block);
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let (dbits, _) = f16_scale(d);
        out.extend_from_slice(&dbits.to_le_bytes());
        let mut qs = [0i8; 32];
        let mut sum = 0i32;
        for (j, &v) in block.iter().enumerate() {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            qs[j] = q;
            sum += q as i32;
        }
        // ggml stores s = d * sum(qs) with the unrounded f32 d, as f16.
        out.extend_from_slice(&f32_to_f16(sum as f32 * d).to_le_bytes());
        for q in qs {
            out.push(q as u8);
        }
    }
    out
}

fn encode_q8_k(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 292);
    for block in values.chunks_exact(256) {
        let amax = max_abs(block);
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d.to_le_bytes());
        let mut qs = [0i8; 256];
        for (j, &v) in block.iter().enumerate() {
            qs[j] = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
        for &q in &qs {
            out.push(q as u8);
        }
        for g in 0..16 {
            let mut sum = 0i32;
            for &q in &qs[g * 16..g * 16 + 16] {
                sum += q as i32;
            }
            out.extend_from_slice(&(sum as i16).to_le_bytes());
        }
    }
    out
}

fn encode_q4_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 18);
    for block in values.chunks_exact(32) {
        // Choose d so that values map to -8..7 symmetrically.
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 7.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        push_f16(&mut out, d);
        let mut q = [0u8; 32];
        for (i, &v) in block.iter().enumerate() {
            q[i] = ((v * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
        }
        for j in 0..16 {
            out.push((q[j] & 0xF) | ((q[j + 16] & 0xF) << 4));
        }
    }
    out
}

fn encode_q4_1(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 20);
    for block in values.chunks_exact(32) {
        let vmin = block.iter().cloned().fold(f32::INFINITY, f32::min);
        let vmax = block.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let d = (vmax - vmin) / 15.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        push_f16(&mut out, d);
        push_f16(&mut out, vmin);
        let mut q = [0u8; 32];
        for (i, &v) in block.iter().enumerate() {
            q[i] = ((v - vmin) * inv).round().clamp(0.0, 15.0) as u8;
        }
        for j in 0..16 {
            out.push((q[j] & 0xF) | ((q[j + 16] & 0xF) << 4));
        }
    }
    out
}

fn encode_q5_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 22);
    for block in values.chunks_exact(32) {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 15.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        push_f16(&mut out, d);
        let mut q = [0u8; 32];
        for (i, &v) in block.iter().enumerate() {
            q[i] = ((v * inv).round().clamp(-16.0, 15.0) as i32 + 16) as u8;
        }
        let mut qh = 0u32;
        for (i, &qi) in q.iter().enumerate() {
            if qi & 0x10 != 0 {
                qh |= 1 << i;
            }
        }
        out.extend_from_slice(&qh.to_le_bytes());
        for j in 0..16 {
            out.push((q[j] & 0xF) | ((q[j + 16] & 0xF) << 4));
        }
    }
    out
}

fn encode_q5_1(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 24);
    for block in values.chunks_exact(32) {
        let vmin = block.iter().cloned().fold(f32::INFINITY, f32::min);
        let vmax = block.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let d = (vmax - vmin) / 31.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        push_f16(&mut out, d);
        push_f16(&mut out, vmin);
        let mut q = [0u8; 32];
        for (i, &v) in block.iter().enumerate() {
            q[i] = ((v - vmin) * inv).round().clamp(0.0, 31.0) as u8;
        }
        let mut qh = 0u32;
        for (i, &qi) in q.iter().enumerate() {
            if qi & 0x10 != 0 {
                qh |= 1 << i;
            }
        }
        out.extend_from_slice(&qh.to_le_bytes());
        for j in 0..16 {
            out.push((q[j] & 0xF) | ((q[j + 16] & 0xF) << 4));
        }
    }
    out
}

// ====================== K-quants ======================

/// Fit `x ≈ a*q - b` with `q in 0..=nmax`, `a >= 0`, `b >= 0`.
/// The range is anchored at 0 when the data is entirely of one sign, matching
/// the constraint that the min offset cannot change sign.
fn affine_fit(vals: &[f32], nmax: f32) -> (f32, f32) {
    let mut lo = 0.0f32;
    let mut hi = 0.0f32;
    for &v in vals {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    let a = (hi - lo) / nmax;
    (a, -lo)
}

#[inline]
fn quant_affine(x: f32, a: f32, b: f32, nmax: f32) -> u8 {
    if a > 0.0 {
        ((x + b) / a).round().clamp(0.0, nmax) as u8
    } else {
        0
    }
}

fn encode_q2_k(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 84);
    for block in values.chunks_exact(256) {
        let mut a = [0f32; 16];
        let mut b = [0f32; 16];
        for sb in 0..16 {
            let (ai, bi) = affine_fit(&block[sb * 16..sb * 16 + 16], 3.0);
            a[sb] = ai;
            b[sb] = bi;
        }
        let max_a = a.iter().cloned().fold(0.0f32, f32::max);
        let max_b = b.iter().cloned().fold(0.0f32, f32::max);
        let (dbits, d) = f16_scale(max_a / 15.0);
        let (dminbits, dmin) = f16_scale(max_b / 15.0);

        let mut scales = [0u8; 16];
        let mut l = [0u8; 256];
        for sb in 0..16 {
            let ls = if d > 0.0 {
                (a[sb] / d).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            let lm = if dmin > 0.0 {
                (b[sb] / dmin).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            scales[sb] = ls | (lm << 4);
            let dl = d * ls as f32;
            let ml = dmin * lm as f32;
            for ii in 0..16 {
                let x = block[sb * 16 + ii];
                l[sb * 16 + ii] = quant_affine(x + ml, dl, 0.0, 3.0);
            }
        }

        let mut blk = vec![0u8; 84];
        blk[0..16].copy_from_slice(&scales);
        for j in (0..256).step_by(128) {
            for i in 0..32 {
                blk[16 + j / 4 + i] =
                    l[j + i] | (l[j + i + 32] << 2) | (l[j + i + 64] << 4) | (l[j + i + 96] << 6);
            }
        }
        blk[80..82].copy_from_slice(&dbits.to_le_bytes());
        blk[82..84].copy_from_slice(&dminbits.to_le_bytes());
        out.extend_from_slice(&blk);
    }
    out
}

/// Pack 16 signed 6-bit scales into the scrambled 12-byte Q3_K layout.
fn pack_q3k_scales(effective: &[i8; 16]) -> [u8; 12] {
    let mut scales = [0u8; 12];
    for j in 0..16 {
        let code = (effective[j] as i32 + 32).clamp(0, 63) as u8;
        if j < 8 {
            scales[j] = code & 0xF;
        } else {
            scales[j - 8] |= (code & 0xF) << 4;
        }
        let hi = code >> 4;
        scales[8 + j % 4] |= hi << (2 * (j / 4));
    }
    scales
}

/// Pack Q3_K 3-bit quants (`L = q + 4` in `0..=7`) into `hmask[32]` + `qs[64]`.
fn pack_q3k_quants(l_in: &[u8; 256]) -> ([u8; 32], [u8; 64]) {
    let mut hmask = [0u8; 32];
    let mut low = [0u8; 256];
    for j in 0..256 {
        let mut v = l_in[j] & 0x7;
        if v > 3 {
            hmask[j % 32] |= 1 << (j / 32);
            v -= 4;
        }
        low[j] = v;
    }
    let mut qs = [0u8; 64];
    for j in (0..256).step_by(128) {
        for i in 0..32 {
            qs[j / 4 + i] = low[j + i]
                | (low[j + i + 32] << 2)
                | (low[j + i + 64] << 4)
                | (low[j + i + 96] << 6);
        }
    }
    (hmask, qs)
}

fn encode_q3_k(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 110);
    for block in values.chunks_exact(256) {
        let mut a = [0f32; 16];
        for sb in 0..16 {
            let sub = &block[sb * 16..sb * 16 + 16];
            let mut pos = 0.0f32;
            let mut neg = 0.0f32;
            for &v in sub {
                if v > pos {
                    pos = v;
                }
                if -v > neg {
                    neg = -v;
                }
            }
            // Signed 3-bit values span -4..=3.
            a[sb] = (pos / 3.0).max(neg / 4.0);
        }
        let max_a = a.iter().cloned().fold(0.0f32, f32::max);
        let (dbits, d) = f16_scale(max_a / 31.0);

        let mut eff_scales = [0i8; 16];
        let mut l = [0u8; 256];
        for sb in 0..16 {
            let sc = if d > 0.0 {
                (a[sb] / d).round().clamp(0.0, 31.0) as i32
            } else {
                0
            };
            eff_scales[sb] = sc as i8;
            let dl = d * sc as f32;
            for ii in 0..16 {
                let x = block[sb * 16 + ii];
                let q = if dl != 0.0 {
                    (x / dl).round().clamp(-4.0, 3.0) as i32
                } else {
                    0
                };
                l[sb * 16 + ii] = (q + 4) as u8;
            }
        }
        let raw_scales = pack_q3k_scales(&eff_scales);
        let (hmask, qs) = pack_q3k_quants(&l);

        let mut blk = vec![0u8; 110];
        blk[0..32].copy_from_slice(&hmask);
        blk[32..96].copy_from_slice(&qs);
        blk[96..108].copy_from_slice(&raw_scales);
        blk[108..110].copy_from_slice(&dbits.to_le_bytes());
        out.extend_from_slice(&blk);
    }
    out
}

/// Pack eight 6-bit scale/min pairs into the 12-byte Q4_K/Q5_K scales layout.
fn pack_k4_scales(ls: &[u8; 8], lm: &[u8; 8]) -> [u8; 12] {
    let mut scales = [0u8; 12];
    for j in 0..8 {
        let s = ls[j].min(63);
        let m = lm[j].min(63);
        if j < 4 {
            scales[j] = s;
            scales[j + 4] = m;
        } else {
            scales[j + 4] = (s & 0xF) | ((m & 0xF) << 4);
            scales[j - 4] |= (s >> 4) << 6;
            scales[j] |= (m >> 4) << 6;
        }
    }
    scales
}

fn encode_q4_k(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 144);
    for block in values.chunks_exact(256) {
        let mut a = [0f32; 8];
        let mut b = [0f32; 8];
        for sb in 0..8 {
            let (ai, bi) = affine_fit(&block[sb * 32..sb * 32 + 32], 15.0);
            a[sb] = ai;
            b[sb] = bi;
        }
        let max_a = a.iter().cloned().fold(0.0f32, f32::max);
        let max_b = b.iter().cloned().fold(0.0f32, f32::max);
        let (dbits, d) = f16_scale(max_a / 63.0);
        let (dminbits, dmin) = f16_scale(max_b / 63.0);

        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        let mut l = [0u8; 256];
        for sb in 0..8 {
            let s = if d > 0.0 {
                (a[sb] / d).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            let m = if dmin > 0.0 {
                (b[sb] / dmin).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            ls[sb] = s;
            lm[sb] = m;
            let dl = d * s as f32;
            let ml = dmin * m as f32;
            for ii in 0..32 {
                l[sb * 32 + ii] = quant_affine(block[sb * 32 + ii] + ml, dl, 0.0, 15.0);
            }
        }
        let scales = pack_k4_scales(&ls, &lm);

        let mut blk = vec![0u8; 144];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());
        blk[2..4].copy_from_slice(&dminbits.to_le_bytes());
        blk[4..16].copy_from_slice(&scales);
        for j in (0..256).step_by(64) {
            for i in 0..32 {
                blk[16 + j / 2 + i] = l[j + i] | (l[j + i + 32] << 4);
            }
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_q5_k(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 176);
    for block in values.chunks_exact(256) {
        let mut a = [0f32; 8];
        let mut b = [0f32; 8];
        for sb in 0..8 {
            let (ai, bi) = affine_fit(&block[sb * 32..sb * 32 + 32], 31.0);
            a[sb] = ai;
            b[sb] = bi;
        }
        let max_a = a.iter().cloned().fold(0.0f32, f32::max);
        let max_b = b.iter().cloned().fold(0.0f32, f32::max);
        let (dbits, d) = f16_scale(max_a / 63.0);
        let (dminbits, dmin) = f16_scale(max_b / 63.0);

        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        let mut l = [0u8; 256];
        for sb in 0..8 {
            let s = if d > 0.0 {
                (a[sb] / d).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            let m = if dmin > 0.0 {
                (b[sb] / dmin).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            ls[sb] = s;
            lm[sb] = m;
            let dl = d * s as f32;
            let ml = dmin * m as f32;
            for ii in 0..32 {
                l[sb * 32 + ii] = quant_affine(block[sb * 32 + ii] + ml, dl, 0.0, 31.0);
            }
        }
        let scales = pack_k4_scales(&ls, &lm);

        let mut qh = [0u8; 32];
        let mut qs = [0u8; 128];
        let mut m1 = 1u8;
        let mut m2 = 2u8;
        for n in (0..256).step_by(64) {
            for i in 0..32 {
                let mut l1 = l[n + i];
                if l1 > 15 {
                    l1 -= 16;
                    qh[i] |= m1;
                }
                let mut l2 = l[n + i + 32];
                if l2 > 15 {
                    l2 -= 16;
                    qh[i] |= m2;
                }
                qs[n / 2 + i] = l1 | (l2 << 4);
            }
            m1 <<= 2;
            m2 <<= 2;
        }

        let mut blk = vec![0u8; 176];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());
        blk[2..4].copy_from_slice(&dminbits.to_le_bytes());
        blk[4..16].copy_from_slice(&scales);
        blk[16..48].copy_from_slice(&qh);
        blk[48..176].copy_from_slice(&qs);
        out.extend_from_slice(&blk);
    }
    out
}

/// Pack Q6_K 6-bit quants (`0..=63`) into `ql[128]` low nibbles and `qh[64]` high 2-bit fields.
fn pack_q6k_quants(l: &[u8; 256]) -> ([u8; 128], [u8; 64]) {
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    for j in (0..256).step_by(128) {
        for i in 0..32 {
            let q1 = l[j + i] & 0xF;
            let q2 = l[j + i + 32] & 0xF;
            let q3 = l[j + i + 64] & 0xF;
            let q4 = l[j + i + 96] & 0xF;
            ql[j / 2 + i] = q1 | (q3 << 4);
            ql[j / 2 + 32 + i] = q2 | (q4 << 4);
            qh[j / 4 + i] = (l[j + i] >> 4)
                | ((l[j + i + 32] >> 4) << 2)
                | ((l[j + i + 64] >> 4) << 4)
                | ((l[j + i + 96] >> 4) << 6);
        }
    }
    (ql, qh)
}

fn encode_q6_k(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 210);
    for block in values.chunks_exact(256) {
        let mut a = [0f32; 16];
        for sb in 0..16 {
            let sub = &block[sb * 16..sb * 16 + 16];
            let mut pos = 0.0f32;
            let mut neg = 0.0f32;
            for &v in sub {
                if v > pos {
                    pos = v;
                }
                if -v > neg {
                    neg = -v;
                }
            }
            // Signed 6-bit values span -32..=31.
            a[sb] = (pos / 31.0).max(neg / 32.0);
        }
        let max_a = a.iter().cloned().fold(0.0f32, f32::max);
        let (dbits, d) = f16_scale(max_a / 127.0);

        let mut scales = [0i8; 16];
        let mut l = [0u8; 256];
        for sb in 0..16 {
            let sc = if d > 0.0 {
                (a[sb] / d).round().clamp(0.0, 127.0) as i32
            } else {
                0
            };
            scales[sb] = sc as i8;
            let dl = d * sc as f32;
            for ii in 0..16 {
                let x = block[sb * 16 + ii];
                let q = if dl != 0.0 {
                    (x / dl).round().clamp(-32.0, 31.0) as i32
                } else {
                    0
                };
                l[sb * 16 + ii] = (q + 32) as u8;
            }
        }

        let (ql, qh) = pack_q6k_quants(&l);

        let mut blk = vec![0u8; 210];
        blk[0..128].copy_from_slice(&ql);
        blk[128..192].copy_from_slice(&qh);
        for (i, &s) in scales.iter().enumerate() {
            blk[192 + i] = s as u8;
        }
        blk[208..210].copy_from_slice(&dbits.to_le_bytes());
        out.extend_from_slice(&blk);
    }
    out
}

// ====================== Ternary / FP4 / 1-2 bit ======================

#[inline]
fn quant_trit(x: f32, inv: f32) -> u8 {
    let v = (x * inv).round().clamp(-1.0, 1.0) as i32;
    (v + 1) as u8
}

/// Scale a base-3 packed value in `0..=242` to its 0..255 byte representation.
#[inline]
fn pack_trit_byte(q: u16) -> u8 {
    ((q as u32 * 256 + 242) / 243) as u8
}

fn encode_tq1_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 54);
    for block in values.chunks_exact(256) {
        let d = max_abs(block);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let (dbits, _) = f16_scale(d);
        let mut blk = vec![0u8; 54];
        blk[52..54].copy_from_slice(&dbits.to_le_bytes());

        for m in 0..32 {
            let mut q = 0u16;
            for n in 0..5 {
                q = q * 3 + quant_trit(block[m + n * 32], inv) as u16;
            }
            blk[m] = pack_trit_byte(q);
        }
        for m in 0..16 {
            let mut q = 0u16;
            for n in 0..5 {
                q = q * 3 + quant_trit(block[160 + m + n * 16], inv) as u16;
            }
            blk[32 + m] = pack_trit_byte(q);
        }
        for j in 0..4 {
            let mut q = 0u16;
            for m in 0..4 {
                q = q * 3 + quant_trit(block[240 + j + m * 4], inv) as u16;
            }
            q *= 3;
            blk[48 + j] = pack_trit_byte(q);
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_tq2_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 66);
    for block in values.chunks_exact(256) {
        let d = max_abs(block);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let (dbits, _) = f16_scale(d);
        let mut blk = vec![0u8; 66];
        blk[64..66].copy_from_slice(&dbits.to_le_bytes());
        for chunk in 0..2 {
            let xbase = chunk * 128;
            for m in 0..32 {
                let mut q = 0u8;
                for n in 0..4 {
                    let xi = quant_trit(block[xbase + m + n * 32], inv);
                    q |= (xi & 3) << (2 * n);
                }
                blk[chunk * 32 + m] = q;
            }
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_ptq1_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 128 * 28);
    for block in values.chunks_exact(128) {
        let d = max_abs(block);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let (dbits, _) = f16_scale(d);
        let mut blk = vec![0u8; 28];
        blk[26..28].copy_from_slice(&dbits.to_le_bytes());

        for m in 0..16 {
            let mut q = 0u16;
            for n in 0..5 {
                q = q * 3 + quant_trit(block[m + n * 16], inv) as u16;
            }
            blk[m] = pack_trit_byte(q);
        }
        for m in 0..8 {
            let mut q = 0u16;
            for n in 0..5 {
                q = q * 3 + quant_trit(block[80 + m + n * 8], inv) as u16;
            }
            blk[16 + m] = pack_trit_byte(q);
        }
        for h in 0..2 {
            let mut q = 0u16;
            for m in 0..4 {
                q = q * 3 + quant_trit(block[120 + h + m * 2], inv) as u16;
            }
            q *= 3;
            blk[24 + h] = pack_trit_byte(q);
        }
        out.extend_from_slice(&blk);
    }
    out
}

#[inline]
fn fp4_best_index(x: f32, d: f32) -> u8 {
    let mut best = 0u8;
    let mut best_err = (KVALUES_FP4[0] as f32 * d - x).abs();
    for i in 1..16 {
        let err = (KVALUES_FP4[i] as f32 * d - x).abs();
        if err < best_err {
            best_err = err;
            best = i as u8;
        }
    }
    best
}

fn encode_mxfp4(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 17);
    for block in values.chunks_exact(32) {
        let amax = max_abs(block);
        let e = if amax > 0.0 && amax.is_finite() {
            let e = ((amax as f64 / 12.0).log2().ceil() + 128.0) as i32;
            e.clamp(0, 252) as u8
        } else {
            0
        };
        let d = e8m0_half(e);
        let mut blk = vec![0u8; 17];
        blk[0] = e;
        for j in 0..16 {
            let lo = fp4_best_index(block[j], d);
            let hi = fp4_best_index(block[j + 16], d);
            blk[1 + j] = lo | (hi << 4);
        }
        out.extend_from_slice(&blk);
    }
    out
}

/// Port of `ggml_fp32_to_ue4m3` from ggml-impl.h (rounded, bias 7).
fn fp32_to_ue4m3(x: f32) -> u8 {
    if !(x > 0.0) {
        return 0;
    }
    let x = x.min(448.0);
    let bits = x.to_bits();
    let fp32_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let fp32_man = ((bits >> 20) & 0x7) as i32;
    let mut ue_exp = fp32_exp + 7;
    if ue_exp <= 0 {
        let mut man = (x * 512.0 + 0.5) as i32;
        if man > 7 {
            man = 7;
        }
        if man < 1 {
            return 0;
        }
        return man as u8;
    }
    if ue_exp >= 15 {
        return 0x7E;
    }
    let round_bit = ((bits >> 19) & 1) as i32;
    let mut ue_man = fp32_man + round_bit;
    if ue_man > 7 {
        ue_man = 0;
        ue_exp += 1;
        if ue_exp >= 15 {
            return 0x7E;
        }
    }
    ((ue_exp << 3) | ue_man) as u8
}

fn encode_nvfp4(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 64 * 36);
    for block in values.chunks_exact(64) {
        let mut blk = vec![0u8; 36];
        for s in 0..4 {
            let sub = &block[s * 16..s * 16 + 16];
            let amax = max_abs(sub);
            let ue = fp32_to_ue4m3(amax / 6.0);
            blk[s] = ue;
            let d = ue4m3_to_fp32(ue);
            for j in 0..8 {
                let lo = fp4_best_index(sub[j], d);
                let hi = fp4_best_index(sub[j + 8], d);
                blk[4 + s * 8 + j] = lo | (hi << 4);
            }
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_q1_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 128 * 18);
    for block in values.chunks_exact(128) {
        let sum_abs = block.iter().fold(0.0f32, |s, v| s + v.abs());
        let (dbits, _) = f16_scale(sum_abs / 128.0);
        let mut blk = vec![0u8; 18];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());
        for (j, &v) in block.iter().enumerate() {
            if v >= 0.0 {
                blk[2 + j / 8] |= 1 << (j % 8);
            }
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_q2_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 64 * 18);
    for block in values.chunks_exact(64) {
        let d = max_abs(block);
        let (dbits, d_eff) = f16_scale(d);
        let inv = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let mut blk = vec![0u8; 18];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());
        for (j, &v) in block.iter().enumerate() {
            let q = ((v * inv).round().clamp(-1.0, 2.0) as i32 + 1) as u8;
            blk[2 + j / 4] |= (q & 3) << (2 * (j % 4));
        }
        out.extend_from_slice(&blk);
    }
    out
}

// ====================== IQ4_NL / IQ4_XS ======================

fn iq4nl_best_index(x: f32, scale: f32) -> u8 {
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for (i, &t) in KVALUES_IQ4NL.iter().enumerate() {
        let err = (x - t as f32 * scale).abs();
        if err < best_err {
            best_err = err;
            best = i as u8;
        }
    }
    best
}

/// Least-squares scale for a group of values using the non-linear IQ4_NL table.
fn iq4nl_fit_scale(vals: &[f32]) -> f32 {
    let mut max_pos = 0.0f32;
    let mut max_neg = 0.0f32;
    for &v in vals {
        if v > max_pos {
            max_pos = v;
        }
        if -v > max_neg {
            max_neg = -v;
        }
    }
    let mut scale = (max_pos / 113.0).max(max_neg / 127.0);
    if !(scale > 0.0) {
        return 0.0;
    }
    for _ in 0..2 {
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for &x in vals {
            let t = KVALUES_IQ4NL[iq4nl_best_index(x, scale) as usize] as f32;
            num += x * t;
            den += t * t;
        }
        if den > 0.0 {
            let s = num / den;
            if s > 0.0 && s.is_finite() {
                scale = s;
            }
        }
    }
    scale
}

fn encode_iq4_nl(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 18);
    for block in values.chunks_exact(32) {
        let scale = iq4nl_fit_scale(block);
        let (dbits, d) = f16_scale(scale);
        let mut blk = vec![0u8; 18];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());
        for j in 0..16 {
            let lo = iq4nl_best_index(block[j], d);
            let hi = iq4nl_best_index(block[j + 16], d);
            blk[2 + j] = lo | (hi << 4);
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_iq4_xs(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 136);
    for block in values.chunks_exact(256) {
        let mut target = [0f32; 8];
        for ib in 0..8 {
            target[ib] = iq4nl_fit_scale(&block[ib * 32..ib * 32 + 32]);
        }
        let max_s = target.iter().cloned().fold(0.0f32, f32::max);
        let (dbits, d) = f16_scale(max_s / 31.0);

        let mut blk = vec![0u8; 136];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());
        let mut scales_h = 0u16;
        let mut scales_l = [0u8; 4];
        for ib in 0..8 {
            let code = if d > 0.0 {
                (target[ib] / d).round().clamp(0.0, 31.0) as u8
            } else {
                0
            };
            let ls = code + 32; // ls in 32..=63 -> dl = d * (ls - 32) >= 0
            scales_l[ib / 2] |= (ls & 0xF) << (4 * (ib % 2));
            scales_h |= (((ls >> 4) & 3) as u16) << (2 * ib);
            let dl = d * code as f32;
            for j in 0..16 {
                let lo = iq4nl_best_index(block[ib * 32 + j], dl);
                let hi = iq4nl_best_index(block[ib * 32 + j + 16], dl);
                blk[8 + ib * 16 + j] = lo | (hi << 4);
            }
        }
        blk[2..4].copy_from_slice(&scales_h.to_le_bytes());
        blk[4..8].copy_from_slice(&scales_l);
        out.extend_from_slice(&blk);
    }
    out
}

// ====================== IQ grid encoders ======================

fn max_byte_u64(table: &[u64]) -> f32 {
    let mut m = 0u8;
    for &w in table {
        for j in 0..8 {
            m = m.max(((w >> (8 * j)) & 0xFF) as u8);
        }
    }
    m as f32
}

fn max_byte_u32(table: &[u32]) -> f32 {
    let mut m = 0u8;
    for &w in table {
        for j in 0..4 {
            m = m.max(((w >> (8 * j)) & 0xFF) as u8);
        }
    }
    m as f32
}

/// Find the 7-bit index whose `KSIGNS_IQ2XS` mask equals `mask` (even parity only).
fn sign_index_for_mask(mask: u8) -> u8 {
    for (i, &m) in KSIGNS_IQ2XS.iter().enumerate() {
        if m == mask {
            return i as u8;
        }
    }
    debug_assert!(false, "IQ sign mask {mask:#04x} has no KSIGNS entry");
    0
}

/// Best 8-value grid for `xs` at scale `db`, requiring an even-parity sign mask.
/// Returns `(grid index, sign mask, squared error)`.
fn best_grid8_even_parity(table: &[u64], xs: &[f32], db: f32) -> (usize, u8, f32) {
    let mut ideal_mask = 0u8;
    let mut ideal_neg = 0u32;
    for j in 0..8 {
        if xs[j] < 0.0 {
            ideal_mask |= 1 << j;
            ideal_neg += 1;
        }
    }
    let mut best_idx = 0usize;
    let mut best_mask = 0u8;
    let mut best_err = f32::INFINITY;
    for (idx, &word) in table.iter().enumerate() {
        let mut base_err = 0.0f32;
        let mut min_pen = f32::INFINITY;
        let mut min_j = 0usize;
        for j in 0..8 {
            let a = xs[j].abs();
            let m = ((word >> (8 * j)) & 0xFF) as f32 * db;
            let diff = a - m;
            base_err += diff * diff;
            let pen = 4.0 * a * m;
            if pen < min_pen {
                min_pen = pen;
                min_j = j;
            }
        }
        let (err, mask) = if ideal_neg % 2 == 0 {
            (base_err, ideal_mask)
        } else {
            (base_err + min_pen, ideal_mask ^ (1 << min_j))
        };
        if err < best_err {
            best_err = err;
            best_idx = idx;
            best_mask = mask;
        }
    }
    (best_idx, best_mask, best_err)
}

/// Best 8-value grid for `xs` at scale `db` with unconstrained signs.
fn best_grid8_free(table: &[u64], xs: &[f32], db: f32) -> (usize, u8, f32) {
    let mut mask = 0u8;
    for j in 0..8 {
        if xs[j] < 0.0 {
            mask |= 1 << j;
        }
    }
    let mut best_idx = 0usize;
    let mut best_err = f32::INFINITY;
    for (idx, &word) in table.iter().enumerate() {
        let mut err = 0.0f32;
        for j in 0..8 {
            let a = xs[j].abs();
            let m = ((word >> (8 * j)) & 0xFF) as f32 * db;
            let diff = a - m;
            err += diff * diff;
        }
        if err < best_err {
            best_err = err;
            best_idx = idx;
        }
    }
    (best_idx, mask, best_err)
}

struct Side4 {
    base_idx: usize,
    base_err: f32,
    base_mask: u8,
    flip_idx: usize,
    flip_err: f32,
    flip_mask: u8,
}

/// Best 4-value grid for `xs` at scale `db`. `base_*` keeps the ideal signs,
/// `flip_*` picks the grid and one sign flip minimizing error when the group
/// parity requires an odd number of flips on this side.
fn search_grid4_side(table: &[u32], xs: &[f32], db: f32) -> Side4 {
    let mut ideal_mask = 0u8;
    for j in 0..4 {
        if xs[j] < 0.0 {
            ideal_mask |= 1 << j;
        }
    }
    let mut res = Side4 {
        base_idx: 0,
        base_err: f32::INFINITY,
        base_mask: ideal_mask,
        flip_idx: 0,
        flip_err: f32::INFINITY,
        flip_mask: ideal_mask,
    };
    for (idx, &word) in table.iter().enumerate() {
        let mut base_err = 0.0f32;
        let mut min_pen = f32::INFINITY;
        let mut min_j = 0usize;
        for j in 0..4 {
            let a = xs[j].abs();
            let m = ((word >> (8 * j)) & 0xFF) as f32 * db;
            let diff = a - m;
            base_err += diff * diff;
            let pen = 4.0 * a * m;
            if pen < min_pen {
                min_pen = pen;
                min_j = j;
            }
        }
        if base_err < res.base_err {
            res.base_err = base_err;
            res.base_idx = idx;
            res.base_mask = ideal_mask;
        }
        let flip_err = base_err + min_pen;
        if flip_err < res.flip_err {
            res.flip_err = flip_err;
            res.flip_idx = idx;
            res.flip_mask = ideal_mask ^ (1 << min_j);
        }
    }
    res
}

/// Best 4-value grid with unconstrained signs.
fn best_grid4_free(table: &[u32], xs: &[f32], db: f32) -> (usize, u8, f32) {
    let mut mask = 0u8;
    for j in 0..4 {
        if xs[j] < 0.0 {
            mask |= 1 << j;
        }
    }
    let mut best_idx = 0usize;
    let mut best_err = f32::INFINITY;
    for (idx, &word) in table.iter().enumerate() {
        let mut err = 0.0f32;
        for j in 0..4 {
            let a = xs[j].abs();
            let m = ((word >> (8 * j)) & 0xFF) as f32 * db;
            let diff = a - m;
            err += diff * diff;
        }
        if err < best_err {
            best_err = err;
            best_idx = idx;
        }
    }
    (best_idx, mask, best_err)
}

/// Choose best grid1/grid2 pair and an even-parity sign mask for an 8-value IQ3 group.
fn best_iq3_pair_even(table: &[u32], xs: &[f32], db: f32) -> (usize, usize, u8, f32) {
    let s1 = search_grid4_side(table, &xs[0..4], db);
    let s2 = search_grid4_side(table, &xs[4..8], db);
    let ideal_neg = xs.iter().filter(|&&x| x < 0.0).count();
    if ideal_neg % 2 == 0 {
        (
            s1.base_idx,
            s2.base_idx,
            s1.base_mask | (s2.base_mask << 4),
            s1.base_err + s2.base_err,
        )
    } else {
        let err_a = s1.flip_err + s2.base_err;
        let err_b = s1.base_err + s2.flip_err;
        if err_a <= err_b {
            (
                s1.flip_idx,
                s2.base_idx,
                s1.flip_mask | (s2.base_mask << 4),
                err_a,
            )
        } else {
            (
                s1.base_idx,
                s2.flip_idx,
                s1.base_mask | (s2.flip_mask << 4),
                err_b,
            )
        }
    }
}

fn encode_iq2_xxs(values: &[f32]) -> Vec<u8> {
    let gmax = max_byte_u64(&IQ2XXS_GRID);
    let mut out = Vec::with_capacity(values.len() / 256 * 66);
    for block in values.chunks_exact(256) {
        let amax = max_abs(block);
        let d_raw = if amax > 0.0 && gmax > 0.0 {
            amax / (gmax * 3.875)
        } else {
            0.0
        };
        let (dbits, d) = f16_scale(d_raw);
        let mut blk = vec![0u8; 66];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());

        for ib32 in 0..8 {
            let mut best_code = 0u8;
            let mut best_err = f32::INFINITY;
            let mut best_idx = [0usize; 4];
            let mut best_mask = [0u8; 4];
            for code in 0..16u32 {
                let db = d * (0.5 + code as f32) * 0.25;
                let mut total = 0.0f32;
                let mut idxs = [0usize; 4];
                let mut masks = [0u8; 4];
                for l in 0..4 {
                    let base = ib32 * 32 + l * 8;
                    let (idx, mask, err) =
                        best_grid8_even_parity(&IQ2XXS_GRID, &block[base..base + 8], db);
                    idxs[l] = idx;
                    masks[l] = mask;
                    total += err;
                }
                if total < best_err {
                    best_err = total;
                    best_code = code as u8;
                    best_idx = idxs;
                    best_mask = masks;
                }
            }
            let a0 = (best_idx[0] as u32)
                | ((best_idx[1] as u32) << 8)
                | ((best_idx[2] as u32) << 16)
                | ((best_idx[3] as u32) << 24);
            let mut a1 = (best_code as u32) << 28;
            for l in 0..4 {
                a1 |= (sign_index_for_mask(best_mask[l]) as u32) << (7 * l);
            }
            let off = 2 + ib32 * 8;
            blk[off..off + 4].copy_from_slice(&a0.to_le_bytes());
            blk[off + 4..off + 8].copy_from_slice(&a1.to_le_bytes());
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_iq2_xs(values: &[f32]) -> Vec<u8> {
    let gmax = max_byte_u64(&IQ2XS_GRID);
    let mut out = Vec::with_capacity(values.len() / 256 * 74);
    for block in values.chunks_exact(256) {
        let amax = max_abs(block);
        let d_raw = if amax > 0.0 && gmax > 0.0 {
            amax / (gmax * 3.875)
        } else {
            0.0
        };
        let (dbits, d) = f16_scale(d_raw);
        let mut blk = vec![0u8; 74];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());

        for ib32 in 0..8 {
            let mut sc = 0u8;
            for half in 0..2 {
                let mut best_code = 0u8;
                let mut best_err = f32::INFINITY;
                let mut best_idx = [0usize; 2];
                let mut best_mask = [0u8; 2];
                for code in 0..16u32 {
                    let db = d * (0.5 + code as f32) * 0.25;
                    let mut total = 0.0f32;
                    let mut idxs = [0usize; 2];
                    let mut masks = [0u8; 2];
                    for k in 0..2 {
                        let l = half * 2 + k;
                        let base = ib32 * 32 + l * 8;
                        let (idx, mask, err) =
                            best_grid8_even_parity(&IQ2XS_GRID, &block[base..base + 8], db);
                        idxs[k] = idx;
                        masks[k] = mask;
                        total += err;
                    }
                    if total < best_err {
                        best_err = total;
                        best_code = code as u8;
                        best_idx = idxs;
                        best_mask = masks;
                    }
                }
                sc |= best_code << (4 * half);
                for k in 0..2 {
                    let l = half * 2 + k;
                    let w =
                        (best_idx[k] as u16) | ((sign_index_for_mask(best_mask[k]) as u16) << 9);
                    let off = 2 + (4 * ib32 + l) * 2;
                    blk[off..off + 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            blk[66 + ib32] = sc;
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_iq2_s(values: &[f32]) -> Vec<u8> {
    let gmax = max_byte_u64(&IQ2S_GRID);
    let mut out = Vec::with_capacity(values.len() / 256 * 82);
    for block in values.chunks_exact(256) {
        let amax = max_abs(block);
        let d_raw = if amax > 0.0 && gmax > 0.0 {
            amax / (gmax * 3.875)
        } else {
            0.0
        };
        let (dbits, d) = f16_scale(d_raw);
        let mut blk = vec![0u8; 82];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());

        for ib32 in 0..8 {
            let mut sc = 0u8;
            let mut qhb = 0u8;
            for half in 0..2 {
                let mut best_code = 0u8;
                let mut best_err = f32::INFINITY;
                let mut best_idx = [0usize; 2];
                let mut best_mask = [0u8; 2];
                for code in 0..16u32 {
                    let db = d * (0.5 + code as f32) * 0.25;
                    let mut total = 0.0f32;
                    let mut idxs = [0usize; 2];
                    let mut masks = [0u8; 2];
                    for k in 0..2 {
                        let l = half * 2 + k;
                        let base = ib32 * 32 + l * 8;
                        let (idx, mask, err) =
                            best_grid8_free(&IQ2S_GRID, &block[base..base + 8], db);
                        idxs[k] = idx;
                        masks[k] = mask;
                        total += err;
                    }
                    if total < best_err {
                        best_err = total;
                        best_code = code as u8;
                        best_idx = idxs;
                        best_mask = masks;
                    }
                }
                sc |= best_code << (4 * half);
                for k in 0..2 {
                    let l = half * 2 + k;
                    let idx = best_idx[k];
                    blk[2 + 4 * ib32 + l] = (idx & 0xFF) as u8;
                    blk[2 + 32 + 4 * ib32 + l] = best_mask[k];
                    qhb |= (((idx >> 8) & 3) as u8) << (2 * l);
                }
            }
            blk[66 + ib32] = qhb;
            blk[74 + ib32] = sc;
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_iq3_xxs(values: &[f32]) -> Vec<u8> {
    let gmax = max_byte_u32(&IQ3XXS_GRID);
    let mut out = Vec::with_capacity(values.len() / 256 * 98);
    for block in values.chunks_exact(256) {
        let amax = max_abs(block);
        let d_raw = if amax > 0.0 && gmax > 0.0 {
            amax / (gmax * 7.75)
        } else {
            0.0
        };
        let (dbits, d) = f16_scale(d_raw);
        let mut blk = vec![0u8; 98];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());

        for ib32 in 0..8 {
            let mut best_code = 0u8;
            let mut best_err = f32::INFINITY;
            let mut best_g1 = [0usize; 4];
            let mut best_g2 = [0usize; 4];
            let mut best_mask = [0u8; 4];
            for code in 0..16u32 {
                let db = d * (0.5 + code as f32) * 0.5;
                let mut total = 0.0f32;
                let mut g1s = [0usize; 4];
                let mut g2s = [0usize; 4];
                let mut masks = [0u8; 4];
                for l in 0..4 {
                    let base = ib32 * 32 + l * 8;
                    let (g1, g2, mask, err) =
                        best_iq3_pair_even(&IQ3XXS_GRID, &block[base..base + 8], db);
                    g1s[l] = g1;
                    g2s[l] = g2;
                    masks[l] = mask;
                    total += err;
                }
                if total < best_err {
                    best_err = total;
                    best_code = code as u8;
                    best_g1 = g1s;
                    best_g2 = g2s;
                    best_mask = masks;
                }
            }
            let mut aux = (best_code as u32) << 28;
            for l in 0..4 {
                blk[2 + 8 * ib32 + 2 * l] = best_g1[l] as u8;
                blk[2 + 8 * ib32 + 2 * l + 1] = best_g2[l] as u8;
                aux |= (sign_index_for_mask(best_mask[l]) as u32) << (7 * l);
            }
            let off = 66 + 4 * ib32;
            blk[off..off + 4].copy_from_slice(&aux.to_le_bytes());
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_iq3_s(values: &[f32]) -> Vec<u8> {
    let gmax = max_byte_u32(&IQ3S_GRID);
    let mut out = Vec::with_capacity(values.len() / 256 * 110);
    for block in values.chunks_exact(256) {
        let amax = max_abs(block);
        let d_raw = if amax > 0.0 && gmax > 0.0 {
            amax / (gmax * 31.0)
        } else {
            0.0
        };
        let (dbits, d) = f16_scale(d_raw);
        let mut blk = vec![0u8; 110];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());
        let mut scales = [0u8; 4];

        for g in 0..8 {
            let mut best_code = 0u8;
            let mut best_err = f32::INFINITY;
            let mut best_i1 = [0usize; 4];
            let mut best_i2 = [0usize; 4];
            let mut best_signs = [0u8; 4];
            for code in 0..16u32 {
                let db = d * (1.0 + 2.0 * code as f32);
                let mut total = 0.0f32;
                let mut i1s = [0usize; 4];
                let mut i2s = [0usize; 4];
                let mut signs = [0u8; 4];
                for l in 0..4 {
                    let base = g * 32 + l * 8;
                    let (i1, m1, e1) = best_grid4_free(&IQ3S_GRID, &block[base..base + 4], db);
                    let (i2, m2, e2) = best_grid4_free(&IQ3S_GRID, &block[base + 4..base + 8], db);
                    i1s[l] = i1;
                    i2s[l] = i2;
                    signs[l] = m1 | (m2 << 4);
                    total += e1 + e2;
                }
                if total < best_err {
                    best_err = total;
                    best_code = code as u8;
                    best_i1 = i1s;
                    best_i2 = i2s;
                    best_signs = signs;
                }
            }
            scales[g / 2] |= best_code << (4 * (g % 2));
            let mut qhb = 0u8;
            for l in 0..4 {
                let i1 = best_i1[l];
                let i2 = best_i2[l];
                blk[2 + 8 * g + 2 * l] = (i1 & 0xFF) as u8;
                blk[2 + 8 * g + 2 * l + 1] = (i2 & 0xFF) as u8;
                if (i1 >> 8) & 1 != 0 {
                    qhb |= 1 << (2 * l);
                }
                if (i2 >> 8) & 1 != 0 {
                    qhb |= 1 << (2 * l + 1);
                }
                blk[74 + 4 * g + l] = best_signs[l];
            }
            blk[66 + g] = qhb;
        }
        blk[106..110].copy_from_slice(&scales);
        out.extend_from_slice(&blk);
    }
    out
}

#[inline]
fn best_iq1s_group(xs: &[f32], dl: f32, neg_delta: bool) -> (usize, f32) {
    let delta = if neg_delta { -0.125f32 } else { 0.125f32 };
    let mut best_idx = 0usize;
    let mut best_err = f32::INFINITY;
    for (idx, &word) in IQ1S_GRID.iter().enumerate() {
        let mut err = 0.0f32;
        for j in 0..8 {
            let g = (((word >> (8 * j)) & 0xFF) as u8 as i8) as f32;
            let v = dl * (g + delta);
            let diff = xs[j] - v;
            err += diff * diff;
        }
        if err < best_err {
            best_err = err;
            best_idx = idx;
        }
    }
    (best_idx, best_err)
}

#[inline]
fn best_iq1s_delta(xs: &[f32], dl: f32) -> (usize, bool, f32) {
    let (i_pos, e_pos) = best_iq1s_group(xs, dl, false);
    let (i_neg, e_neg) = best_iq1s_group(xs, dl, true);
    if e_neg < e_pos {
        (i_neg, true, e_neg)
    } else {
        (i_pos, false, e_pos)
    }
}

#[inline]
fn iq1_scale_estimate(group_amax: f32, d: f32) -> i32 {
    if !(d > 0.0) || !group_amax.is_finite() {
        return 0;
    }
    let factor = group_amax / (1.125 * d);
    (((factor - 1.0) * 0.5).round() as i32).clamp(0, 7)
}

#[inline]
fn push_candidate(cands: &mut [i32; 8], n: &mut usize, c: i32) {
    let c = c.clamp(0, 7);
    if !cands[..*n].contains(&c) && *n < cands.len() {
        cands[*n] = c;
        *n += 1;
    }
}

fn encode_iq1_s(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 50);
    for block in values.chunks_exact(256) {
        let amax = max_abs(block);
        let d_raw = if amax > 0.0 {
            amax / (15.0 * 1.125)
        } else {
            0.0
        };
        let (dbits, d) = f16_scale(d_raw);
        let mut blk = vec![0u8; 50];
        blk[0..2].copy_from_slice(&dbits.to_le_bytes());

        for ib in 0..8 {
            let base = ib * 32;
            let group_amax = max_abs(&block[base..base + 32]);
            let est = iq1_scale_estimate(group_amax, d);
            let mut cands = [0i32; 8];
            let mut nc = 0usize;
            for dc in [-2, -1, 0, 1] {
                push_candidate(&mut cands, &mut nc, est + dc);
            }
            let mut best_code = 0u8;
            let mut best_neg = false;
            let mut best_idx = [0usize; 4];
            let mut best_err = f32::INFINITY;
            for &code in &cands[..nc] {
                let dl = d * (2 * code as i32 + 1) as f32;
                for neg in [false, true] {
                    let mut total = 0.0f32;
                    let mut idxs = [0usize; 4];
                    for l in 0..4 {
                        let (idx, err) =
                            best_iq1s_group(&block[base + l * 8..base + l * 8 + 8], dl, neg);
                        idxs[l] = idx;
                        total += err;
                    }
                    if total < best_err {
                        best_err = total;
                        best_code = code as u8;
                        best_neg = neg;
                        best_idx = idxs;
                    }
                }
            }
            let mut qhw = ((best_code as u16) << 12) | if best_neg { 0x8000 } else { 0 };
            for l in 0..4 {
                blk[2 + 4 * ib + l] = (best_idx[l] & 0xFF) as u8;
                qhw |= (((best_idx[l] >> 8) & 7) as u16) << (3 * l);
            }
            blk[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&qhw.to_le_bytes());
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_iq1_m(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 256 * 56);
    for block in values.chunks_exact(256) {
        let amax = max_abs(block);
        let d_raw = if amax > 0.0 {
            amax / (15.0 * 1.125)
        } else {
            0.0
        };
        let (dbits, d) = f16_scale(d_raw);

        // Pack the f16 d bits into the top nibbles of the four u16 scale words.
        let mut sc_words = [0u16; 4];
        for p in 0..4 {
            sc_words[p] = (((dbits >> (4 * p)) & 0xF) as u16) << 12;
        }
        let mut blk = vec![0u8; 56];

        for ib in 0..8 {
            let base = ib * 32;
            let word = ib / 2;
            let sh = 6 * (ib % 2);
            for pair in 0..2 {
                let l0 = pair * 2;
                let l1 = l0 + 1;
                let a0 = max_abs(&block[base + l0 * 8..base + l0 * 8 + 8]);
                let a1 = max_abs(&block[base + l1 * 8..base + l1 * 8 + 8]);
                let est0 = iq1_scale_estimate(a0, d);
                let est1 = iq1_scale_estimate(a1, d);
                let mut cands = [0i32; 8];
                let mut nc = 0usize;
                for dc in [-2, -1, 0, 1] {
                    push_candidate(&mut cands, &mut nc, est0 + dc);
                    push_candidate(&mut cands, &mut nc, est1 + dc);
                }
                let mut best_code = 0u8;
                let mut best_err = f32::INFINITY;
                let mut best_idx = [0usize; 2];
                let mut best_neg = [false; 2];
                for &code in &cands[..nc] {
                    let dl = d * (2 * code as i32 + 1) as f32;
                    let mut total = 0.0f32;
                    let mut idxs = [0usize; 2];
                    let mut negs = [false; 2];
                    for k in 0..2 {
                        let l = pair * 2 + k;
                        let (idx, neg, err) =
                            best_iq1s_delta(&block[base + l * 8..base + l * 8 + 8], dl);
                        idxs[k] = idx;
                        negs[k] = neg;
                        total += err;
                    }
                    if total < best_err {
                        best_err = total;
                        best_code = code as u8;
                        best_idx = idxs;
                        best_neg = negs;
                    }
                }
                sc_words[word] |= (best_code as u16) << (sh + 3 * pair);
                let qh_idx = 32 + 2 * ib + pair;
                for k in 0..2 {
                    let l = pair * 2 + k;
                    let idx = best_idx[k];
                    blk[4 * ib + l] = (idx & 0xFF) as u8;
                    let bit_base = if k == 0 { 0 } else { 4 };
                    blk[qh_idx] |= (((idx >> 8) & 7) as u8) << bit_base;
                    if best_neg[k] {
                        blk[qh_idx] |= if k == 0 { 0x08 } else { 0x80 };
                    }
                }
            }
        }
        for p in 0..4 {
            blk[48 + 2 * p..50 + 2 * p].copy_from_slice(&sc_words[p].to_le_bytes());
        }
        out.extend_from_slice(&blk);
    }
    out
}

/// Encode f32 values into ggml block storage for `ty`.
pub fn encode_f32(values: &[f32], ty: GgmlType) -> Result<Vec<u8>, QuantError> {
    let bs = ty.block_size();
    if values.len() % bs != 0 {
        return Err(QuantError::MisalignedRow {
            ty,
            len: values.len(),
            block: bs,
        });
    }
    Ok(match ty {
        GgmlType::F32 => encode_f32_raw(values),
        GgmlType::F16 => encode_f16(values),
        GgmlType::BF16 => encode_bf16(values),
        GgmlType::Q8_0 => encode_q8_0(values),
        GgmlType::Q8_1 => encode_q8_1(values),
        GgmlType::Q4_0 => encode_q4_0(values),
        GgmlType::Q4_1 => encode_q4_1(values),
        GgmlType::Q5_0 => encode_q5_0(values),
        GgmlType::Q5_1 => encode_q5_1(values),
        GgmlType::Q2_K => encode_q2_k(values),
        GgmlType::Q3_K => encode_q3_k(values),
        GgmlType::Q4_K => encode_q4_k(values),
        GgmlType::Q5_K => encode_q5_k(values),
        GgmlType::Q6_K => encode_q6_k(values),
        GgmlType::Q8_K => encode_q8_k(values),
        GgmlType::IQ2_XXS => encode_iq2_xxs(values),
        GgmlType::IQ2_XS => encode_iq2_xs(values),
        GgmlType::IQ3_XXS => encode_iq3_xxs(values),
        GgmlType::IQ1_S => encode_iq1_s(values),
        GgmlType::IQ4_NL => encode_iq4_nl(values),
        GgmlType::IQ3_S => encode_iq3_s(values),
        GgmlType::IQ2_S => encode_iq2_s(values),
        GgmlType::IQ4_XS => encode_iq4_xs(values),
        GgmlType::IQ1_M => encode_iq1_m(values),
        GgmlType::TQ1_0 => encode_tq1_0(values),
        GgmlType::TQ2_0 => encode_tq2_0(values),
        GgmlType::MXFP4 => encode_mxfp4(values),
        GgmlType::NVFP4 => encode_nvfp4(values),
        GgmlType::Q1_0 => encode_q1_0(values),
        GgmlType::Q2_0 => encode_q2_0(values),
        GgmlType::PTQ1_0 => encode_ptq1_0(values),
        GgmlType::I8 => encode_i8(values),
        GgmlType::I16 => encode_i16(values),
        GgmlType::I32 => encode_i32(values),
        GgmlType::I64 => encode_i64(values),
        GgmlType::F64 => encode_f64(values),
        other => return Err(QuantError::NotQuantizable(other)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dequantize_row;

    const ALL_TYPES: &[GgmlType] = &[
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::Q8_1,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_K,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ3_XXS,
        GgmlType::IQ1_S,
        GgmlType::IQ4_NL,
        GgmlType::IQ3_S,
        GgmlType::IQ2_S,
        GgmlType::IQ4_XS,
        GgmlType::I8,
        GgmlType::I16,
        GgmlType::I32,
        GgmlType::I64,
        GgmlType::F64,
        GgmlType::IQ1_M,
        GgmlType::BF16,
        GgmlType::Q4_0_4_4,
        GgmlType::Q4_0_4_8,
        GgmlType::Q4_0_8_8,
        GgmlType::TQ1_0,
        GgmlType::TQ2_0,
        GgmlType::IQ4_NL_4_4,
        GgmlType::IQ4_NL_4_8,
        GgmlType::IQ4_NL_8_8,
        GgmlType::MXFP4,
        GgmlType::NVFP4,
        GgmlType::Q1_0,
        GgmlType::Q2_0,
        GgmlType::PTQ1_0,
    ];

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn random_values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let u = (lcg(&mut s) >> 40) as f32 / (1u32 << 24) as f32; // [0,1)
            let v = u * 4.0 - 2.0;
            out.push(v.clamp(-2.0, 2.0));
        }
        out
    }

    fn relative_rmse(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len() as f32;
        let mse: f32 = a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x - *y) * (*x - *y))
            .sum::<f32>()
            / n;
        let ms: f32 = a.iter().map(|x| x * x).sum::<f32>() / n;
        (mse / ms.max(1e-30)).sqrt()
    }

    fn rd_u16(b: &[u8], off: usize) -> u16 {
        u16::from_le_bytes([b[off], b[off + 1]])
    }

    fn rd_u32(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }

    fn avg_abs_max_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0f32, f32::max)
    }

    fn tolerance(ty: GgmlType) -> f32 {
        use GgmlType::*;
        match ty {
            F32 | F64 | I8 | I16 | I32 | I64 => 0.0,
            F16 => 0.002,
            BF16 => 0.01,
            Q8_0 | Q8_1 | Q8_K => 0.015,
            Q5_0 | Q5_1 | Q5_K => 0.06,
            Q6_K => 0.04,
            Q4_0 | Q4_1 => 0.10,
            Q4_K => 0.08,
            IQ4_NL | IQ4_XS => 0.085,
            Q3_K => 0.22,
            Q2_K => 0.38,
            IQ2_XXS => 0.42,
            IQ2_XS => 0.36,
            IQ2_S => 0.32,
            IQ3_XXS => 0.26,
            IQ3_S => 0.21,
            IQ1_S => 0.52,
            IQ1_M => 0.50,
            MXFP4 | NVFP4 => 0.16,
            Q1_0 => 0.60,
            Q2_0 | TQ1_0 | TQ2_0 | PTQ1_0 => 0.65,
            _ => panic!("no tolerance for {ty:?}"),
        }
    }

    #[test]
    fn all_supported_types_roundtrip_and_tolerances() {
        for (ti, &ty) in ALL_TYPES.iter().enumerate() {
            if !ty.is_supported() {
                continue;
            }
            let n = ty.block_size() * 2;
            let mut vals = random_values(
                n,
                0x9e37_79b9_7f4a_7c15 ^ (ti as u64).wrapping_mul(0x1234_5678),
            );
            match ty {
                GgmlType::I8 | GgmlType::I16 | GgmlType::I32 | GgmlType::I64 => {
                    vals = vals.iter().map(|v| v.round()).collect();
                }
                _ => {}
            }
            let enc = encode_f32(&vals, ty).unwrap_or_else(|e| panic!("{ty:?} encode failed: {e}"));
            assert_eq!(enc.len(), ty.type_size() * 2, "{ty:?} encoded byte length");
            let mut out = vec![0f32; n];
            dequantize_row(ty, &enc, &mut out)
                .unwrap_or_else(|e| panic!("{ty:?} dequantize failed: {e}"));
            assert!(
                out.iter().all(|v| v.is_finite()),
                "{ty:?} produced non-finite output"
            );
            let rel = relative_rmse(&vals, &out);
            let tol = tolerance(ty);
            assert!(
                rel <= tol,
                "{ty:?} relative RMSE {rel:.4} exceeds tolerance {tol}"
            );
        }
    }

    #[test]
    fn unsupported_types_and_misaligned_input() {
        for &ty in ALL_TYPES {
            let n = ty.block_size();
            if ty.is_supported() {
                assert!(
                    encode_f32(&vec![0.0; n], ty).is_ok(),
                    "{ty:?} is supported but has no encoder"
                );
            } else {
                let err = encode_f32(&vec![0.0; n], ty).unwrap_err();
                assert!(
                    matches!(err, QuantError::NotQuantizable(t) if t == ty),
                    "{ty:?} returned {err:?}"
                );
            }
        }
        let err = encode_f32(&vec![0.0; 255], GgmlType::TQ2_0).unwrap_err();
        assert!(matches!(
            err,
            QuantError::MisalignedRow {
                ty: GgmlType::TQ2_0,
                len: 255,
                block: 256
            }
        ));
        let err = encode_f32(&vec![0.0; 63], GgmlType::Q2_0).unwrap_err();
        assert!(matches!(
            err,
            QuantError::MisalignedRow {
                ty: GgmlType::Q2_0,
                len: 63,
                block: 64
            }
        ));
    }

    #[test]
    fn element_wise_rounding_and_lossless() {
        let vals = [0.4f32, -0.6, 2.5, -2.5, 40000.0, -40000.0];
        let enc = encode_f32(&vals, GgmlType::I16).unwrap();
        let got: Vec<i16> = enc
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got, vec![0, -1, 3, -3, 32767, -32768]);

        let vals32 = [1.4f32, -1.6, 1e12, -1e12];
        let enc32 = encode_f32(&vals32, GgmlType::I32).unwrap();
        let got32: Vec<i32> = enc32
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got32, vec![1, -2, i32::MAX, i32::MIN]);

        let vals64 = [1.5f32, -2.5, 1e15, -1e15];
        let enc64 = encode_f32(&vals64, GgmlType::I64).unwrap();
        let got64: Vec<i64> = enc64
            .chunks_exact(8)
            .map(|c| {
                let mut a = [0u8; 8];
                a.copy_from_slice(c);
                i64::from_le_bytes(a)
            })
            .collect();
        assert_eq!(
            got64,
            vec![2, -3, (1e15f32).round() as i64, (-1e15f32).round() as i64]
        );

        let src = [0.1f32, -3.25, 0.0, 1234.5];
        let encf64 = encode_f32(&src, GgmlType::F64).unwrap();
        let gotf64: Vec<f64> = encf64
            .chunks_exact(8)
            .map(|c| {
                let mut a = [0u8; 8];
                a.copy_from_slice(c);
                f64::from_le_bytes(a)
            })
            .collect();
        for (g, s) in gotf64.iter().zip(&src) {
            assert_eq!(*g, *s as f64);
        }
    }

    #[test]
    fn q1_0_and_q2_0_exact_blocks() {
        // Q1_0: alternating +2/-2 gives d = 2.0 and 0x55 sign bytes.
        let vals: Vec<f32> = (0..128)
            .map(|j| if j % 2 == 0 { 2.0 } else { -2.0 })
            .collect();
        let enc = encode_f32(&vals, GgmlType::Q1_0).unwrap();
        let mut expected = vec![0u8; 18];
        expected[0..2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        for b in expected[2..18].iter_mut() {
            *b = 0x55;
        }
        assert_eq!(enc, expected);
        let mut out = vec![0f32; 128];
        dequantize_row(GgmlType::Q1_0, &enc, &mut out).unwrap();
        assert_eq!(out, vals);

        // Q2_0: levels -2, 0, +2 with d = amax = 2 -> codes 0, 1, 2.
        let vals: Vec<f32> = (0..64)
            .map(|j| match j % 3 {
                0 => -2.0,
                1 => 0.0,
                _ => 2.0,
            })
            .collect();
        let enc = encode_f32(&vals, GgmlType::Q2_0).unwrap();
        let mut expected = vec![0u8; 18];
        expected[0..2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        for (j, &v) in vals.iter().enumerate() {
            let code = ((v / 2.0).round() as i32 + 1) as u8;
            expected[2 + j / 4] |= code << (2 * (j % 4));
        }
        assert_eq!(enc, expected);
        let mut out = vec![0f32; 64];
        dequantize_row(GgmlType::Q2_0, &enc, &mut out).unwrap();
        assert_eq!(out, vals);
    }

    #[test]
    fn q8_1_known_fields() {
        let mut vals = vec![0f32; 32];
        vals[0] = 127.0;
        vals[1] = -127.0;
        for j in 2..32 {
            vals[j] = (((j as i32 * 37) % 255) - 127) as f32;
        }
        let enc = encode_f32(&vals, GgmlType::Q8_1).unwrap();
        assert_eq!(enc.len(), 36);
        // d = amax/127 = 1.0
        assert_eq!(rd_u16(&enc, 0), f32_to_f16(1.0));
        let mut sum = 0i32;
        for j in 0..32 {
            assert_eq!(enc[4 + j] as i8 as f32, vals[j], "qs[{j}]");
            sum += enc[4 + j] as i8 as i32;
        }
        assert_eq!(
            rd_u16(&enc, 2),
            f32_to_f16(sum as f32),
            "s field must be d * sum(qs) as f16"
        );
        let mut out = vec![0f32; 32];
        dequantize_row(GgmlType::Q8_1, &enc, &mut out).unwrap();
        assert_eq!(out, vals);

        // Non-trivial scale: check the d field and that s uses the same d convention.
        let vals2: Vec<f32> = (0..32).map(|j| ((j as f32) - 16.0) * 0.03).collect();
        let enc2 = encode_f32(&vals2, GgmlType::Q8_1).unwrap();
        let amax2 = max_abs(&vals2);
        let d2 = amax2 / 127.0;
        assert_eq!(rd_u16(&enc2, 0), f32_to_f16(d2));
        let sum2: i32 = (0..32).map(|j| enc2[4 + j] as i8 as i32).sum();
        assert_eq!(rd_u16(&enc2, 2), f32_to_f16(sum2 as f32 * d2));

        // Zero block stays finite and zero.
        let zero = encode_f32(&vec![0.0; 32], GgmlType::Q8_1).unwrap();
        assert_eq!(zero, vec![0u8; 36]);
    }

    #[test]
    fn q8_k_known_fields_and_bsums() {
        let mut vals = vec![0f32; 256];
        vals[0] = 127.0;
        vals[1] = -127.0;
        for j in 2..256 {
            vals[j] = (((j as i32 * 73) % 255) - 127) as f32;
        }
        let enc = encode_f32(&vals, GgmlType::Q8_K).unwrap();
        assert_eq!(enc.len(), 292);
        assert_eq!(rd_u32(&enc, 0), 1.0f32.to_bits());
        let mut qs = [0i8; 256];
        for j in 0..256 {
            qs[j] = enc[4 + j] as i8;
            assert_eq!(qs[j] as f32, vals[j], "qs[{j}]");
        }
        for g in 0..16 {
            let sum: i32 = qs[g * 16..g * 16 + 16].iter().map(|&q| q as i32).sum();
            let stored = rd_u16(&enc, 260 + g * 2) as i16;
            assert_eq!(stored as i32, sum, "bsums[{g}]");
        }
        let mut out = vec![0f32; 256];
        dequantize_row(GgmlType::Q8_K, &enc, &mut out).unwrap();
        assert_eq!(out, vals);

        let zero = encode_f32(&vec![0.0; 256], GgmlType::Q8_K).unwrap();
        assert_eq!(zero, vec![0u8; 292]);
    }

    fn ternary_values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let v = ((lcg(&mut s) >> 32) % 3) as i32 - 1;
            out.push(v as f32);
        }
        out[0] = 1.0;
        out[1] = -1.0;
        out[2] = 0.0;
        out
    }

    fn ref_tq1_0(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for block in values.chunks_exact(256) {
            let amax = max_abs(block);
            let id = if amax > 0.0 { 1.0 / amax } else { 0.0 };
            let mut blk = vec![0u8; 54];
            blk[52..54].copy_from_slice(&f32_to_f16(amax).to_le_bytes());
            for m in 0..32 {
                let mut q = 0u8;
                for n in 0..5 {
                    let xi = ((block[m + n * 32] * id).round() as i32 + 1) as u8;
                    q = q * 3 + xi;
                }
                blk[m] = (((q as u16) * 256 + 242) / 243) as u8;
            }
            for m in 0..16 {
                let mut q = 0u8;
                for n in 0..5 {
                    let xi = ((block[160 + m + n * 16] * id).round() as i32 + 1) as u8;
                    q = q * 3 + xi;
                }
                blk[32 + m] = (((q as u16) * 256 + 242) / 243) as u8;
            }
            for j in 0..4 {
                let mut q = 0u8;
                for m in 0..4 {
                    let xi = ((block[240 + j + m * 4] * id).round() as i32 + 1) as u8;
                    q = q * 3 + xi;
                }
                q *= 3;
                blk[48 + j] = (((q as u16) * 256 + 242) / 243) as u8;
            }
            out.extend_from_slice(&blk);
        }
        out
    }

    fn ref_tq2_0(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for block in values.chunks_exact(256) {
            let amax = max_abs(block);
            let id = if amax > 0.0 { 1.0 / amax } else { 0.0 };
            let mut blk = vec![0u8; 66];
            blk[64..66].copy_from_slice(&f32_to_f16(amax).to_le_bytes());
            for chunk in 0..2 {
                for m in 0..32 {
                    let mut q = 0u8;
                    for n in 0..4 {
                        let xi = ((block[chunk * 128 + m + n * 32] * id).round() as i32 + 1) as u8;
                        q += (xi & 3) << (2 * n);
                    }
                    blk[chunk * 32 + m] = q;
                }
            }
            out.extend_from_slice(&blk);
        }
        out
    }

    fn ref_ptq1_0(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for block in values.chunks_exact(128) {
            let amax = max_abs(block);
            let id = if amax > 0.0 { 1.0 / amax } else { 0.0 };
            let mut blk = vec![0u8; 28];
            blk[26..28].copy_from_slice(&f32_to_f16(amax).to_le_bytes());
            for m in 0..16 {
                let mut q = 0u8;
                for n in 0..5 {
                    let xi = ((block[m + n * 16] * id).round() as i32 + 1) as u8;
                    q = q * 3 + xi;
                }
                blk[m] = (((q as u16) * 256 + 242) / 243) as u8;
            }
            for m in 0..8 {
                let mut q = 0u8;
                for n in 0..5 {
                    let xi = ((block[80 + m + n * 8] * id).round() as i32 + 1) as u8;
                    q = q * 3 + xi;
                }
                blk[16 + m] = (((q as u16) * 256 + 242) / 243) as u8;
            }
            for h in 0..2 {
                let mut q = 0u8;
                for m in 0..4 {
                    let xi = ((block[120 + h + m * 2] * id).round() as i32 + 1) as u8;
                    q = q * 3 + xi;
                }
                q *= 3;
                blk[24 + h] = (((q as u16) * 256 + 242) / 243) as u8;
            }
            out.extend_from_slice(&blk);
        }
        out
    }

    #[test]
    fn ternary_encoders_match_reference_packing() {
        let vals = ternary_values(256, 0x1122_3344_5566_7788);
        let enc = encode_f32(&vals, GgmlType::TQ1_0).unwrap();
        assert_eq!(enc, ref_tq1_0(&vals));
        let mut out = vec![0f32; 256];
        dequantize_row(GgmlType::TQ1_0, &enc, &mut out).unwrap();
        assert_eq!(out, vals, "TQ1_0 ternary roundtrip");

        let enc = encode_f32(&vals, GgmlType::TQ2_0).unwrap();
        assert_eq!(enc, ref_tq2_0(&vals));
        let mut out = vec![0f32; 256];
        dequantize_row(GgmlType::TQ2_0, &enc, &mut out).unwrap();
        assert_eq!(out, vals, "TQ2_0 ternary roundtrip");

        let vals128 = ternary_values(128, 0x99aa_bbcc_ddee_ff00);
        let enc = encode_f32(&vals128, GgmlType::PTQ1_0).unwrap();
        assert_eq!(enc, ref_ptq1_0(&vals128));
        let mut out = vec![0f32; 128];
        dequantize_row(GgmlType::PTQ1_0, &enc, &mut out).unwrap();
        assert_eq!(out, vals128, "PTQ1_0 ternary roundtrip");
    }

    #[test]
    fn mxfp4_exact_known_block() {
        // e = 127 -> d = 0.5; includes kvalues_fp4[7]=12 and [15]=-12
        // so amax = 6 and the encoder selects e = 127.
        let low_idx: Vec<u8> = (0..16u8)
            .map(|j| match j {
                0 => 7,
                1 => 15,
                _ if j % 2 == 0 => (j % 7) + 1,
                _ => 9 + (j % 7),
            })
            .collect();
        let high_idx: Vec<u8> = (0..16u8)
            .map(|j| match j {
                0 => 15,
                1 => 7,
                _ if j % 2 == 0 => 9 + (j % 7),
                _ => (j % 7) + 1,
            })
            .collect();
        let d = 0.5f32;
        let mut vals = vec![0f32; 32];
        for j in 0..16 {
            vals[j] = KVALUES_FP4[low_idx[j] as usize] as f32 * d;
            vals[j + 16] = KVALUES_FP4[high_idx[j] as usize] as f32 * d;
        }
        let enc = encode_f32(&vals, GgmlType::MXFP4).unwrap();
        let mut expected = vec![0u8; 17];
        expected[0] = 127;
        for j in 0..16 {
            expected[1 + j] = low_idx[j] | (high_idx[j] << 4);
        }
        assert_eq!(enc, expected);
        let mut out = vec![0f32; 32];
        dequantize_row(GgmlType::MXFP4, &enc, &mut out).unwrap();
        assert_eq!(out, vals);

        let zero = encode_f32(&vec![0.0; 32], GgmlType::MXFP4).unwrap();
        assert_eq!(zero, vec![0u8; 17]);
        let mut zout = vec![1f32; 32];
        dequantize_row(GgmlType::MXFP4, &zero, &mut zout).unwrap();
        assert!(zout.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn nvfp4_exact_known_block() {
        // UE4M3 codes for scales 0.5, 1.0, 0.25, 2.0.
        let codes = [0x38u8, 0x40, 0x30, 0x48];
        let scales = [0.5f32, 1.0, 0.25, 2.0];
        let low_idx = [7u8, 1, 2, 3, 4, 5, 6, 15];
        let high_idx = [9u8, 10, 11, 12, 13, 14, 15, 1];
        let mut vals = vec![0f32; 64];
        let mut expected = vec![0u8; 36];
        for s in 0..4 {
            assert_eq!(ue4m3_to_fp32(codes[s]), scales[s]);
            assert_eq!(fp32_to_ue4m3(scales[s] * 2.0), codes[s]);
            expected[s] = codes[s];
            for j in 0..8 {
                vals[s * 16 + j] = KVALUES_FP4[low_idx[j] as usize] as f32 * scales[s];
                vals[s * 16 + j + 8] = KVALUES_FP4[high_idx[j] as usize] as f32 * scales[s];
                expected[4 + s * 8 + j] = low_idx[j] | (high_idx[j] << 4);
            }
        }
        let enc = encode_f32(&vals, GgmlType::NVFP4).unwrap();
        assert_eq!(enc, expected);
        let mut out = vec![0f32; 64];
        dequantize_row(GgmlType::NVFP4, &enc, &mut out).unwrap();
        assert_eq!(out, vals);

        let zero = encode_f32(&vec![0.0; 64], GgmlType::NVFP4).unwrap();
        assert_eq!(zero, vec![0u8; 36]);
        let mut zout = vec![1f32; 64];
        dequantize_row(GgmlType::NVFP4, &zero, &mut zout).unwrap();
        assert!(zout.iter().all(|&v| v == 0.0));
    }

    fn unpack_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            (
                (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
                (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
            )
        }
    }

    #[test]
    fn pack_k4_scales_roundtrip() {
        let ls = [0u8, 1, 31, 32, 47, 62, 63, 13];
        let lm = [63u8, 32, 0, 17, 63, 1, 48, 62];
        let packed = pack_k4_scales(&ls, &lm);
        for j in 0..8 {
            assert_eq!(unpack_k4(j, &packed), (ls[j], lm[j]), "j={j}");
        }
        // Explicit known layout check for j = 4..7 high bits.
        for ls in [0u8, 1, 31, 32, 47, 62, 63, 13] {
            for lm in [0u8, 7, 16, 33, 63] {
                let mut a = [0u8; 8];
                let mut b = [0u8; 8];
                for i in 0..8 {
                    a[i] = (ls + i as u8) & 63;
                    b[i] = (lm + (i as u8) * 7) & 63;
                }
                let p = pack_k4_scales(&a, &b);
                for j in 0..8 {
                    let (ds, dm) = unpack_k4(j, &p);
                    assert_eq!(ds, a[j]);
                    assert_eq!(dm, b[j]);
                }
            }
        }
    }

    #[test]
    fn pack_q3k_scales_and_quants() {
        let eff = [
            -32i8, -31, -1, 0, 1, 15, 30, 31, -12, 7, 22, -20, 3, -5, 28, -2,
        ];
        let raw = pack_q3k_scales(&eff);
        let mut aux = [0u32; 3];
        for k in 0..3 {
            aux[k] = rd_u32(&raw, 4 * k);
        }
        let tmp = aux[2];
        let unpacked = [
            (aux[0] & 0x0f0f_0f0f) | ((tmp & 0x0303_0303) << 4),
            (aux[1] & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4),
            ((aux[0] >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4),
            ((aux[1] >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4),
        ];
        for j in 0..16 {
            let got = ((unpacked[j / 4] >> (8 * (j % 4))) & 0xFF) as u8 as i8;
            assert_eq!(got, eff[j] + 32, "q3k scale j={j}");
        }

        let mut l = [0u8; 256];
        for j in 0..256 {
            l[j] = ((j * 5 + (j / 17) * 3 + 1) % 8) as u8;
        }
        let (hm, qs) = pack_q3k_quants(&l);
        for k in 0..256 {
            let n = k / 128;
            let off = k % 128;
            let i = off % 32;
            let c = off / 32;
            let low = (qs[32 * n + i] >> (2 * c)) & 0x3;
            let hm_bit = (hm[k % 32] >> (k / 32)) & 1;
            let got = if hm_bit != 0 { low + 4 } else { low };
            assert_eq!(got, l[k], "q3k quant k={k}");
        }
    }

    #[test]
    fn pack_q6k_quants_roundtrip() {
        let mut l = [0u8; 256];
        for j in 0..256 {
            l[j] = ((j * 37 + (j / 16) * 11 + 5) % 64) as u8;
        }
        let (ql, qh) = pack_q6k_quants(&l);
        for n in 0..2 {
            let lbase = 128 * n;
            let qlbase = 64 * n;
            let qhbase = 32 * n;
            for i in 0..32 {
                let ql0 = ql[qlbase + i];
                let ql1 = ql[qlbase + 32 + i];
                let qh0 = qh[qhbase + i];
                let q1 = (ql0 & 0xF) | ((qh0 & 3) << 4);
                let q2 = (ql1 & 0xF) | (((qh0 >> 2) & 3) << 4);
                let q3 = (ql0 >> 4) | (((qh0 >> 4) & 3) << 4);
                let q4 = (ql1 >> 4) | (((qh0 >> 6) & 3) << 4);
                assert_eq!(q1, l[lbase + i], "q6k q1 n={n} i={i}");
                assert_eq!(q2, l[lbase + i + 32], "q6k q2 n={n} i={i}");
                assert_eq!(q3, l[lbase + i + 64], "q6k q3 n={n} i={i}");
                assert_eq!(q4, l[lbase + i + 96], "q6k q4 n={n} i={i}");
            }
        }
    }

    fn find_idx_u64(table: &[u64], target: u8) -> usize {
        for (idx, &w) in table.iter().enumerate() {
            if (0..8).any(|j| ((w >> (8 * j)) & 0xFF) as u8 == target) {
                return idx;
            }
        }
        panic!("no grid entry containing byte {target}");
    }

    fn find_idx_u32(table: &[u32], target: u8) -> usize {
        for (idx, &w) in table.iter().enumerate() {
            if (0..4).any(|j| ((w >> (8 * j)) & 0xFF) as u8 == target) {
                return idx;
            }
        }
        panic!("no grid entry containing byte {target}");
    }

    fn check_iq_hand(ty: GgmlType, hand: &[u8]) {
        assert_eq!(hand.len(), ty.type_size());
        let bs = ty.block_size();
        let mut vals = vec![0f32; bs];
        dequantize_row(ty, hand, &mut vals).unwrap();
        let enc = encode_f32(&vals, ty).unwrap();
        assert_eq!(enc.len(), ty.type_size(), "{ty:?} encoded length");
        let mut out = vec![0f32; bs];
        dequantize_row(ty, &enc, &mut out).unwrap();
        let max_err = avg_abs_max_err(&vals, &out);
        let tol = 1e-4 * (1.0 + max_abs(&vals));
        assert!(
            max_err <= tol,
            "{ty:?} hand-block roundtrip max_err={max_err} tol={tol}"
        );
    }

    #[test]
    fn iq_hand_blocks_roundtrip() {
        let sign_ids = [0u8, 1, 3, 0x0f];

        // IQ2_XXS: d = 1, scale code 15, even-parity KSIGNS sign indices.
        {
            let gmax = max_byte_u64(&IQ2XXS_GRID) as u8;
            let idx_max = find_idx_u64(&IQ2XXS_GRID, gmax);
            let mut blk = vec![0u8; 66];
            blk[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
            for ib in 0..8 {
                let mut a0 = 0u32;
                for l in 0..4 {
                    let idx = if ib == 0 && l == 0 {
                        idx_max
                    } else {
                        (ib * 37 + l * 11 + 5) % 256
                    };
                    a0 |= (idx as u32) << (8 * l);
                }
                let mut a1 = 15u32 << 28;
                for l in 0..4 {
                    a1 |= (sign_ids[l] as u32) << (7 * l);
                }
                let off = 2 + 8 * ib;
                blk[off..off + 4].copy_from_slice(&a0.to_le_bytes());
                blk[off + 4..off + 8].copy_from_slice(&a1.to_le_bytes());
            }
            check_iq_hand(GgmlType::IQ2_XXS, &blk);
        }

        // IQ2_XS: d = 1, both scale nibbles 15.
        {
            let gmax = max_byte_u64(&IQ2XS_GRID) as u8;
            let idx_max = find_idx_u64(&IQ2XS_GRID, gmax);
            let mut blk = vec![0u8; 74];
            blk[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
            for ib in 0..8 {
                blk[66 + ib] = 0xFF;
                for l in 0..4 {
                    let idx = if ib == 0 && l == 0 {
                        idx_max
                    } else {
                        (ib * 53 + l * 17 + 3) % 512
                    };
                    let w = (idx as u16) | ((sign_ids[l] as u16) << 9);
                    let off = 2 + (4 * ib + l) * 2;
                    blk[off..off + 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            check_iq_hand(GgmlType::IQ2_XS, &blk);
        }

        // IQ2_S: d = 1, both scale nibbles 15, free raw sign masks in upper qs.
        {
            let gmax = max_byte_u64(&IQ2S_GRID) as u8;
            let idx_max = find_idx_u64(&IQ2S_GRID, gmax);
            let mut blk = vec![0u8; 82];
            blk[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
            for ib in 0..8 {
                blk[74 + ib] = 0xFF;
                let mut qhb = 0u8;
                for l in 0..4 {
                    let idx = if ib == 0 && l == 0 {
                        idx_max
                    } else {
                        (ib * 137 + l * 53 + 7) % 1024
                    };
                    blk[2 + 4 * ib + l] = (idx & 0xFF) as u8;
                    blk[2 + 32 + 4 * ib + l] = [0x81u8, 0x42, 0x24, 0x18][l];
                    qhb |= (((idx >> 8) & 3) as u8) << (2 * l);
                }
                blk[66 + ib] = qhb;
            }
            check_iq_hand(GgmlType::IQ2_S, &blk);
        }

        // IQ3_XXS: d = 1, scale code 15, even-parity sign indices.
        {
            let gmax = max_byte_u32(&IQ3XXS_GRID) as u8;
            let idx_max = find_idx_u32(&IQ3XXS_GRID, gmax);
            let mut blk = vec![0u8; 98];
            blk[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
            for ib in 0..8 {
                let mut aux = 15u32 << 28;
                for l in 0..4 {
                    let g1 = if ib == 0 && l == 0 {
                        idx_max
                    } else {
                        (ib * 23 + l * 7 + 1) % 256
                    };
                    let g2 = (ib * 41 + l * 13 + 3) % 256;
                    blk[2 + 8 * ib + 2 * l] = g1 as u8;
                    blk[2 + 8 * ib + 2 * l + 1] = g2 as u8;
                    aux |= (sign_ids[l] as u32) << (7 * l);
                }
                let off = 66 + 4 * ib;
                blk[off..off + 4].copy_from_slice(&aux.to_le_bytes());
            }
            check_iq_hand(GgmlType::IQ3_XXS, &blk);
        }

        // IQ3_S: d = 1, all 4-bit scale nibbles 15, free raw signs.
        {
            let gmax = max_byte_u32(&IQ3S_GRID) as u8;
            let idx_max = find_idx_u32(&IQ3S_GRID, gmax);
            let mut blk = vec![0u8; 110];
            blk[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
            blk[106..110].copy_from_slice(&[0xFF; 4]);
            for g in 0..8 {
                let mut qhb = 0u8;
                for l in 0..4 {
                    let i1 = if g == 0 && l == 0 {
                        idx_max
                    } else {
                        (g * 61 + l * 29 + 7) % 512
                    };
                    let i2 = (g * 89 + l * 43 + 11) % 512;
                    blk[2 + 8 * g + 2 * l] = (i1 & 0xFF) as u8;
                    blk[2 + 8 * g + 2 * l + 1] = (i2 & 0xFF) as u8;
                    if (i1 >> 8) & 1 != 0 {
                        qhb |= 1 << (2 * l);
                    }
                    if (i2 >> 8) & 1 != 0 {
                        qhb |= 1 << (2 * l + 1);
                    }
                    blk[74 + 4 * g + l] = [0x81u8, 0x42, 0x24, 0x18][l];
                }
                blk[66 + g] = qhb;
            }
            check_iq_hand(GgmlType::IQ3_S, &blk);
        }

        // IQ1_S: d = 1, scale code 7 (dl = 15), positive delta, varied high bits.
        {
            let mut blk = vec![0u8; 50];
            blk[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
            let idxs = [1usize, 0x155, 0x3AA, 0x6F0];
            for ib in 0..8 {
                let mut qhw = 7u16 << 12; // positive delta (bit 15 clear)
                for l in 0..4 {
                    let idx = idxs[l];
                    blk[2 + 4 * ib + l] = (idx & 0xFF) as u8;
                    qhw |= (((idx >> 8) & 7) as u16) << (3 * l);
                }
                blk[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&qhw.to_le_bytes());
            }
            check_iq_hand(GgmlType::IQ1_S, &blk);
        }

        // IQ1_M: d = 1 (f16 0x3C00), all 3-bit scale fields 7, varied high bits.
        {
            fn find_grid_abs1(high: u8) -> (usize, bool) {
                let start = (high as usize) << 8;
                for idx in start..start + 256 {
                    let w = IQ1S_GRID[idx];
                    let mut has_pos = false;
                    let mut has_neg = false;
                    for j in 0..8 {
                        let b = ((w >> (8 * j)) & 0xFF) as u8 as i8;
                        if b == 1 {
                            has_pos = true;
                        }
                        if b == -1 {
                            has_neg = true;
                        }
                    }
                    if has_pos {
                        return (idx, false);
                    }
                    if has_neg {
                        return (idx, true);
                    }
                }
                panic!("no IQ1S grid entry with +/-1 in high bits {high}");
            }
            let idxs = [
                (1usize, false),
                find_grid_abs1(1),
                find_grid_abs1(3),
                find_grid_abs1(6),
            ];
            let mut blk = vec![0u8; 56];
            // sc_words: low 12 bits = four 3-bit scale codes 7; top nibbles spell f16(1.0)=0x3C00.
            let sc_words = [0x0FFFu16, 0x0FFF, 0xCFFF, 0x3FFF];
            for p in 0..4 {
                blk[48 + 2 * p..50 + 2 * p].copy_from_slice(&sc_words[p].to_le_bytes());
            }
            for ib in 0..8 {
                for l in 0..4 {
                    blk[4 * ib + l] = (idxs[l].0 & 0xFF) as u8;
                }
                let mut qh0 =
                    (((idxs[0].0 >> 8) & 7) as u8) | ((((idxs[1].0 >> 8) & 7) as u8) << 4);
                if idxs[0].1 {
                    qh0 |= 0x08;
                }
                if idxs[1].1 {
                    qh0 |= 0x80;
                }
                let mut qh1 =
                    (((idxs[2].0 >> 8) & 7) as u8) | ((((idxs[3].0 >> 8) & 7) as u8) << 4);
                if idxs[2].1 {
                    qh1 |= 0x08;
                }
                if idxs[3].1 {
                    qh1 |= 0x80;
                }
                blk[32 + 2 * ib] = qh0;
                blk[32 + 2 * ib + 1] = qh1;
            }
            check_iq_hand(GgmlType::IQ1_M, &blk);
        }
    }

    #[test]
    fn iq4_nl_and_xs_exact_nibble_order() {
        // IQ4_NL: hand block with d = 1 and every kvalues_iq4nl level present.
        let mut vals = vec![0f32; 32];
        let mut expected = vec![0u8; 18];
        expected[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        for j in 0..16usize {
            let lo = j as u8;
            let hi = (15 - j) as u8;
            vals[j] = KVALUES_IQ4NL[lo as usize] as f32;
            vals[j + 16] = KVALUES_IQ4NL[hi as usize] as f32;
            expected[2 + j] = lo | (hi << 4);
        }
        let enc = encode_f32(&vals, GgmlType::IQ4_NL).unwrap();
        assert_eq!(enc, expected);
        let mut out = vec![0f32; 32];
        dequantize_row(GgmlType::IQ4_NL, &enc, &mut out).unwrap();
        assert_eq!(out, vals);

        // IQ4_XS: hand block with d = 1 and ls = 33 (dl = 1.0) in every sub-block.
        let mut vals = vec![0f32; 256];
        let mut expected_qs = vec![0u8; 128];
        for ib in 0..8usize {
            for j in 0..16usize {
                let lo = ((j + ib) % 16) as u8;
                let hi = (15 - (j + ib) % 16) as u8;
                vals[ib * 32 + j] = KVALUES_IQ4NL[lo as usize] as f32;
                vals[ib * 32 + j + 16] = KVALUES_IQ4NL[hi as usize] as f32;
                expected_qs[ib * 16 + j] = lo | (hi << 4);
            }
        }
        let enc = encode_f32(&vals, GgmlType::IQ4_XS).unwrap();
        assert_eq!(enc.len(), 136);
        assert_eq!(&enc[8..136], &expected_qs[..], "IQ4_XS nibble order");
        let mut out = vec![0f32; 256];
        dequantize_row(GgmlType::IQ4_XS, &enc, &mut out).unwrap();
        let rel = relative_rmse(&vals, &out);
        assert!(rel < 2e-3, "IQ4_XS exact-level relative RMSE {rel}");
    }

    #[test]
    fn iq2_even_parity_sign_encoding() {
        // One negative per 8-value group: odd sign parity, which KSIGNS cannot
        // represent directly. The encoder must still emit valid even-parity
        // sign indices and approximate the input.
        let mut vals = vec![1.0f32; 256];
        for j in 0..256 {
            if j % 8 == 0 {
                vals[j] = -1.0;
            }
        }
        let enc_xxs = encode_f32(&vals, GgmlType::IQ2_XXS).unwrap();
        for ib in 0..8 {
            let a1 = rd_u32(&enc_xxs, 2 + 8 * ib + 4);
            for l in 0..4 {
                let si = ((a1 >> (7 * l)) & 127) as usize;
                let mask = KSIGNS_IQ2XS[si];
                assert_eq!(mask.count_ones() % 2, 0, "IQ2_XXS even parity");
            }
        }
        let mut out = vec![0f32; 256];
        dequantize_row(GgmlType::IQ2_XXS, &enc_xxs, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        let rel = relative_rmse(&vals, &out);
        assert!(rel < 0.75, "IQ2_XXS odd-parity relative RMSE {rel}");

        let enc_xs = encode_f32(&vals, GgmlType::IQ2_XS).unwrap();
        for ib in 0..8 {
            for l in 0..4 {
                let w = rd_u16(&enc_xs, 2 + (4 * ib + l) * 2);
                let si = (w >> 9) as usize;
                let mask = KSIGNS_IQ2XS[si];
                assert_eq!(mask.count_ones() % 2, 0, "IQ2_XS even parity");
            }
        }
        let mut out = vec![0f32; 256];
        dequantize_row(GgmlType::IQ2_XS, &enc_xs, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        let rel = relative_rmse(&vals, &out);
        assert!(rel < 0.75, "IQ2_XS odd-parity relative RMSE {rel}");
    }
}
