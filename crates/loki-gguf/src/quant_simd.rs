//! x86_64 AVX2+FMA dot-product kernels for the most common ggml types.
//!
//! All functions assume the caller validated row/x sizes (see `dot_row`).
//! Results are validated against the scalar dequantize+dot path in unit tests.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::quant::{f16_to_f32, GgmlType};

static SIMD_STATE: AtomicU8 = AtomicU8::new(0);

fn simd_available() -> bool {
    match SIMD_STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let ok = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");
            SIMD_STATE.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
            ok
        }
    }
}

/// Dot product using AVX2+FMA when available and `ty` has a kernel.
pub(crate) fn try_dot(ty: GgmlType, row: &[u8], x: &[f32]) -> Option<f32> {
    if !simd_available() {
        return None;
    }
    unsafe {
        match ty {
            GgmlType::Q4_0 => Some(dot_q4_0(row, x)),
            GgmlType::Q5_0 => Some(dot_q5_0(row, x)),
            GgmlType::Q8_0 => Some(dot_q8_0(row, x)),
            GgmlType::Q4_K => Some(dot_q4_k(row, x)),
            GgmlType::Q6_K => Some(dot_q6_k(row, x)),
            _ => None,
        }
    }
}

/// Dequantize a full row using AVX2 wideners when available and `ty` has a
/// kernel. Returns `false` when the caller should use the scalar path.
pub(crate) fn try_dequantize_row(ty: GgmlType, row: &[u8], out: &mut [f32]) -> bool {
    if !simd_available() {
        return false;
    }
    let bs = ty.block_size();
    let ts = ty.type_size();
    if bs == 0 || ts == 0 || out.len() % bs != 0 || row.len() != out.len() / bs * ts {
        return false;
    }
    unsafe {
        match ty {
            GgmlType::Q4_0 => dequant_q4_0(row, out),
            GgmlType::Q5_0 => dequant_q5_0(row, out),
            GgmlType::Q8_0 => dequant_q8_0(row, out),
            GgmlType::Q4_K => dequant_q4_k(row, out),
            GgmlType::Q6_K => dequant_q6_k(row, out),
            _ => return false,
        }
    }
    true
}

/// Q4_0: `out[j] = (lo_nibble - 8) * d`, `out[j + 16] = (hi_nibble - 8) * d`.
#[target_feature(enable = "avx2")]
unsafe fn dequant_q4_0(row: &[u8], out: &mut [f32]) {
    let mask0f = _mm_set1_epi8(0x0F);
    let eight = _mm256_set1_epi32(8);
    for (blk, ob) in row.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dv = _mm256_set1_ps(d);
        let qs = blk.as_ptr().add(2);
        let dst = ob.as_mut_ptr();
        for c in 0..2usize {
            let raw = _mm_cvtsi64_si128(load_u64(qs.add(c * 8)) as i64);
            let lo = _mm256_cvtepu8_epi32(_mm_and_si128(raw, mask0f));
            let hi = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f));
            let lo_f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(lo, eight)), dv);
            let hi_f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(hi, eight)), dv);
            _mm256_storeu_ps(dst.add(c * 8), lo_f);
            _mm256_storeu_ps(dst.add(16 + c * 8), hi_f);
        }
    }
}

/// Q5_0: 5-bit values with a 32-bit high-bit plane, offset by 16.
#[target_feature(enable = "avx2")]
unsafe fn dequant_q5_0(row: &[u8], out: &mut [f32]) {
    let mask0f = _mm_set1_epi8(0x0F);
    let bitpos = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let one = _mm256_set1_epi32(1);
    let sixteen = _mm256_set1_epi32(16);
    for (blk, ob) in row.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dv = _mm256_set1_ps(d);
        let qh = load_u32(blk.as_ptr().add(2));
        let qs = blk.as_ptr().add(6);
        let dst = ob.as_mut_ptr();
        for c in 0..2usize {
            let raw = _mm_cvtsi64_si128(load_u64(qs.add(c * 8)) as i64);
            let lo = _mm256_cvtepu8_epi32(_mm_and_si128(raw, mask0f));
            let hi = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f));
            let b0 = ((qh >> (c * 8)) & 0xFF) as i32;
            let b1 = ((qh >> (16 + c * 8)) & 0xFF) as i32;
            let h0 = _mm256_slli_epi32::<4>(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(b0), bitpos),
                one,
            ));
            let h1 = _mm256_slli_epi32::<4>(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(b1), bitpos),
                one,
            ));
            let q0 = _mm256_sub_epi32(_mm256_or_si256(lo, h0), sixteen);
            let q1 = _mm256_sub_epi32(_mm256_or_si256(hi, h1), sixteen);
            _mm256_storeu_ps(dst.add(c * 8), _mm256_mul_ps(_mm256_cvtepi32_ps(q0), dv));
            _mm256_storeu_ps(
                dst.add(16 + c * 8),
                _mm256_mul_ps(_mm256_cvtepi32_ps(q1), dv),
            );
        }
    }
}

/// Q8_0: signed 8-bit values scaled by an f16 block scale.
#[target_feature(enable = "avx2")]
unsafe fn dequant_q8_0(row: &[u8], out: &mut [f32]) {
    for (blk, ob) in row.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dv = _mm256_set1_ps(d);
        let qs = blk.as_ptr().add(2);
        let dst = ob.as_mut_ptr();
        for c in 0..4usize {
            let q = widen_i8_8(load_u64(qs.add(c * 8)));
            _mm256_storeu_ps(dst.add(c * 8), _mm256_mul_ps(_mm256_cvtepi32_ps(q), dv));
        }
    }
}

/// Q4_K: 8 sub-blocks of 32 4-bit values with 6-bit scales/mins.
#[target_feature(enable = "avx2")]
unsafe fn dequant_q4_k(row: &[u8], out: &mut [f32]) {
    let mask0f = _mm_set1_epi8(0x0F);
    for (blk, ob) in row.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = blk.as_ptr().add(16);
        let dst = ob.as_mut_ptr();
        for j in 0..8usize {
            let (sc, m) = scale_min_k4(j, scales);
            let d1 = _mm256_set1_ps(d * sc);
            let m1 = _mm256_set1_ps(dmin * m);
            let qbase = qs.add(32 * (j / 2));
            let high = j & 1 == 1;
            let sub = dst.add(j * 32);
            for c in 0..4usize {
                let raw = _mm_cvtsi64_si128(load_u64(qbase.add(c * 8)) as i64);
                let bytes = if high {
                    _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f)
                } else {
                    _mm_and_si128(raw, mask0f)
                };
                let qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                let val = _mm256_sub_ps(_mm256_mul_ps(qf, d1), m1);
                _mm256_storeu_ps(sub.add(c * 8), val);
            }
        }
    }
}

/// Q6_K: 6-bit values (4-bit low plane + 2-bit high plane) with int8 scales.
#[target_feature(enable = "avx2")]
unsafe fn dequant_q6_k(row: &[u8], out: &mut [f32]) {
    let mask0f = _mm_set1_epi8(0x0F);
    let three = _mm256_set1_epi32(3);
    let thirtytwo = _mm256_set1_epi32(32);
    for (blk, ob) in row.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2usize {
            let ql = blk.as_ptr().add(half * 64);
            let qh = blk.as_ptr().add(128 + half * 32);
            let sc = blk.as_ptr().add(192 + half * 8);
            let dst = ob.as_mut_ptr().add(half * 128);
            for &l0 in &[0usize, 8, 16, 24] {
                let is = l0 / 16;
                let qh32 = widen_u8_8(load_u64(qh.add(l0)));
                let raw1 = _mm_cvtsi64_si128(load_u64(ql.add(l0)) as i64);
                let raw2 = _mm_cvtsi64_si128(load_u64(ql.add(32 + l0)) as i64);
                let low1 = _mm256_cvtepu8_epi32(_mm_and_si128(raw1, mask0f));
                let low2 = _mm256_cvtepu8_epi32(_mm_and_si128(raw2, mask0f));
                let high1 = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw1), mask0f));
                let high2 = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw2), mask0f));

                let hi1 = _mm256_slli_epi32::<4>(_mm256_and_si256(qh32, three));
                let q1 = _mm256_sub_epi32(_mm256_or_si256(low1, hi1), thirtytwo);
                let s1 = *sc.add(is) as i8 as f32;
                _mm256_storeu_ps(
                    dst.add(l0),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q1), _mm256_set1_ps(d * s1)),
                );

                let hi2 =
                    _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<2>(qh32), three));
                let q2 = _mm256_sub_epi32(_mm256_or_si256(low2, hi2), thirtytwo);
                let s2 = *sc.add(is + 2) as i8 as f32;
                _mm256_storeu_ps(
                    dst.add(32 + l0),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q2), _mm256_set1_ps(d * s2)),
                );

                let hi3 =
                    _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<4>(qh32), three));
                let q3 = _mm256_sub_epi32(_mm256_or_si256(high1, hi3), thirtytwo);
                let s3 = *sc.add(is + 4) as i8 as f32;
                _mm256_storeu_ps(
                    dst.add(64 + l0),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q3), _mm256_set1_ps(d * s3)),
                );

                let hi4 =
                    _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<6>(qh32), three));
                let q4 = _mm256_sub_epi32(_mm256_or_si256(high2, hi4), thirtytwo);
                let s4 = *sc.add(is + 6) as i8 as f32;
                _mm256_storeu_ps(
                    dst.add(96 + l0),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q4), _mm256_set1_ps(d * s4)),
                );
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums)
}

#[target_feature(enable = "avx2")]
unsafe fn widen_u8_8(v: u64) -> __m256i {
    _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(v as i64))
}

#[target_feature(enable = "avx2")]
unsafe fn widen_i8_8(v: u64) -> __m256i {
    _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(v as i64))
}

#[inline(always)]
unsafe fn load_u64(p: *const u8) -> u64 {
    (p as *const u64).read_unaligned()
}

#[inline(always)]
unsafe fn load_u32(p: *const u8) -> u32 {
    (p as *const u32).read_unaligned()
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dvec = _mm256_set1_ps(d);
        let q = blk.as_ptr().add(2);
        let xp = xb.as_ptr();
        for c in 0..4 {
            let qf = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(c * 8))));
            let xv = _mm256_loadu_ps(xp.add(c * 8));
            acc = _mm256_fmadd_ps(_mm256_mul_ps(qf, dvec), xv, acc);
        }
    }
    hsum256(acc)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_0(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let eight = _mm256_set1_epi32(8);
    for (blk, xb) in row.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dvec = _mm256_set1_ps(d);
        let qs = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
        let lo = _mm_and_si128(qs, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask0f);
        let parts = [
            _mm_cvtsi128_si64(lo) as u64,
            _mm_cvtsi128_si64(_mm_srli_si128::<8>(lo)) as u64,
            _mm_cvtsi128_si64(hi) as u64,
            _mm_cvtsi128_si64(_mm_srli_si128::<8>(hi)) as u64,
        ];
        for (c, bits) in parts.into_iter().enumerate() {
            let q = _mm256_sub_epi32(widen_u8_8(bits), eight);
            let qf = _mm256_cvtepi32_ps(q);
            let xv = _mm256_loadu_ps(xb.as_ptr().add(c * 8));
            acc = _mm256_fmadd_ps(_mm256_mul_ps(qf, dvec), xv, acc);
        }
    }
    hsum256(acc)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q5_0(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let shifts = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let ones = _mm256_set1_epi32(1);
    let sixteen = _mm256_set1_epi32(16);
    for (blk, xb) in row.chunks_exact(22).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dvec = _mm256_set1_ps(d);
        let qh = load_u32(blk.as_ptr().add(2));
        let qs = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
        let lo = _mm_and_si128(qs, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask0f);
        let lo0 = _mm_cvtsi128_si64(lo) as u64;
        let lo1 = _mm_cvtsi128_si64(_mm_srli_si128::<8>(lo)) as u64;
        let hi0 = _mm_cvtsi128_si64(hi) as u64;
        let hi1 = _mm_cvtsi128_si64(_mm_srli_si128::<8>(hi)) as u64;
        macro_rules! step {
            ($nib:expr, $qshift:expr, $xoff:expr) => {{
                let qu = widen_u8_8($nib);
                let qhb = _mm256_set1_epi32(((qh >> $qshift) & 0xFF) as i32);
                let bits =
                    _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srlv_epi32(qhb, shifts), ones));
                let q = _mm256_sub_epi32(_mm256_or_si256(qu, bits), sixteen);
                let qf = _mm256_cvtepi32_ps(q);
                let xv = _mm256_loadu_ps(xb.as_ptr().add($xoff));
                acc = _mm256_fmadd_ps(_mm256_mul_ps(qf, dvec), xv, acc);
            }};
        }
        step!(lo0, 0u32, 0usize);
        step!(lo1, 8u32, 8usize);
        step!(hi0, 16u32, 16usize);
        step!(hi1, 24u32, 24usize);
    }
    hsum256(acc)
}

#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    let (d, m) = if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    };
    (d as f32, m as f32)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    for (blk, xb) in row.chunks_exact(144).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = blk.as_ptr().add(16);
        for j in 0..8 {
            let (sc, m) = scale_min_k4(j, scales);
            let d1 = _mm256_set1_ps(d * sc);
            let m1 = _mm256_set1_ps(dmin * m);
            let qbase = qs.add(32 * (j / 2));
            let high = j & 1 == 1;
            for c in 0..4 {
                let raw = _mm_cvtsi64_si128(load_u64(qbase.add(c * 8)) as i64);
                let bytes = if high {
                    _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f)
                } else {
                    _mm_and_si128(raw, mask0f)
                };
                let qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                let val = _mm256_fmsub_ps(qf, d1, m1);
                let xv = _mm256_loadu_ps(xb.as_ptr().add(j * 32 + c * 8));
                acc = _mm256_fmadd_ps(val, xv, acc);
            }
        }
    }
    hsum256(acc)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let three = _mm256_set1_epi32(3);
    let thirtytwo = _mm256_set1_epi32(32);
    for (blk, xb) in row.chunks_exact(210).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2usize {
            let ql = blk.as_ptr().add(half * 64);
            let qh = blk.as_ptr().add(128 + half * 32);
            let sc = blk.as_ptr().add(192 + half * 8);
            let ybase = half * 128;
            for &l0 in &[0usize, 8, 16, 24] {
                let is = l0 / 16;
                let qh32 = widen_u8_8(load_u64(qh.add(l0)));
                let raw1 = load_u64(ql.add(l0));
                let raw2 = load_u64(ql.add(32 + l0));
                let ql1x = _mm_cvtsi64_si128(raw1 as i64);
                let ql2x = _mm_cvtsi64_si128(raw2 as i64);
                let low1 = _mm256_cvtepu8_epi32(_mm_and_si128(ql1x, mask0f));
                let low2 = _mm256_cvtepu8_epi32(_mm_and_si128(ql2x, mask0f));
                let high1 = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(ql1x), mask0f));
                let high2 = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(ql2x), mask0f));

                let hi1 = _mm256_slli_epi32::<4>(_mm256_and_si256(qh32, three));
                let q1 = _mm256_sub_epi32(_mm256_or_si256(low1, hi1), thirtytwo);
                let s1 = *sc.add(is) as i8 as f32;
                let x1 = _mm256_loadu_ps(xb.as_ptr().add(ybase + l0));
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q1), _mm256_set1_ps(d * s1)),
                    x1,
                    acc,
                );

                let hi2 =
                    _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<2>(qh32), three));
                let q2 = _mm256_sub_epi32(_mm256_or_si256(low2, hi2), thirtytwo);
                let s2 = *sc.add(is + 2) as i8 as f32;
                let x2 = _mm256_loadu_ps(xb.as_ptr().add(ybase + 32 + l0));
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q2), _mm256_set1_ps(d * s2)),
                    x2,
                    acc,
                );

                let hi3 =
                    _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<4>(qh32), three));
                let q3 = _mm256_sub_epi32(_mm256_or_si256(high1, hi3), thirtytwo);
                let s3 = *sc.add(is + 4) as i8 as f32;
                let x3 = _mm256_loadu_ps(xb.as_ptr().add(ybase + 64 + l0));
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q3), _mm256_set1_ps(d * s3)),
                    x3,
                    acc,
                );

                let hi4 =
                    _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<6>(qh32), three));
                let q4 = _mm256_sub_epi32(_mm256_or_si256(high2, hi4), thirtytwo);
                let s4 = *sc.add(is + 6) as i8 as f32;
                let x4 = _mm256_loadu_ps(xb.as_ptr().add(ybase + 96 + l0));
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q4), _mm256_set1_ps(d * s4)),
                    x4,
                    acc,
                );
            }
        }
    }
    hsum256(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dequantize_row, tensor_byte_len};

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn make_row(ty: GgmlType, blocks: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
        let bs = ty.block_size();
        let ts = ty.type_size();
        let mut s = seed;
        let mut row = vec![0u8; blocks * ts];
        for b in 0..blocks {
            for i in 0..ts {
                row[b * ts + i] = (lcg(&mut s) >> 33) as u8;
            }
            // Keep scale factors finite and small.
            match ty {
                GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => {
                    row[b * ts..b * ts + 2]
                        .copy_from_slice(&crate::quant::f32_to_f16(0.013).to_le_bytes());
                }
                GgmlType::Q4_K => {
                    row[b * ts..b * ts + 2]
                        .copy_from_slice(&crate::quant::f32_to_f16(0.011).to_le_bytes());
                    row[b * ts + 2..b * ts + 4]
                        .copy_from_slice(&crate::quant::f32_to_f16(0.007).to_le_bytes());
                }
                GgmlType::Q6_K => {
                    row[b * ts + 208..b * ts + 210]
                        .copy_from_slice(&crate::quant::f32_to_f16(0.009).to_le_bytes());
                }
                _ => {}
            }
        }
        let x: Vec<f32> = (0..blocks * bs)
            .map(|i| ((i as f32) * 0.37).sin() * 0.5)
            .collect();
        (row, x)
    }

    fn scalar_dot(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
        let mut deq = vec![0f32; x.len()];
        dequantize_row(ty, row, &mut deq).unwrap();
        deq.iter().zip(x).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn avx2_matches_scalar_for_supported_types() {
        if !simd_available() {
            return;
        }
        let cases = [
            (GgmlType::Q4_0, 3, 1u64),
            (GgmlType::Q5_0, 3, 2),
            (GgmlType::Q8_0, 3, 3),
            (GgmlType::Q4_K, 2, 4),
            (GgmlType::Q6_K, 2, 5),
        ];
        for (ty, blocks, seed) in cases {
            let (row, x) = make_row(ty, blocks, seed);
            assert_eq!(
                row.len() as u64,
                tensor_byte_len(ty, (blocks * ty.block_size()) as u64).unwrap()
            );
            let expected = scalar_dot(ty, &row, &x);
            let actual = try_dot(ty, &row, &x).unwrap();
            let tol = 1e-3 * (1.0 + expected.abs());
            assert!(
                (expected - actual).abs() <= tol,
                "{ty:?}: scalar={expected} avx2={actual} diff={}",
                (expected - actual).abs()
            );
        }
    }

    #[test]
    fn avx2_dequant_matches_scalar_exactly() {
        if !simd_available() {
            return;
        }
        let cases = [
            (GgmlType::Q4_0, 3, 11u64),
            (GgmlType::Q5_0, 3, 12),
            (GgmlType::Q8_0, 3, 13),
            (GgmlType::Q4_K, 2, 14),
            (GgmlType::Q6_K, 2, 15),
        ];
        for (ty, blocks, seed) in cases {
            let (row, _) = make_row(ty, blocks, seed);
            let n = blocks * ty.block_size();
            let mut expected = vec![0f32; n];
            dequantize_row(ty, &row, &mut expected).unwrap();
            let mut actual = vec![0f32; n];
            assert!(
                try_dequantize_row(ty, &row, &mut actual),
                "{ty:?}: AVX2 dequant should be available"
            );
            for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
                assert_eq!(
                    e.to_bits(),
                    a.to_bits(),
                    "{ty:?}: element {i} differs (scalar {e} vs avx2 {a})"
                );
            }
        }
        // Unsupported types fall back to the scalar path.
        assert!(!try_dequantize_row(
            GgmlType::F32,
            &[0u8; 8],
            &mut [0f32; 2]
        ));
    }
}
