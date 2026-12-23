//! x86_64 AVX-512 dot-product and dequantization kernels.
//!
//! Every kernel is compiled with the `avx512f,avx512bw,avx512dq,avx512vl`
//! feature set (plus AVX2+FMA for the shared 256-bit helpers / 8-lane tails)
//! and is only reachable through the runtime dispatch in
//! [`crate::quant_simd`], which verifies those CPU features before selecting
//! the AVX-512 backend. Rows and `x` are validated by the public entry points
//! (`dot_row` / `dequantize_row_simd`); all loads within a row are unaligned
//! and stay inside the caller-provided slices.
//!
//! Numeric behavior mirrors the scalar dequantize+dot formulas; only the
//! floating-point reduction lane order differs from the AVX2 kernels (within
//! the tolerances checked by the parity tests).

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use crate::quant::{e8m0_half, f16_to_f32, ue4m3_to_fp32, GgmlType, KVALUES_IQ4NL};
use crate::quant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_FP4,
};

use super::quant_simd::{
    f16_le, hsum256, load_u16, load_u32, load_u64, q3_k_scale_deltas, scale_min_k4,
    trit_value_scalar, widen_u8_8,
};

/// Whether this backend has an AVX-512 dot kernel for `ty`.
///
/// Covers all 34 types the AVX2 backend supports (including `F16`, because
/// `_mm512_cvtph_ps` is part of AVX-512F and does not need F16C).
pub(crate) fn supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q8_1
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::Q8_K
            | GgmlType::IQ4_NL
            | GgmlType::IQ4_XS
            | GgmlType::MXFP4
            | GgmlType::NVFP4
            | GgmlType::Q1_0
            | GgmlType::Q2_0
            | GgmlType::TQ2_0
            | GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::I8
            | GgmlType::I16
            | GgmlType::I32
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ1_S
            | GgmlType::IQ1_M
            | GgmlType::TQ1_0
            | GgmlType::PTQ1_0
    )
}

/// Whether this backend has an AVX-512 dequantize-row kernel for `ty`.
#[cfg(test)]
pub(crate) fn supports_dequant(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q6_K
    )
}

/// Dispatch to the AVX-512 dot kernel for `ty`.
///
/// # Safety
/// The caller must have verified that the CPU supports the AVX-512 feature
/// set and that `row`/`x` have valid lengths for `ty`.
pub(crate) unsafe fn try_dot(ty: GgmlType, row: &[u8], x: &[f32]) -> Option<f32> {
    Some(match ty {
        GgmlType::Q4_0 => dot_q4_0(row, x),
        GgmlType::Q4_1 => dot_q4_1(row, x),
        GgmlType::Q5_0 => dot_q5_0(row, x),
        GgmlType::Q5_1 => dot_q5_1(row, x),
        GgmlType::Q8_0 => dot_q8_0(row, x),
        GgmlType::Q8_1 => dot_q8_1(row, x),
        GgmlType::Q2_K => dot_q2_k(row, x),
        GgmlType::Q3_K => dot_q3_k(row, x),
        GgmlType::Q4_K => dot_q4_k(row, x),
        GgmlType::Q5_K => dot_q5_k(row, x),
        GgmlType::Q6_K => dot_q6_k(row, x),
        GgmlType::Q8_K => dot_q8_k(row, x),
        GgmlType::IQ4_NL => dot_iq4_nl(row, x),
        GgmlType::IQ4_XS => dot_iq4_xs(row, x),
        GgmlType::MXFP4 => dot_mxfp4(row, x),
        GgmlType::NVFP4 => dot_nvfp4(row, x),
        GgmlType::Q1_0 => dot_q1_0(row, x),
        GgmlType::Q2_0 => dot_q2_0(row, x),
        GgmlType::TQ2_0 => dot_tq2_0(row, x),
        GgmlType::F32 => dot_f32(row, x),
        GgmlType::F16 => dot_f16(row, x),
        GgmlType::BF16 => dot_bf16(row, x),
        GgmlType::I8 => dot_i8(row, x),
        GgmlType::I16 => dot_i16(row, x),
        GgmlType::I32 => dot_i32(row, x),
        GgmlType::IQ2_XXS => dot_iq2_xxs(row, x),
        GgmlType::IQ2_XS => dot_iq2_xs(row, x),
        GgmlType::IQ2_S => dot_iq2_s(row, x),
        GgmlType::IQ3_XXS => dot_iq3_xxs(row, x),
        GgmlType::IQ3_S => dot_iq3_s(row, x),
        GgmlType::IQ1_S => dot_iq1_s(row, x),
        GgmlType::IQ1_M => dot_iq1_m(row, x),
        GgmlType::TQ1_0 => dot_tq1_0(row, x),
        GgmlType::PTQ1_0 => dot_ptq1_0(row, x),
        _ => return None,
    })
}

/// Dispatch to the AVX-512 dequantize-row kernel for `ty`.
///
/// # Safety
/// Same requirements as [`try_dot`]; additionally `out.len()` is a multiple of
/// `block_size` and `row.len() == out.len() / block_size * type_size`.
pub(crate) unsafe fn dequantize_row(ty: GgmlType, row: &[u8], out: &mut [f32]) -> bool {
    match ty {
        GgmlType::Q4_0 => dequant_q4_0(row, out),
        GgmlType::Q5_0 => dequant_q5_0(row, out),
        GgmlType::Q8_0 => dequant_q8_0(row, out),
        GgmlType::Q4_K => dequant_q4_k(row, out),
        GgmlType::Q6_K => dequant_q6_k(row, out),
        _ => return false,
    }
    true
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn hsum512(v: __m512) -> f32 {
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm512_extractf32x8_ps::<1>(v);
    let sum = _mm256_add_ps(lo, hi);
    let lo128 = _mm256_castps256_ps128(sum);
    let hi128 = _mm256_extractf128_ps::<1>(sum);
    let s4 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    let s1 = _mm_add_ss(s2, shuf2);
    _mm_cvtss_f32(s1)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn sum4_512(a: __m512, b: __m512, c: __m512, d: __m512) -> f32 {
    hsum512(_mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d)))
}

/// 16 f32 signs (+1 when the corresponding bit of `signs` is clear, -1 when
/// set), matching the IQ `KSIGNS_IQ2XS` / `IQ_SIGN_TABLE` convention.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn iq_signs16(signs: u16) -> __m512 {
    _mm512_mask_blend_ps(signs, _mm512_set1_ps(1.0), _mm512_set1_ps(-1.0))
}

/// Dot one 16-value IQ group (two packed 8-byte unsigned grids plus two sign
/// bytes) against `xp[xoff..xoff + 16]`, scaled by `scale`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn iq_grid_dot16(
    grids16: __m128i,
    signs: u16,
    scale: __m512,
    xp: *const f32,
    xoff: usize,
    acc: __m512,
) -> __m512 {
    let gf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(grids16));
    let val = _mm512_mul_ps(_mm512_mul_ps(gf, iq_signs16(signs)), scale);
    _mm512_fmadd_ps(val, _mm512_loadu_ps(xp.add(xoff)), acc)
}

/// Dot one 16-value signed IQ1 group (two packed 8-byte two's-complement
/// grids plus per-lane delta) against `xp[xoff..xoff + 16]`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn iq1_grid_dot16(
    grids16: __m128i,
    delta: __m512,
    scale: __m512,
    xp: *const f32,
    xoff: usize,
    acc: __m512,
) -> __m512 {
    let gf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(grids16));
    let val = _mm512_mul_ps(_mm512_add_ps(gf, delta), scale);
    _mm512_fmadd_ps(val, _mm512_loadu_ps(xp.add(xoff)), acc)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut k = 0usize;
    for (blk, xb) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
        let dvec = _mm512_set1_ps(f16_le(blk, 0));
        let q = blk.as_ptr().add(2);
        let xp = xb.as_ptr();
        let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q as *const __m128i)));
        let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
            q.add(16) as *const __m128i
        )));
        let v0 = _mm512_mul_ps(q0, dvec);
        let v1 = _mm512_mul_ps(q1, dvec);
        let x0 = _mm512_loadu_ps(xp);
        let x1 = _mm512_loadu_ps(xp.add(16));
        if k & 1 == 0 {
            a0 = _mm512_fmadd_ps(v0, x0, a0);
            a1 = _mm512_fmadd_ps(v1, x1, a1);
        } else {
            a2 = _mm512_fmadd_ps(v0, x0, a2);
            a3 = _mm512_fmadd_ps(v1, x1, a3);
        }
        k += 1;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q8_1(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut k = 0usize;
    for (blk, xb) in row.chunks_exact(36).zip(x.chunks_exact(32)) {
        let dvec = _mm512_set1_ps(f16_le(blk, 0));
        let q = blk.as_ptr().add(4);
        let xp = xb.as_ptr();
        let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q as *const __m128i)));
        let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
            q.add(16) as *const __m128i
        )));
        let v0 = _mm512_mul_ps(q0, dvec);
        let v1 = _mm512_mul_ps(q1, dvec);
        let x0 = _mm512_loadu_ps(xp);
        let x1 = _mm512_loadu_ps(xp.add(16));
        if k & 1 == 0 {
            a0 = _mm512_fmadd_ps(v0, x0, a0);
            a1 = _mm512_fmadd_ps(v1, x1, a1);
        } else {
            a2 = _mm512_fmadd_ps(v0, x0, a2);
            a3 = _mm512_fmadd_ps(v1, x1, a3);
        }
        k += 1;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q4_0(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let eight = _mm512_set1_epi32(8);
    let mut k = 0usize;
    for (blk, xb) in row.chunks_exact(18).zip(x.chunks_exact(32)) {
        let dvec = _mm512_set1_ps(f16_le(blk, 0));
        let qs = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
        let lo = _mm_and_si128(qs, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask0f);
        let q0 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(lo), eight);
        let q1 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(hi), eight);
        let v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(q0), dvec);
        let v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(q1), dvec);
        let xp = xb.as_ptr();
        let x0 = _mm512_loadu_ps(xp);
        let x1 = _mm512_loadu_ps(xp.add(16));
        if k & 1 == 0 {
            a0 = _mm512_fmadd_ps(v0, x0, a0);
            a1 = _mm512_fmadd_ps(v1, x1, a1);
        } else {
            a2 = _mm512_fmadd_ps(v0, x0, a2);
            a3 = _mm512_fmadd_ps(v1, x1, a3);
        }
        k += 1;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q4_1(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let mut k = 0usize;
    for (blk, xb) in row.chunks_exact(20).zip(x.chunks_exact(32)) {
        let dvec = _mm512_set1_ps(f16_le(blk, 0));
        let mvec = _mm512_set1_ps(f16_le(blk, 2));
        let qs = _mm_loadu_si128(blk.as_ptr().add(4) as *const __m128i);
        let lo = _mm_and_si128(qs, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask0f);
        let q0 = _mm512_cvtepu8_epi32(lo);
        let q1 = _mm512_cvtepu8_epi32(hi);
        let val0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q0), dvec, mvec);
        let val1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q1), dvec, mvec);
        let xp = xb.as_ptr();
        let x0 = _mm512_loadu_ps(xp);
        let x1 = _mm512_loadu_ps(xp.add(16));
        if k & 1 == 0 {
            a0 = _mm512_fmadd_ps(val0, x0, a0);
            a1 = _mm512_fmadd_ps(val1, x1, a1);
        } else {
            a2 = _mm512_fmadd_ps(val0, x0, a2);
            a3 = _mm512_fmadd_ps(val1, x1, a3);
        }
        k += 1;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q5_0(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let sixteen = _mm512_set1_epi32(16);
    let mut k = 0usize;
    for (blk, xb) in row.chunks_exact(22).zip(x.chunks_exact(32)) {
        let dvec = _mm512_set1_ps(f16_le(blk, 0));
        let qh = load_u32(blk.as_ptr().add(2));
        let qs = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
        let lo = _mm512_cvtepu8_epi32(_mm_and_si128(qs, mask0f));
        let hi = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(qs), mask0f));
        let h0 = _mm512_maskz_mov_epi32((qh & 0xFFFF) as __mmask16, sixteen);
        let h1 = _mm512_maskz_mov_epi32((qh >> 16) as __mmask16, sixteen);
        let q0 = _mm512_sub_epi32(_mm512_or_si512(lo, h0), sixteen);
        let q1 = _mm512_sub_epi32(_mm512_or_si512(hi, h1), sixteen);
        let v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(q0), dvec);
        let v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(q1), dvec);
        let xp = xb.as_ptr();
        let x0 = _mm512_loadu_ps(xp);
        let x1 = _mm512_loadu_ps(xp.add(16));
        if k & 1 == 0 {
            a0 = _mm512_fmadd_ps(v0, x0, a0);
            a1 = _mm512_fmadd_ps(v1, x1, a1);
        } else {
            a2 = _mm512_fmadd_ps(v0, x0, a2);
            a3 = _mm512_fmadd_ps(v1, x1, a3);
        }
        k += 1;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q5_1(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let sixteen = _mm512_set1_epi32(16);
    let mut k = 0usize;
    for (blk, xb) in row.chunks_exact(24).zip(x.chunks_exact(32)) {
        let dvec = _mm512_set1_ps(f16_le(blk, 0));
        let mvec = _mm512_set1_ps(f16_le(blk, 2));
        let qh = load_u32(blk.as_ptr().add(4));
        let qs = _mm_loadu_si128(blk.as_ptr().add(8) as *const __m128i);
        let lo = _mm512_cvtepu8_epi32(_mm_and_si128(qs, mask0f));
        let hi = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(qs), mask0f));
        let h0 = _mm512_maskz_mov_epi32((qh & 0xFFFF) as __mmask16, sixteen);
        let h1 = _mm512_maskz_mov_epi32((qh >> 16) as __mmask16, sixteen);
        let q0 = _mm512_or_si512(lo, h0);
        let q1 = _mm512_or_si512(hi, h1);
        let val0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q0), dvec, mvec);
        let val1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q1), dvec, mvec);
        let xp = xb.as_ptr();
        let x0 = _mm512_loadu_ps(xp);
        let x1 = _mm512_loadu_ps(xp.add(16));
        if k & 1 == 0 {
            a0 = _mm512_fmadd_ps(val0, x0, a0);
            a1 = _mm512_fmadd_ps(val1, x1, a1);
        } else {
            a2 = _mm512_fmadd_ps(val0, x0, a2);
            a3 = _mm512_fmadd_ps(val1, x1, a3);
        }
        k += 1;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q2_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask03 = _mm_set1_epi8(0x03);
    for (blk, xb) in row.chunks_exact(84).zip(x.chunks_exact(256)) {
        let scales = &blk[0..16];
        let qs = blk.as_ptr().add(16);
        let d = f16_le(blk, 80);
        let dmin = f16_le(blk, 82);
        let xp = xb.as_ptr();
        let mut is = 0usize;
        for n in 0..2usize {
            let qbase = qs.add(n * 32);
            let qlow = _mm_loadu_si128(qbase as *const __m128i);
            let qhigh = _mm_loadu_si128(qbase.add(16) as *const __m128i);
            for j in 0..4usize {
                let (lo, hi) = match j {
                    0 => (_mm_and_si128(qlow, mask03), _mm_and_si128(qhigh, mask03)),
                    1 => (
                        _mm_and_si128(_mm_srli_epi16::<2>(qlow), mask03),
                        _mm_and_si128(_mm_srli_epi16::<2>(qhigh), mask03),
                    ),
                    2 => (
                        _mm_and_si128(_mm_srli_epi16::<4>(qlow), mask03),
                        _mm_and_si128(_mm_srli_epi16::<4>(qhigh), mask03),
                    ),
                    _ => (
                        _mm_and_si128(_mm_srli_epi16::<6>(qlow), mask03),
                        _mm_and_si128(_mm_srli_epi16::<6>(qhigh), mask03),
                    ),
                };
                let sc_lo = scales[is];
                let sc_hi = scales[is + 1];
                is += 2;
                let dl0 = _mm512_set1_ps(d * (sc_lo & 0x0F) as f32);
                let ml0 = _mm512_set1_ps(dmin * (sc_lo >> 4) as f32);
                let dl1 = _mm512_set1_ps(d * (sc_hi & 0x0F) as f32);
                let ml1 = _mm512_set1_ps(dmin * (sc_hi >> 4) as f32);
                let qf0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo));
                let qf1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi));
                let val0 = _mm512_fmsub_ps(qf0, dl0, ml0);
                let val1 = _mm512_fmsub_ps(qf1, dl1, ml1);
                let y = n * 128 + j * 32;
                let x0 = _mm512_loadu_ps(xp.add(y));
                let x1 = _mm512_loadu_ps(xp.add(y + 16));
                if j & 1 == 0 {
                    a0 = _mm512_fmadd_ps(val0, x0, a0);
                    a1 = _mm512_fmadd_ps(val1, x1, a1);
                } else {
                    a2 = _mm512_fmadd_ps(val0, x0, a2);
                    a3 = _mm512_fmadd_ps(val1, x1, a3);
                }
            }
        }
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q3_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask03 = _mm_set1_epi8(0x03);
    let four_b = _mm_set1_epi8(4);
    for (blk, xb) in row.chunks_exact(110).zip(x.chunks_exact(256)) {
        let hm = blk.as_ptr();
        let qs = hm.add(32);
        let d_all = f16_le(blk, 108);
        let deltas = q3_k_scale_deltas(blk);
        let hm_lo = _mm_loadu_si128(hm as *const __m128i);
        let hm_hi = _mm_loadu_si128(hm.add(16) as *const __m128i);
        let xp = xb.as_ptr();
        let mut is = 0usize;
        for n in 0..2usize {
            let qbase = qs.add(n * 32);
            let qlow = _mm_loadu_si128(qbase as *const __m128i);
            let qhigh = _mm_loadu_si128(qbase.add(16) as *const __m128i);
            for j in 0..4usize {
                let (lo, hi) = match j {
                    0 => (_mm_and_si128(qlow, mask03), _mm_and_si128(qhigh, mask03)),
                    1 => (
                        _mm_and_si128(_mm_srli_epi16::<2>(qlow), mask03),
                        _mm_and_si128(_mm_srli_epi16::<2>(qhigh), mask03),
                    ),
                    2 => (
                        _mm_and_si128(_mm_srli_epi16::<4>(qlow), mask03),
                        _mm_and_si128(_mm_srli_epi16::<4>(qhigh), mask03),
                    ),
                    _ => (
                        _mm_and_si128(_mm_srli_epi16::<6>(qlow), mask03),
                        _mm_and_si128(_mm_srli_epi16::<6>(qhigh), mask03),
                    ),
                };
                let bitvec = _mm_set1_epi8((1u8 << (n * 4 + j)) as i8);
                let hb_lo =
                    _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(hm_lo, bitvec), bitvec), four_b);
                let hb_hi =
                    _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(hm_hi, bitvec), bitvec), four_b);
                let signed_lo = _mm_sub_epi8(lo, hb_lo);
                let signed_hi = _mm_sub_epi8(hi, hb_hi);
                let dl0 = _mm512_set1_ps(d_all * deltas[is]);
                let dl1 = _mm512_set1_ps(d_all * deltas[is + 1]);
                is += 2;
                let qf0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(signed_lo));
                let qf1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(signed_hi));
                let val0 = _mm512_mul_ps(qf0, dl0);
                let val1 = _mm512_mul_ps(qf1, dl1);
                let y = n * 128 + j * 32;
                let x0 = _mm512_loadu_ps(xp.add(y));
                let x1 = _mm512_loadu_ps(xp.add(y + 16));
                if j & 1 == 0 {
                    a0 = _mm512_fmadd_ps(val0, x0, a0);
                    a1 = _mm512_fmadd_ps(val1, x1, a1);
                } else {
                    a2 = _mm512_fmadd_ps(val0, x0, a2);
                    a3 = _mm512_fmadd_ps(val1, x1, a3);
                }
            }
        }
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q4_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    for (blk, xb) in row.chunks_exact(144).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let dmin = f16_le(blk, 2);
        let scales = &blk[4..16];
        let qs = blk.as_ptr().add(16);
        let xp = xb.as_ptr();
        for j in 0..8usize {
            let (sc, m) = scale_min_k4(j, scales);
            let d1 = _mm512_set1_ps(d * sc);
            let m1 = _mm512_set1_ps(dmin * m);
            let qbase = qs.add(32 * (j / 2));
            let xbase = xp.add(j * 32);
            macro_rules! chunk {
                ($off:expr, $acc:ident) => {{
                    let raw = _mm_loadu_si128(qbase.add($off) as *const __m128i);
                    let bytes = if j & 1 == 1 {
                        _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f)
                    } else {
                        _mm_and_si128(raw, mask0f)
                    };
                    let qf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
                    let val = _mm512_fmsub_ps(qf, d1, m1);
                    let xv = _mm512_loadu_ps(xbase.add($off));
                    $acc = _mm512_fmadd_ps(val, xv, $acc);
                }};
            }
            if j & 1 == 0 {
                chunk!(0, a0);
                chunk!(16, a1);
            } else {
                chunk!(0, a2);
                chunk!(16, a3);
            }
        }
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q5_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let sixteen_b = _mm_set1_epi8(16);
    for (blk, xb) in row.chunks_exact(176).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let dmin = f16_le(blk, 2);
        let scales = &blk[4..16];
        let qh = blk.as_ptr().add(16);
        let qs = blk.as_ptr().add(48);
        let xp = xb.as_ptr();
        for j in 0..8usize {
            let (sc, m) = scale_min_k4(j, scales);
            let d1 = _mm512_set1_ps(d * sc);
            let m1 = _mm512_set1_ps(dmin * m);
            let qbase = qs.add(32 * (j / 2));
            let xbase = xp.add(j * 32);
            let hmask = _mm_set1_epi8((1u8 << j) as i8);
            macro_rules! chunk {
                ($off:expr, $acc:ident) => {{
                    let raw = _mm_loadu_si128(qbase.add($off) as *const __m128i);
                    let nib = if j & 1 == 1 {
                        _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f)
                    } else {
                        _mm_and_si128(raw, mask0f)
                    };
                    let hb = _mm_loadu_si128(qh.add($off) as *const __m128i);
                    let hi =
                        _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hb, hmask), hmask), sixteen_b);
                    let packed = _mm_or_si128(nib, hi);
                    let qf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(packed));
                    let val = _mm512_fmsub_ps(qf, d1, m1);
                    let xv = _mm512_loadu_ps(xbase.add($off));
                    $acc = _mm512_fmadd_ps(val, xv, $acc);
                }};
            }
            if j & 1 == 0 {
                chunk!(0, a0);
                chunk!(16, a1);
            } else {
                chunk!(0, a2);
                chunk!(16, a3);
            }
        }
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q6_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let three = _mm512_set1_epi32(3);
    let thirtytwo = _mm512_set1_epi32(32);
    for (blk, xb) in row.chunks_exact(210).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 208);
        let xp = xb.as_ptr();
        for half in 0..2usize {
            let ql = blk.as_ptr().add(half * 64);
            let qh = blk.as_ptr().add(128 + half * 32);
            let sc = blk.as_ptr().add(192 + half * 8);
            let ybase = half * 128;
            for l0 in [0usize, 16] {
                let is = l0 / 16;
                let qh16 = _mm_loadu_si128(qh.add(l0) as *const __m128i);
                let qh32 = _mm512_cvtepu8_epi32(qh16);
                let raw1 = _mm_loadu_si128(ql.add(l0) as *const __m128i);
                let raw2 = _mm_loadu_si128(ql.add(32 + l0) as *const __m128i);
                let low1 = _mm512_cvtepu8_epi32(_mm_and_si128(raw1, mask0f));
                let low2 = _mm512_cvtepu8_epi32(_mm_and_si128(raw2, mask0f));
                let high1 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw1), mask0f));
                let high2 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw2), mask0f));

                let hi1 = _mm512_slli_epi32::<4>(_mm512_and_si512(qh32, three));
                let q1 = _mm512_sub_epi32(_mm512_or_si512(low1, hi1), thirtytwo);
                let s1 = *sc.add(is) as i8 as f32;
                a0 = _mm512_fmadd_ps(
                    _mm512_mul_ps(_mm512_cvtepi32_ps(q1), _mm512_set1_ps(d * s1)),
                    _mm512_loadu_ps(xp.add(ybase + l0)),
                    a0,
                );

                let hi2 =
                    _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<2>(qh32), three));
                let q2 = _mm512_sub_epi32(_mm512_or_si512(low2, hi2), thirtytwo);
                let s2 = *sc.add(is + 2) as i8 as f32;
                a1 = _mm512_fmadd_ps(
                    _mm512_mul_ps(_mm512_cvtepi32_ps(q2), _mm512_set1_ps(d * s2)),
                    _mm512_loadu_ps(xp.add(ybase + 32 + l0)),
                    a1,
                );

                let hi3 =
                    _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<4>(qh32), three));
                let q3 = _mm512_sub_epi32(_mm512_or_si512(high1, hi3), thirtytwo);
                let s3 = *sc.add(is + 4) as i8 as f32;
                a2 = _mm512_fmadd_ps(
                    _mm512_mul_ps(_mm512_cvtepi32_ps(q3), _mm512_set1_ps(d * s3)),
                    _mm512_loadu_ps(xp.add(ybase + 64 + l0)),
                    a2,
                );

                let hi4 =
                    _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<6>(qh32), three));
                let q4 = _mm512_sub_epi32(_mm512_or_si512(high2, hi4), thirtytwo);
                let s4 = *sc.add(is + 6) as i8 as f32;
                a3 = _mm512_fmadd_ps(
                    _mm512_mul_ps(_mm512_cvtepi32_ps(q4), _mm512_set1_ps(d * s4)),
                    _mm512_loadu_ps(xp.add(ybase + 96 + l0)),
                    a3,
                );
            }
        }
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q8_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    for (blk, xb) in row.chunks_exact(292).zip(x.chunks_exact(256)) {
        let dvec = _mm512_set1_ps(f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]));
        let q = blk.as_ptr().add(4);
        let xp = xb.as_ptr();
        for g in 0..4usize {
            let base = g * 64;
            macro_rules! chunk {
                ($off:expr, $acc:ident) => {{
                    let qf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        q.add(base + $off) as *const __m128i,
                    )));
                    let val = _mm512_mul_ps(qf, dvec);
                    let xv = _mm512_loadu_ps(xp.add(base + $off));
                    $acc = _mm512_fmadd_ps(val, xv, $acc);
                }};
            }
            chunk!(0, a0);
            chunk!(16, a1);
            chunk!(32, a2);
            chunk!(48, a3);
        }
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_iq4_nl(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let mut k = 0usize;
    for (blk, xb) in row.chunks_exact(18).zip(x.chunks_exact(32)) {
        let dvec = _mm512_set1_ps(f16_le(blk, 0));
        let raw = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
        let lo = _mm_and_si128(raw, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
        let v0 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, lo))),
            dvec,
        );
        let v1 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, hi))),
            dvec,
        );
        let xp = xb.as_ptr();
        let x0 = _mm512_loadu_ps(xp);
        let x1 = _mm512_loadu_ps(xp.add(16));
        if k & 1 == 0 {
            a0 = _mm512_fmadd_ps(v0, x0, a0);
            a1 = _mm512_fmadd_ps(v1, x1, a1);
        } else {
            a2 = _mm512_fmadd_ps(v0, x0, a2);
            a3 = _mm512_fmadd_ps(v1, x1, a3);
        }
        k += 1;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_iq4_xs(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    for (blk, xb) in row.chunks_exact(136).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]) as u32;
        let scales_l = &blk[4..8];
        let qs = blk.as_ptr().add(8);
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as u32
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = _mm512_set1_ps(d * (ls as i32 - 32) as f32);
            let raw = _mm_loadu_si128(qs.add(ib * 16) as *const __m128i);
            let lo = _mm_and_si128(raw, mask0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
            let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, lo)));
            let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, hi)));
            let v0 = _mm512_mul_ps(q0, dl);
            let v1 = _mm512_mul_ps(q1, dl);
            let x0 = _mm512_loadu_ps(xp.add(ib * 32));
            let x1 = _mm512_loadu_ps(xp.add(ib * 32 + 16));
            if ib & 1 == 0 {
                a0 = _mm512_fmadd_ps(v0, x0, a0);
                a1 = _mm512_fmadd_ps(v1, x1, a1);
            } else {
                a2 = _mm512_fmadd_ps(v0, x0, a2);
                a3 = _mm512_fmadd_ps(v1, x1, a3);
            }
        }
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_mxfp4(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let lut = _mm_loadu_si128(KVALUES_FP4.as_ptr() as *const __m128i);
    let mut k = 0usize;
    for (blk, xb) in row.chunks_exact(17).zip(x.chunks_exact(32)) {
        let dvec = _mm512_set1_ps(e8m0_half(blk[0]));
        let raw = _mm_loadu_si128(blk.as_ptr().add(1) as *const __m128i);
        let lo = _mm_and_si128(raw, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
        let v0 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, lo))),
            dvec,
        );
        let v1 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, hi))),
            dvec,
        );
        let xp = xb.as_ptr();
        let x0 = _mm512_loadu_ps(xp);
        let x1 = _mm512_loadu_ps(xp.add(16));
        if k & 1 == 0 {
            a0 = _mm512_fmadd_ps(v0, x0, a0);
            a1 = _mm512_fmadd_ps(v1, x1, a1);
        } else {
            a2 = _mm512_fmadd_ps(v0, x0, a2);
            a3 = _mm512_fmadd_ps(v1, x1, a3);
        }
        k += 1;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_nvfp4(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let lut = _mm_loadu_si128(KVALUES_FP4.as_ptr() as *const __m128i);
    for (blk, xb) in row.chunks_exact(36).zip(x.chunks_exact(64)) {
        let qs = blk.as_ptr().add(4);
        let xp = xb.as_ptr();
        macro_rules! sub {
            ($s:expr, $acc:ident) => {{
                let dvec = _mm512_set1_ps(ue4m3_to_fp32(blk[$s]));
                let raw = _mm_loadl_epi64(qs.add($s * 8) as *const __m128i);
                let lo = _mm_and_si128(raw, mask0f);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
                let idx = _mm_unpacklo_epi64(lo, hi);
                let qf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, idx)));
                let val = _mm512_mul_ps(qf, dvec);
                $acc = _mm512_fmadd_ps(val, _mm512_loadu_ps(xp.add($s * 16)), $acc);
            }};
        }
        sub!(0, a0);
        sub!(1, a1);
        sub!(2, a2);
        sub!(3, a3);
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q1_0(row: &[u8], x: &[f32]) -> f32 {
    let plus = _mm512_set1_ps(1.0);
    let minus = _mm512_set1_ps(-1.0);
    let mut total = 0f32;
    for (blk, xb) in row.chunks_exact(18).zip(x.chunks_exact(128)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let xp = xb.as_ptr();
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        macro_rules! chunk {
            ($b:expr, $acc:ident) => {{
                let b: usize = $b;
                let mask = *qs.add(2 * b) as u16 | ((*qs.add(2 * b + 1) as u16) << 8);
                let signs = _mm512_mask_blend_ps(mask, minus, plus);
                $acc = _mm512_fmadd_ps(signs, _mm512_loadu_ps(xp.add(b * 16)), $acc);
            }};
        }
        for b in (0..8usize).step_by(4) {
            chunk!(b, a0);
            chunk!(b + 1, a1);
            chunk!(b + 2, a2);
            chunk!(b + 3, a3);
        }
        total += d * sum4_512(a0, a1, a2, a3);
    }
    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_q2_0(row: &[u8], x: &[f32]) -> f32 {
    let shifts = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let mask3 = _mm512_set1_epi32(3);
    let one = _mm512_set1_epi32(1);
    let mut total = 0f32;
    for (blk, xb) in row.chunks_exact(18).zip(x.chunks_exact(64)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let xp = xb.as_ptr();
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        macro_rules! chunk {
            ($g:expr, $acc:ident) => {{
                let g: usize = $g;
                let w = load_u32(qs.add(4 * g)) as i32;
                let codes =
                    _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(w), shifts), mask3);
                let lf = _mm512_cvtepi32_ps(_mm512_sub_epi32(codes, one));
                $acc = _mm512_fmadd_ps(lf, _mm512_loadu_ps(xp.add(g * 16)), $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(1, a1);
        chunk!(2, a2);
        chunk!(3, a3);
        total += d * sum4_512(a0, a1, a2, a3);
    }
    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_tq2_0(row: &[u8], x: &[f32]) -> f32 {
    let mask3 = _mm512_set1_epi32(3);
    let one = _mm512_set1_epi32(1);
    let mut total = 0f32;
    for (blk, xb) in row.chunks_exact(66).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 64);
        let qs = blk.as_ptr();
        let xp = xb.as_ptr();
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        macro_rules! l_chunk {
            ($chunk:expr, $l:expr, $xbase:expr, $acc_lo:ident, $acc_hi:ident) => {{
                let chunk: *const u8 = $chunk;
                let shifts = _mm512_set1_epi32((2 * $l) as i32);
                let lo = _mm512_cvtepu8_epi32(_mm_loadu_si128(chunk as *const __m128i));
                let hi = _mm512_cvtepu8_epi32(_mm_loadu_si128(chunk.add(16) as *const __m128i));
                let lv0 =
                    _mm512_sub_epi32(_mm512_and_si512(_mm512_srlv_epi32(lo, shifts), mask3), one);
                let lv1 =
                    _mm512_sub_epi32(_mm512_and_si512(_mm512_srlv_epi32(hi, shifts), mask3), one);
                $acc_lo = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(lv0),
                    _mm512_loadu_ps(xp.add($xbase)),
                    $acc_lo,
                );
                $acc_hi = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(lv1),
                    _mm512_loadu_ps(xp.add($xbase + 16)),
                    $acc_hi,
                );
            }};
        }
        for ci in 0..2usize {
            let chunk = qs.add(ci * 32);
            let xb = ci * 128;
            l_chunk!(chunk, 0, xb, a0, a1);
            l_chunk!(chunk, 1, xb + 32, a2, a3);
            l_chunk!(chunk, 2, xb + 64, a0, a1);
            l_chunk!(chunk, 3, xb + 96, a2, a3);
        }
        total += d * sum4_512(a0, a1, a2, a3);
    }
    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_tq1_0(row: &[u8], x: &[f32]) -> f32 {
    let pow3s = [1u32, 3, 9, 27, 81];
    let mask255 = _mm512_set1_epi32(0xFF);
    let three = _mm512_set1_epi32(3);
    let one = _mm512_set1_epi32(1);
    let mut total = 0f32;
    for (blk, xb) in row.chunks_exact(54).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 52);
        let dvec = _mm512_set1_ps(d);
        let qs = blk.as_ptr();
        let xp = xb.as_ptr();
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        macro_rules! trit16 {
            ($qptr:expr, $xptr:expr, $pow:expr, $acc:ident) => {{
                let w = _mm512_cvtepu8_epi32(_mm_loadu_si128($qptr as *const __m128i));
                let pv = _mm512_set1_epi32($pow as i32);
                let q = _mm512_and_si512(_mm512_mullo_epi32(w, pv), mask255);
                let xi = _mm512_srli_epi32::<8>(_mm512_mullo_epi32(q, three));
                let f = _mm512_cvtepi32_ps(_mm512_sub_epi32(xi, one));
                let val = _mm512_mul_ps(f, dvec);
                $acc = _mm512_fmadd_ps(val, _mm512_loadu_ps($xptr), $acc);
            }};
        }
        for (p, &pow3) in pow3s.iter().enumerate() {
            let xoff = p * 32;
            if p & 1 == 0 {
                trit16!(qs, xp.add(xoff), pow3, a0);
                trit16!(qs.add(16), xp.add(xoff + 16), pow3, a1);
            } else {
                trit16!(qs, xp.add(xoff), pow3, a2);
                trit16!(qs.add(16), xp.add(xoff + 16), pow3, a3);
            }
        }
        for (p, &pow3) in pow3s.iter().enumerate() {
            let xoff = 160 + p * 16;
            match p {
                0 => trit16!(qs.add(32), xp.add(xoff), pow3, a0),
                1 => trit16!(qs.add(32), xp.add(xoff), pow3, a1),
                2 => trit16!(qs.add(32), xp.add(xoff), pow3, a2),
                3 => trit16!(qs.add(32), xp.add(xoff), pow3, a3),
                _ => trit16!(qs.add(32), xp.add(xoff), pow3, a0),
            }
        }
        total += sum4_512(a0, a1, a2, a3);
        for (pi, &pow3) in pow3s[..4].iter().enumerate() {
            for (hi, &byte) in blk[48..52].iter().enumerate() {
                total += trit_value_scalar(byte, pow3) * d * xb[240 + pi * 4 + hi];
            }
        }
    }
    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_ptq1_0(row: &[u8], x: &[f32]) -> f32 {
    let pow3s = [1u32, 3, 9, 27, 81];
    let mask255 = _mm512_set1_epi32(0xFF);
    let three = _mm512_set1_epi32(3);
    let one = _mm512_set1_epi32(1);
    let mask255_256 = _mm256_set1_epi32(0xFF);
    let three_256 = _mm256_set1_epi32(3);
    let one_256 = _mm256_set1_epi32(1);
    let mut total = 0f32;
    for (blk, xb) in row.chunks_exact(28).zip(x.chunks_exact(128)) {
        let d = f16_le(blk, 26);
        let dvec = _mm512_set1_ps(d);
        let dvec256 = _mm256_set1_ps(d);
        let qs = blk.as_ptr();
        let xp = xb.as_ptr();
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut b0 = _mm256_setzero_ps();
        let mut b1 = _mm256_setzero_ps();
        macro_rules! trit16 {
            ($xoff:expr, $pow:expr, $acc:ident) => {{
                let w = _mm512_cvtepu8_epi32(_mm_loadu_si128(qs as *const __m128i));
                let pv = _mm512_set1_epi32($pow as i32);
                let q = _mm512_and_si512(_mm512_mullo_epi32(w, pv), mask255);
                let xi = _mm512_srli_epi32::<8>(_mm512_mullo_epi32(q, three));
                let f = _mm512_cvtepi32_ps(_mm512_sub_epi32(xi, one));
                let val = _mm512_mul_ps(f, dvec);
                $acc = _mm512_fmadd_ps(val, _mm512_loadu_ps(xp.add($xoff)), $acc);
            }};
        }
        trit16!(0, pow3s[0], a0);
        trit16!(16, pow3s[1], a1);
        trit16!(32, pow3s[2], a2);
        trit16!(48, pow3s[3], a3);
        trit16!(64, pow3s[4], a0);
        for (p, &pow3) in pow3s.iter().enumerate() {
            let xoff = 80 + p * 8;
            let w = widen_u8_8(load_u64(qs.add(16)));
            let pv = _mm256_set1_epi32(pow3 as i32);
            let q = _mm256_and_si256(_mm256_mullo_epi32(w, pv), mask255_256);
            let xi = _mm256_srli_epi32::<8>(_mm256_mullo_epi32(q, three_256));
            let f = _mm256_cvtepi32_ps(_mm256_sub_epi32(xi, one_256));
            let val = _mm256_mul_ps(f, dvec256);
            let xv = _mm256_loadu_ps(xp.add(xoff));
            if p & 1 == 0 {
                b0 = _mm256_fmadd_ps(val, xv, b0);
            } else {
                b1 = _mm256_fmadd_ps(val, xv, b1);
            }
        }
        total += sum4_512(a0, a1, a2, a3) + hsum256(_mm256_add_ps(b0, b1));
        for (pi, &pow3) in pow3s[..4].iter().enumerate() {
            for (hi, &byte) in blk[24..26].iter().enumerate() {
                total += trit_value_scalar(byte, pow3) * d * xb[120 + pi * 2 + hi];
            }
        }
    }
    total
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_f32(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let n = x.len();
    let main = n / 64 * 64;
    let mut i = 0usize;
    let rp = row.as_ptr() as *const f32;
    let xp = x.as_ptr();
    while i < main {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(rp.add(i)), _mm512_loadu_ps(xp.add(i)), a0);
        a1 = _mm512_fmadd_ps(
            _mm512_loadu_ps(rp.add(i + 16)),
            _mm512_loadu_ps(xp.add(i + 16)),
            a1,
        );
        a2 = _mm512_fmadd_ps(
            _mm512_loadu_ps(rp.add(i + 32)),
            _mm512_loadu_ps(xp.add(i + 32)),
            a2,
        );
        a3 = _mm512_fmadd_ps(
            _mm512_loadu_ps(rp.add(i + 48)),
            _mm512_loadu_ps(xp.add(i + 48)),
            a3,
        );
        i += 64;
    }
    // Masked 16-lane remainder vectors (covers the 1..63 tail without scalar work).
    while i < n {
        let lanes = (n - i).min(16);
        let mask: __mmask16 = if lanes == 16 {
            0xFFFF
        } else {
            (1u16 << lanes) - 1
        };
        let rv = _mm512_maskz_loadu_ps(mask, rp.add(i));
        let xv = _mm512_maskz_loadu_ps(mask, xp.add(i));
        a0 = _mm512_fmadd_ps(rv, xv, a0);
        i += lanes;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_f16(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let n = x.len();
    let main = n / 64 * 64;
    let mut i = 0usize;
    let rp = row.as_ptr();
    let xp = x.as_ptr();
    while i < main {
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let off: usize = $off;
                let h = _mm256_loadu_si256(rp.add((i + off) * 2) as *const __m256i);
                let rv = _mm512_cvtph_ps(h);
                $acc = _mm512_fmadd_ps(rv, _mm512_loadu_ps(xp.add(i + off)), $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(16, a1);
        chunk!(32, a2);
        chunk!(48, a3);
        i += 64;
    }
    while i < n {
        let lanes = (n - i).min(16);
        let mask: __mmask16 = if lanes == 16 {
            0xFFFF
        } else {
            (1u16 << lanes) - 1
        };
        let h = _mm256_maskz_loadu_epi16(mask, rp.add(i * 2) as *const i16);
        let rv = _mm512_cvtph_ps(h);
        let xv = _mm512_maskz_loadu_ps(mask, xp.add(i));
        a0 = _mm512_fmadd_ps(rv, xv, a0);
        i += lanes;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_bf16(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let n = x.len();
    let main = n / 64 * 64;
    let mut i = 0usize;
    let rp = row.as_ptr();
    let xp = x.as_ptr();
    while i < main {
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let off: usize = $off;
                let h = _mm256_loadu_si256(rp.add((i + off) * 2) as *const __m256i);
                let bits = _mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h));
                let rv = _mm512_castsi512_ps(bits);
                $acc = _mm512_fmadd_ps(rv, _mm512_loadu_ps(xp.add(i + off)), $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(16, a1);
        chunk!(32, a2);
        chunk!(48, a3);
        i += 64;
    }
    while i < n {
        let lanes = (n - i).min(16);
        let mask: __mmask16 = if lanes == 16 {
            0xFFFF
        } else {
            (1u16 << lanes) - 1
        };
        let h = _mm256_maskz_loadu_epi16(mask, rp.add(i * 2) as *const i16);
        let bits = _mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h));
        let rv = _mm512_castsi512_ps(bits);
        let xv = _mm512_maskz_loadu_ps(mask, xp.add(i));
        a0 = _mm512_fmadd_ps(rv, xv, a0);
        i += lanes;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_i8(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let n = x.len();
    let main = n / 64 * 64;
    let mut i = 0usize;
    let rp = row.as_ptr();
    let xp = x.as_ptr();
    while i < main {
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let off: usize = $off;
                let q = _mm512_cvtepi8_epi32(_mm_loadu_si128(rp.add(i + off) as *const __m128i));
                let rv = _mm512_cvtepi32_ps(q);
                $acc = _mm512_fmadd_ps(rv, _mm512_loadu_ps(xp.add(i + off)), $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(16, a1);
        chunk!(32, a2);
        chunk!(48, a3);
        i += 64;
    }
    while i < n {
        let lanes = (n - i).min(16);
        let mask: __mmask16 = if lanes == 16 {
            0xFFFF
        } else {
            (1u16 << lanes) - 1
        };
        let bytes = _mm_maskz_loadu_epi8(mask, rp.add(i) as *const i8);
        let rv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes));
        let xv = _mm512_maskz_loadu_ps(mask, xp.add(i));
        a0 = _mm512_fmadd_ps(rv, xv, a0);
        i += lanes;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_i16(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let n = x.len();
    let main = n / 64 * 64;
    let mut i = 0usize;
    let rp = row.as_ptr();
    let xp = x.as_ptr();
    while i < main {
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let off: usize = $off;
                let h = _mm256_loadu_si256(rp.add((i + off) * 2) as *const __m256i);
                let rv = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(h));
                $acc = _mm512_fmadd_ps(rv, _mm512_loadu_ps(xp.add(i + off)), $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(16, a1);
        chunk!(32, a2);
        chunk!(48, a3);
        i += 64;
    }
    while i < n {
        let lanes = (n - i).min(16);
        let mask: __mmask16 = if lanes == 16 {
            0xFFFF
        } else {
            (1u16 << lanes) - 1
        };
        let h = _mm256_maskz_loadu_epi16(mask, rp.add(i * 2) as *const i16);
        let rv = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(h));
        let xv = _mm512_maskz_loadu_ps(mask, xp.add(i));
        a0 = _mm512_fmadd_ps(rv, xv, a0);
        i += lanes;
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_i32(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let n = x.len();
    let main = n / 64 * 64;
    let mut i = 0usize;
    let rp = row.as_ptr();
    let xp = x.as_ptr();
    while i < main {
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let off: usize = $off;
                let raw = _mm512_loadu_si512(rp.add((i + off) * 4) as *const __m512i);
                let rv = _mm512_cvtepi32_ps(raw);
                $acc = _mm512_fmadd_ps(rv, _mm512_loadu_ps(xp.add(i + off)), $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(16, a1);
        chunk!(32, a2);
        chunk!(48, a3);
        i += 64;
    }
    while i < n {
        let lanes = (n - i).min(16);
        let mask: __mmask16 = if lanes == 16 {
            0xFFFF
        } else {
            (1u16 << lanes) - 1
        };
        let raw = _mm512_maskz_loadu_epi32(mask, rp.add(i * 4) as *const i32);
        let rv = _mm512_cvtepi32_ps(raw);
        let xv = _mm512_maskz_loadu_ps(mask, xp.add(i));
        a0 = _mm512_fmadd_ps(rv, xv, a0);
        i += lanes;
    }
    sum4_512(a0, a1, a2, a3)
}

/// IQ1_M weights before scaling, as signed bytes in units of 1/8: grid entry
/// `idx & 2047`, shifted by -1/8 when bit 11 of the index is set, else by +1/8.
static IQ1M_VALUES: [u64; 4096] = {
    let mut values = [0u64; 4096];
    let mut i = 0;
    while i < 4096 {
        let grid = IQ1S_GRID[i & 2047].to_le_bytes();
        let delta = if i & 2048 != 0 { -1 } else { 1 };
        let mut bytes = [0u8; 8];
        let mut k = 0;
        while k < 8 {
            bytes[k] = (8 * (grid[k] as i8) + delta) as u8;
            k += 1;
        }
        values[i] = u64::from_le_bytes(bytes);
        i += 1;
    }
    values
};

/// Bit 7 of every byte set to the parity of its low seven bits (which `bits`
/// must be limited to): the implied eighth sign of the IQ2/IQ3 formats.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn with_parity_sign(bits: __m256i) -> __m256i {
    let p = _mm256_xor_si256(bits, _mm256_srli_epi32::<4>(bits));
    let p = _mm256_xor_si256(p, _mm256_srli_epi32::<2>(p));
    let p = _mm256_xor_si256(p, _mm256_srli_epi32::<1>(p));
    let parity = _mm256_slli_epi32::<7>(_mm256_and_si256(p, _mm256_set1_epi8(1)));
    _mm256_or_si256(bits, parity)
}

/// The four 7-bit sign masks in the low 28 bits of every word, as one byte of
/// eight signs per 8-value group.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn packed_signs(aux: __m256i) -> __m256i {
    let field = |shifted: __m256i, mask: i32| _mm256_and_si256(shifted, _mm256_set1_epi32(mask));
    with_parity_sign(_mm256_or_si256(
        _mm256_or_si256(field(aux, 0x7f), field(_mm256_slli_epi32::<1>(aux), 0x7f00)),
        _mm256_or_si256(
            field(_mm256_slli_epi32::<2>(aux), 0x7f_0000),
            field(_mm256_slli_epi32::<3>(aux), 0x7f00_0000),
        ),
    ))
}

/// Dot product of 16 signed byte weights with `x[..16]`, before scaling.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot16_i8(weights: __m128i, x: *const f32) -> __m512 {
    _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(weights)),
        _mm512_loadu_ps(x),
    )
}

/// Two 8-byte grid entries, negated where `signs` is set.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn signed_grid16(grid: &[u64], lo: usize, hi: usize, signs: u16) -> __m128i {
    let entries = _mm_set_epi64x(grid[hi] as i64, grid[lo] as i64);
    _mm_mask_sub_epi8(entries, signs, _mm_setzero_si128(), entries)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_iq2_xxs(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = [_mm512_setzero_ps(); 4];
    // Words alternate between four grid indices and their signs and scale.
    let split = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (blk, xb) in row.chunks_exact(66).zip(x.chunks_exact(256)) {
        let xp = xb.as_ptr();
        let words = _mm512_loadu_si512(blk.as_ptr().add(2) as *const __m512i);
        let words = _mm512_permutexvar_epi32(split, words);
        let aux = _mm512_extracti64x4_epi64::<1>(words);
        let mut idx = [0u8; 32];
        _mm256_storeu_si256(
            idx.as_mut_ptr() as *mut __m256i,
            _mm512_castsi512_si256(words),
        );
        let mut signs = [0u16; 16];
        _mm256_storeu_si256(signs.as_mut_ptr() as *mut __m256i, packed_signs(aux));
        // d * (0.5 + scale) * 0.25
        let mut scales = [0f32; 8];
        let scale = _mm256_cvtepi32_ps(_mm256_srli_epi32::<28>(aux));
        let d = _mm256_set1_ps(f16_le(blk, 0) * 0.25);
        _mm256_storeu_ps(
            scales.as_mut_ptr(),
            _mm256_mul_ps(_mm256_add_ps(scale, _mm256_set1_ps(0.5)), d),
        );
        for ib in 0..8usize {
            let half = |h: usize| {
                let at = 4 * ib + 2 * h;
                signed_grid16(
                    &IQ2XXS_GRID,
                    idx[at] as usize,
                    idx[at + 1] as usize,
                    signs[2 * ib + h],
                )
            };
            let sum = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(half(1))),
                _mm512_loadu_ps(xp.add(32 * ib + 16)),
                dot16_i8(half(0), xp.add(32 * ib)),
            );
            acc[ib & 3] = _mm512_fmadd_ps(sum, _mm512_set1_ps(scales[ib]), acc[ib & 3]);
        }
    }
    sum4_512(acc[0], acc[1], acc[2], acc[3])
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_iq2_xs(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = [_mm512_setzero_ps(); 4];
    for (blk, xb) in row.chunks_exact(74).zip(x.chunks_exact(256)) {
        let xp = xb.as_ptr();
        // Nine bits of grid index and seven signs per 8-value group.
        let words = _mm512_loadu_si512(blk.as_ptr().add(2) as *const __m512i);
        let mut idx = [0u16; 32];
        _mm512_storeu_si512(
            idx.as_mut_ptr() as *mut __m512i,
            _mm512_and_si512(words, _mm512_set1_epi16(511)),
        );
        let mut signs = [0u16; 16];
        _mm256_storeu_si256(
            signs.as_mut_ptr() as *mut __m256i,
            with_parity_sign(_mm512_cvtepi16_epi8(_mm512_srli_epi16::<9>(words))),
        );
        // d * (0.5 + scale) * 0.25, one 4-bit scale per 16 values
        let packed = _mm_loadl_epi64(blk.as_ptr().add(66) as *const __m128i);
        let low = _mm_set1_epi8(0x0f);
        let nibbles = _mm_unpacklo_epi8(
            _mm_and_si128(packed, low),
            _mm_and_si128(_mm_srli_epi16::<4>(packed), low),
        );
        let d = f16_le(blk, 0) * 0.25;
        let mut scales = [0f32; 16];
        _mm512_storeu_ps(
            scales.as_mut_ptr(),
            _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(nibbles)),
                _mm512_set1_ps(d),
                _mm512_set1_ps(0.5 * d),
            ),
        );
        for h in 0..16usize {
            let weights = signed_grid16(
                &IQ2XS_GRID,
                idx[2 * h] as usize,
                idx[2 * h + 1] as usize,
                signs[h],
            );
            acc[h & 3] = _mm512_fmadd_ps(
                dot16_i8(weights, xp.add(16 * h)),
                _mm512_set1_ps(scales[h]),
                acc[h & 3],
            );
        }
    }
    sum4_512(acc[0], acc[1], acc[2], acc[3])
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_iq2_s(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    for (blk, xb) in row.chunks_exact(82).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let sc = scales[ib];
            let db0 = _mm512_set1_ps(d * (0.5 + (sc & 0xF) as f32) * 0.25);
            let db1 = _mm512_set1_ps(d * (0.5 + (sc >> 4) as f32) * 0.25);
            let qhb = qh[ib] as usize;
            let mut g = [0u64; 4];
            let mut sn = [0u16; 4];
            for l in 0..4usize {
                let idx = *qs.add(4 * ib + l) as usize | (((qhb >> (2 * l)) & 3) << 8);
                g[l] = IQ2S_GRID[idx];
                sn[l] = *qs.add(32 + 4 * ib + l) as u16;
            }
            let grids01 = _mm_set_epi64x(g[1] as i64, g[0] as i64);
            let grids23 = _mm_set_epi64x(g[3] as i64, g[2] as i64);
            let m01 = sn[0] | (sn[1] << 8);
            let m23 = sn[2] | (sn[3] << 8);
            let base = ib * 32;
            if ib & 1 == 0 {
                a0 = iq_grid_dot16(grids01, m01, db0, xp, base, a0);
                a1 = iq_grid_dot16(grids23, m23, db1, xp, base + 16, a1);
            } else {
                a2 = iq_grid_dot16(grids01, m01, db0, xp, base, a2);
                a3 = iq_grid_dot16(grids23, m23, db1, xp, base + 16, a3);
            }
        }
    }
    sum4_512(a0, a1, a2, a3)
}

/// Byte `p` of every IQ3_XXS grid entry, for `vpermi2b` lookups.
static IQ3XXS_PLANES: [[u8; 256]; 4] = {
    let mut planes = [[0u8; 256]; 4];
    let mut i = 0;
    while i < 256 {
        let bytes = IQ3XXS_GRID[i].to_le_bytes();
        let mut p = 0;
        while p < 4 {
            planes[p][i] = bytes[p];
            p += 1;
        }
        i += 1;
    }
    planes
};

unsafe fn dot_iq3_xxs(row: &[u8], x: &[f32]) -> f32 {
    if std::arch::is_x86_feature_detected!("avx512vbmi") {
        dot_iq3_xxs_vbmi(row, x)
    } else {
        dot_iq3_xxs_grid(row, x)
    }
}

/// IQ3_XXS with the 64 grid lookups of a super-block done as byte permutes.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx2,fma")]
unsafe fn dot_iq3_xxs_vbmi(row: &[u8], x: &[f32]) -> f32 {
    let table = |p: usize, part: usize| {
        _mm512_loadu_si512(IQ3XXS_PLANES[p].as_ptr().add(64 * part) as *const __m512i)
    };
    let planes: [[__m512i; 4]; 4] = [
        [table(0, 0), table(0, 1), table(0, 2), table(0, 3)],
        [table(1, 0), table(1, 1), table(1, 2), table(1, 3)],
        [table(2, 0), table(2, 1), table(2, 2), table(2, 3)],
        [table(3, 0), table(3, 1), table(3, 2), table(3, 3)],
    ];
    let zero = _mm512_setzero_si512();
    let half = _mm256_set1_ps(0.5);
    // Sign halves in the order the unpacks below produce the values.
    let sign_order = _mm256_setr_epi16(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let mut acc = [_mm512_setzero_ps(); 4];
    for (blk, xb) in row.chunks_exact(98).zip(x.chunks_exact(256)) {
        let xp = xb.as_ptr();
        let idx = _mm512_loadu_si512(blk.as_ptr().add(2) as *const __m512i);
        let aux = _mm256_loadu_si256(blk.as_ptr().add(66) as *const __m256i);

        let signs = _mm256_permutexvar_epi16(sign_order, packed_signs(aux));
        let mut masks = [0u64; 4];
        _mm256_storeu_si256(masks.as_mut_ptr() as *mut __m256i, signs);

        // d * (0.5 + scale) * 0.5
        let mut scales = [0f32; 8];
        let scale = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<28>(aux)), half);
        let d = _mm256_set1_ps(f16_le(blk, 0) * 0.5);
        _mm256_storeu_ps(scales.as_mut_ptr(), _mm256_mul_ps(scale, d));

        let high = _mm512_movepi8_mask(idx);
        let lookup = |t: &[__m512i; 4]| {
            _mm512_mask_blend_epi8(
                high,
                _mm512_permutex2var_epi8(t[0], idx, t[1]),
                _mm512_permutex2var_epi8(t[2], idx, t[3]),
            )
        };
        let (b0, b1) = (lookup(&planes[0]), lookup(&planes[1]));
        let (b2, b3) = (lookup(&planes[2]), lookup(&planes[3]));
        let (lo01, hi01) = (_mm512_unpacklo_epi8(b0, b1), _mm512_unpackhi_epi8(b0, b1));
        let (lo23, hi23) = (_mm512_unpacklo_epi8(b2, b3), _mm512_unpackhi_epi8(b2, b3));
        // Lane `l` of `values[k]` holds values `64 l + 16 k ..` of the block.
        let values = [
            _mm512_unpacklo_epi16(lo01, lo23),
            _mm512_unpackhi_epi16(lo01, lo23),
            _mm512_unpacklo_epi16(hi01, hi23),
            _mm512_unpackhi_epi16(hi01, hi23),
        ];
        let signed = |k: usize| _mm512_mask_sub_epi8(values[k], masks[k], zero, values[k]);
        let values = [signed(0), signed(1), signed(2), signed(3)];
        macro_rules! lane {
            ($l:literal) => {{
                let widen = |v: __m512i| {
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<$l>(v)))
                };
                let at = |k: usize| _mm512_loadu_ps(xp.add(64 * $l + 16 * k));
                let first = _mm512_mul_ps(widen(values[0]), at(0));
                let first = _mm512_fmadd_ps(widen(values[1]), at(1), first);
                let second = _mm512_mul_ps(widen(values[2]), at(2));
                let second = _mm512_fmadd_ps(widen(values[3]), at(3), second);
                acc[$l] = _mm512_fmadd_ps(first, _mm512_set1_ps(scales[2 * $l]), acc[$l]);
                acc[$l] = _mm512_fmadd_ps(second, _mm512_set1_ps(scales[2 * $l + 1]), acc[$l]);
            }};
        }
        lane!(0);
        lane!(1);
        lane!(2);
        lane!(3);
    }
    sum4_512(acc[0], acc[1], acc[2], acc[3])
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_iq3_xxs_grid(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    for (blk, xb) in row.chunks_exact(98).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let aux = load_u32(qs.add(64 + 4 * ib));
            let scale = _mm512_set1_ps(d * (0.5 + (aux >> 28) as f32) * 0.5);
            let mut g = [0u64; 4];
            let mut sn = [0u16; 4];
            for l in 0..4usize {
                g[l] = IQ3XXS_GRID[*qs.add(8 * ib + 2 * l) as usize] as u64
                    | ((IQ3XXS_GRID[*qs.add(8 * ib + 2 * l + 1) as usize] as u64) << 32);
                sn[l] = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as u16;
            }
            let grids01 = _mm_set_epi64x(g[1] as i64, g[0] as i64);
            let grids23 = _mm_set_epi64x(g[3] as i64, g[2] as i64);
            let m01 = sn[0] | (sn[1] << 8);
            let m23 = sn[2] | (sn[3] << 8);
            let base = ib * 32;
            if ib & 1 == 0 {
                a0 = iq_grid_dot16(grids01, m01, scale, xp, base, a0);
                a1 = iq_grid_dot16(grids23, m23, scale, xp, base + 16, a1);
            } else {
                a2 = iq_grid_dot16(grids01, m01, scale, xp, base, a2);
                a3 = iq_grid_dot16(grids23, m23, scale, xp, base + 16, a3);
            }
        }
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_iq3_s(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    for (blk, xb) in row.chunks_exact(110).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let xp = xb.as_ptr();
        for g in 0..8usize {
            let sc = (scales[g / 2] >> (4 * (g % 2))) & 0xF;
            let scale = _mm512_set1_ps(d * (1 + 2 * sc as i32) as f32);
            let qhb = qh[g] as usize;
            let mut gr = [0u64; 4];
            let mut sn = [0u16; 4];
            for l in 0..4usize {
                let idx1 = *qs.add(8 * g + 2 * l) as usize | (((qhb >> (2 * l)) & 1) << 8);
                let idx2 = *qs.add(8 * g + 2 * l + 1) as usize | (((qhb >> (2 * l + 1)) & 1) << 8);
                gr[l] = IQ3S_GRID[idx1] as u64 | ((IQ3S_GRID[idx2] as u64) << 32);
                sn[l] = signs[4 * g + l] as u16;
            }
            let grids01 = _mm_set_epi64x(gr[1] as i64, gr[0] as i64);
            let grids23 = _mm_set_epi64x(gr[3] as i64, gr[2] as i64);
            let m01 = sn[0] | (sn[1] << 8);
            let m23 = sn[2] | (sn[3] << 8);
            let base = g * 32;
            if g & 1 == 0 {
                a0 = iq_grid_dot16(grids01, m01, scale, xp, base, a0);
                a1 = iq_grid_dot16(grids23, m23, scale, xp, base + 16, a1);
            } else {
                a2 = iq_grid_dot16(grids01, m01, scale, xp, base, a2);
                a3 = iq_grid_dot16(grids23, m23, scale, xp, base + 16, a3);
            }
        }
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_iq1_s(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    for (blk, xb) in row.chunks_exact(50).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let qh = blk.as_ptr().add(34);
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let qhw = load_u16(qh.add(2 * ib));
            let dl = _mm512_set1_ps(d * (2 * ((qhw >> 12) & 7) + 1) as f32);
            let delta = _mm512_set1_ps(if qhw & 0x8000 != 0 { -0.125 } else { 0.125 });
            let mut g = [0u64; 4];
            for l in 0..4usize {
                let idx = *qs.add(4 * ib + l) as usize | ((((qhw >> (3 * l)) & 7) as usize) << 8);
                g[l] = IQ1S_GRID[idx];
            }
            let grids01 = _mm_set_epi64x(g[1] as i64, g[0] as i64);
            let grids23 = _mm_set_epi64x(g[3] as i64, g[2] as i64);
            let base = ib * 32;
            if ib & 1 == 0 {
                a0 = iq1_grid_dot16(grids01, delta, dl, xp, base, a0);
                a1 = iq1_grid_dot16(grids23, delta, dl, xp, base + 16, a1);
            } else {
                a2 = iq1_grid_dot16(grids01, delta, dl, xp, base, a2);
                a3 = iq1_grid_dot16(grids23, delta, dl, xp, base + 16, a3);
            }
        }
    }
    sum4_512(a0, a1, a2, a3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dot_iq1_m(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = [_mm512_setzero_ps(); 4];
    let low = _mm_set1_epi8(0x0f);
    let scale_word = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let scale_shift = _mm512_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9);
    for (blk, xb) in row.chunks_exact(56).zip(x.chunks_exact(256)) {
        let xp = xb.as_ptr();
        // Index bits 0-7 are bytes; bits 8-10 and the shift bit are nibbles.
        let bytes = _mm256_loadu_si256(blk.as_ptr() as *const __m256i);
        let packed = _mm_loadu_si128(blk.as_ptr().add(32) as *const __m128i);
        let (even, odd) = (
            _mm_and_si128(packed, low),
            _mm_and_si128(_mm_srli_epi16::<4>(packed), low),
        );
        let nibbles = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(even, odd)),
            _mm_unpackhi_epi8(even, odd),
        );
        let mut idx = [0u16; 32];
        _mm512_storeu_si512(
            idx.as_mut_ptr() as *mut __m512i,
            _mm512_or_si512(
                _mm512_cvtepu8_epi16(bytes),
                _mm512_slli_epi16::<8>(_mm512_cvtepu8_epi16(nibbles)),
            ),
        );
        // Four 3-bit scales per word, and four bits each of the block's f16.
        let sc = load_u64(blk.as_ptr().add(48));
        let d = f16_to_f32(
            ((sc >> 12) & 0x000f) as u16
                | ((sc >> 24) & 0x00f0) as u16
                | ((sc >> 36) & 0x0f00) as u16
                | ((sc >> 48) & 0xf000) as u16,
        );
        let words = _mm_cvtepu16_epi32(_mm_cvtsi64_si128(sc as i64));
        let fields = _mm512_srlv_epi32(
            _mm512_permutexvar_epi32(scale_word, _mm512_castsi128_si512(words)),
            scale_shift,
        );
        let fields = _mm512_and_si512(fields, _mm512_set1_epi32(7));
        // d * (2 * scale + 1), in units of 1/8
        let mut scales = [0f32; 16];
        _mm512_storeu_ps(
            scales.as_mut_ptr(),
            _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(fields),
                _mm512_set1_ps(d * 0.25),
                _mm512_set1_ps(d * 0.125),
            ),
        );
        for h in 0..16usize {
            let weights = _mm_set_epi64x(
                IQ1M_VALUES[(idx[2 * h + 1] & 4095) as usize] as i64,
                IQ1M_VALUES[(idx[2 * h] & 4095) as usize] as i64,
            );
            acc[h & 3] = _mm512_fmadd_ps(
                dot16_i8(weights, xp.add(16 * h)),
                _mm512_set1_ps(scales[h]),
                acc[h & 3],
            );
        }
    }
    sum4_512(acc[0], acc[1], acc[2], acc[3])
}

// ---------------------------------------------------------------------------
// AVX-512 dequantize-row kernels (bit-identical to the scalar path; they use
// separate mul/sub operations rather than FMA to preserve rounding).
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dequant_q4_0(row: &[u8], out: &mut [f32]) {
    let mask0f = _mm_set1_epi8(0x0F);
    let eight = _mm512_set1_epi32(8);
    for (blk, ob) in row.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let dv = _mm512_set1_ps(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
        let raw = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
        let lo = _mm_and_si128(raw, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
        let q0 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(lo), eight);
        let q1 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(hi), eight);
        let dst = ob.as_mut_ptr();
        _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_cvtepi32_ps(q0), dv));
        _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(_mm512_cvtepi32_ps(q1), dv));
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dequant_q5_0(row: &[u8], out: &mut [f32]) {
    let mask0f = _mm_set1_epi8(0x0F);
    let sixteen = _mm512_set1_epi32(16);
    for (blk, ob) in row.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
        let dv = _mm512_set1_ps(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
        let qh = load_u32(blk.as_ptr().add(2));
        let raw = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
        let lo = _mm512_cvtepu8_epi32(_mm_and_si128(raw, mask0f));
        let hi = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f));
        let h0 = _mm512_maskz_mov_epi32((qh & 0xFFFF) as __mmask16, sixteen);
        let h1 = _mm512_maskz_mov_epi32((qh >> 16) as __mmask16, sixteen);
        let q0 = _mm512_sub_epi32(_mm512_or_si512(lo, h0), sixteen);
        let q1 = _mm512_sub_epi32(_mm512_or_si512(hi, h1), sixteen);
        let dst = ob.as_mut_ptr();
        _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_cvtepi32_ps(q0), dv));
        _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(_mm512_cvtepi32_ps(q1), dv));
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dequant_q8_0(row: &[u8], out: &mut [f32]) {
    for (blk, ob) in row.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let dv = _mm512_set1_ps(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
        let qs = blk.as_ptr().add(2);
        let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(qs as *const __m128i)));
        let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
            qs.add(16) as *const __m128i
        )));
        let dst = ob.as_mut_ptr();
        _mm512_storeu_ps(dst, _mm512_mul_ps(q0, dv));
        _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(q1, dv));
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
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
            let d1 = _mm512_set1_ps(d * sc);
            let m1 = _mm512_set1_ps(dmin * m);
            let qbase = qs.add(32 * (j / 2));
            let sub = dst.add(j * 32);
            for h in 0..2usize {
                let raw = _mm_loadu_si128(qbase.add(h * 16) as *const __m128i);
                let bytes = if j & 1 == 1 {
                    _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f)
                } else {
                    _mm_and_si128(raw, mask0f)
                };
                let qf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
                let val = _mm512_sub_ps(_mm512_mul_ps(qf, d1), m1);
                _mm512_storeu_ps(sub.add(h * 16), val);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn dequant_q6_k(row: &[u8], out: &mut [f32]) {
    let mask0f = _mm_set1_epi8(0x0F);
    let three = _mm512_set1_epi32(3);
    let thirtytwo = _mm512_set1_epi32(32);
    for (blk, ob) in row.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2usize {
            let ql = blk.as_ptr().add(half * 64);
            let qh = blk.as_ptr().add(128 + half * 32);
            let sc = blk.as_ptr().add(192 + half * 8);
            let dst = ob.as_mut_ptr().add(half * 128);
            for l0 in [0usize, 16] {
                let is = l0 / 16;
                let qh32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qh.add(l0) as *const __m128i));
                let raw1 = _mm_loadu_si128(ql.add(l0) as *const __m128i);
                let raw2 = _mm_loadu_si128(ql.add(32 + l0) as *const __m128i);
                let low1 = _mm512_cvtepu8_epi32(_mm_and_si128(raw1, mask0f));
                let low2 = _mm512_cvtepu8_epi32(_mm_and_si128(raw2, mask0f));
                let high1 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw1), mask0f));
                let high2 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw2), mask0f));

                let hi1 = _mm512_slli_epi32::<4>(_mm512_and_si512(qh32, three));
                let q1 = _mm512_sub_epi32(_mm512_or_si512(low1, hi1), thirtytwo);
                let s1 = *sc.add(is) as i8 as f32;
                _mm512_storeu_ps(
                    dst.add(l0),
                    _mm512_mul_ps(_mm512_cvtepi32_ps(q1), _mm512_set1_ps(d * s1)),
                );

                let hi2 =
                    _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<2>(qh32), three));
                let q2 = _mm512_sub_epi32(_mm512_or_si512(low2, hi2), thirtytwo);
                let s2 = *sc.add(is + 2) as i8 as f32;
                _mm512_storeu_ps(
                    dst.add(32 + l0),
                    _mm512_mul_ps(_mm512_cvtepi32_ps(q2), _mm512_set1_ps(d * s2)),
                );

                let hi3 =
                    _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<4>(qh32), three));
                let q3 = _mm512_sub_epi32(_mm512_or_si512(high1, hi3), thirtytwo);
                let s3 = *sc.add(is + 4) as i8 as f32;
                _mm512_storeu_ps(
                    dst.add(64 + l0),
                    _mm512_mul_ps(_mm512_cvtepi32_ps(q3), _mm512_set1_ps(d * s3)),
                );

                let hi4 =
                    _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<6>(qh32), three));
                let q4 = _mm512_sub_epi32(_mm512_or_si512(high2, hi4), thirtytwo);
                let s4 = *sc.add(is + 6) as i8 as f32;
                _mm512_storeu_ps(
                    dst.add(96 + l0),
                    _mm512_mul_ps(_mm512_cvtepi32_ps(q4), _mm512_set1_ps(d * s4)),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Blocks as 16-bit integers for `quant_batch`
// ---------------------------------------------------------------------------

/// Whether [`decode_i16`] knows `ty` on this CPU.
pub(crate) fn decodes_i16(ty: GgmlType) -> bool {
    match ty {
        GgmlType::Q3_K
        | GgmlType::Q4_K
        | GgmlType::IQ4_XS
        | GgmlType::IQ2_XXS
        | GgmlType::IQ2_XS
        | GgmlType::IQ1_M => true,
        GgmlType::IQ3_XXS => std::arch::is_x86_feature_detected!("avx512vbmi"),
        _ => false,
    }
}

/// Decode a block to integers in units of the returned scale, without the
/// offsets of Q4_K.
///
/// # Safety
/// The CPU must have the AVX-512 features of this module.
pub(crate) unsafe fn decode_i16(ty: GgmlType, block: &[u8], out: &mut [i16; 256]) -> Option<f32> {
    debug_assert_eq!(block.len(), ty.type_size());
    let dst = out.as_mut_ptr();
    decodes_i16(ty).then(|| match ty {
        GgmlType::Q3_K => i16_q3_k(block, dst),
        GgmlType::Q4_K => i16_q4_k(block, dst),
        GgmlType::IQ4_XS => i16_iq4_xs(block, dst),
        GgmlType::IQ2_XXS => i16_iq2_xxs(block, dst),
        GgmlType::IQ2_XS => i16_iq2_xs(block, dst),
        GgmlType::IQ1_M => i16_iq1_m(block, dst),
        _ => i16_iq3_xxs(block, dst),
    })
}

/// 32 signed bytes times `low` (first half) and `high`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn put32(values: __m256i, low: i16, high: i16, dst: *mut i16) {
    let scale = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_set1_epi16(low)),
        _mm256_set1_epi16(high),
    );
    let product = _mm512_mullo_epi16(_mm512_cvtepi8_epi16(values), scale);
    _mm512_storeu_si512(dst.cast(), product);
}

/// The 32 signed bytes `j` of a block, times the scales of their groups of 16.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn put_groups(values: __m256i, scales: __m256i, j: usize, dst: *mut i16) {
    const GROUPS: [[i16; 32]; 8] = {
        let mut groups = [[0; 32]; 8];
        let mut i = 0;
        while i < 256 {
            groups[i / 32][i % 32] = (i / 16) as i16;
            i += 1;
        }
        groups
    };
    let groups = _mm512_loadu_si512(GROUPS[j].as_ptr().cast());
    let scales = _mm512_permutexvar_epi16(groups, _mm512_castsi256_si512(scales));
    let product = _mm512_mullo_epi16(_mm512_cvtepi8_epi16(values), scales);
    _mm512_storeu_si512(dst.add(32 * j).cast(), product);
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn i16_q3_k(blk: &[u8], dst: *mut i16) -> f32 {
    // Four low bits of the 16 scales, then two high bits.
    let low = _mm_loadl_epi64(blk.as_ptr().add(96).cast());
    let low = _mm_unpacklo_epi64(low, _mm_srli_epi16::<4>(low));
    let high = _mm_set1_epi32(load_u32(blk.as_ptr().add(104)) as i32);
    let high = _mm_srlv_epi32(high, _mm_setr_epi32(0, 2, 4, 6));
    let scales = _mm_or_si128(
        _mm_and_si128(low, _mm_set1_epi8(0xF)),
        _mm_slli_epi16::<4>(_mm_and_si128(high, _mm_set1_epi8(3))),
    );
    let scales = _mm256_sub_epi16(_mm256_cvtepu8_epi16(scales), _mm256_set1_epi16(32));

    let pairs = _mm512_loadu_si512(blk.as_ptr().add(32).cast());
    let high = _mm256_loadu_si256(blk.as_ptr().cast());
    let high = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(high), _mm256_srli_epi16::<4>(high));
    for j in 0..4usize {
        let q = _mm512_srl_epi16(pairs, _mm_cvtsi32_si128(2 * j as i32));
        let q = _mm512_and_si512(q, _mm512_set1_epi8(3));
        // Four less where the high bit is not set.
        let clear = _mm512_testn_epi8_mask(high, _mm512_set1_epi8(1 << j));
        let q = _mm512_mask_sub_epi8(q, clear, q, _mm512_set1_epi8(4));
        put_groups(_mm512_castsi512_si256(q), scales, j, dst);
        put_groups(_mm512_extracti64x4_epi64::<1>(q), scales, j + 4, dst);
    }
    f16_le(blk, 108)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn i16_q4_k(blk: &[u8], dst: *mut i16) -> f32 {
    let (scales, _) = crate::quant_batch::scales_offsets_k4(&blk[4..16]);
    let scales = _mm_cvtsi64_si128(scales as i64);
    let scales = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(scales, scales));
    let low = _mm256_set1_epi8(0xF);
    for j in 0..4usize {
        let q = _mm256_loadu_si256(blk.as_ptr().add(16 + 32 * j).cast());
        put_groups(_mm256_and_si256(q, low), scales, 2 * j, dst);
        let q = _mm256_and_si256(_mm256_srli_epi16::<4>(q), low);
        put_groups(q, scales, 2 * j + 1, dst);
    }
    f16_le(blk, 0)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn i16_iq4_xs(blk: &[u8], dst: *mut i16) -> f32 {
    // Four low bits of the 8 scales, then two high bits.
    let low = _mm_cvtsi32_si128(load_u32(blk.as_ptr().add(4)) as i32);
    let low = _mm_unpacklo_epi8(low, _mm_srli_epi16::<4>(low));
    let low = _mm_cvtepu8_epi16(_mm_and_si128(low, _mm_set1_epi8(0xF)));
    let high = _mm_set1_epi16(load_u16(blk.as_ptr().add(2)) as i16);
    let high = _mm_srlv_epi16(high, _mm_setr_epi16(0, 2, 4, 6, 8, 10, 12, 14));
    let high = _mm_slli_epi16::<4>(_mm_and_si128(high, _mm_set1_epi16(3)));
    let scales = _mm_sub_epi16(_mm_or_si128(low, high), _mm_set1_epi16(32));
    let twice = _mm256_setr_epi16(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let scales = _mm256_permutexvar_epi16(twice, _mm256_castsi128_si256(scales));

    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast()));
    let shift = _mm256_setr_epi64x(0, 0, 0x0004_0004_0004_0004, 0x0004_0004_0004_0004);
    for j in 0..8usize {
        let q = _mm256_broadcastsi128_si256(_mm_loadu_si128(blk.as_ptr().add(8 + 16 * j).cast()));
        let q = _mm256_and_si256(_mm256_srlv_epi16(q, shift), _mm256_set1_epi8(0xF));
        put_groups(_mm256_shuffle_epi8(table, q), scales, j, dst);
    }
    f16_le(blk, 0)
}

/// Two pairs of 8-byte grid entries, negated where `signs` is set.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn signed_grid32(grid: &[u64], index: &[usize; 4], signs: u32) -> __m256i {
    let entry = |k: usize| grid[index[k]] as i64;
    let entries = _mm256_set_epi64x(entry(3), entry(2), entry(1), entry(0));
    _mm256_mask_sub_epi8(entries, signs, _mm256_setzero_si256(), entries)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn i16_iq2_xxs(blk: &[u8], dst: *mut i16) -> f32 {
    // Words alternate between four grid indices and their signs and scale.
    let split = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    let words = _mm512_loadu_si512(blk.as_ptr().add(2).cast());
    let words = _mm512_permutexvar_epi32(split, words);
    let aux = _mm512_extracti64x4_epi64::<1>(words);
    let mut index = [0u8; 32];
    _mm256_storeu_si256(index.as_mut_ptr().cast(), _mm512_castsi512_si256(words));
    let mut signs = [0u32; 8];
    _mm256_storeu_si256(signs.as_mut_ptr().cast(), packed_signs(aux));
    let mut scales = [0u32; 8];
    _mm256_storeu_si256(scales.as_mut_ptr().cast(), _mm256_srli_epi32::<28>(aux));
    for j in 0..8usize {
        let at = [
            index[4 * j] as usize,
            index[4 * j + 1] as usize,
            index[4 * j + 2] as usize,
            index[4 * j + 3] as usize,
        ];
        let scale = 2 * scales[j] as i16 + 1;
        put32(
            signed_grid32(&IQ2XXS_GRID, &at, signs[j]),
            scale,
            scale,
            dst.add(32 * j),
        );
    }
    f16_le(blk, 0) * 0.125
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn i16_iq2_xs(blk: &[u8], dst: *mut i16) -> f32 {
    // Nine bits of grid index and seven signs per 8-value group.
    let words = _mm512_loadu_si512(blk.as_ptr().add(2).cast());
    let mut index = [0u16; 32];
    _mm512_storeu_si512(
        index.as_mut_ptr().cast(),
        _mm512_and_si512(words, _mm512_set1_epi16(511)),
    );
    let mut signs = [0u32; 8];
    _mm256_storeu_si256(
        signs.as_mut_ptr().cast(),
        with_parity_sign(_mm512_cvtepi16_epi8(_mm512_srli_epi16::<9>(words))),
    );
    for j in 0..8usize {
        let at = [
            index[4 * j] as usize,
            index[4 * j + 1] as usize,
            index[4 * j + 2] as usize,
            index[4 * j + 3] as usize,
        ];
        let scale = i16::from(blk[66 + j]);
        put32(
            signed_grid32(&IQ2XS_GRID, &at, signs[j]),
            2 * (scale & 0xF) + 1,
            2 * (scale >> 4) + 1,
            dst.add(32 * j),
        );
    }
    f16_le(blk, 0) * 0.125
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn i16_iq1_m(blk: &[u8], dst: *mut i16) -> f32 {
    let scales = load_u64(blk.as_ptr().add(48));
    for j in 0..8usize {
        // Index bits 8-10 and the shift bit are nibbles.
        let extra = load_u16(blk.as_ptr().add(32 + 2 * j)) as usize;
        let value = |k: usize| {
            let index = blk[4 * j + k] as usize | (extra >> (4 * k) & 0xF) << 8;
            IQ1M_VALUES[index] as i64
        };
        let values = _mm256_set_epi64x(value(3), value(2), value(1), value(0));
        let scale = (scales >> (16 * (j / 2) + 6 * (j % 2))) as i16;
        put32(
            values,
            2 * (scale & 7) + 1,
            2 * (scale >> 3 & 7) + 1,
            dst.add(32 * j),
        );
    }
    let bits = (scales >> 12 & 0x000f)
        | (scales >> 24 & 0x00f0)
        | (scales >> 36 & 0x0f00)
        | (scales >> 48 & 0xf000);
    f16_to_f32(bits as u16) * 0.125
}

/// See [`dot_iq3_xxs_vbmi`].
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx2,fma")]
unsafe fn i16_iq3_xxs(blk: &[u8], dst: *mut i16) -> f32 {
    let table = |p: usize, part: usize| {
        _mm512_loadu_si512(IQ3XXS_PLANES[p].as_ptr().add(64 * part) as *const __m512i)
    };
    let planes: [[__m512i; 4]; 4] = [
        [table(0, 0), table(0, 1), table(0, 2), table(0, 3)],
        [table(1, 0), table(1, 1), table(1, 2), table(1, 3)],
        [table(2, 0), table(2, 1), table(2, 2), table(2, 3)],
        [table(3, 0), table(3, 1), table(3, 2), table(3, 3)],
    ];
    let zero = _mm512_setzero_si512();
    // Sign halves in the order the unpacks below produce the values.
    let sign_order = _mm256_setr_epi16(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let idx = _mm512_loadu_si512(blk.as_ptr().add(2) as *const __m512i);
    let aux = _mm256_loadu_si256(blk.as_ptr().add(66) as *const __m256i);
    let signs = _mm256_permutexvar_epi16(sign_order, packed_signs(aux));
    let mut masks = [0u64; 4];
    _mm256_storeu_si256(masks.as_mut_ptr() as *mut __m256i, signs);
    let mut scales = [0u32; 8];
    _mm256_storeu_si256(scales.as_mut_ptr().cast(), _mm256_srli_epi32::<28>(aux));
    let high = _mm512_movepi8_mask(idx);
    let lookup = |t: &[__m512i; 4]| {
        _mm512_mask_blend_epi8(
            high,
            _mm512_permutex2var_epi8(t[0], idx, t[1]),
            _mm512_permutex2var_epi8(t[2], idx, t[3]),
        )
    };
    let (b0, b1) = (lookup(&planes[0]), lookup(&planes[1]));
    let (b2, b3) = (lookup(&planes[2]), lookup(&planes[3]));
    let (lo01, hi01) = (_mm512_unpacklo_epi8(b0, b1), _mm512_unpackhi_epi8(b0, b1));
    let (lo23, hi23) = (_mm512_unpacklo_epi8(b2, b3), _mm512_unpackhi_epi8(b2, b3));
    // Lane `l` of `values[k]` holds values `64 l + 16 k ..` of the block.
    let values = [
        _mm512_unpacklo_epi16(lo01, lo23),
        _mm512_unpackhi_epi16(lo01, lo23),
        _mm512_unpacklo_epi16(hi01, hi23),
        _mm512_unpackhi_epi16(hi01, hi23),
    ];
    let signed = |k: usize| _mm512_mask_sub_epi8(values[k], masks[k], zero, values[k]);
    let values = [signed(0), signed(1), signed(2), signed(3)];
    // Two rows of 128 values each from the lanes of the four registers.
    let pairs = [
        _mm512_shuffle_i64x2::<0b10_00_10_00>(values[0], values[1]),
        _mm512_shuffle_i64x2::<0b10_00_10_00>(values[2], values[3]),
        _mm512_shuffle_i64x2::<0b11_01_11_01>(values[0], values[1]),
        _mm512_shuffle_i64x2::<0b11_01_11_01>(values[2], values[3]),
    ];
    let order = _mm512_setr_epi64(0, 1, 4, 5, 2, 3, 6, 7);
    for (p, &pair) in pairs.iter().enumerate() {
        // Lanes `l` and `l + 2` of a pair of registers.
        let pair = _mm512_permutexvar_epi64(order, pair);
        let at = 2 * (p / 2) + p % 2;
        let scale = |j: usize| 2 * scales[j] as i16 + 1;
        let low = _mm512_castsi512_si256(pair);
        let high = _mm512_extracti64x4_epi64::<1>(pair);
        put32(low, scale(at), scale(at), dst.add(32 * at));
        put32(high, scale(at + 4), scale(at + 4), dst.add(32 * (at + 4)));
    }
    f16_le(blk, 0) * 0.25
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dispatcher only reaches one of the two IQ3_XXS kernels on a given
    /// CPU, so compare both with the scalar decoder here.
    #[test]
    fn iq3_xxs_kernels_match_scalar_on_random_blocks() {
        if !std::arch::is_x86_feature_detected!("avx512bw")
            || !std::arch::is_x86_feature_detected!("avx512dq")
            || !std::arch::is_x86_feature_detected!("avx512vl")
        {
            eprintln!("skipping iq3_xxs_kernels_match_scalar_on_random_blocks: no AVX-512");
            return;
        }
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        const BLOCKS: usize = 5;
        for _ in 0..50 {
            // Every index, scale and sign pattern is valid; only the f16 scale
            // has to be finite.
            let mut row: Vec<u8> = (0..BLOCKS * 98).map(|_| (next() >> 32) as u8).collect();
            for block in row.chunks_exact_mut(98) {
                let scale = 0x1800u16 | (next() as u16 & 0x83ff);
                block[..2].copy_from_slice(&scale.to_le_bytes());
            }
            let x: Vec<f32> = (0..BLOCKS * 256)
                .map(|_| (next() >> 40) as f32 / (1 << 23) as f32 - 1.0)
                .collect();
            let mut weights = vec![0f32; x.len()];
            crate::quant::dequantize_row(GgmlType::IQ3_XXS, &row, &mut weights).unwrap();
            let want: f64 = weights
                .iter()
                .zip(&x)
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            let size: f64 = weights
                .iter()
                .zip(&x)
                .map(|(&w, &x)| f64::from(w * x).abs())
                .sum();
            let check = |name: &str, got: f32| {
                assert!(
                    (f64::from(got) - want).abs() <= 1e-6 * size,
                    "{name}: {got} vs {want}"
                );
            };
            check("grid", unsafe { dot_iq3_xxs_grid(&row, &x) });
            if std::arch::is_x86_feature_detected!("avx512vbmi") {
                check("vbmi", unsafe { dot_iq3_xxs_vbmi(&row, &x) });
            }
        }
    }
}
