//! x86_64 AVX-512 and AVX2+FMA dot-product kernels for the supported ggml types.
//!
//! The active backend is selected once at runtime (CPU feature detection plus
//! an optional `LOKI_SIMD=avx512|avx2|scalar` override). AVX-512 kernels live
//! in [`crate::quant_simd_avx512`]; the AVX2+FMA kernels remain the fallback.
//! All functions assume the caller validated row/x sizes (see `dot_row`).
//! Results are validated against the scalar dequantize+dot path in unit tests.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::quant::{e8m0_half, f16_to_f32, ue4m3_to_fp32, GgmlType, SimdBackend, KVALUES_IQ4NL};
use crate::quant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_FP4,
};

/// Resolved dispatch mode: auto-selected AVX-512 uses AVX2 for a few measured-slower types,
/// while `LOKI_SIMD=avx512` forces AVX-512 for all 34 types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimdMode {
    Scalar,
    Avx2,
    Avx512Auto,
    Avx512Forced,
}

impl SimdMode {
    fn code(self) -> u8 {
        match self {
            SimdMode::Scalar => 1,
            SimdMode::Avx2 => 2,
            SimdMode::Avx512Auto => 3,
            SimdMode::Avx512Forced => 4,
        }
    }

    fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(SimdMode::Scalar),
            2 => Some(SimdMode::Avx2),
            3 => Some(SimdMode::Avx512Auto),
            4 => Some(SimdMode::Avx512Forced),
            _ => None,
        }
    }

    fn backend(self) -> SimdBackend {
        match self {
            SimdMode::Scalar => SimdBackend::Scalar,
            SimdMode::Avx2 => SimdBackend::Avx2,
            SimdMode::Avx512Auto | SimdMode::Avx512Forced => SimdBackend::Avx512,
        }
    }
}

/// Resolved mode code: 0 = not yet resolved, then `SimdMode::code()` values.
/// `Relaxed` is sufficient: every value is a valid immutable mode once written,
/// and resolution is idempotent.
static SIMD_STATE: AtomicU8 = AtomicU8::new(0);

/// Minimum AVX-512 feature set required by the AVX-512 kernels:
/// `avx512f` (512-bit FP/int/FMA/conversions), `avx512bw` (byte/word ops,
/// 512-bit `vpshufb`), `avx512dq` (256-bit lane extract/insert for horizontal
/// sums), `avx512vl` (EVEX 128/256-bit encodings) plus `avx2+fma` for shared
/// 256-bit helpers and `f16c`-free `v_cvtph2ps`.
fn avx2_caps() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

fn avx512_caps() -> bool {
    avx2_caps()
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

#[cfg(test)]
fn backend_cpu_supported(backend: SimdBackend) -> bool {
    match backend {
        SimdBackend::Scalar => true,
        SimdBackend::Neon => false,
        SimdBackend::Avx2 => avx2_caps(),
        SimdBackend::Avx512 => avx512_caps(),
    }
}

/// Whether automatic AVX-512 dispatch should use the AVX2+FMA kernel for `ty`.
///
/// These types measured equal or slightly slower on AVX-512 on Zen 4
/// (double-pumped 512-bit execution and LUT/mask overhead): NVFP4 plus four
/// element-wise formats. IQ3_XXS joins them only on CPUs without VBMI, which
/// its fast kernel needs. Forced `LOKI_SIMD=avx512`
/// bypasses this list and uses AVX-512 for all 34 types.
fn auto_avx512_uses_avx2(ty: GgmlType) -> bool {
    match ty {
        GgmlType::NVFP4 | GgmlType::BF16 | GgmlType::I16 | GgmlType::I32 => true,
        GgmlType::IQ3_XXS => !std::arch::is_x86_feature_detected!("avx512vbmi"),
        // AVX2 F16 needs F16C; if it is absent stay on AVX-512 (`vcvtph2ps`).
        GgmlType::F16 => std::arch::is_x86_feature_detected!("f16c"),
        _ => false,
    }
}

/// Concrete backend preferred for `ty` under a resolved mode.
fn preferred_backend_for(mode: SimdMode, ty: GgmlType) -> SimdBackend {
    match mode {
        SimdMode::Scalar => SimdBackend::Scalar,
        SimdMode::Avx2 => SimdBackend::Avx2,
        SimdMode::Avx512Auto => {
            if auto_avx512_uses_avx2(ty) && avx2_type_supported(ty) {
                SimdBackend::Avx2
            } else {
                SimdBackend::Avx512
            }
        }
        SimdMode::Avx512Forced => SimdBackend::Avx512,
    }
}

/// Select the dispatch mode from the optional `LOKI_SIMD` override and CPU support.
///
/// Supported override values (case-insensitive, surrounding whitespace
/// ignored): `scalar` (also `none`/`off`/`0`), `avx2` (also `avx2+fma`), and
/// `avx512` (also `avx-512`/`avx512f`). Unset, invalid, or unsupported
/// requests fall back to auto-selection: AVX-512 when available, else
/// AVX2+FMA, else scalar. Overrides can only select a backend the CPU supports.
/// Auto-selected AVX-512 differs from forced `avx512`: auto uses AVX2 for a
/// small list of measured-slower types (see [`preferred_backend_for`]).
fn select_mode(requested: Option<&str>, avx2: bool, avx512: bool) -> SimdMode {
    let auto = if avx512 {
        SimdMode::Avx512Auto
    } else if avx2 {
        SimdMode::Avx2
    } else {
        SimdMode::Scalar
    };
    let Some(raw) = requested else {
        return auto;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "scalar" | "none" | "off" | "0" => SimdMode::Scalar,
        "avx2" | "avx2+fma" => {
            if avx2 {
                SimdMode::Avx2
            } else {
                auto
            }
        }
        "avx512" | "avx-512" | "avx512f" => {
            if avx512 {
                SimdMode::Avx512Forced
            } else {
                auto
            }
        }
        _ => auto,
    }
}

fn resolve_mode() -> SimdMode {
    let avx2 = avx2_caps();
    let avx512 = avx512_caps();
    let requested = std::env::var("LOKI_SIMD").ok();
    let mode = select_mode(requested.as_deref(), avx2, avx512);
    SIMD_STATE.store(mode.code(), Ordering::Relaxed);
    mode
}

/// The resolved dispatch mode (parsed once per process).
fn active_mode() -> SimdMode {
    match SimdMode::from_code(SIMD_STATE.load(Ordering::Relaxed)) {
        Some(mode) => mode,
        None => resolve_mode(),
    }
}

/// The resolved CPU SIMD backend (parsed once per process).
pub(crate) fn active_backend() -> SimdBackend {
    active_mode().backend()
}

/// Concrete backend selected for `ty` under the active mode (or `Scalar` when
/// no SIMD kernel applies).
pub(crate) fn active_backend_for(ty: GgmlType) -> SimdBackend {
    let backend = preferred_backend_for(active_mode(), ty);
    if type_supported_for_resolved_backend(backend, ty) {
        backend
    } else {
        SimdBackend::Scalar
    }
}

/// Whether `ty` has an AVX2+FMA kernel in the legacy kernel set.
fn avx2_type_supported(ty: GgmlType) -> bool {
    match ty {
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
        | GgmlType::PTQ1_0 => true,
        // F16 needs F16C in addition to AVX2+FMA.
        GgmlType::F16 => std::arch::is_x86_feature_detected!("f16c"),
        _ => false,
    }
}

fn type_supported_for_resolved_backend(backend: SimdBackend, ty: GgmlType) -> bool {
    match backend {
        SimdBackend::Scalar | SimdBackend::Neon => false,
        SimdBackend::Avx2 => avx2_type_supported(ty),
        SimdBackend::Avx512 => crate::quant_simd_avx512::supports(ty),
    }
}

#[cfg(test)]
fn dot_supported_for(backend: SimdBackend, ty: GgmlType) -> bool {
    match backend {
        SimdBackend::Scalar | SimdBackend::Neon => false,
        SimdBackend::Avx2 => backend_cpu_supported(SimdBackend::Avx2) && avx2_type_supported(ty),
        SimdBackend::Avx512 => {
            backend_cpu_supported(SimdBackend::Avx512) && crate::quant_simd_avx512::supports(ty)
        }
    }
}

/// Whether `ty` has a runtime kernel for the active mode/type dispatch that
/// [`try_dot`] would use.
pub(crate) fn dot_simd_supported(ty: GgmlType) -> bool {
    active_backend_for(ty) != SimdBackend::Scalar
}

/// Dot product using an explicit backend (tests compare every backend).
#[cfg(test)]
pub(crate) fn try_dot_at(backend: SimdBackend, ty: GgmlType, row: &[u8], x: &[f32]) -> Option<f32> {
    if !dot_supported_for(backend, ty) {
        return None;
    }
    unsafe { dispatch_dot(backend, ty, row, x) }
}

unsafe fn dispatch_dot(backend: SimdBackend, ty: GgmlType, row: &[u8], x: &[f32]) -> Option<f32> {
    debug_assert_eq!(x.len() % ty.block_size(), 0);
    debug_assert_eq!(row.len(), x.len() / ty.block_size() * ty.type_size());
    match backend {
        SimdBackend::Scalar | SimdBackend::Neon => None,
        SimdBackend::Avx512 => crate::quant_simd_avx512::try_dot(ty, row, x),
        SimdBackend::Avx2 => try_dot_avx2(ty, row, x),
    }
}

/// Dot product using the runtime-selected mode and per-type backend (AVX-512,
/// AVX2+FMA, or `None` for the scalar fallback).
pub(crate) fn try_dot(ty: GgmlType, row: &[u8], x: &[f32]) -> Option<f32> {
    let backend = active_backend_for(ty);
    if backend == SimdBackend::Scalar {
        return None;
    }
    unsafe { dispatch_dot(backend, ty, row, x) }
}

unsafe fn try_dot_avx2(ty: GgmlType, row: &[u8], x: &[f32]) -> Option<f32> {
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
        GgmlType::F16 => {
            // The legacy AVX2 kernel for F16 uses VCVTPH2PS (F16C).
            if !std::arch::is_x86_feature_detected!("f16c") {
                return None;
            }
            dot_f16(row, x)
        }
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

#[cfg(test)]
fn dequant_type_supported(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q6_K
    )
}

#[cfg(test)]
fn dequant_supported_for(backend: SimdBackend, ty: GgmlType) -> bool {
    match backend {
        SimdBackend::Scalar | SimdBackend::Neon => false,
        SimdBackend::Avx2 => backend_cpu_supported(SimdBackend::Avx2) && dequant_type_supported(ty),
        SimdBackend::Avx512 => {
            backend_cpu_supported(SimdBackend::Avx512)
                && crate::quant_simd_avx512::supports_dequant(ty)
        }
    }
}

/// Dequantize a full row using the active backend's wideners when available
/// and `ty` has a kernel. Returns `false` when the caller should use the
/// scalar path.
pub(crate) fn try_dequantize_row(ty: GgmlType, row: &[u8], out: &mut [f32]) -> bool {
    dispatch_dequant(active_backend(), ty, row, out)
}

#[cfg(test)]
fn try_dequantize_row_at(backend: SimdBackend, ty: GgmlType, row: &[u8], out: &mut [f32]) -> bool {
    if !dequant_supported_for(backend, ty) {
        return false;
    }
    dispatch_dequant(backend, ty, row, out)
}

fn dispatch_dequant(backend: SimdBackend, ty: GgmlType, row: &[u8], out: &mut [f32]) -> bool {
    let bs = ty.block_size();
    let ts = ty.type_size();
    if bs == 0 || ts == 0 || out.len() % bs != 0 || row.len() != out.len() / bs * ts {
        return false;
    }
    unsafe {
        match backend {
            SimdBackend::Scalar | SimdBackend::Neon => return false,
            SimdBackend::Avx512 => return crate::quant_simd_avx512::dequantize_row(ty, row, out),
            SimdBackend::Avx2 => match ty {
                GgmlType::Q4_0 => dequant_q4_0(row, out),
                GgmlType::Q5_0 => dequant_q5_0(row, out),
                GgmlType::Q8_0 => dequant_q8_0(row, out),
                GgmlType::Q4_K => dequant_q4_k(row, out),
                GgmlType::Q6_K => dequant_q6_k(row, out),
                _ => return false,
            },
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
pub(crate) unsafe fn hsum256(v: __m256) -> f32 {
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
pub(crate) unsafe fn widen_u8_8(v: u64) -> __m256i {
    _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(v as i64))
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn widen_i8_8(v: u64) -> __m256i {
    _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(v as i64))
}

#[inline(always)]
pub(crate) unsafe fn load_u64(p: *const u8) -> u64 {
    (p as *const u64).read_unaligned()
}

#[inline(always)]
pub(crate) unsafe fn load_u32(p: *const u8) -> u32 {
    (p as *const u32).read_unaligned()
}

#[inline(always)]
pub(crate) unsafe fn load_u16(p: *const u8) -> u16 {
    (p as *const u16).read_unaligned()
}

#[inline(always)]
pub(crate) fn f16_le(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dvec = _mm256_set1_ps(d);
        let q = blk.as_ptr().add(2);
        let xp = xb.as_ptr();
        let q0 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q)));
        let x0 = _mm256_loadu_ps(xp);
        a0 = _mm256_fmadd_ps(_mm256_mul_ps(q0, dvec), x0, a0);
        let q1 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(8))));
        let x1 = _mm256_loadu_ps(xp.add(8));
        a1 = _mm256_fmadd_ps(_mm256_mul_ps(q1, dvec), x1, a1);
        let q2 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(16))));
        let x2 = _mm256_loadu_ps(xp.add(16));
        a2 = _mm256_fmadd_ps(_mm256_mul_ps(q2, dvec), x2, a2);
        let q3 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(24))));
        let x3 = _mm256_loadu_ps(xp.add(24));
        a3 = _mm256_fmadd_ps(_mm256_mul_ps(q3, dvec), x3, a3);
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_1(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(36).zip(x.chunks_exact(32)) {
        let dvec = _mm256_set1_ps(f16_le(blk, 0));
        let q = blk.as_ptr().add(4);
        let xp = xb.as_ptr();
        let q0 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q)));
        a0 = _mm256_fmadd_ps(_mm256_mul_ps(q0, dvec), _mm256_loadu_ps(xp), a0);
        let q1 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(8))));
        a1 = _mm256_fmadd_ps(_mm256_mul_ps(q1, dvec), _mm256_loadu_ps(xp.add(8)), a1);
        let q2 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(16))));
        a2 = _mm256_fmadd_ps(_mm256_mul_ps(q2, dvec), _mm256_loadu_ps(xp.add(16)), a2);
        let q3 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(24))));
        a3 = _mm256_fmadd_ps(_mm256_mul_ps(q3, dvec), _mm256_loadu_ps(xp.add(24)), a3);
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_1(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    for (blk, xb) in row.chunks_exact(20).zip(x.chunks_exact(32)) {
        let dvec = _mm256_set1_ps(f16_le(blk, 0));
        let mvec = _mm256_set1_ps(f16_le(blk, 2));
        let qs = _mm_loadu_si128(blk.as_ptr().add(4) as *const __m128i);
        let lo = _mm_and_si128(qs, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask0f);
        let xp = xb.as_ptr();
        macro_rules! chunk {
            ($nib:expr, $xoff:expr, $acc:ident) => {{
                let qf = _mm256_cvtepi32_ps(widen_u8_8($nib));
                let val = _mm256_fmadd_ps(qf, dvec, mvec);
                let xv = _mm256_loadu_ps(xp.add($xoff));
                $acc = _mm256_fmadd_ps(val, xv, $acc);
            }};
        }
        chunk!(_mm_cvtsi128_si64(lo) as u64, 0usize, a0);
        chunk!(_mm_cvtsi128_si64(_mm_srli_si128::<8>(lo)) as u64, 8, a1);
        chunk!(_mm_cvtsi128_si64(hi) as u64, 16, a2);
        chunk!(_mm_cvtsi128_si64(_mm_srli_si128::<8>(hi)) as u64, 24, a3);
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q5_1(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    for (blk, xb) in row.chunks_exact(24).zip(x.chunks_exact(32)) {
        let dvec = _mm256_set1_ps(f16_le(blk, 0));
        let mvec = _mm256_set1_ps(f16_le(blk, 2));
        let qs = _mm_loadu_si128(blk.as_ptr().add(8) as *const __m128i);
        let lo = _mm_and_si128(qs, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask0f);
        let xp = xb.as_ptr();
        let qhp = blk.as_ptr().add(4);
        macro_rules! chunk {
            ($nib:expr, $hb_off:expr, $xoff:expr, $acc:ident) => {{
                let qu = widen_u8_8($nib);
                let hb = *qhp.add($hb_off) as usize;
                let bits = _mm256_loadu_si256(Q5_HI_TABLE.as_ptr().add(hb) as *const __m256i);
                let qf = _mm256_cvtepi32_ps(_mm256_or_si256(qu, bits));
                let val = _mm256_fmadd_ps(qf, dvec, mvec);
                let xv = _mm256_loadu_ps(xp.add($xoff));
                $acc = _mm256_fmadd_ps(val, xv, $acc);
            }};
        }
        chunk!(_mm_cvtsi128_si64(lo) as u64, 0usize, 0usize, a0);
        chunk!(_mm_cvtsi128_si64(_mm_srli_si128::<8>(lo)) as u64, 1, 8, a1);
        chunk!(_mm_cvtsi128_si64(hi) as u64, 2, 16, a2);
        chunk!(_mm_cvtsi128_si64(_mm_srli_si128::<8>(hi)) as u64, 3, 24, a3);
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_0(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let eight = _mm256_set1_epi32(8);
    for (blk, xb) in row.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dvec = _mm256_set1_ps(d);
        let qs = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
        let lo = _mm_and_si128(qs, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask0f);
        let xp = xb.as_ptr();
        macro_rules! chunk {
            ($nib:expr, $xoff:expr, $acc:ident) => {{
                let q = _mm256_sub_epi32(widen_u8_8($nib), eight);
                let qf = _mm256_cvtepi32_ps(q);
                let xv = _mm256_loadu_ps(xp.add($xoff));
                $acc = _mm256_fmadd_ps(_mm256_mul_ps(qf, dvec), xv, $acc);
            }};
        }
        chunk!(_mm_cvtsi128_si64(lo) as u64, 0usize, a0);
        chunk!(_mm_cvtsi128_si64(_mm_srli_si128::<8>(lo)) as u64, 8, a1);
        chunk!(_mm_cvtsi128_si64(hi) as u64, 16, a2);
        chunk!(_mm_cvtsi128_si64(_mm_srli_si128::<8>(hi)) as u64, 24, a3);
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

const fn make_q5_hi_table() -> [[i32; 8]; 256] {
    let mut table = [[0i32; 8]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut lane = 0usize;
        while lane < 8 {
            if (byte >> lane) & 1 != 0 {
                table[byte][lane] = 16;
            }
            lane += 1;
        }
        byte += 1;
    }
    table
}

/// Maps a Q5_0 high-bit byte to eight 0/16 lane masks.
static Q5_HI_TABLE: [[i32; 8]; 256] = make_q5_hi_table();

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q5_0(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let sixteen = _mm256_set1_epi32(16);
    for (blk, xb) in row.chunks_exact(22).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dvec = _mm256_set1_ps(d);
        let qs = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
        let lo = _mm_and_si128(qs, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), mask0f);
        let xp = xb.as_ptr();
        let qhp = blk.as_ptr().add(2);
        macro_rules! chunk {
            ($nib:expr, $hb_off:expr, $xoff:expr, $acc:ident) => {{
                let qu = widen_u8_8($nib);
                let hb = *qhp.add($hb_off) as usize;
                let bits = _mm256_loadu_si256(Q5_HI_TABLE.as_ptr().add(hb) as *const __m256i);
                let q = _mm256_sub_epi32(_mm256_or_si256(qu, bits), sixteen);
                let qf = _mm256_cvtepi32_ps(q);
                let xv = _mm256_loadu_ps(xp.add($xoff));
                $acc = _mm256_fmadd_ps(_mm256_mul_ps(qf, dvec), xv, $acc);
            }};
        }
        chunk!(_mm_cvtsi128_si64(lo) as u64, 0usize, 0usize, a0);
        chunk!(_mm_cvtsi128_si64(_mm_srli_si128::<8>(lo)) as u64, 1, 8, a1);
        chunk!(_mm_cvtsi128_si64(hi) as u64, 2, 16, a2);
        chunk!(_mm_cvtsi128_si64(_mm_srli_si128::<8>(hi)) as u64, 3, 24, a3);
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[inline(always)]
pub(crate) fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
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

/// Unpack Q3_K's 16 signed 6-bit scales (stored as 12 bytes) into
/// `(scale - 32)` floats in sub-block order, matching `quant.rs`.
#[inline(always)]
pub(crate) fn q3_k_scale_deltas(blk: &[u8]) -> [f32; 16] {
    let raw = &blk[96..108];
    let mut aux = [0u32; 4];
    for k in 0..3 {
        aux[k] = u32::from_le_bytes([raw[4 * k], raw[4 * k + 1], raw[4 * k + 2], raw[4 * k + 3]]);
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4);
    aux[0] = (aux[0] & 0x0f0f_0f0f) | ((tmp & 0x0303_0303) << 4);
    aux[1] = (aux[1] & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4);
    let mut out = [0f32; 16];
    for (k, word) in aux.iter().enumerate() {
        for b in 0..4 {
            let s = ((*word >> (8 * b)) & 0xFF) as u8 as i8 as i32;
            out[k * 4 + b] = (s - 32) as f32;
        }
    }
    out
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q5_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let sixteen_b = _mm_set1_epi8(16);
    for (blk, xb) in row.chunks_exact(176).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let dmin = f16_le(blk, 2);
        let scales = &blk[4..16];
        let qh = blk.as_ptr().add(16);
        let qs = blk.as_ptr().add(48);
        let xp = xb.as_ptr();
        for j in 0..8 {
            let (sc, m) = scale_min_k4(j, scales);
            let d1 = _mm256_set1_ps(d * sc);
            let m1 = _mm256_set1_ps(dmin * m);
            let qbase = qs.add(32 * (j / 2));
            let xbase = xp.add(j * 32);
            let hmask = _mm_set1_epi8((1u8 << j) as i8);
            macro_rules! chunk {
                ($c:expr, $acc:ident) => {{
                    let raw = _mm_cvtsi64_si128(load_u64(qbase.add($c * 8)) as i64);
                    let nib = if j & 1 == 0 {
                        _mm_and_si128(raw, mask0f)
                    } else {
                        _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f)
                    };
                    let hb = _mm_cvtsi64_si128(load_u64(qh.add($c * 8)) as i64);
                    let hi =
                        _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hb, hmask), hmask), sixteen_b);
                    let packed = _mm_or_si128(nib, hi);
                    let qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(packed));
                    let val = _mm256_fmsub_ps(qf, d1, m1);
                    let xv = _mm256_loadu_ps(xbase.add($c * 8));
                    $acc = _mm256_fmadd_ps(val, xv, $acc);
                }};
            }
            chunk!(0, a0);
            chunk!(1, a1);
            chunk!(2, a2);
            chunk!(3, a3);
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q2_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask03 = _mm_set1_epi8(0x03);
    for (blk, xb) in row.chunks_exact(84).zip(x.chunks_exact(256)) {
        let scales = &blk[0..16];
        let qs = blk.as_ptr().add(16);
        let d = f16_le(blk, 80);
        let dmin = f16_le(blk, 82);
        let xp = xb.as_ptr();
        let mut is = 0usize;
        macro_rules! subblock {
            ($qv:expr, $sc:expr, $off:expr, $acc0:ident, $acc1:ident) => {{
                let scb: u8 = $sc;
                let dl = _mm256_set1_ps(d * (scb & 0x0F) as f32);
                let ml = _mm256_set1_ps(dmin * (scb >> 4) as f32);
                let qv: __m128i = $qv;
                let qf0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qv));
                let val0 = _mm256_fmsub_ps(qf0, dl, ml);
                let x0 = _mm256_loadu_ps(xp.add($off));
                $acc0 = _mm256_fmadd_ps(val0, x0, $acc0);
                let qf1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(qv)));
                let val1 = _mm256_fmsub_ps(qf1, dl, ml);
                let x1 = _mm256_loadu_ps(xp.add($off + 8));
                $acc1 = _mm256_fmadd_ps(val1, x1, $acc1);
            }};
        }
        for n in 0..2 {
            let qbase = qs.add(n * 32);
            let qlow = _mm_loadu_si128(qbase as *const __m128i);
            let qhigh = _mm_loadu_si128(qbase.add(16) as *const __m128i);
            for j in 0..4 {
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
                let y = n * 128 + j * 32;
                subblock!(lo, scales[is], y, a0, a1);
                is += 1;
                subblock!(hi, scales[is], y + 16, a2, a3);
                is += 1;
            }
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q3_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask03 = _mm_set1_epi8(0x03);
    let four_b = _mm_set1_epi8(4);
    for (blk, xb) in row.chunks_exact(110).zip(x.chunks_exact(256)) {
        let hm = blk.as_ptr();
        let qs = blk.as_ptr().add(32);
        let d_all = f16_le(blk, 108);
        let scale_deltas = q3_k_scale_deltas(blk);
        let hm_lo = _mm_loadu_si128(hm as *const __m128i);
        let hm_hi = _mm_loadu_si128(hm.add(16) as *const __m128i);
        let xp = xb.as_ptr();
        let mut is = 0usize;
        macro_rules! half {
            ($q2:expr, $hm:expr, $bitvec:expr, $delta:expr, $off:expr, $acc0:ident, $acc1:ident) => {{
                let qv: __m128i = $q2;
                let hb =
                    _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128($hm, $bitvec), $bitvec), four_b);
                let signed = _mm_sub_epi8(qv, hb);
                let dl = _mm256_set1_ps(d_all * $delta);
                let qf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(signed));
                let val0 = _mm256_mul_ps(qf0, dl);
                let x0 = _mm256_loadu_ps(xp.add($off));
                $acc0 = _mm256_fmadd_ps(val0, x0, $acc0);
                let signed_hi = _mm_srli_si128::<8>(signed);
                let qf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(signed_hi));
                let val1 = _mm256_mul_ps(qf1, dl);
                let x1 = _mm256_loadu_ps(xp.add($off + 8));
                $acc1 = _mm256_fmadd_ps(val1, x1, $acc1);
            }};
        }
        for n in 0..2 {
            let qbase = qs.add(n * 32);
            let qlow = _mm_loadu_si128(qbase as *const __m128i);
            let qhigh = _mm_loadu_si128(qbase.add(16) as *const __m128i);
            for j in 0..4 {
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
                let y = n * 128 + j * 32;
                half!(lo, hm_lo, bitvec, scale_deltas[is], y, a0, a1);
                is += 1;
                half!(hi, hm_hi, bitvec, scale_deltas[is], y + 16, a2, a3);
                is += 1;
            }
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(292).zip(x.chunks_exact(256)) {
        let dvec = _mm256_set1_ps(f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]));
        let q = blk.as_ptr().add(4);
        let xp = xb.as_ptr();
        for g in 0..8 {
            let base = g * 32;
            let qf0 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(base))));
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(qf0, dvec), _mm256_loadu_ps(xp.add(base)), a0);
            let qf1 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(base + 8))));
            a1 = _mm256_fmadd_ps(
                _mm256_mul_ps(qf1, dvec),
                _mm256_loadu_ps(xp.add(base + 8)),
                a1,
            );
            let qf2 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(base + 16))));
            a2 = _mm256_fmadd_ps(
                _mm256_mul_ps(qf2, dvec),
                _mm256_loadu_ps(xp.add(base + 16)),
                a2,
            );
            let qf3 = _mm256_cvtepi32_ps(widen_i8_8(load_u64(q.add(base + 24))));
            a3 = _mm256_fmadd_ps(
                _mm256_mul_ps(qf3, dvec),
                _mm256_loadu_ps(xp.add(base + 24)),
                a3,
            );
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    for (blk, xb) in row.chunks_exact(144).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = blk.as_ptr().add(16);
        let xp = xb.as_ptr();
        for j in 0..8 {
            let (sc, m) = scale_min_k4(j, scales);
            let d1 = _mm256_set1_ps(d * sc);
            let m1 = _mm256_set1_ps(dmin * m);
            let qbase = qs.add(32 * (j / 2));
            let xbase = xp.add(j * 32);
            macro_rules! chunk {
                ($c:expr, $acc:ident) => {{
                    let raw = _mm_cvtsi64_si128(load_u64(qbase.add($c * 8)) as i64);
                    let bytes = if j & 1 == 1 {
                        _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f)
                    } else {
                        _mm_and_si128(raw, mask0f)
                    };
                    let qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                    let val = _mm256_fmsub_ps(qf, d1, m1);
                    let xv = _mm256_loadu_ps(xbase.add($c * 8));
                    $acc = _mm256_fmadd_ps(val, xv, $acc);
                }};
            }
            chunk!(0, a0);
            chunk!(1, a1);
            chunk!(2, a2);
            chunk!(3, a3);
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k(row: &[u8], x: &[f32]) -> f32 {
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let three = _mm256_set1_epi32(3);
    let thirtytwo = _mm256_set1_epi32(32);
    for (blk, xb) in row.chunks_exact(210).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let xp = xb.as_ptr();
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
                let x1 = _mm256_loadu_ps(xp.add(ybase + l0));
                a1 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q1), _mm256_set1_ps(d * s1)),
                    x1,
                    a1,
                );

                let hi2 =
                    _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<2>(qh32), three));
                let q2 = _mm256_sub_epi32(_mm256_or_si256(low2, hi2), thirtytwo);
                let s2 = *sc.add(is + 2) as i8 as f32;
                let x2 = _mm256_loadu_ps(xp.add(ybase + 32 + l0));
                a2 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q2), _mm256_set1_ps(d * s2)),
                    x2,
                    a2,
                );

                let hi3 =
                    _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<4>(qh32), three));
                let q3 = _mm256_sub_epi32(_mm256_or_si256(high1, hi3), thirtytwo);
                let s3 = *sc.add(is + 4) as i8 as f32;
                let x3 = _mm256_loadu_ps(xp.add(ybase + 64 + l0));
                a3 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q3), _mm256_set1_ps(d * s3)),
                    x3,
                    a3,
                );

                let hi4 =
                    _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<6>(qh32), three));
                let q4 = _mm256_sub_epi32(_mm256_or_si256(high2, hi4), thirtytwo);
                let s4 = *sc.add(is + 6) as i8 as f32;
                let x4 = _mm256_loadu_ps(xp.add(ybase + 96 + l0));
                a4 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q4), _mm256_set1_ps(d * s4)),
                    x4,
                    a4,
                );
            }
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a1, a2), _mm256_add_ps(a3, a4)))
}

macro_rules! decode_nibble_lut32 {
    ($raw:expr, $lut256:expr, $mask0f:expr) => {{
        let raw: __m128i = $raw;
        let lo = _mm_and_si128(raw, $mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), $mask0f);
        let idx = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
        _mm256_shuffle_epi8($lut256, idx)
    }};
}

macro_rules! acc_lut32 {
    ($vals:expr, $dvec:expr, $xp:expr, $xoff:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
        let vals: __m256i = $vals;
        let lo = _mm256_castsi256_si128(vals);
        let hi = _mm256_extracti128_si256::<1>(vals);
        let v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), $dvec);
        $a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps($xp.add($xoff)), $a0);
        let v1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo))),
            $dvec,
        );
        $a1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps($xp.add($xoff + 8)), $a1);
        let v2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), $dvec);
        $a2 = _mm256_fmadd_ps(v2, _mm256_loadu_ps($xp.add($xoff + 16)), $a2);
        let v3 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi))),
            $dvec,
        );
        $a3 = _mm256_fmadd_ps(v3, _mm256_loadu_ps($xp.add($xoff + 24)), $a3);
    }};
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_nl(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    for (blk, xb) in row.chunks_exact(18).zip(x.chunks_exact(32)) {
        let dvec = _mm256_set1_ps(f16_le(blk, 0));
        let raw = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
        let vals = decode_nibble_lut32!(raw, lut256, mask0f);
        acc_lut32!(vals, dvec, xb.as_ptr(), 0usize, a0, a1, a2, a3);
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_xs(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    for (blk, xb) in row.chunks_exact(136).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]) as u32;
        let scales_l = &blk[4..8];
        let qs = blk.as_ptr().add(8);
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as u32
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = _mm256_set1_ps(d * (ls as i32 - 32) as f32);
            let raw = _mm_loadu_si128(qs.add(ib * 16) as *const __m128i);
            let vals = decode_nibble_lut32!(raw, lut256, mask0f);
            acc_lut32!(vals, dl, xp, ib * 32, a0, a1, a2, a3);
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_mxfp4(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let lut128 = _mm_loadu_si128(KVALUES_FP4.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    for (blk, xb) in row.chunks_exact(17).zip(x.chunks_exact(32)) {
        let dvec = _mm256_set1_ps(e8m0_half(blk[0]));
        let raw = _mm_loadu_si128(blk.as_ptr().add(1) as *const __m128i);
        let vals = decode_nibble_lut32!(raw, lut256, mask0f);
        acc_lut32!(vals, dvec, xb.as_ptr(), 0usize, a0, a1, a2, a3);
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_nvfp4(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let lut128 = _mm_loadu_si128(KVALUES_FP4.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    for (blk, xb) in row.chunks_exact(36).zip(x.chunks_exact(64)) {
        let qs = blk.as_ptr().add(4);
        let xp = xb.as_ptr();
        for s in 0..4usize {
            let dvec = _mm256_set1_ps(ue4m3_to_fp32(blk[s]));
            let raw = _mm_cvtsi64_si128(load_u64(qs.add(s * 8)) as i64);
            let lo = _mm_and_si128(raw, mask0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
            let idx128 = _mm_unpacklo_epi64(lo, hi);
            let idx256 = _mm256_broadcastsi128_si256(idx128);
            let vals128 = _mm256_castsi256_si128(_mm256_shuffle_epi8(lut256, idx256));
            let q0 = _mm256_cvtepi8_epi32(vals128);
            let q1 = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(vals128));
            let v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(q0), dvec);
            let v1 = _mm256_mul_ps(_mm256_cvtepi32_ps(q1), dvec);
            let off = s * 16;
            if s & 1 == 0 {
                a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xp.add(off)), a0);
                a1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xp.add(off + 8)), a1);
            } else {
                a2 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xp.add(off)), a2);
                a3 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xp.add(off + 8)), a3);
            }
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

const fn make_q1_sign_table() -> [[f32; 8]; 256] {
    let mut table = [[0f32; 8]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut lane = 0usize;
        while lane < 8 {
            table[byte][lane] = if (byte >> lane) & 1 != 0 { 1.0 } else { -1.0 };
            lane += 1;
        }
        byte += 1;
    }
    table
}

/// Q1_0 sign pattern per byte: bit `j` set means `+1`, clear means `-1`.
static Q1_SIGN_TABLE: [[f32; 8]; 256] = make_q1_sign_table();

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q1_0(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0f32;
    for (blk, xb) in row.chunks_exact(18).zip(x.chunks_exact(128)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let xp = xb.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        macro_rules! chunk {
            ($c:expr, $acc:ident) => {{
                let signs =
                    _mm256_loadu_ps(Q1_SIGN_TABLE.as_ptr().add(*qs.add($c) as usize) as *const f32);
                let xv = _mm256_loadu_ps(xp.add($c * 8));
                $acc = _mm256_fmadd_ps(signs, xv, $acc);
            }};
        }
        for c in (0..16usize).step_by(4) {
            chunk!(c, a0);
            chunk!(c + 1, a1);
            chunk!(c + 2, a2);
            chunk!(c + 3, a3);
        }
        let block_sum = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        total += d * block_sum;
    }
    total
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q2_0(row: &[u8], x: &[f32]) -> f32 {
    let shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let mask3 = _mm256_set1_epi32(3);
    let one = _mm256_set1_epi32(1);
    let mut total = 0f32;
    for (blk, xb) in row.chunks_exact(18).zip(x.chunks_exact(64)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let xp = xb.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        macro_rules! chunk {
            ($idx:expr, $acc:ident) => {{
                let i: usize = $idx;
                let w = (*qs.add(2 * i) as u32) | ((*qs.add(2 * i + 1) as u32) << 8);
                let wv = _mm256_set1_epi32(w as i32);
                let codes = _mm256_and_si256(_mm256_srlv_epi32(wv, shifts), mask3);
                let levels = _mm256_sub_epi32(codes, one);
                let lf = _mm256_cvtepi32_ps(levels);
                let xv = _mm256_loadu_ps(xp.add(i * 8));
                $acc = _mm256_fmadd_ps(lf, xv, $acc);
            }};
        }
        for c in (0..8usize).step_by(4) {
            chunk!(c, a0);
            chunk!(c + 1, a1);
            chunk!(c + 2, a2);
            chunk!(c + 3, a3);
        }
        let block_sum = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        total += d * block_sum;
    }
    total
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_tq2_0(row: &[u8], x: &[f32]) -> f32 {
    let mask3 = _mm256_set1_epi32(3);
    let one = _mm256_set1_epi32(1);
    let mut total = 0f32;
    for (blk, xb) in row.chunks_exact(66).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 64);
        let qs = blk.as_ptr();
        let xp = xb.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut y = 0usize;
        for chunk_i in 0..2usize {
            let chunk = qs.add(chunk_i * 32);
            for l in 0..4usize {
                let shifts = _mm256_set1_epi32((2 * l) as i32);
                macro_rules! group {
                    ($g:expr, $acc:ident) => {{
                        let raw = _mm_cvtsi64_si128(load_u64(chunk.add($g * 8)) as i64);
                        let w = _mm256_cvtepu8_epi32(raw);
                        let codes = _mm256_and_si256(_mm256_srlv_epi32(w, shifts), mask3);
                        let levels = _mm256_sub_epi32(codes, one);
                        let lf = _mm256_cvtepi32_ps(levels);
                        let xv = _mm256_loadu_ps(xp.add(y + $g * 8));
                        $acc = _mm256_fmadd_ps(lf, xv, $acc);
                    }};
                }
                group!(0, a0);
                group!(1, a1);
                group!(2, a2);
                group!(3, a3);
                y += 32;
            }
        }
        let block_sum = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        total += d * block_sum;
    }
    total
}

const fn make_iq_sign_table() -> [[f32; 8]; 256] {
    let mut table = [[0f32; 8]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut lane = 0usize;
        while lane < 8 {
            // A set sign bit negates the grid value (ggml `sign_iq`).
            table[byte][lane] = if (byte >> lane) & 1 != 0 { -1.0 } else { 1.0 };
            lane += 1;
        }
        byte += 1;
    }
    table
}

/// Sign multiplier per IQ sign byte: bit `j` set means `-1`, clear means `+1`.
static IQ_SIGN_TABLE: [[f32; 8]; 256] = make_iq_sign_table();

macro_rules! iq_grid_dot8 {
    ($grid:expr, $signs:expr, $scale:expr, $xp:expr, $xoff:expr, $acc:ident) => {{
        let gf = _mm256_cvtepi32_ps(widen_u8_8($grid));
        let sf = _mm256_loadu_ps(IQ_SIGN_TABLE.as_ptr().add($signs as usize) as *const f32);
        let val = _mm256_mul_ps(_mm256_mul_ps(gf, sf), $scale);
        let xv = _mm256_loadu_ps($xp.add($xoff));
        $acc = _mm256_fmadd_ps(val, xv, $acc);
    }};
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xxs(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(66).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let w0 = load_u32(qs.add(ib * 8));
            let w1 = load_u32(qs.add(ib * 8 + 4));
            let scale = _mm256_set1_ps(d * (0.5 + (w1 >> 28) as f32) * 0.25);
            macro_rules! chunk {
                ($l:expr, $acc:ident) => {{
                    let l: usize = $l;
                    let idx = ((w0 >> (8 * l)) & 0xFF) as usize;
                    let signs = KSIGNS_IQ2XS[((w1 >> (7 * l)) & 127) as usize];
                    let grid = IQ2XXS_GRID[idx];
                    iq_grid_dot8!(grid, signs, scale, xp, ib * 32 + l * 8, $acc);
                }};
            }
            chunk!(0, a0);
            chunk!(1, a1);
            chunk!(2, a2);
            chunk!(3, a3);
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xs(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(74).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let scales = &blk[66..74];
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let sc = scales[ib];
            let db0 = _mm256_set1_ps(d * (0.5 + (sc & 0xF) as f32) * 0.25);
            let db1 = _mm256_set1_ps(d * (0.5 + (sc >> 4) as f32) * 0.25);
            macro_rules! chunk {
                ($l:expr, $scale:expr, $acc:ident) => {{
                    let l: usize = $l;
                    let w = load_u16(qs.add((4 * ib + l) * 2));
                    let idx = (w & 511) as usize;
                    let signs = KSIGNS_IQ2XS[(w >> 9) as usize];
                    let grid = IQ2XS_GRID[idx];
                    iq_grid_dot8!(grid, signs, $scale, xp, ib * 32 + l * 8, $acc);
                }};
            }
            chunk!(0, db0, a0);
            chunk!(1, db0, a1);
            chunk!(2, db1, a2);
            chunk!(3, db1, a3);
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_s(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(82).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let sc = scales[ib];
            let db0 = _mm256_set1_ps(d * (0.5 + (sc & 0xF) as f32) * 0.25);
            let db1 = _mm256_set1_ps(d * (0.5 + (sc >> 4) as f32) * 0.25);
            let qhb = qh[ib] as usize;
            macro_rules! chunk {
                ($l:expr, $scale:expr, $acc:ident) => {{
                    let l: usize = $l;
                    let idx = *qs.add(4 * ib + l) as usize | (((qhb >> (2 * l)) & 3) << 8);
                    let signs = *qs.add(32 + 4 * ib + l);
                    let grid = IQ2S_GRID[idx];
                    iq_grid_dot8!(grid, signs, $scale, xp, ib * 32 + l * 8, $acc);
                }};
            }
            chunk!(0, db0, a0);
            chunk!(1, db0, a1);
            chunk!(2, db1, a2);
            chunk!(3, db1, a3);
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_xxs(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(98).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let aux = load_u32(qs.add(64 + 4 * ib));
            let scale = _mm256_set1_ps(d * (0.5 + (aux >> 28) as f32) * 0.5);
            macro_rules! chunk {
                ($l:expr, $acc:ident) => {{
                    let l: usize = $l;
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[*qs.add(8 * ib + 2 * l) as usize] as u64;
                    let g2 = IQ3XXS_GRID[*qs.add(8 * ib + 2 * l + 1) as usize] as u64;
                    let grid = g1 | (g2 << 32);
                    iq_grid_dot8!(grid, signs, scale, xp, ib * 32 + l * 8, $acc);
                }};
            }
            chunk!(0, a0);
            chunk!(1, a1);
            chunk!(2, a2);
            chunk!(3, a3);
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_s(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(110).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let xp = xb.as_ptr();
        for g in 0..8usize {
            let sc = (scales[g / 2] >> (4 * (g % 2))) & 0xF;
            let scale = _mm256_set1_ps(d * (1 + 2 * sc as i32) as f32);
            let qhb = qh[g] as usize;
            macro_rules! chunk {
                ($l:expr, $acc:ident) => {{
                    let l: usize = $l;
                    let idx1 = *qs.add(8 * g + 2 * l) as usize | (((qhb >> (2 * l)) & 1) << 8);
                    let idx2 =
                        *qs.add(8 * g + 2 * l + 1) as usize | (((qhb >> (2 * l + 1)) & 1) << 8);
                    let g1 = IQ3S_GRID[idx1] as u64;
                    let g2 = IQ3S_GRID[idx2] as u64;
                    let grid = g1 | (g2 << 32);
                    let sgn = signs[4 * g + l];
                    iq_grid_dot8!(grid, sgn, scale, xp, g * 32 + l * 8, $acc);
                }};
            }
            chunk!(0, a0);
            chunk!(1, a1);
            chunk!(2, a2);
            chunk!(3, a3);
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq1_s(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(50).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 0);
        let qs = blk.as_ptr().add(2);
        let qh = blk.as_ptr().add(34);
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let qhw = load_u16(qh.add(2 * ib));
            let dl = _mm256_set1_ps(d * (2 * ((qhw >> 12) & 7) + 1) as f32);
            let delta = _mm256_set1_ps(if qhw & 0x8000 != 0 { -0.125 } else { 0.125 });
            macro_rules! chunk {
                ($l:expr, $acc:ident) => {{
                    let l: usize = $l;
                    let idx =
                        *qs.add(4 * ib + l) as usize | ((((qhw >> (3 * l)) & 7) as usize) << 8);
                    let grid = IQ1S_GRID[idx];
                    let gf = _mm256_cvtepi32_ps(widen_i8_8(grid));
                    let val = _mm256_mul_ps(_mm256_add_ps(gf, delta), dl);
                    let xv = _mm256_loadu_ps(xp.add(ib * 32 + l * 8));
                    $acc = _mm256_fmadd_ps(val, xv, $acc);
                }};
            }
            chunk!(0, a0);
            chunk!(1, a1);
            chunk!(2, a2);
            chunk!(3, a3);
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq1_m(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for (blk, xb) in row.chunks_exact(56).zip(x.chunks_exact(256)) {
        let qs = blk.as_ptr();
        let qh = blk.as_ptr().add(32);
        let scales = blk.as_ptr().add(48);
        let sc0 = load_u16(scales);
        let sc1 = load_u16(scales.add(2));
        let sc2 = load_u16(scales.add(4));
        let sc3 = load_u16(scales.add(6));
        let scale_bits =
            (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        let d = f16_to_f32(scale_bits);
        let xp = xb.as_ptr();
        for ib in 0..8usize {
            let scw = match ib / 2 {
                0 => sc0,
                1 => sc1,
                2 => sc2,
                _ => sc3,
            };
            let sh = 6 * (ib % 2);
            let dl1 = _mm256_set1_ps(d * (2 * ((scw >> sh) & 7) + 1) as f32);
            let dl2 = _mm256_set1_ps(d * (2 * ((scw >> (sh + 3)) & 7) + 1) as f32);
            let qh0 = *qh.add(2 * ib);
            let qh1 = *qh.add(2 * ib + 1);
            let idx0 = *qs.add(4 * ib) as usize | ((qh0 & 7) as usize) << 8;
            let idx1 = *qs.add(4 * ib + 1) as usize | (((qh0 >> 4) & 7) as usize) << 8;
            let idx2 = *qs.add(4 * ib + 2) as usize | ((qh1 & 7) as usize) << 8;
            let idx3 = *qs.add(4 * ib + 3) as usize | (((qh1 >> 4) & 7) as usize) << 8;
            let delta0 = if qh0 & 0x08 != 0 { -0.125 } else { 0.125 };
            let delta1 = if qh0 & 0x80 != 0 { -0.125 } else { 0.125 };
            let delta2 = if qh1 & 0x08 != 0 { -0.125 } else { 0.125 };
            let delta3 = if qh1 & 0x80 != 0 { -0.125 } else { 0.125 };
            macro_rules! chunk {
                ($idx:expr, $dl:expr, $delta:expr, $l:expr, $acc:ident) => {{
                    let l: usize = $l;
                    let grid = IQ1S_GRID[$idx];
                    let gf = _mm256_cvtepi32_ps(widen_i8_8(grid));
                    let val = _mm256_mul_ps(_mm256_add_ps(gf, _mm256_set1_ps($delta)), $dl);
                    let xv = _mm256_loadu_ps(xp.add(ib * 32 + l * 8));
                    $acc = _mm256_fmadd_ps(val, xv, $acc);
                }};
            }
            chunk!(idx0, dl1, delta0, 0, a0);
            chunk!(idx1, dl1, delta1, 1, a1);
            chunk!(idx2, dl2, delta2, 2, a2);
            chunk!(idx3, dl2, delta3, 3, a3);
        }
    }
    hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[inline(always)]
pub(crate) fn trit_value_scalar(byte: u8, pow3: u32) -> f32 {
    let q = (byte as u32).wrapping_mul(pow3) & 0xFF;
    let xi = (q * 3) >> 8;
    (xi as i32 - 1) as f32
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_tq1_0(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0f32;
    let pow3s = [1u32, 3, 9, 27, 81];
    let mask255 = _mm256_set1_epi32(0xFF);
    let three = _mm256_set1_epi32(3);
    let one = _mm256_set1_epi32(1);
    for (blk, xb) in row.chunks_exact(54).zip(x.chunks_exact(256)) {
        let d = f16_le(blk, 52);
        let dvec = _mm256_set1_ps(d);
        let qs = blk.as_ptr();
        let xp = xb.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        macro_rules! chunk {
            ($byte_off:expr, $xoff:expr, $pow:expr, $acc:ident) => {{
                let w = widen_u8_8(load_u64(qs.add($byte_off)));
                let pv = _mm256_set1_epi32($pow as i32);
                let q = _mm256_and_si256(_mm256_mullo_epi32(w, pv), mask255);
                let xi = _mm256_srli_epi32::<8>(_mm256_mullo_epi32(q, three));
                let f = _mm256_cvtepi32_ps(_mm256_sub_epi32(xi, one));
                let val = _mm256_mul_ps(f, dvec);
                let xv = _mm256_loadu_ps(xp.add($xoff));
                $acc = _mm256_fmadd_ps(val, xv, $acc);
            }};
        }
        for (p, &pow3) in pow3s.iter().enumerate() {
            let xoff = p * 32;
            chunk!(0, xoff, pow3, a0);
            chunk!(8, xoff + 8, pow3, a1);
            chunk!(16, xoff + 16, pow3, a2);
            chunk!(24, xoff + 24, pow3, a3);
        }
        for (p, &pow3) in pow3s.iter().enumerate() {
            let xoff = 160 + p * 16;
            chunk!(32, xoff, pow3, a0);
            chunk!(40, xoff + 8, pow3, a1);
        }
        let block_sum = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        total += block_sum;
        // Tail: qh[0..4] yields 4 values for each of pow3 = 1,3,9,27.
        for (pi, &pow3) in pow3s[..4].iter().enumerate() {
            for (hi, &byte) in blk[48..52].iter().enumerate() {
                total += trit_value_scalar(byte, pow3) * d * xb[240 + pi * 4 + hi];
            }
        }
    }
    total
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_ptq1_0(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0f32;
    let pow3s = [1u32, 3, 9, 27, 81];
    let mask255 = _mm256_set1_epi32(0xFF);
    let three = _mm256_set1_epi32(3);
    let one = _mm256_set1_epi32(1);
    for (blk, xb) in row.chunks_exact(28).zip(x.chunks_exact(128)) {
        let d = f16_le(blk, 26);
        let dvec = _mm256_set1_ps(d);
        let qs = blk.as_ptr();
        let xp = xb.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        macro_rules! chunk {
            ($byte_off:expr, $xoff:expr, $pow:expr, $acc:ident) => {{
                let w = widen_u8_8(load_u64(qs.add($byte_off)));
                let pv = _mm256_set1_epi32($pow as i32);
                let q = _mm256_and_si256(_mm256_mullo_epi32(w, pv), mask255);
                let xi = _mm256_srli_epi32::<8>(_mm256_mullo_epi32(q, three));
                let f = _mm256_cvtepi32_ps(_mm256_sub_epi32(xi, one));
                let val = _mm256_mul_ps(f, dvec);
                let xv = _mm256_loadu_ps(xp.add($xoff));
                $acc = _mm256_fmadd_ps(val, xv, $acc);
            }};
        }
        for (p, &pow3) in pow3s.iter().enumerate() {
            let xoff = p * 16;
            chunk!(0, xoff, pow3, a0);
            chunk!(8, xoff + 8, pow3, a1);
        }
        for (p, &pow3) in pow3s.iter().enumerate() {
            let xoff = 80 + p * 8;
            if p & 1 == 0 {
                chunk!(16, xoff, pow3, a2);
            } else {
                chunk!(16, xoff, pow3, a3);
            }
        }
        let block_sum = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        total += block_sum;
        // Tail: qh[0..2] yields 2 values for each of pow3 = 1,3,9,27.
        for (pi, &pow3) in pow3s[..4].iter().enumerate() {
            for (hi, &byte) in blk[24..26].iter().enumerate() {
                total += trit_value_scalar(byte, pow3) * d * xb[120 + pi * 2 + hi];
            }
        }
    }
    total
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let main = x.len() / 32 * 32;
    let mut i = 0usize;
    while i < main {
        let rp = row.as_ptr().add(i * 4) as *const f32;
        let xp = x.as_ptr().add(i);
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let rv = _mm256_loadu_ps(rp.add($off));
                let xv = _mm256_loadu_ps(xp.add($off));
                $acc = _mm256_fmadd_ps(rv, xv, $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(8, a1);
        chunk!(16, a2);
        chunk!(24, a3);
        i += 32;
    }
    let mut total = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while i < x.len() {
        let off = i * 4;
        let v = f32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
        total += v * x[i];
        i += 1;
    }
    total
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let main = x.len() / 32 * 32;
    let mut i = 0usize;
    while i < main {
        let rp = row.as_ptr().add(i * 2);
        let xp = x.as_ptr().add(i);
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let h = _mm_loadu_si128(rp.add($off * 2) as *const __m128i);
                let rv = _mm256_cvtph_ps(h);
                let xv = _mm256_loadu_ps(xp.add($off));
                $acc = _mm256_fmadd_ps(rv, xv, $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(8, a1);
        chunk!(16, a2);
        chunk!(24, a3);
        i += 32;
    }
    let mut total = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while i < x.len() {
        let off = i * 2;
        let v = f16_to_f32(u16::from_le_bytes([row[off], row[off + 1]]));
        total += v * x[i];
        i += 1;
    }
    total
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let main = x.len() / 32 * 32;
    let mut i = 0usize;
    while i < main {
        let rp = row.as_ptr().add(i * 2);
        let xp = x.as_ptr().add(i);
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let h = _mm_loadu_si128(rp.add($off * 2) as *const __m128i);
                let rv = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h)));
                let xv = _mm256_loadu_ps(xp.add($off));
                $acc = _mm256_fmadd_ps(rv, xv, $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(8, a1);
        chunk!(16, a2);
        chunk!(24, a3);
        i += 32;
    }
    let mut total = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while i < x.len() {
        let off = i * 2;
        let bits = (u16::from_le_bytes([row[off], row[off + 1]]) as u32) << 16;
        total += f32::from_bits(bits) * x[i];
        i += 1;
    }
    total
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let main = x.len() / 32 * 32;
    let mut i = 0usize;
    while i < main {
        let rp = row.as_ptr().add(i);
        let xp = x.as_ptr().add(i);
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let rv = _mm256_cvtepi32_ps(widen_i8_8(load_u64(rp.add($off))));
                let xv = _mm256_loadu_ps(xp.add($off));
                $acc = _mm256_fmadd_ps(rv, xv, $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(8, a1);
        chunk!(16, a2);
        chunk!(24, a3);
        i += 32;
    }
    let mut total = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while i < x.len() {
        total += (row[i] as i8 as f32) * x[i];
        i += 1;
    }
    total
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i16(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let main = x.len() / 32 * 32;
    let mut i = 0usize;
    while i < main {
        let rp = row.as_ptr().add(i * 2);
        let xp = x.as_ptr().add(i);
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let h = _mm_loadu_si128(rp.add($off * 2) as *const __m128i);
                let rv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(h));
                let xv = _mm256_loadu_ps(xp.add($off));
                $acc = _mm256_fmadd_ps(rv, xv, $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(8, a1);
        chunk!(16, a2);
        chunk!(24, a3);
        i += 32;
    }
    let mut total = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while i < x.len() {
        let off = i * 2;
        let v = i16::from_le_bytes([row[off], row[off + 1]]) as f32;
        total += v * x[i];
        i += 1;
    }
    total
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i32(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let main = x.len() / 32 * 32;
    let mut i = 0usize;
    while i < main {
        let rp = row.as_ptr().add(i * 4);
        let xp = x.as_ptr().add(i);
        macro_rules! chunk {
            ($off:expr, $acc:ident) => {{
                let rv = _mm256_cvtepi32_ps(_mm256_loadu_si256(rp.add($off * 4) as *const __m256i));
                let xv = _mm256_loadu_ps(xp.add($off));
                $acc = _mm256_fmadd_ps(rv, xv, $acc);
            }};
        }
        chunk!(0, a0);
        chunk!(8, a1);
        chunk!(16, a2);
        chunk!(24, a3);
        i += 32;
    }
    let mut total = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while i < x.len() {
        let off = i * 4;
        let v = i32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]) as f32;
        total += v * x[i];
        i += 1;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dequantize_row;
    use crate::quant_convert::encode_f32;

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn random_f32s(n: usize, seed: u64, amp: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                let u = (lcg(&mut s) >> 40) as f32 / (1u32 << 24) as f32;
                (u * 2.0 - 1.0) * amp
            })
            .collect()
    }

    /// Every type handled by `try_dot`, with a small block count for tests.
    const SIMD_TYPES: &[(GgmlType, usize)] = &[
        (GgmlType::Q4_0, 3),
        (GgmlType::Q4_1, 3),
        (GgmlType::Q5_0, 3),
        (GgmlType::Q5_1, 3),
        (GgmlType::Q8_0, 3),
        (GgmlType::Q8_1, 3),
        (GgmlType::Q2_K, 2),
        (GgmlType::Q3_K, 2),
        (GgmlType::Q4_K, 2),
        (GgmlType::Q5_K, 2),
        (GgmlType::Q6_K, 2),
        (GgmlType::Q8_K, 2),
        (GgmlType::IQ4_NL, 3),
        (GgmlType::IQ4_XS, 2),
        (GgmlType::IQ2_XXS, 2),
        (GgmlType::IQ2_XS, 2),
        (GgmlType::IQ2_S, 2),
        (GgmlType::IQ3_XXS, 2),
        (GgmlType::IQ3_S, 2),
        (GgmlType::IQ1_S, 2),
        (GgmlType::IQ1_M, 2),
        (GgmlType::MXFP4, 3),
        (GgmlType::NVFP4, 3),
        (GgmlType::Q1_0, 3),
        (GgmlType::Q2_0, 3),
        (GgmlType::TQ1_0, 2),
        (GgmlType::TQ2_0, 2),
        (GgmlType::PTQ1_0, 3),
    ];

    fn scalar_dot(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
        let mut deq = vec![0f32; x.len()];
        dequantize_row(ty, row, &mut deq).unwrap();
        deq.iter().zip(x).map(|(a, b)| a * b).sum()
    }

    fn put_f16(blk: &mut [u8], off: usize, v: f32) {
        blk[off..off + 2].copy_from_slice(&crate::quant::f32_to_f16(v).to_le_bytes());
    }

    fn set_scales(ty: GgmlType, blk: &mut [u8], variant: usize) {
        let d = [-0.03125f32, 0.0, 0.046875][variant % 3];
        let dmin = [-0.015625f32, 0.0, 0.03125][(variant + 1) % 3];
        let m = [0.25f32, 0.0, -0.125][(variant + 2) % 3];
        match ty {
            GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::IQ4_NL
            | GgmlType::IQ4_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ1_S
            | GgmlType::Q1_0
            | GgmlType::Q2_0 => put_f16(blk, 0, d),
            GgmlType::IQ1_M => {
                // IQ1_M packs its f16 block scale (`d`) into the high nibbles
                // of the high bytes of the four scale words.
                let scale_bits = [0x2800u16, 0x3000, 0x3400, 0x2000][variant % 4] as u16;
                for (i, off) in [49usize, 51, 53, 55].into_iter().enumerate() {
                    let nib = ((scale_bits >> (4 * i)) & 0xF) as u8;
                    blk[off] = (blk[off] & 0x0F) | (nib << 4);
                }
            }
            GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q8_1 => {
                put_f16(blk, 0, d);
                put_f16(blk, 2, m);
            }
            GgmlType::Q2_K => {
                put_f16(blk, 80, d);
                put_f16(blk, 82, dmin);
            }
            GgmlType::Q3_K => put_f16(blk, 108, d),
            GgmlType::Q4_K | GgmlType::Q5_K => {
                put_f16(blk, 0, d);
                put_f16(blk, 2, dmin);
            }
            GgmlType::Q6_K => put_f16(blk, 208, d),
            GgmlType::Q8_K => {
                let v = if d == 0.0 { 0.0 } else { d / 4.0 };
                blk[0..4].copy_from_slice(&v.to_le_bytes());
            }
            GgmlType::MXFP4 => {
                blk[0] = [120u8, 126, 130, 134][variant % 4];
            }
            GgmlType::NVFP4 => {
                let vals: [[u8; 4]; 4] = [
                    [0, 0, 0, 0],
                    [1, 0x38, 0x7E, 0x20],
                    [0x40, 0x48, 0x50, 0x58],
                    [0x7F, 0x00, 0x30, 0x60],
                ];
                blk[0..4].copy_from_slice(&vals[variant % 4]);
            }
            GgmlType::TQ1_0 => put_f16(blk, 52, d),
            GgmlType::TQ2_0 => put_f16(blk, 64, d),
            GgmlType::PTQ1_0 => put_f16(blk, 26, d),
            _ => unreachable!("edge-scale helper missing {ty:?}"),
        }
    }

    fn set_zero_scales(ty: GgmlType, blk: &mut [u8]) {
        match ty {
            GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::IQ4_NL
            | GgmlType::IQ4_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ1_S
            | GgmlType::Q1_0
            | GgmlType::Q2_0 => put_f16(blk, 0, 0.0),
            GgmlType::IQ1_M => {
                for off in [49usize, 51, 53, 55] {
                    blk[off] &= 0x0F;
                }
            }
            GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q8_1 => {
                put_f16(blk, 0, 0.0);
                put_f16(blk, 2, 0.0);
            }
            GgmlType::Q2_K => {
                put_f16(blk, 80, 0.0);
                put_f16(blk, 82, 0.0);
            }
            GgmlType::Q3_K => put_f16(blk, 108, 0.0),
            GgmlType::Q4_K | GgmlType::Q5_K => {
                put_f16(blk, 0, 0.0);
                put_f16(blk, 2, 0.0);
            }
            GgmlType::Q6_K => put_f16(blk, 208, 0.0),
            GgmlType::Q8_K => blk[0..4].copy_from_slice(&0f32.to_le_bytes()),
            GgmlType::MXFP4 => blk[0] = 0,
            GgmlType::NVFP4 => blk[0..4].fill(0),
            GgmlType::TQ1_0 => put_f16(blk, 52, 0.0),
            GgmlType::TQ2_0 => put_f16(blk, 64, 0.0),
            GgmlType::PTQ1_0 => put_f16(blk, 26, 0.0),
            _ => unreachable!("zero-scale helper missing {ty:?}"),
        }
    }

    fn backends() -> Vec<SimdBackend> {
        let mut out = Vec::new();
        if backend_cpu_supported(SimdBackend::Avx2) {
            out.push(SimdBackend::Avx2);
        }
        if backend_cpu_supported(SimdBackend::Avx512) {
            out.push(SimdBackend::Avx512);
        }
        out
    }

    #[test]
    fn simd_matches_scalar_for_supported_types() {
        if backends().is_empty() {
            eprintln!(
                "skipping simd_matches_scalar_for_supported_types: CPU lacks AVX2+FMA and AVX-512"
            );
            return;
        }
        for (ti, &(ty, blocks)) in SIMD_TYPES.iter().enumerate() {
            let n = blocks * ty.block_size();
            let values = random_f32s(n, 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(ti as u64 + 1), 2.0);
            let row = encode_f32(&values, ty).unwrap();
            assert_eq!(row.len(), blocks * ty.type_size(), "{ty:?}");
            assert_eq!(
                row.len() as u64,
                crate::quant::tensor_byte_len(ty, n as u64).unwrap()
            );
            let x = random_f32s(
                n,
                0x1234_5678_9abc_def0u64 ^ (ti as u64).wrapping_mul(0x1000_0000_01b3),
                1.0,
            );
            let expected = scalar_dot(ty, &row, &x);
            let zeros = vec![0f32; n];
            let row0 = encode_f32(&zeros, ty).unwrap();
            let expected0 = scalar_dot(ty, &row0, &x);
            assert_eq!(try_dot_at(SimdBackend::Scalar, ty, &row, &x), None);
            assert!(!dot_supported_for(SimdBackend::Scalar, ty));
            for backend in backends() {
                assert!(
                    dot_supported_for(backend, ty),
                    "{backend:?} should cover {ty:?}"
                );
                let actual = try_dot_at(backend, ty, &row, &x)
                    .unwrap_or_else(|| panic!("{backend:?} kernel should be selected for {ty:?}"));
                assert!(expected.is_finite() && actual.is_finite(), "{ty:?}");
                let diff = (expected - actual).abs();
                let tol = 1e-4 * (1.0 + expected.abs());
                assert!(
                    diff <= tol,
                    "{ty:?} {backend:?}: scalar={expected} simd={actual} diff={diff} tol={tol}"
                );

                // All-zero input blocks must also agree.
                let actual0 = try_dot_at(backend, ty, &row0, &x).unwrap();
                let tol0 = 1e-4 * (1.0 + expected0.abs());
                assert!(
                    (expected0 - actual0).abs() <= tol0,
                    "{ty:?} {backend:?} zeros: scalar={expected0} simd={actual0}"
                );
            }
        }
    }

    #[test]
    fn simd_dequant_matches_scalar_exactly() {
        let cases = [
            (GgmlType::Q4_0, 3, 11u64),
            (GgmlType::Q5_0, 3, 12),
            (GgmlType::Q8_0, 3, 13),
            (GgmlType::Q4_K, 1, 14),
            (GgmlType::Q6_K, 1, 15),
            (GgmlType::Q4_0, 1, 16),
            (GgmlType::Q5_0, 1, 17),
            (GgmlType::Q8_0, 1, 18),
            (GgmlType::Q4_K, 3, 19),
            (GgmlType::Q6_K, 3, 20),
        ];
        if backends().is_empty() {
            eprintln!(
                "skipping simd_dequant_matches_scalar_exactly: CPU lacks AVX2+FMA and AVX-512"
            );
            return;
        }
        for backend in backends() {
            for (ti, &(ty, blocks, seed)) in cases.iter().enumerate() {
                let ts = ty.type_size();
                let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
                let mut row = vec![0u8; blocks * ts];
                for b in 0..blocks {
                    for byte in row[b * ts..(b + 1) * ts].iter_mut() {
                        *byte = (lcg(&mut s) >> 33) as u8;
                    }
                    set_scales(ty, &mut row[b * ts..(b + 1) * ts], (ti + b) % 4);
                }
                let n = blocks * ty.block_size();
                let mut expected = vec![0f32; n];
                dequantize_row(ty, &row, &mut expected).unwrap();
                let mut actual = vec![0f32; n];
                assert!(
                    try_dequantize_row_at(backend, ty, &row, &mut actual),
                    "{backend:?} {ty:?}: dequant kernel should be available"
                );
                for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
                    assert_eq!(
                        e.to_bits(),
                        a.to_bits(),
                        "{backend:?} {ty:?}: element {i} differs (scalar {e} vs simd {a})"
                    );
                }
            }
            // Unsupported types and malformed sizes fall back to the scalar path.
            assert!(!try_dequantize_row_at(
                backend,
                GgmlType::F32,
                &[0u8; 8],
                &mut [0f32; 2]
            ));
            assert!(!try_dequantize_row_at(
                backend,
                GgmlType::Q4_0,
                &[0u8; 17],
                &mut [0f32; 32]
            ));
            assert!(!try_dequantize_row_at(
                backend,
                GgmlType::Q4_0,
                &[0u8; 18],
                &mut [0f32; 16]
            ));
        }
    }

    #[test]
    fn simd_matches_scalar_on_edge_blocks() {
        if backends().is_empty() {
            eprintln!(
                "skipping simd_matches_scalar_on_edge_blocks: CPU lacks AVX2+FMA and AVX-512"
            );
            return;
        }
        for (ti, &(ty, blocks)) in SIMD_TYPES.iter().enumerate() {
            let n = blocks * ty.block_size();
            let ts = ty.type_size();
            let x = random_f32s(n, 0x0abc_def1_2345_6789u64 ^ ti as u64, 1.5);
            for fill in [0x00u8, 0xFF, 0xA5, 0x5A] {
                let mut row = vec![fill; blocks * ts];
                if fill == 0xA5 {
                    // Mix in random payload bytes for one variant.
                    let mut s = 0xdead_beefu64 ^ ti as u64;
                    for b in row.iter_mut() {
                        *b = (lcg(&mut s) >> 33) as u8;
                    }
                }
                for b in 0..blocks {
                    let blk = &mut row[b * ts..(b + 1) * ts];
                    set_scales(ty, blk, (ti + b + fill as usize) % 4);
                }
                let expected = scalar_dot(ty, &row, &x);
                for backend in backends() {
                    let actual = try_dot_at(backend, ty, &row, &x).unwrap();
                    let diff = (expected - actual).abs();
                    let tol = 2e-3 * (1.0 + expected.abs());
                    assert!(
                        diff <= tol,
                        "{ty:?} {backend:?} fill={fill:#04x}: scalar={expected} simd={actual} diff={diff}"
                    );
                }
            }

            if ty == GgmlType::MXFP4 {
                // E8M0 has no zero encoding: scale byte 0 is 2^-128. With payload
                // 0xFF (two -12 nibbles per byte) and x = 1.0 the dot is a tiny
                // non-zero value that must still match the scalar path.
                let mut row = vec![0xFFu8; blocks * ts];
                for b in 0..blocks {
                    row[b * ts] = 0;
                }
                let x1 = vec![1.0f32; n];
                let expected = scalar_dot(ty, &row, &x1);
                assert!(
                    expected != 0.0 && expected.is_finite(),
                    "MXFP4 smallest-scale dot should be non-zero, got {expected}"
                );
                for backend in backends() {
                    let actual = try_dot_at(backend, ty, &row, &x1).unwrap();
                    let rel = (expected - actual).abs() / expected.abs();
                    assert!(
                        rel <= 1e-3,
                        "{ty:?} {backend:?} smallest scale: scalar={expected} simd={actual} rel={rel}"
                    );
                }
                continue;
            }

            // Zero scales with arbitrary payload bytes => zero dot product.
            let mut row = vec![0xFFu8; blocks * ts];
            for b in 0..blocks {
                let blk = &mut row[b * ts..(b + 1) * ts];
                set_zero_scales(ty, blk);
            }
            let expected = scalar_dot(ty, &row, &x);
            for backend in backends() {
                let actual = try_dot_at(backend, ty, &row, &x).unwrap();
                let tol = 1e-6 * (1.0 + expected.abs());
                assert!(
                    (expected - actual).abs() <= tol,
                    "{ty:?} {backend:?} zero scales: scalar={expected} simd={actual}"
                );
            }
        }
    }

    #[test]
    fn simd_matches_scalar_for_elementwise_types() {
        if backends().is_empty() {
            eprintln!(
                "skipping simd_matches_scalar_for_elementwise_types: CPU lacks AVX2+FMA and AVX-512"
            );
            return;
        }
        let has_f16c = std::arch::is_x86_feature_detected!("f16c");
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::I8,
            GgmlType::I16,
            GgmlType::I32,
        ];
        for backend in backends() {
            for &ty in &types {
                if backend == SimdBackend::Avx2 && ty == GgmlType::F16 && !has_f16c {
                    continue;
                }
                for &n in &[
                    1usize, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 80, 131,
                ] {
                    let values = random_f32s(n, 0xfeed_face_cafe_beefu64 ^ n as u64, 2.0);
                    let row = encode_f32(&values, ty).unwrap();
                    let x =
                        random_f32s(n, 0x0123_4567_89ab_cdefu64.wrapping_mul(n as u64 + 1), 1.5);
                    let expected = scalar_dot(ty, &row, &x);
                    assert!(
                        dot_supported_for(backend, ty),
                        "{backend:?}: {ty:?} should be advertised"
                    );
                    let actual = try_dot_at(backend, ty, &row, &x)
                        .unwrap_or_else(|| panic!("{backend:?}: {ty:?} kernel missing"));
                    let diff = (expected - actual).abs();
                    let tol = 1e-4 * (1.0 + expected.abs());
                    assert!(
                        diff <= tol,
                        "{ty:?} {backend:?} n={n}: scalar={expected} simd={actual} diff={diff}"
                    );
                }
                // Empty row must be safe too.
                let empty: Vec<u8> = Vec::new();
                let x: Vec<f32> = Vec::new();
                assert_eq!(
                    try_dot_at(backend, ty, &empty, &x),
                    Some(0.0),
                    "{backend:?} {ty:?}"
                );
                // Reach the masked-remainder and tail paths after full 64-value chunks.
                for &n in &[47usize, 48, 63, 65, 67, 80, 129, 130] {
                    let values = random_f32s(n, 0x5151_2222_3333_4444u64 ^ n as u64, 1.0);
                    let row = encode_f32(&values, ty).unwrap();
                    let x = random_f32s(n, 0x9999_0000_1111_2222u64 ^ n as u64, 1.0);
                    let expected = scalar_dot(ty, &row, &x);
                    let actual = try_dot_at(backend, ty, &row, &x).unwrap();
                    let tol = 1e-4 * (1.0 + expected.abs());
                    assert!((expected - actual).abs() <= tol, "{ty:?} n={n}");
                }
            }
            // Non-SIMD / unsupported types remain on the scalar fallback.
            for ty in [GgmlType::I64, GgmlType::F64, GgmlType::Q4_0_4_4] {
                assert!(!dot_supported_for(backend, ty), "{backend:?} {ty:?}");
                assert_eq!(try_dot_at(backend, ty, &[0u8; 64], &[0f32; 8]), None);
            }
        }
    }

    fn assert_special_matches(expected: f32, actual: f32, ctx: &str) {
        if expected.is_nan() {
            assert!(actual.is_nan(), "{ctx}: expected NaN, got {actual}");
        } else if expected.is_infinite() {
            assert_eq!(actual, expected, "{ctx}: infinity sign/value differs");
        } else {
            let tol = 1e-5 * (1.0 + expected.abs());
            assert!(
                (actual - expected).abs() <= tol,
                "{ctx}: expected {expected} ({:#010x}), got {actual} ({:#010x})",
                expected.to_bits(),
                actual.to_bits()
            );
        }
    }

    #[test]
    fn f16_bf16_special_values_match_scalar_semantics() {
        if backends().is_empty() {
            eprintln!(
                "skipping f16_bf16_special_values_match_scalar_semantics: CPU lacks AVX2+FMA and AVX-512"
            );
            return;
        }
        let specials: [(f32, &str); 7] = [
            (0.0, "+0"),
            (-0.0, "-0"),
            // Subnormal in f16 (2^-20); normal and exactly representable in bf16.
            (2.0f32.powi(-20), "f16-subnormal"),
            (-2.0f32.powi(-20), "neg-f16-subnormal"),
            (f32::INFINITY, "+inf"),
            (f32::NEG_INFINITY, "-inf"),
            (f32::NAN, "nan"),
        ];
        let has_f16c = std::arch::is_x86_feature_detected!("f16c");
        for ty in [GgmlType::F16, GgmlType::BF16] {
            for &(val, label) in &specials {
                for &n in &[17usize, 48, 63, 65] {
                    for &pos in &[0usize, 15, 16, n - 1] {
                        let mut values = vec![0.0f32; n];
                        values[pos] = val;
                        let row = encode_f32(&values, ty).unwrap();
                        let x = vec![1.0f32; n];
                        let expected = scalar_dot(ty, &row, &x);
                        for backend in backends() {
                            if backend == SimdBackend::Avx2 && ty == GgmlType::F16 && !has_f16c {
                                continue;
                            }
                            let actual = try_dot_at(backend, ty, &row, &x).unwrap();
                            assert_special_matches(
                                expected,
                                actual,
                                &format!("{ty:?} {backend:?} {label} n={n} pos={pos}"),
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn select_mode_override_and_auto_priority() {
        use SimdMode::*;
        assert_eq!(select_mode(None, true, true), Avx512Auto);
        assert_eq!(select_mode(None, true, false), Avx2);
        assert_eq!(select_mode(None, false, false), Scalar);
        // Explicit downgrades/forces work on capable CPUs.
        assert_eq!(select_mode(Some("avx2"), true, true), Avx2);
        assert_eq!(select_mode(Some(" AVX2+FMA "), true, true), Avx2);
        assert_eq!(select_mode(Some("scalar"), true, true), Scalar);
        assert_eq!(select_mode(Some("none"), true, true), Scalar);
        assert_eq!(select_mode(Some("off"), true, true), Scalar);
        assert_eq!(select_mode(Some("0"), true, true), Scalar);
        assert_eq!(select_mode(Some("avx512"), true, true), Avx512Forced);
        assert_eq!(select_mode(Some("AVX-512"), true, true), Avx512Forced);
        assert_eq!(select_mode(Some("avx512f\n"), true, true), Avx512Forced);
        // Unsupported or invalid requests fall back to auto selection.
        assert_eq!(select_mode(Some("avx512"), true, false), Avx2);
        assert_eq!(select_mode(Some("avx512"), false, false), Scalar);
        assert_eq!(select_mode(Some("avx2"), false, false), Scalar);
        assert_eq!(select_mode(Some("bogus"), true, true), Avx512Auto);
        assert_eq!(select_mode(Some("bogus"), true, false), Avx2);
        assert_eq!(select_mode(Some("bogus"), false, false), Scalar);
        assert_eq!(select_mode(Some(""), false, false), Scalar);
        // Public backend mapping: auto and forced AVX-512 both report Avx512.
        assert_eq!(Avx512Auto.backend(), SimdBackend::Avx512);
        assert_eq!(Avx512Forced.backend(), SimdBackend::Avx512);
        assert_eq!(Avx2.backend(), SimdBackend::Avx2);
        assert_eq!(Scalar.backend(), SimdBackend::Scalar);
    }

    #[test]
    fn auto_avx512_falls_back_to_avx2_for_measured_slower_types() {
        use SimdBackend::*;
        let fallback = [
            GgmlType::NVFP4,
            GgmlType::BF16,
            GgmlType::I16,
            GgmlType::I32,
        ];
        let iq3_xxs_auto = if std::arch::is_x86_feature_detected!("avx512vbmi") {
            Avx512
        } else {
            Avx2
        };
        assert_eq!(
            preferred_backend_for(SimdMode::Avx512Auto, GgmlType::IQ3_XXS),
            iq3_xxs_auto
        );
        for ty in fallback {
            assert_eq!(
                preferred_backend_for(SimdMode::Avx512Auto, ty),
                Avx2,
                "{ty:?} should use AVX2 in auto AVX-512 mode"
            );
            assert_eq!(
                preferred_backend_for(SimdMode::Avx512Forced, ty),
                Avx512,
                "{ty:?} should use AVX-512 when forced"
            );
        }
        let f16_auto = if std::arch::is_x86_feature_detected!("f16c") {
            Avx2
        } else {
            Avx512
        };
        assert_eq!(
            preferred_backend_for(SimdMode::Avx512Auto, GgmlType::F16),
            f16_auto
        );
        assert_eq!(
            preferred_backend_for(SimdMode::Avx512Forced, GgmlType::F16),
            Avx512
        );
        let avx512_types = [
            GgmlType::IQ1_M,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            GgmlType::Q8_0,
            GgmlType::Q5_K,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_1,
            GgmlType::Q8_K,
            GgmlType::Q2_K,
            GgmlType::Q3_K,
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
            GgmlType::MXFP4,
            GgmlType::Q1_0,
            GgmlType::Q2_0,
            GgmlType::TQ2_0,
            GgmlType::TQ1_0,
            GgmlType::PTQ1_0,
            GgmlType::IQ2_S,
            GgmlType::IQ3_S,
            GgmlType::IQ1_S,
            GgmlType::F32,
            GgmlType::I8,
        ];
        for ty in avx512_types {
            assert_eq!(
                preferred_backend_for(SimdMode::Avx512Auto, ty),
                Avx512,
                "{ty:?} should stay on AVX-512 in auto mode"
            );
            assert_eq!(preferred_backend_for(SimdMode::Avx512Forced, ty), Avx512);
        }
        // All 34 SIMD-supported types are classified exactly once.
        let mut covered = 0usize;
        for &(ty, _) in SIMD_TYPES.iter() {
            covered += 1;
            let expected = if fallback.contains(&ty) {
                Avx2
            } else if ty == GgmlType::IQ3_XXS {
                iq3_xxs_auto
            } else if ty == GgmlType::F16 {
                f16_auto
            } else {
                Avx512
            };
            assert_eq!(
                preferred_backend_for(SimdMode::Avx512Auto, ty),
                expected,
                "{ty:?}"
            );
        }
        for ty in [
            GgmlType::F16,
            GgmlType::F32,
            GgmlType::BF16,
            GgmlType::I8,
            GgmlType::I16,
            GgmlType::I32,
        ] {
            covered += 1;
            let expected = if fallback.contains(&ty) {
                Avx2
            } else if ty == GgmlType::F16 {
                f16_auto
            } else {
                Avx512
            };
            assert_eq!(
                preferred_backend_for(SimdMode::Avx512Auto, ty),
                expected,
                "{ty:?}"
            );
        }
        assert_eq!(covered, 34);
    }

    #[test]
    fn active_backend_dequant_and_public_wrapper_match_scalar_exactly() {
        let cases = [
            (GgmlType::Q4_0, 3, 31u64),
            (GgmlType::Q5_0, 1, 32),
            (GgmlType::Q8_0, 3, 33),
            (GgmlType::Q4_K, 1, 34),
            (GgmlType::Q6_K, 3, 35),
        ];
        for (ti, &(ty, blocks, seed)) in cases.iter().enumerate() {
            let ts = ty.type_size();
            let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
            let mut row = vec![0u8; blocks * ts];
            for b in 0..blocks {
                for byte in row[b * ts..(b + 1) * ts].iter_mut() {
                    *byte = (lcg(&mut s) >> 33) as u8;
                }
                set_scales(ty, &mut row[b * ts..(b + 1) * ts], (ti + b) % 4);
            }
            let n = blocks * ty.block_size();
            let mut expected = vec![0f32; n];
            dequantize_row(ty, &row, &mut expected).unwrap();
            let mut active = vec![0f32; n];
            let used = try_dequantize_row(ty, &row, &mut active);
            let mut public = vec![0f32; n];
            let used_public = crate::quant::dequantize_row_simd(ty, &row, &mut public);
            assert_eq!(used, used_public, "{ty:?}");
            if active_backend() == SimdBackend::Scalar {
                assert!(!used, "{ty:?}: scalar mode must fall back");
            } else {
                assert!(used, "{ty:?}: active SIMD backend should dequantize");
            }
            if used {
                for (i, (e, a)) in expected.iter().zip(public.iter()).enumerate() {
                    assert_eq!(
                        e.to_bits(),
                        a.to_bits(),
                        "public wrapper {ty:?} element {i}: {e} vs {a}"
                    );
                }
                for (i, (e, a)) in expected.iter().zip(active.iter()).enumerate() {
                    assert_eq!(
                        e.to_bits(),
                        a.to_bits(),
                        "active backend {ty:?} element {i}: {e} vs {a}"
                    );
                }
            } else {
                crate::quant::dequantize_row(ty, &row, &mut active).unwrap();
                for (i, (e, a)) in expected.iter().zip(active.iter()).enumerate() {
                    assert_eq!(
                        e.to_bits(),
                        a.to_bits(),
                        "scalar fallback {ty:?} element {i}: {e} vs {a}"
                    );
                }
            }
        }
    }

    /// Microbenchmark: per-type dot throughput (AVX2 vs forced AVX-512 kernels)
    /// and AVX2/AVX-512 dequantize-row wideners.
    ///
    /// The working set (`row + x` for dot, `row + out` for dequant) is sized to
    /// ~256 KiB so both operands stay L2-resident; throughput counts combined
    /// bytes (row + 4*n floats), not weight bytes alone.
    ///
    /// Run with:
    /// `cargo test --release -p loki-gguf --lib -- --ignored --nocapture bench_dot_backends`
    #[test]
    #[ignore = "microbenchmark: run in release with -- --ignored --nocapture"]
    fn bench_dot_backends() {
        use std::time::Instant;
        let avail = backends();
        if avail.is_empty() {
            eprintln!("no AVX2/AVX-512 backend available on this CPU");
            return;
        }
        const WORKING_BYTES: usize = 256 * 1024;
        const ROUNDS: usize = 5;
        const ITERS: usize = 2000;
        println!(
            "Dot microbench (working set row+x <= {WORKING_BYTES} bytes, L2-resident; GB/s = combined row+4*n bytes/s; median of {ROUNDS} rounds x {ITERS} dots)"
        );
        println!(
            "| type | row KiB | x KiB | total KiB | auto | avx2 GB/s | avx512 GB/s | 512/2 | max rel diff |"
        );
        println!("|---|---:|---:|---:|---|---:|---:|---:|---:|");
        let all_types = [
            (GgmlType::Q4_0, 64usize),
            (GgmlType::Q4_1, 64),
            (GgmlType::Q5_0, 64),
            (GgmlType::Q5_1, 64),
            (GgmlType::Q8_0, 64),
            (GgmlType::Q8_1, 64),
            (GgmlType::Q2_K, 32),
            (GgmlType::Q3_K, 32),
            (GgmlType::Q4_K, 32),
            (GgmlType::Q5_K, 32),
            (GgmlType::Q6_K, 32),
            (GgmlType::Q8_K, 32),
            (GgmlType::IQ4_NL, 64),
            (GgmlType::IQ4_XS, 32),
            (GgmlType::MXFP4, 64),
            (GgmlType::NVFP4, 64),
            (GgmlType::Q1_0, 64),
            (GgmlType::Q2_0, 64),
            (GgmlType::TQ2_0, 32),
            (GgmlType::TQ1_0, 32),
            (GgmlType::PTQ1_0, 64),
            (GgmlType::IQ2_XXS, 32),
            (GgmlType::IQ2_XS, 32),
            (GgmlType::IQ2_S, 32),
            (GgmlType::IQ3_XXS, 32),
            (GgmlType::IQ3_S, 32),
            (GgmlType::IQ1_S, 32),
            (GgmlType::IQ1_M, 32),
            (GgmlType::F32, 0),
            (GgmlType::F16, 0),
            (GgmlType::BF16, 0),
            (GgmlType::I8, 0),
            (GgmlType::I16, 0),
            (GgmlType::I32, 0),
        ];
        for (ti, &(ty, _)) in all_types.iter().enumerate() {
            let ts = ty.type_size();
            let bs = ty.block_size();
            let blocks = (WORKING_BYTES / (ts + 4 * bs)).max(1);
            let n = blocks * bs;
            let seed = 0x1234_5678_9abc_def0u64 ^ (ti as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let row = encode_f32(&random_f32s(n, seed, 1.5), ty).unwrap();
            let x = random_f32s(n, seed ^ 0x5555_aaaa_5555_aaaa, 1.0);
            let total_bytes = row.len() + 4 * n;
            let mut results = Vec::new();
            for backend in [SimdBackend::Avx2, SimdBackend::Avx512] {
                if !avail.contains(&backend) {
                    results.push(None);
                    continue;
                }
                let mut samples = Vec::with_capacity(ROUNDS);
                for _ in 0..ROUNDS {
                    let t0 = Instant::now();
                    let mut sink = 0f64;
                    for _ in 0..ITERS {
                        let v = try_dot_at(backend, ty, &row, &x).unwrap();
                        sink += v as f64;
                    }
                    let ns = t0.elapsed().as_secs_f64() * 1e9 / ITERS as f64;
                    std::hint::black_box(sink);
                    samples.push(ns);
                }
                samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let best_ns = samples[ROUNDS / 2];
                let gbps = total_bytes as f64 / best_ns;
                results.push(Some(gbps));
            }
            let v2 = results[0];
            let v5 = results[1];
            let ratio = match (v2, v5) {
                (Some(a), Some(b)) => format!("{:.2}x", b / a),
                _ => "-".to_string(),
            };
            let diff = match (
                try_dot_at(SimdBackend::Avx2, ty, &row, &x),
                try_dot_at(SimdBackend::Avx512, ty, &row, &x),
            ) {
                (Some(a), Some(b)) => {
                    format!("{:.2e}", (a - b).abs() / (1.0 + a.abs()))
                }
                _ => "-".to_string(),
            };
            let fmt = |v: Option<f64>| match v {
                Some(g) => format!("{g:.2}"),
                None => "-".to_string(),
            };
            let auto = if avail.contains(&SimdBackend::Avx512) {
                preferred_backend_for(SimdMode::Avx512Auto, ty)
            } else if avail.contains(&SimdBackend::Avx2) {
                SimdBackend::Avx2
            } else {
                SimdBackend::Scalar
            };
            let auto_label = match auto {
                SimdBackend::Avx512 => "avx512",
                SimdBackend::Avx2 => "avx2",
                SimdBackend::Scalar | SimdBackend::Neon => "scalar",
            };
            println!(
                "| {} | {:.1} | {:.1} | {:.1} | {} | {} | {} | {} | {} |",
                ty.name(),
                row.len() as f64 / 1024.0,
                (4 * n) as f64 / 1024.0,
                total_bytes as f64 / 1024.0,
                auto_label,
                fmt(v2),
                fmt(v5),
                ratio,
                diff
            );
        }

        println!();
        println!(
            "Dequantize-row microbench (working set row+out <= {WORKING_BYTES} bytes; GB/s = combined row+4*out bytes/s; bit-exact = AVX2 output bits == AVX-512 output bits)"
        );
        println!("| type | row KiB | out KiB | avx2 GB/s | avx512 GB/s | 512/2 | bit-exact |");
        println!("|---|---:|---:|---:|---:|---:|---|");
        for (ti, ty) in [
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q8_0,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
        ]
        .into_iter()
        .enumerate()
        {
            let ts = ty.type_size();
            let bs = ty.block_size();
            let blocks = (WORKING_BYTES / (ts + 4 * bs)).max(1);
            let n = blocks * bs;
            let seed = 0x2468_ace0_1357_9bdfu64 ^ (ti as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let row = encode_f32(&random_f32s(n, seed, 1.5), ty).unwrap();
            let total_bytes = row.len() + 4 * n;
            let mut results = Vec::new();
            let mut outputs: Vec<Option<Vec<f32>>> = Vec::new();
            for backend in [SimdBackend::Avx2, SimdBackend::Avx512] {
                let mut out = vec![0f32; n];
                if !avail.contains(&backend) || !try_dequantize_row_at(backend, ty, &row, &mut out)
                {
                    results.push(None);
                    outputs.push(None);
                    continue;
                }
                let mut samples = Vec::with_capacity(ROUNDS);
                for _ in 0..ROUNDS {
                    let t0 = Instant::now();
                    for _ in 0..ITERS {
                        let ok = try_dequantize_row_at(backend, ty, &row, &mut out);
                        std::hint::black_box(ok);
                    }
                    let ns = t0.elapsed().as_secs_f64() * 1e9 / ITERS as f64;
                    std::hint::black_box(&out);
                    samples.push(ns);
                }
                samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let best_ns = samples[ROUNDS / 2];
                let gbps = total_bytes as f64 / best_ns;
                results.push(Some(gbps));
                outputs.push(Some(out));
            }
            let v2 = results[0];
            let v5 = results[1];
            let ratio = match (v2, v5) {
                (Some(a), Some(b)) => format!("{:.2}x", b / a),
                _ => "-".to_string(),
            };
            let exact = match (&outputs[0], &outputs[1]) {
                (Some(a), Some(b)) => {
                    let same = a
                        .iter()
                        .zip(b.iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits());
                    if same {
                        "yes"
                    } else {
                        "NO"
                    }
                }
                _ => "-",
            };
            let fmt = |v: Option<f64>| match v {
                Some(g) => format!("{g:.2}"),
                None => "-".to_string(),
            };
            println!(
                "| {} | {:.1} | {:.1} | {} | {} | {} | {} |",
                ty.name(),
                row.len() as f64 / 1024.0,
                (4 * n) as f64 / 1024.0,
                fmt(v2),
                fmt(v5),
                ratio,
                exact
            );
        }
    }
}
