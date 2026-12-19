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
}
