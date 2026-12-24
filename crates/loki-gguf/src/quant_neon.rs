//! Products of quantized rows with one vector for 64-bit ARM processors.
//!
//! NEON is part of every such processor. The weights of a group are widened from bytes to
//! `f32` and multiplied with the vector as it is, so the results differ from plain loops
//! only in the order of the additions. Matrices with blocks of 256 values usually take the
//! faster way through [`quant_batch`](crate::quant_batch).

use std::arch::aarch64::*;
use std::sync::OnceLock;

use crate::quant::{e8m0_half, f16_to_f32, GgmlType, KVALUES_IQ4NL};
use crate::quant_batch::{scales_offsets_k4, scales_q3_k};
use crate::quant_tables::KVALUES_FP4;

/// Whether the kernels are in use: always, unless `LOKI_SIMD=scalar` turns them off.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let wish = std::env::var("LOKI_SIMD").unwrap_or_default();
        let wish = wish.trim().to_ascii_lowercase();
        !matches!(wish.as_str(), "scalar" | "none" | "off" | "0")
    })
}

pub(crate) fn supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ4_NL
            | GgmlType::IQ4_XS
            | GgmlType::MXFP4
    )
}

/// The product of a row with `x`, or `None` for formats without a kernel. The caller has
/// checked that `row` holds as many values as `x`, in whole blocks.
pub(crate) fn try_dot(ty: GgmlType, row: &[u8], x: &[f32]) -> Option<f32> {
    if !supports(ty) || !enabled() {
        return None;
    }
    let (values, bytes) = (ty.block_size(), ty.type_size());
    let count = x.len() / values;
    assert!(x.len() % values == 0 && row.len() == count * bytes);
    // SAFETY: NEON is part of the architecture, and every block and its values are within
    // `row` and `x`.
    unsafe {
        Some(match ty {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => dot_floats(ty, row, x),
            _ => {
                let mut sums = Sums::new();
                for b in 0..count {
                    let block = row.as_ptr().add(b * bytes);
                    let x = x.as_ptr().add(b * values);
                    match ty {
                        GgmlType::Q4_0 => q4_0(block, x, &mut sums),
                        GgmlType::Q4_1 => q4_1(block, x, &mut sums),
                        GgmlType::Q5_0 => q5_0(block, x, &mut sums),
                        GgmlType::Q5_1 => q5_1(block, x, &mut sums),
                        GgmlType::Q8_0 => q8_0(block, x, &mut sums),
                        GgmlType::Q2_K => q2_k(block, x, &mut sums),
                        GgmlType::Q3_K => q3_k(block, x, &mut sums),
                        GgmlType::Q4_K => q45_k(block, x, &mut sums, group_q4_k),
                        GgmlType::Q5_K => q45_k(block, x, &mut sums, group_q5_k),
                        GgmlType::Q6_K => q6_k(block, x, &mut sums),
                        GgmlType::IQ4_NL => {
                            let scale = f16_to_f32(u16_at(block, 0));
                            nibbles(block.add(2), x, &KVALUES_IQ4NL, scale, &mut sums);
                        }
                        GgmlType::IQ4_XS => iq4_xs(block, x, &mut sums),
                        GgmlType::MXFP4 => {
                            nibbles(block.add(1), x, &KVALUES_FP4, e8m0_half(*block), &mut sums);
                        }
                        _ => unreachable!("checked by supports"),
                    }
                }
                vaddvq_f32(sums.total)
            }
        })
    }
}

#[inline(always)]
unsafe fn u16_at(block: *const u8, at: usize) -> u16 {
    u16::from_le_bytes([*block.add(at), *block.add(at + 1)])
}

/// Products of a group that shares a scale, and of everything so far.
struct Sums {
    parts: [float32x4_t; 4],
    plain: [float32x4_t; 2],
    total: float32x4_t,
}

impl Sums {
    #[inline(always)]
    unsafe fn new() -> Self {
        let zero = vdupq_n_f32(0.0);
        Self {
            parts: [zero; 4],
            plain: [zero; 2],
            total: zero,
        }
    }

    /// Add the products of 16 values.
    #[inline(always)]
    unsafe fn add(&mut self, weights: int8x16_t, x: *const f32) {
        let low = vmovl_s8(vget_low_s8(weights));
        let high = vmovl_high_s8(weights);
        let weights = [
            vmovl_s16(vget_low_s16(low)),
            vmovl_high_s16(low),
            vmovl_s16(vget_low_s16(high)),
            vmovl_high_s16(high),
        ];
        for (i, weights) in weights.into_iter().enumerate() {
            let x = vld1q_f32(x.add(4 * i));
            self.parts[i] = vfmaq_f32(self.parts[i], vcvtq_f32_s32(weights), x);
        }
    }

    /// Add 16 values to the sum that an offset is multiplied with.
    #[inline(always)]
    unsafe fn add_plain(&mut self, x: *const f32) {
        let (a, b) = (vld1q_f32(x), vld1q_f32(x.add(4)));
        let (c, d) = (vld1q_f32(x.add(8)), vld1q_f32(x.add(12)));
        self.plain[0] = vaddq_f32(self.plain[0], vaddq_f32(a, b));
        self.plain[1] = vaddq_f32(self.plain[1], vaddq_f32(c, d));
    }

    /// End a group whose weights are the values times `scale`.
    #[inline(always)]
    unsafe fn scale(&mut self, scale: f32) {
        let [a, b, c, d] = self.parts;
        let sum = vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d));
        self.total = vfmaq_n_f32(self.total, sum, scale);
        self.parts = [vdupq_n_f32(0.0); 4];
    }

    /// The same, plus `offset`.
    #[inline(always)]
    unsafe fn scale_offset(&mut self, scale: f32, offset: f32) {
        self.scale(scale);
        let sum = vaddq_f32(self.plain[0], self.plain[1]);
        self.total = vfmaq_n_f32(self.total, sum, offset);
        self.plain = [vdupq_n_f32(0.0); 2];
    }
}

/// The lower and the upper halves of 16 bytes.
#[inline(always)]
unsafe fn halves(bytes: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
    (vandq_u8(bytes, vdupq_n_u8(0xF)), vshrq_n_u8::<4>(bytes))
}

/// 16 where a bit is set, for 16 bits.
#[inline(always)]
unsafe fn sixteens(bits: *const u8) -> uint8x16_t {
    let bits = vcombine_u8(vdup_n_u8(*bits), vdup_n_u8(*bits.add(1)));
    let each = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
    vandq_u8(vtstq_u8(bits, each), vdupq_n_u8(16))
}

#[inline(always)]
unsafe fn less(bytes: uint8x16_t, by: i8) -> int8x16_t {
    vsubq_s8(vreinterpretq_s8_u8(bytes), vdupq_n_s8(by))
}

#[inline(always)]
unsafe fn q4_0(block: *const u8, x: *const f32, sums: &mut Sums) {
    let (low, high) = halves(vld1q_u8(block.add(2)));
    sums.add(less(low, 8), x);
    sums.add(less(high, 8), x.add(16));
    sums.scale(f16_to_f32(u16_at(block, 0)));
}

#[inline(always)]
unsafe fn q4_1(block: *const u8, x: *const f32, sums: &mut Sums) {
    let (low, high) = halves(vld1q_u8(block.add(4)));
    sums.add(vreinterpretq_s8_u8(low), x);
    sums.add(vreinterpretq_s8_u8(high), x.add(16));
    sums.add_plain(x);
    sums.add_plain(x.add(16));
    sums.scale_offset(f16_to_f32(u16_at(block, 0)), f16_to_f32(u16_at(block, 2)));
}

#[inline(always)]
unsafe fn q5_0(block: *const u8, x: *const f32, sums: &mut Sums) {
    let (low, high) = halves(vld1q_u8(block.add(6)));
    sums.add(less(vorrq_u8(low, sixteens(block.add(2))), 16), x);
    sums.add(less(vorrq_u8(high, sixteens(block.add(4))), 16), x.add(16));
    sums.scale(f16_to_f32(u16_at(block, 0)));
}

#[inline(always)]
unsafe fn q5_1(block: *const u8, x: *const f32, sums: &mut Sums) {
    let (low, high) = halves(vld1q_u8(block.add(8)));
    sums.add(
        vreinterpretq_s8_u8(vorrq_u8(low, sixteens(block.add(4)))),
        x,
    );
    let high = vorrq_u8(high, sixteens(block.add(6)));
    sums.add(vreinterpretq_s8_u8(high), x.add(16));
    sums.add_plain(x);
    sums.add_plain(x.add(16));
    sums.scale_offset(f16_to_f32(u16_at(block, 0)), f16_to_f32(u16_at(block, 2)));
}

#[inline(always)]
unsafe fn q8_0(block: *const u8, x: *const f32, sums: &mut Sums) {
    let weights = block.add(2).cast::<i8>();
    sums.add(vld1q_s8(weights), x);
    sums.add(vld1q_s8(weights.add(16)), x.add(16));
    sums.scale(f16_to_f32(u16_at(block, 0)));
}

/// 32 indices of four bits into a table; the lower halves come first.
#[inline(always)]
unsafe fn nibbles(
    indices: *const u8,
    x: *const f32,
    table: &[i8; 16],
    scale: f32,
    sums: &mut Sums,
) {
    let table = vld1q_s8(table.as_ptr());
    let (low, high) = halves(vld1q_u8(indices));
    sums.add(vqtbl1q_s8(table, low), x);
    sums.add(vqtbl1q_s8(table, high), x.add(16));
    sums.scale(scale);
}

/// `bytes >> by`.
#[inline(always)]
unsafe fn down(bytes: uint8x16_t, by: usize) -> uint8x16_t {
    vshlq_u8(bytes, vdupq_n_s8(-(by as i8)))
}

/// `value` where the bit is set.
#[inline(always)]
unsafe fn where_set(bytes: uint8x16_t, bit: usize, value: u8) -> uint8x16_t {
    vandq_u8(vtstq_u8(bytes, vdupq_n_u8(1 << bit)), vdupq_n_u8(value))
}

/// Group `g` of 16 values of a block, from 0 to 3.
#[inline(always)]
pub(crate) unsafe fn group_q2_k(block: *const u8, g: usize) -> uint8x16_t {
    let q = vld1q_u8(block.add(16 + 32 * (g / 8) + 16 * (g % 2)));
    vandq_u8(down(q, 2 * (g / 2 % 4)), vdupq_n_u8(3))
}

/// From 0 to 7, for -4 to 3.
#[inline(always)]
pub(crate) unsafe fn group_q3_k(block: *const u8, g: usize) -> uint8x16_t {
    let q = vld1q_u8(block.add(32 + 32 * (g / 8) + 16 * (g % 2)));
    let q = vandq_u8(down(q, 2 * (g / 2 % 4)), vdupq_n_u8(3));
    vorrq_u8(q, where_set(vld1q_u8(block.add(16 * (g % 2))), g / 2, 4))
}

/// From 0 to 15.
#[inline(always)]
pub(crate) unsafe fn group_q4_k(block: *const u8, g: usize) -> uint8x16_t {
    let (low, high) = halves(vld1q_u8(block.add(16 + 32 * (g / 4) + 16 * (g % 2))));
    if g / 2 % 2 == 0 {
        low
    } else {
        high
    }
}

/// From 0 to 31.
#[inline(always)]
pub(crate) unsafe fn group_q5_k(block: *const u8, g: usize) -> uint8x16_t {
    // The lower four bits are stored like all of Q4_K, 32 bytes further on.
    let q = group_q4_k(block.add(32), g);
    vorrq_u8(
        q,
        where_set(vld1q_u8(block.add(16 + 16 * (g % 2))), g / 2, 16),
    )
}

/// From 0 to 63, for -32 to 31.
#[inline(always)]
pub(crate) unsafe fn group_q6_k(block: *const u8, g: usize) -> uint8x16_t {
    let (half, part, l0) = (g / 8, g % 8 / 2, 16 * (g % 2));
    let (low, high) = halves(vld1q_u8(block.add(64 * half + 32 * (part % 2) + l0)));
    let q = if part < 2 { low } else { high };
    let top = down(vld1q_u8(block.add(128 + 32 * half + l0)), 2 * part);
    vorrq_u8(q, vshlq_n_u8::<4>(vandq_u8(top, vdupq_n_u8(3))))
}

/// From -127 to 113.
#[inline(always)]
pub(crate) unsafe fn group_iq4_xs(block: *const u8, g: usize) -> int8x16_t {
    let (low, high) = halves(vld1q_u8(block.add(8 + 16 * (g / 2))));
    let indices = if g % 2 == 0 { low } else { high };
    vqtbl1q_s8(vld1q_s8(KVALUES_IQ4NL.as_ptr()), indices)
}

#[inline(always)]
unsafe fn iq4_xs(block: *const u8, x: *const f32, sums: &mut Sums) {
    let (scale, high) = (f16_to_f32(u16_at(block, 0)), u16_at(block, 2));
    for j in 0..8 {
        let step = (*block.add(4 + j / 2) >> (4 * (j % 2))) & 0xF;
        let step = i32::from(step | ((high >> (2 * j)) as u8 & 3) << 4) - 32;
        for g in [2 * j, 2 * j + 1] {
            sums.add(group_iq4_xs(block, g), x.add(16 * g));
        }
        sums.scale(step as f32 * scale);
    }
}

#[inline(always)]
unsafe fn q2_k(block: *const u8, x: *const f32, sums: &mut Sums) {
    let scale = f16_to_f32(u16_at(block, 80));
    let offset = f16_to_f32(u16_at(block, 82));
    for g in 0..16 {
        let x = x.add(16 * g);
        sums.add(vreinterpretq_s8_u8(group_q2_k(block, g)), x);
        sums.add_plain(x);
        let (step, less) = (*block.add(g) & 0xF, *block.add(g) >> 4);
        sums.scale_offset(f32::from(step) * scale, f32::from(less) * -offset);
    }
}

#[inline(always)]
unsafe fn q3_k(block: *const u8, x: *const f32, sums: &mut Sums) {
    let scale = f16_to_f32(u16_at(block, 108));
    let steps = scales_q3_k(std::slice::from_raw_parts(block.add(96), 12));
    for (g, step) in steps.into_iter().enumerate() {
        sums.add(less(group_q3_k(block, g), 4), x.add(16 * g));
        sums.scale(f32::from(step) * scale);
    }
}

/// Q4_K and Q5_K: a step and an offset for 32 values.
#[inline(always)]
unsafe fn q45_k(
    block: *const u8,
    x: *const f32,
    sums: &mut Sums,
    group: unsafe fn(*const u8, usize) -> uint8x16_t,
) {
    let (scale, offset) = (f16_to_f32(u16_at(block, 0)), f16_to_f32(u16_at(block, 2)));
    let (steps, offsets) = scales_offsets_k4(std::slice::from_raw_parts(block.add(4), 12));
    let (steps, offsets) = (steps.to_le_bytes(), offsets.to_le_bytes());
    for j in 0..8 {
        for g in [2 * j, 2 * j + 1] {
            let x = x.add(16 * g);
            sums.add(vreinterpretq_s8_u8(group(block, g)), x);
            sums.add_plain(x);
        }
        let (step, less) = (f32::from(steps[j]), f32::from(offsets[j]));
        sums.scale_offset(step * scale, less * -offset);
    }
}

#[inline(always)]
unsafe fn q6_k(block: *const u8, x: *const f32, sums: &mut Sums) {
    let scale = f16_to_f32(u16_at(block, 208));
    for g in 0..16 {
        sums.add(less(group_q6_k(block, g), 32), x.add(16 * g));
        sums.scale(f32::from(*block.add(192 + g) as i8) * scale);
    }
}

/// Four numbers of 16 bits as `f32`.
#[inline(always)]
unsafe fn half(bits: uint16x4_t) -> float32x4_t {
    let out: float32x4_t;
    // The intrinsic is not stable in the oldest supported Rust. The instruction is part of
    // every 64-bit ARM processor.
    std::arch::asm!(
        "fcvtl {0:v}.4s, {1:v}.4h",
        lateout(vreg) out,
        in(vreg) bits,
        options(pure, nomem, nostack, preserves_flags),
    );
    out
}

unsafe fn dot_floats(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    let whole = x.len() / 16 * 16;
    let (at, size) = (row.as_ptr(), ty.type_size());
    let mut sums = [vdupq_n_f32(0.0); 4];
    for i in (0..whole).step_by(16) {
        for (k, sum) in sums.iter_mut().enumerate() {
            let at = at.add(size * (i + 4 * k));
            let weights = match ty {
                GgmlType::F32 => vreinterpretq_f32_u8(vld1q_u8(at)),
                _ => {
                    let bits = vreinterpret_u16_u8(vld1_u8(at));
                    match ty {
                        GgmlType::F16 => half(bits),
                        _ => vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(bits))),
                    }
                }
            };
            *sum = vfmaq_f32(*sum, weights, vld1q_f32(x.as_ptr().add(i + 4 * k)));
        }
    }
    let [a, b, c, d] = sums;
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
    for (i, x) in x.iter().enumerate().skip(whole) {
        let at = at.add(size * i);
        let weight = match ty {
            GgmlType::F32 => f32::from_le_bytes(*at.cast::<[u8; 4]>()),
            GgmlType::F16 => f16_to_f32(u16_at(at, 0)),
            _ => f32::from_bits(u32::from(u16_at(at, 0)) << 16),
        };
        sum += weight * x;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dequantize_row;
    use crate::quant_batch::tests::Noise;

    const TYPES: [GgmlType; 16] = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::IQ4_NL,
        GgmlType::IQ4_XS,
        GgmlType::MXFP4,
    ];

    #[test]
    fn products_agree_with_decoded_rows() {
        let mut noise = Noise(0x0123_4567_89ab_cdef);
        for ty in TYPES {
            assert!(supports(ty));
            for blocks in [1, 2, 7, 35] {
                let len = blocks * ty.block_size();
                let row = noise.row(ty, blocks);
                let x = noise.vector(len);
                let mut weights = vec![0f32; len];
                dequantize_row(ty, &row, &mut weights).unwrap();
                let want: f64 = weights
                    .iter()
                    .zip(&x)
                    .map(|(w, x)| f64::from(*w) * f64::from(*x))
                    .sum();
                let most = weights.iter().fold(0f64, |m, w| m.max(f64::from(w.abs())));
                let got = f64::from(try_dot(ty, &row, &x).unwrap());
                let bound = 2e-6 * most * len as f64;
                assert!(
                    (got - want).abs() <= bound,
                    "{ty:?}, {blocks} blocks: {got} instead of {want}"
                );
            }
        }
    }

    /// `cargo test --release -p loki-gguf row_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn row_speed() {
        const LEN: usize = 4096;
        const ROWS: usize = 256;
        let mut noise = Noise(1);
        for ty in TYPES {
            let data = noise.row(ty, ROWS * LEN / ty.block_size());
            let x = noise.vector(LEN);
            let start = std::time::Instant::now();
            let mut sum = 0.0;
            for _ in 0..8 {
                for row in data.chunks_exact(data.len() / ROWS) {
                    sum += try_dot(ty, row, &x).unwrap();
                }
            }
            std::hint::black_box(sum);
            let work = (8 * ROWS * LEN) as f64 / 1e9;
            let speed = work / start.elapsed().as_secs_f64();
            println!("{ty:?}: {speed:.1} billion products per second");
        }
    }
}
