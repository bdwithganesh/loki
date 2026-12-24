//! Products of quantized rows for processors that multiply and add bytes.
//!
//! The weights of the formats with blocks of 256 values are small numbers times an integer
//! step per 16 or 32 of them, so they fit into bytes. A value of a vector has 16 bits and
//! goes through the instruction as two bytes: `x = 256 * upper + lower`. All sums up to a
//! whole block are integers without any rounding.
//!
//! One instruction multiplies 16 pairs, where the products of 16-bit numbers on ARM take
//! four. Everything but the kernel is tested on all processors.

use super::{
    scales_offsets_k4, scales_q3_k, u16_at, u32_at, VectorBatch, BATCH_ROWS, BLOCK, GROUP, STEP,
    TILE,
};
use crate::quant::{f16_to_f32, GgmlType};

/// Decoded block for dot products of bytes: a weight is `values[i]` times the step of
/// its group in units of `scale`, minus the offset of its group.
#[repr(align(64))]
#[derive(Clone, Copy)]
pub(super) struct Block {
    values: [u8; BLOCK],
    steps: [i32; BLOCK / GROUP],
    offsets: [f32; BLOCK / GROUP],
    scale: f32,
    /// Sum of all values times their steps.
    sum: i32,
}

const EMPTY: Block = Block {
    values: [0; BLOCK],
    steps: [0; BLOCK / GROUP],
    offsets: [0.0; BLOCK / GROUP],
    scale: 0.0,
    sum: 0,
};

/// Products of four blocks with the same block of up to [`TILE`] vectors, added to a
/// sum per vector and row.
pub(super) type Products = unsafe fn(
    rows: &[&Block; BATCH_ROWS],
    vectors: &[Input<'_>],
    wide: bool,
    totals: &mut [[f32; BATCH_ROWS]],
);

/// A block of a vector.
#[derive(Clone, Copy)]
pub(super) struct Input<'a> {
    values: &'a [i16; BLOCK],
    scale: f32,
    sums: &'a [f32; BLOCK / GROUP],
}

/// Decoded blocks and results, reused between calls.
#[derive(Default)]
pub(super) struct Scratch {
    blocks: Vec<Block>,
    totals: Vec<[f32; BATCH_ROWS]>,
}

impl Scratch {
    /// The same as [`dot_rows`](super::dot_rows), which checks the arguments: products per
    /// member and row.
    pub(super) fn dot_rows(
        &mut self,
        ty: GgmlType,
        rows: [&[u8]; BATCH_ROWS],
        vectors: &VectorBatch,
        members: &[usize],
        products: Products,
    ) -> &[[f32; BATCH_ROWS]] {
        let blocks = vectors.len / BLOCK;
        let block_bytes = ty.type_size();
        let wide = wide_steps(ty);
        self.blocks.resize(STEP * BATCH_ROWS, EMPTY);
        self.totals.clear();
        self.totals.resize(members.len(), [0.0; BATCH_ROWS]);
        for at in (0..blocks).step_by(STEP) {
            let count = STEP.min(blocks - at);
            for (r, row) in rows.iter().enumerate() {
                for b in 0..count {
                    let block = &row[(at + b) * block_bytes..(at + b + 1) * block_bytes];
                    decode(ty, block, &mut self.blocks[r * STEP + b]);
                }
            }
            for (members, totals) in members.chunks(TILE).zip(self.totals.chunks_mut(TILE)) {
                for b in 0..count {
                    let rows = std::array::from_fn(|r| &self.blocks[r * STEP + b]);
                    // Unused places repeat the last vector.
                    let tile: [Input; TILE] = std::array::from_fn(|i| {
                        let index = members[i.min(members.len() - 1)] * blocks + at + b;
                        Input {
                            // SAFETY: `block` checks the index, a block has 256 values.
                            values: unsafe { &*vectors.block(index).cast() },
                            scale: vectors.scales[index],
                            sums: &vectors.sums[index].0,
                        }
                    });
                    // SAFETY: the caller chose products that this processor has.
                    unsafe { products(&rows, &tile[..members.len()], wide, totals) };
                }
            }
        }
        &self.totals
    }
}

/// Whether two groups of 16 values always share a step.
fn wide_steps(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::IQ4_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ1_S
    )
}

/// Decode a block. Signed weights are moved up to make them positive, and the offset of
/// their group takes that back.
fn decode(ty: GgmlType, block: &[u8], out: &mut Block) {
    let raised = steps(ty, block, out);
    if raised != 0 {
        for (offset, step) in out.offsets.iter_mut().zip(&out.steps) {
            *offset = (raised * step) as f32 * out.scale;
        }
    }
    #[cfg(target_arch = "aarch64")]
    arm::values(ty, block, out);
    #[cfg(not(target_arch = "aarch64"))]
    values(ty, block, raised, out);
}

/// The scale, the steps and the offsets of a block. The result is what its weights are
/// moved up by, instead of an offset.
#[inline(always)]
fn steps(ty: GgmlType, block: &[u8], out: &mut Block) -> i32 {
    let steps = &mut out.steps;
    let first = f16_to_f32(u16_at(block, 0));
    out.scale = first;
    // Formats with grids have odd steps.
    let odd = |step: u32| 2 * step as i32 + 1;
    let nibble = |at: usize, i: usize| u32::from(block[at + i / 2] >> (4 * (i % 2)) & 0xF);
    match ty {
        GgmlType::Q2_K => {
            out.scale = f16_to_f32(u16_at(block, 80));
            let offset_scale = f16_to_f32(u16_at(block, 82));
            for g in 0..16 {
                steps[g] = i32::from(block[g] & 0xF);
                out.offsets[g] = f32::from(block[g] >> 4) * offset_scale;
            }
            return 0;
        }
        GgmlType::Q3_K => {
            out.scale = f16_to_f32(u16_at(block, 108));
            *steps = scales_q3_k(&block[96..108]).map(i32::from);
            return 4;
        }
        GgmlType::Q4_K | GgmlType::Q5_K => {
            let offset_scale = f16_to_f32(u16_at(block, 2));
            let (packed_steps, offsets) = scales_offsets_k4(&block[4..16]);
            let (packed_steps, offsets) = (packed_steps.to_le_bytes(), offsets.to_le_bytes());
            for g in 0..16 {
                steps[g] = i32::from(packed_steps[g / 2]);
                out.offsets[g] = f32::from(offsets[g / 2]) * offset_scale;
            }
            return 0;
        }
        GgmlType::Q6_K => {
            out.scale = f16_to_f32(u16_at(block, 208));
            for (step, &byte) in steps.iter_mut().zip(&block[192..208]) {
                *step = i32::from(byte as i8);
            }
            return 32;
        }
        GgmlType::IQ4_XS => {
            let high = u32::from(u16_at(block, 2));
            for g in 0..16 {
                let j = g / 2;
                steps[g] = (nibble(4, j) | (high >> (2 * j) & 3) << 4) as i32 - 32;
            }
            return 127;
        }
        GgmlType::IQ2_XXS => {
            out.scale = first * 0.125;
            for g in 0..16 {
                steps[g] = odd(u32_at(block, 6 + 8 * (g / 2)) >> 28);
            }
        }
        GgmlType::IQ2_XS | GgmlType::IQ2_S => {
            out.scale = first * 0.125;
            let at = if ty == GgmlType::IQ2_XS { 66 } else { 74 };
            for g in 0..16 {
                steps[g] = odd(nibble(at, g));
            }
        }
        GgmlType::IQ3_XXS => {
            out.scale = first * 0.25;
            for g in 0..16 {
                steps[g] = odd(u32_at(block, 66 + 4 * (g / 2)) >> 28);
            }
        }
        GgmlType::IQ3_S => {
            for g in 0..16 {
                steps[g] = odd(nibble(106, g / 2));
            }
        }
        GgmlType::IQ1_S => {
            out.scale = first * 0.125;
            for g in 0..16 {
                steps[g] = odd(u32::from(u16_at(block, 34 + 2 * (g / 2)) >> 12 & 7));
            }
        }
        GgmlType::IQ1_M => {
            let words: [u16; 4] = std::array::from_fn(|k| u16_at(block, 48 + 2 * k));
            let bits = (words[0] >> 12)
                | (words[1] >> 8 & 0x00f0)
                | (words[2] >> 4 & 0x0f00)
                | (words[3] & 0xf000);
            out.scale = f16_to_f32(bits) * 0.125;
            for g in 0..16 {
                steps[g] = odd(u32::from(words[g / 4] >> (3 * (g % 4)) & 7));
            }
        }
        _ => unreachable!("checked by min_vectors"),
    }
    64
}

/// The values of a block and the sum of the weights, for tests on other processors.
#[cfg(not(target_arch = "aarch64"))]
fn values(ty: GgmlType, block: &[u8], raised: i32, out: &mut Block) {
    let mut weights = [0i16; BLOCK];
    super::decode_portable(ty, block, &mut weights);
    out.sum = 0;
    for (i, weight) in weights.into_iter().enumerate() {
        let step = out.steps[i / GROUP];
        let value = i32::from(weight).checked_div(step).unwrap_or(0) + raised;
        out.values[i] = u8::try_from(value).expect("weights fit into bytes");
        out.sum += value * step;
    }
}

/// Products of bytes without vector instructions, the reference for the others.
#[cfg(test)]
unsafe fn plain(
    rows: &[&Block; BATCH_ROWS],
    vectors: &[Input<'_>],
    _wide: bool,
    totals: &mut [[f32; BATCH_ROWS]],
) {
    for (vector, totals) in vectors.iter().zip(totals) {
        for (row, total) in rows.iter().zip(totals) {
            let (mut high, mut low) = (0i32, 0i32);
            for i in 0..BLOCK {
                let x = vector.values[i] as u16 ^ 0x8000;
                let weight = row.steps[i / GROUP] * i32::from(row.values[i]);
                high += weight * i32::from(x >> 8);
                low += weight * i32::from(x & 0xff);
            }
            let sum = i64::from(high - 128 * row.sum) * 256 + i64::from(low);
            let mut offset = 0.0;
            for (sum, by) in vector.sums.iter().zip(&row.offsets) {
                offset += sum * by;
            }
            *total += sum as f32 * (row.scale * vector.scale) - offset;
        }
    }
}

/// Products of bytes for ARM processors.
#[cfg(target_arch = "aarch64")]
pub(super) mod arm {
    use super::{u16_at, u32_at, Block, Input, BATCH_ROWS, BLOCK, GROUP, TILE};
    use crate::quant::GgmlType;
    use crate::quant_neon::{
        group_iq4_xs, group_q2_k, group_q3_k, group_q4_k, group_q5_k, group_q6_k,
    };
    use crate::quant_tables::{
        IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    };
    use std::arch::aarch64::*;

    /// The values of a block whose steps are known, and the sum of its weights.
    pub(super) fn values(ty: GgmlType, block: &[u8], out: &mut Block) {
        assert_eq!(block.len(), ty.type_size());
        let at = block.as_ptr();
        // SAFETY: NEON is part of the architecture, and the block is complete.
        unsafe {
            match ty {
                GgmlType::Q2_K => fill(out, |g| group_q2_k(at, g)),
                GgmlType::Q3_K => fill(out, |g| group_q3_k(at, g)),
                GgmlType::Q4_K => fill(out, |g| group_q4_k(at, g)),
                GgmlType::Q5_K => fill(out, |g| group_q5_k(at, g)),
                GgmlType::Q6_K => fill(out, |g| group_q6_k(at, g)),
                GgmlType::IQ4_XS => {
                    let raise = vdupq_n_u8(127);
                    fill(out, |g| {
                        vaddq_u8(vreinterpretq_u8_s8(group_iq4_xs(at, g)), raise)
                    });
                }
                GgmlType::IQ1_S | GgmlType::IQ1_M => fill(out, |g| {
                    let (first, second) =
                        (ternary(ty, block, 2 * g), ternary(ty, block, 2 * g + 1));
                    // -1, 0 or 1 in units of an eighth, one more or less, and 64.
                    let grid = vcombine_u8(vcreate_u8(first.0), vcreate_u8(second.0));
                    let raise = |down: bool| vdup_n_u8(if down { 63 } else { 65 });
                    let raise = vcombine_u8(raise(first.1), raise(second.1));
                    vaddq_u8(vshlq_n_u8::<3>(grid), raise)
                }),
                _ => {
                    let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
                    fill(out, |g| {
                        let (first, second) = (grid(ty, block, 2 * g), grid(ty, block, 2 * g + 1));
                        let grid = vcombine_u8(vcreate_u8(first.0), vcreate_u8(second.0));
                        let signs = vcombine_u8(vdup_n_u8(first.1), vdup_n_u8(second.1));
                        // 64 plus the value, or minus it where its sign is set.
                        let raise = vdupq_n_u8(64);
                        vbslq_u8(
                            vtstq_u8(signs, bits),
                            vsubq_u8(raise, grid),
                            vaddq_u8(raise, grid),
                        )
                    });
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn fill(out: &mut Block, group: impl Fn(usize) -> uint8x16_t) {
        out.sum = 0;
        for g in 0..BLOCK / GROUP {
            let values = group(g);
            vst1q_u8(out.values.as_mut_ptr().add(GROUP * g), values);
            out.sum += i32::from(vaddlvq_u8(values)) * out.steps[g];
        }
    }

    /// Eight values, and a bit for each that is negative.
    #[inline(always)]
    fn grid(ty: GgmlType, block: &[u8], i: usize) -> (u64, u8) {
        let at = |at: usize| usize::from(block[at]);
        let pair = |low: u32, high: u32| u64::from(low) | u64::from(high) << 32;
        match ty {
            GgmlType::IQ2_XXS => {
                let signs = u32_at(block, 6 + 8 * (i / 4)) >> (7 * (i % 4)) & 127;
                let index = at(2 + 8 * (i / 4) + i % 4);
                (IQ2XXS_GRID[index], KSIGNS_IQ2XS[signs as usize])
            }
            GgmlType::IQ2_XS => {
                let word = usize::from(u16_at(block, 2 + 2 * i));
                (IQ2XS_GRID[word & 511], KSIGNS_IQ2XS[word >> 9])
            }
            GgmlType::IQ2_S => {
                let high = at(66 + i / 4) >> (2 * (i % 4)) & 3;
                (IQ2S_GRID[at(2 + i) | high << 8], block[34 + i])
            }
            GgmlType::IQ3_XXS => {
                let signs = u32_at(block, 66 + 4 * (i / 4)) >> (7 * (i % 4)) & 127;
                let (low, high) = (at(2 + 2 * i), at(3 + 2 * i));
                let grid = pair(IQ3XXS_GRID[low], IQ3XXS_GRID[high]);
                (grid, KSIGNS_IQ2XS[signs as usize])
            }
            _ => {
                let high = at(66 + i / 4) >> (2 * (i % 4));
                let low = IQ3S_GRID[at(2 + 2 * i) | (high & 1) << 8];
                let high = IQ3S_GRID[at(3 + 2 * i) | (high >> 1 & 1) << 8];
                (pair(low, high), block[74 + i])
            }
        }
    }

    /// Eight values -1, 0 or 1, and whether they are shifted down instead of up.
    #[inline(always)]
    fn ternary(ty: GgmlType, block: &[u8], i: usize) -> (u64, bool) {
        if ty == GgmlType::IQ1_S {
            let word = u16_at(block, 34 + 2 * (i / 4));
            let index = usize::from(block[2 + i]) | usize::from(word >> (3 * (i % 4)) & 7) << 8;
            (IQ1S_GRID[index], word >> 15 != 0)
        } else {
            let extra = block[32 + i / 2] >> (4 * (i % 2));
            let index = usize::from(block[i]) | usize::from(extra & 7) << 8;
            (IQ1S_GRID[index], extra & 8 != 0)
        }
    }

    /// Add the products of 16 pairs of bytes in groups of four.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn udot(mut sums: uint32x4_t, a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
        // The intrinsic is not stable in the oldest supported Rust.
        std::arch::asm!(
            "udot {0:v}.4s, {1:v}.16b, {2:v}.16b",
            inout(vreg) sums,
            in(vreg) a,
            in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
        sums
    }

    /// # Safety
    /// The processor needs dot products. `totals` has a place for every vector.
    #[target_feature(enable = "neon,dotprod")]
    pub(in super::super) unsafe fn products(
        rows: &[&Block; BATCH_ROWS],
        vectors: &[Input<'_>],
        wide: bool,
        totals: &mut [[f32; BATCH_ROWS]],
    ) {
        const { assert!(TILE == 4) };
        // Two vectors and four rows have their sums in 16 of the 32 registers.
        for (vectors, totals) in vectors.chunks(2).zip(totals.chunks_mut(2)) {
            match (vectors.len(), wide) {
                (2, false) => tile::<2, false>(rows, vectors, totals),
                (2, true) => tile::<2, true>(rows, vectors, totals),
                (_, false) => tile::<1, false>(rows, vectors, totals),
                (_, true) => tile::<1, true>(rows, vectors, totals),
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn tile<const V: usize, const WIDE: bool>(
        rows: &[&Block; BATCH_ROWS],
        vectors: &[Input<'_>],
        totals: &mut [[f32; BATCH_ROWS]],
    ) {
        let zero = vdupq_n_u32(0);
        let mut high = [[zero; BATCH_ROWS]; V];
        let mut low = [[zero; BATCH_ROWS]; V];
        let top = vdupq_n_u8(0x80);
        // The bytes of 16 values: the upper ones moved up by 128, and the lower ones.
        let split = |v: usize, g: usize| {
            let at = vectors.get_unchecked(v).values.as_ptr().add(GROUP * g);
            let first = vreinterpretq_u8_s16(vld1q_s16(at));
            let second = vreinterpretq_u8_s16(vld1q_s16(at.add(8)));
            let upper = veorq_u8(vuzp2q_u8(first, second), top);
            (upper, vuzp1q_u8(first, second))
        };
        let groups = if WIDE { 2 } else { 1 };
        for g in (0..16).step_by(groups) {
            let mut x = [[(top, top); 2]; V];
            for v in 0..V {
                for k in 0..groups {
                    x[v][k] = split(v, g + k);
                }
            }
            for r in 0..BATCH_ROWS {
                let row = rows.get_unchecked(r);
                let step = vld1q_dup_u32(row.steps.as_ptr().add(g).cast());
                let mut w = [top; 2];
                for k in 0..groups {
                    w[k] = vld1q_u8(row.values.as_ptr().add(GROUP * (g + k)));
                }
                for v in 0..V {
                    let (mut upper, mut lower) = (zero, zero);
                    for k in 0..groups {
                        upper = udot(upper, w[k], x[v][k].0);
                        lower = udot(lower, w[k], x[v][k].1);
                    }
                    high[v][r] = vmlaq_u32(high[v][r], upper, step);
                    low[v][r] = vmlaq_u32(low[v][r], lower, step);
                }
            }
        }
        for v in 0..V {
            let vector = vectors.get_unchecked(v);
            for r in 0..BATCH_ROWS {
                let row = rows.get_unchecked(r);
                let high = vaddvq_u32(high[v][r]) as i32 - 128 * row.sum;
                let low = vaddvq_u32(low[v][r]) as i32;
                let sum = i64::from(high) * 256 + i64::from(low);
                let mut offset = vdupq_n_f32(0.0);
                for g in (0..16).step_by(4) {
                    let by = vld1q_f32(row.offsets.as_ptr().add(g));
                    offset = vfmaq_f32(offset, vld1q_f32(vector.sums.as_ptr().add(g)), by);
                }
                totals.get_unchecked_mut(v)[r] +=
                    sum as f32 * (row.scale * vector.scale) - vaddvq_f32(offset);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{Noise, TYPES};
    use super::*;
    use crate::quant::{dequantize_block, dequantize_row, dot_row};

    #[test]
    fn blocks_decode_to_bytes() {
        let mut noise = Noise(0x1234_5678_9abc_def1);
        for ty in TYPES {
            for _ in 0..200 {
                let block = noise.row(ty, 1);
                let mut want = [0f32; BLOCK];
                dequantize_block(ty, &block, &mut want).unwrap();
                let mut got = EMPTY;
                decode(ty, &block, &mut got);
                let mut sum = 0;
                for (i, &want) in want.iter().enumerate() {
                    let step = got.steps[i / GROUP];

                    let weight = i32::from(got.values[i]) * step;
                    sum += weight;
                    let value = weight as f32 * got.scale - got.offsets[i / GROUP];
                    let size = (weight as f32 * got.scale).abs();
                    assert!((value - want).abs() <= 1e-6 * size, "{ty:?} value {i}");
                    assert!(!wide_steps(ty) || got.steps[i / 32 * 2] == step);
                }
                assert_eq!(got.sum, sum);
            }
        }
    }

    #[test]
    fn products_of_bytes_agree_with_dot_row() {
        const LEN: usize = 11 * BLOCK;
        let mut kernels: Vec<(&str, Products)> = vec![("plain", plain)];
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            kernels.push(("arm", arm::products));
        }
        kernels.reverse();
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        let mut xs: Vec<Vec<f32>> = (0..6).map(|_| noise.vector(LEN)).collect();
        // One huge value must not blur the other blocks; a block may be empty, and the
        // largest values must not overflow.
        xs[1][300] = 500.0;
        xs[2][512..768].fill(0.0);
        xs[3].fill(1.0);
        xs[4].fill(-1.0);
        let mut vectors = VectorBatch::default();
        vectors.resize(xs.len(), LEN);
        for (i, x) in xs.iter().enumerate() {
            // SAFETY: there is only this thread.
            unsafe { vectors.set(i, x) };
        }
        let members = [5, 1, 3, 2, 0, 4, 1];
        for ty in TYPES {
            let mut rows: Vec<Vec<u8>> = (0..BATCH_ROWS).map(|_| noise.row(ty, 11)).collect();
            // The largest weights and steps, with valid scales.
            let size = ty.type_size();
            let example = noise.row(ty, 11);
            let scales: &[usize] = match ty {
                GgmlType::Q2_K => &[80, 81, 82, 83],
                GgmlType::Q3_K => &[108, 109],
                GgmlType::Q6_K => &[208, 209],
                GgmlType::Q4_K | GgmlType::Q5_K => &[0, 1, 2, 3],
                GgmlType::IQ1_M => &[49, 51, 53, 55],
                _ => &[0, 1],
            };
            for (i, byte) in rows[3].iter_mut().enumerate() {
                *byte = if scales.contains(&(i % size)) {
                    example[i]
                } else {
                    0xff
                };
            }
            let rows: [&[u8]; BATCH_ROWS] = std::array::from_fn(|r| &rows[r][..]);
            for (name, kernel) in &kernels {
                let mut scratch = Scratch::default();
                let all = scratch
                    .dot_rows(ty, rows, &vectors, &members, *kernel)
                    .to_vec();
                for (at, (&member, got)) in members.iter().zip(&all).enumerate() {
                    let x = &xs[member];
                    // The number of vectors makes no difference.
                    let alone = scratch.dot_rows(ty, rows, &vectors, &[member], *kernel);
                    assert_eq!(alone, [*got], "{ty:?} {name} vector {at}");
                    for (row, got) in rows.iter().zip(got) {
                        let want = dot_row(ty, row, x).unwrap();
                        let mut weights = vec![0f32; LEN];
                        dequantize_row(ty, row, &mut weights).unwrap();
                        // Half a step of every block, and the rounding of the sums.
                        let bound: f32 = weights
                            .chunks(BLOCK)
                            .zip(x.chunks(BLOCK))
                            .map(|(w, x)| {
                                let most =
                                    |v: &[f32]| v.iter().fold(0.0, |m: f32, v| m.max(v.abs()));
                                let (step, largest) = (most(x) / 32767.0, most(w));
                                let size = |(w, x): (&f32, &f32)| {
                                    w.abs() * 0.5 * step + 2e-6 * largest * x.abs()
                                };
                                w.iter().zip(x).map(size).sum::<f32>()
                            })
                            .sum();
                        assert!(
                            (got - want).abs() <= bound,
                            "{ty:?} {name} vector {at}: {got} instead of {want}, {bound}"
                        );
                    }
                }
            }
        }
    }
}
