//! Products of quantized rows with many vectors.
//!
//! [`dot_row`](crate::quant::dot_row) decodes a row for every vector. When a
//! batch of tokens shares a matrix, the row is read and decoded only once here
//! and then multiplied with all vectors while it is in the cache.
//!
//! The formats with 256-value blocks store integers times one float scale per
//! block, so their weights decode to 16-bit integers without any loss. The
//! vectors are rounded to 16-bit integers with a scale per 256 values, which is
//! about 256 times finer than the usual 8-bit activations and close to the
//! rounding of `f32` sums. An integer product of two such vectors takes half the
//! instructions and half the memory traffic of a floating-point one.
//!
//! Every instruction set gives the same result bit for bit, except for ARM processors
//! with dot products of bytes: they take the weights as bytes with an integer step per
//! group, and the vectors as two bytes per value (module `bytes`). That is as exact, and
//! rounds the sums of the blocks in another order.

use crate::quant::{f16_to_f32, GgmlType, QuantError};
use crate::quant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
};

#[cfg(any(target_arch = "aarch64", test))]
mod bytes;

/// Rows that are decoded and multiplied together.
pub const BATCH_ROWS: usize = 4;
/// Values per scale.
const BLOCK: usize = 256;
/// Values per offset of the formats that have them.
const GROUP: usize = 16;
/// Partial sums per row and vector.
const LANES: usize = 16;
/// Blocks per step: the four decoded rows of a step take half of an L1 cache.
const STEP: usize = 8;
/// Vectors that go through the kernels together: every weight is then loaded
/// once for all of them.
const TILE: usize = 4;

/// Largest magnitude of a decoded weight. The sum of the 16 products in a lane
/// still fits into 32 bits.
const MAX_WEIGHT: i32 = 4096;
const _: () = assert!((BLOCK / LANES) as i64 * MAX_WEIGHT as i64 * 32767 <= i32::MAX as i64);

/// A cache line: vector loads that straddle two of them take twice as long.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Line<T, const N: usize>([T; N]);

/// Decoded block: weights in units of `scale`, minus the offset of their group.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Scales {
    offsets: [f32; BLOCK / GROUP],
    scale: f32,
}

const NO_SCALES: Scales = Scales {
    offsets: [0.0; BLOCK / GROUP],
    scale: 0.0,
};

/// Whether the weights of `ty` have offsets.
fn has_offsets(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q2_K | GgmlType::Q4_K | GgmlType::Q5_K)
}

/// Vectors rounded to 16-bit integers.
#[derive(Default)]
pub struct VectorBatch {
    len: usize,
    values: Vec<Line<i16, 32>>,
    scales: Vec<f32>,
    /// Sums of [`GROUP`] values, for weights with an offset.
    sums: Vec<Line<f32, 16>>,
}

impl VectorBatch {
    /// Make room for `count` vectors of `len` values, a multiple of 256.
    pub fn resize(&mut self, count: usize, len: usize) {
        assert_eq!(len % BLOCK, 0, "vectors come in blocks of {BLOCK} values");
        self.len = len;
        let blocks = count * (len / BLOCK);
        if self.scales.len() < blocks {
            self.values.resize(blocks * (BLOCK / 32), Line([0; 32]));
            self.scales.resize(blocks, 0.0);
            self.sums.resize(blocks, Line([0.0; 16]));
        }
    }

    /// Round `x` into vector `index`.
    ///
    /// # Safety
    /// No other thread may access the same vector at the same time.
    pub unsafe fn set(&self, index: usize, x: &[f32]) {
        let blocks = self.len / BLOCK;
        assert!(x.len() == self.len && (index + 1) * blocks <= self.scales.len());
        let first = index * blocks;
        for (b, x) in x.chunks_exact(BLOCK).enumerate() {
            let x: &[f32; BLOCK] = x.try_into().expect("a whole block");
            // SAFETY: in bounds as asserted, and only this thread uses them.
            let (values, scale, sums) = unsafe {
                (
                    &mut *(self.values.as_ptr().cast_mut().cast::<[i16; BLOCK]>()).add(first + b),
                    &mut *self.scales.as_ptr().cast_mut().add(first + b),
                    &mut *(self.sums.as_ptr().cast_mut().cast::<[f32; 16]>()).add(first + b),
                )
            };
            *scale = round_block(x, values, sums);
        }
    }

    fn block(&self, index: usize) -> *const i16 {
        self.values[index * (BLOCK / 32)..].as_ptr().cast()
    }
}

/// Decoded rows and partial sums, reused between calls.
#[derive(Default)]
pub struct BatchScratch {
    rows: Vec<Line<i16, 32>>,
    scales: Vec<Scales>,
    sums: Vec<Line<f32, 16>>,
    #[cfg(target_arch = "aarch64")]
    bytes: bytes::Scratch,
}

/// The number of vectors from which on [`dot_rows`] is faster than
/// [`dot_row`](crate::quant::dot_row), or `None` for formats it does not know.
pub fn min_vectors(ty: GgmlType) -> Option<usize> {
    let known = matches!(
        ty,
        GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ4_XS
            | GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_S
            | GgmlType::IQ1_M
    );
    known.then(|| match level() {
        #[cfg(target_arch = "x86_64")]
        Level::Vnni | Level::Avx512 if crate::quant_simd_avx512::decodes_i16(ty) => 2,
        // One of a few formats that `dot_row` reads as fast as this decodes them.
        #[cfg(target_arch = "aarch64")]
        _ if matches!(ty, GgmlType::Q3_K | GgmlType::IQ4_XS) => 2,
        #[cfg(target_arch = "aarch64")]
        _ => 1,
        #[cfg(not(target_arch = "aarch64"))]
        _ => 4,
    })
}

/// Multiply [`BATCH_ROWS`] rows with the vectors `members` of `vectors`:
/// `emit(position in members, products)`.
pub fn dot_rows(
    ty: GgmlType,
    rows: [&[u8]; BATCH_ROWS],
    next: [&[u8]; BATCH_ROWS],
    vectors: &VectorBatch,
    members: &[usize],
    scratch: &mut BatchScratch,
    mut emit: impl FnMut(usize, [f32; BATCH_ROWS]),
) -> Result<(), QuantError> {
    if min_vectors(ty).is_none() {
        return Err(QuantError::NotDequantizable(ty));
    }
    let blocks = vectors.len / BLOCK;
    let block_bytes = ty.type_size();
    for row in rows {
        if row.len() != blocks * block_bytes {
            return Err(QuantError::SizeMismatch {
                ty,
                numel: vectors.len,
                expected: blocks * block_bytes,
                actual: row.len(),
            });
        }
    }
    if let Some(&bad) = members
        .iter()
        .find(|&&member| (member + 1) * blocks > vectors.scales.len())
    {
        panic!("vector {bad} is outside of the batch");
    }
    let level = level();
    #[cfg(target_arch = "aarch64")]
    if level == Level::Bytes {
        let totals = scratch
            .bytes
            .dot_rows(ty, rows, vectors, members, bytes::arm::products);
        for (position, totals) in totals.iter().enumerate() {
            emit(position, *totals);
        }
        return Ok(());
    }
    scratch
        .rows
        .resize(STEP * BATCH_ROWS * (BLOCK / 32), Line([0; 32]));
    scratch.scales.resize(STEP * BATCH_ROWS, NO_SCALES);
    scratch.sums.clear();
    scratch
        .sums
        .resize(members.len() * BATCH_ROWS, Line([0.0; LANES]));
    let decoded = scratch.rows.as_mut_ptr().cast::<[i16; BLOCK]>();
    for at in (0..blocks).step_by(STEP) {
        let count = STEP.min(blocks - at);
        for (r, row) in rows.iter().enumerate() {
            for b in 0..count {
                let block = &row[(at + b) * block_bytes..(at + b + 1) * block_bytes];
                // SAFETY: `rows` holds `STEP * BATCH_ROWS` blocks.
                let out = unsafe { &mut *decoded.add(r * STEP + b) };
                let scales = decode_block(level, ty, block, out);
                scratch.scales[r * STEP + b] = scales;
            }
        }
        let weights = Weights {
            // SAFETY: as above.
            values: std::array::from_fn(|r| unsafe { decoded.add(r * STEP).cast_const() }),
            scales: std::array::from_fn(|r| &scratch.scales[r * STEP..r * STEP + count]),
            offsets: has_offsets(ty),
        };
        let vector = |member: usize| {
            let first = member * blocks + at;
            Vector {
                values: vectors.block(first).cast(),
                scales: &vectors.scales[first..first + count],
                sums: &vectors.sums[first..first + count],
            }
        };
        let (sums, _) = scratch.sums.as_chunks_mut::<BATCH_ROWS>();
        // The next rows arrive from memory while these are in use.
        let tiles = members.len().div_ceil(TILE);
        let ahead = (at * block_bytes, (at + count) * block_bytes);
        let lines = (ahead.1 - ahead.0).div_ceil(64);
        let mut line = 0;
        for (i, (members, sums)) in members.chunks(TILE).zip(sums.chunks_mut(TILE)).enumerate() {
            while line < lines * (i + 1) / tiles {
                for next in next {
                    prefetch(next, ahead.0 + 64 * line);
                }
                line += 1;
            }
            // Unused places repeat the last vector.
            let tile: [Vector; TILE] =
                std::array::from_fn(|i| vector(members[i.min(members.len() - 1)]));
            dot_blocks(level, &weights, &tile[..members.len()], sums);
        }
    }
    for (position, sums) in scratch.sums.chunks_exact(BATCH_ROWS).enumerate() {
        emit(position, std::array::from_fn(|r| total(&sums[r].0)));
    }
    Ok(())
}

/// Ask for the cache line at `at`, if there is one.
#[inline(always)]
fn prefetch(bytes: &[u8], at: usize) {
    #[cfg(target_arch = "x86_64")]
    if let Some(byte) = bytes.get(at) {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T1};
        // SAFETY: a hint for an address within the slice.
        unsafe { _mm_prefetch::<_MM_HINT_T1>(std::ptr::from_ref(byte).cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (bytes, at);
}

/// One step of the decoded rows.
struct Weights<'a> {
    values: [*const [i16; BLOCK]; BATCH_ROWS],
    scales: [&'a [Scales]; BATCH_ROWS],
    offsets: bool,
}

/// The same blocks of a vector.
struct Vector<'a> {
    values: *const [i16; BLOCK],
    scales: &'a [f32],
    sums: &'a [Line<f32, 16>],
}

fn total(lanes: &[f32; LANES]) -> f32 {
    let mut sums = *lanes;
    let mut n = LANES;
    while n > 1 {
        n /= 2;
        for i in 0..n {
            sums[i] += sums[i + n];
        }
    }
    sums[0]
}

/// Instruction sets, best first.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Level {
    #[cfg(target_arch = "x86_64")]
    Vnni,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// Dot products of bytes, see the module `bytes`.
    #[cfg(target_arch = "aarch64")]
    Bytes,
    Portable,
}

fn level() -> Level {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::quant::SimdBackend;
        use crate::quant_simd::active_backend;
        match active_backend() {
            SimdBackend::Avx512 if std::arch::is_x86_feature_detected!("avx512vnni") => Level::Vnni,
            SimdBackend::Avx512 => Level::Avx512,
            SimdBackend::Avx2 => Level::Avx2,
            SimdBackend::Scalar | SimdBackend::Neon => Level::Portable,
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::quant_neon::enabled() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return Level::Bytes;
    }
    #[cfg(not(target_arch = "x86_64"))]
    Level::Portable
}

fn decode_block(level: Level, ty: GgmlType, block: &[u8], out: &mut [i16; BLOCK]) -> Scales {
    match level {
        // SAFETY: the level implies the instruction sets.
        #[cfg(target_arch = "x86_64")]
        Level::Vnni | Level::Avx512 => unsafe {
            if let Some(scale) = crate::quant_simd_avx512::decode_i16(ty, block, out) {
                let mut scales = Scales { scale, ..NO_SCALES };
                if ty == GgmlType::Q4_K {
                    offsets_k4(block, &mut scales);
                }
                return scales;
            }
            decode_avx2(ty, block, out)
        },
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { decode_avx2(ty, block, out) },
        #[cfg(target_arch = "aarch64")]
        Level::Bytes => decode_portable(ty, block, out),
        Level::Portable => decode_portable(ty, block, out),
    }
}

/// The portable decoder, compiled for AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_avx2(ty: GgmlType, block: &[u8], out: &mut [i16; BLOCK]) -> Scales {
    decode_portable(ty, block, out)
}

#[inline(always)]
fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

#[inline(always)]
fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// The scales and offsets of Q4_K and Q5_K, a byte for every 32 values.
#[inline(always)]
pub(crate) fn scales_offsets_k4(packed: &[u8]) -> (u64, u64) {
    let word = |i: usize| u64::from(u32_at(packed, 4 * i));
    let (six, two, four) = (0x3f3f_3f3f, 0x3030_3030, 0x0f0f_0f0f);
    let (a, b, c) = (word(0), word(1), word(2));
    let scales = (a & six) | ((c & four) | ((a >> 2) & two)) << 32;
    let offsets = (b & six) | (((c >> 4) & four) | ((b >> 2) & two)) << 32;
    (scales, offsets)
}

#[inline(always)]
fn offsets_k4(block: &[u8], scales: &mut Scales) {
    let scale = f16_to_f32(u16_at(block, 2));
    let offsets = scales_offsets_k4(&block[4..16]).1.to_le_bytes();
    for j in 0..8 {
        let offset = f32::from(offsets[j]) * scale;
        scales.offsets[2 * j] = offset;
        scales.offsets[2 * j + 1] = offset;
    }
}

/// The 16 signed 6-bit scales of Q3_K.
#[inline(always)]
pub(crate) fn scales_q3_k(raw: &[u8]) -> [i16; 16] {
    std::array::from_fn(|i| {
        let low = (raw[i % 8] >> (4 * (i / 8))) & 0xF;
        let high = (raw[8 + i % 4] >> (2 * (i / 4))) & 3;
        i16::from(low | (high << 4)) - 32
    })
}

/// Eight grid values with their signs, times `scale`.
#[inline(always)]
fn put8(grid: [u8; 8], signs: u8, scale: i16, out: &mut [i16]) {
    for j in 0..8 {
        let value = i16::from(grid[j]) * scale;
        out[j] = if signs >> j & 1 != 0 { -value } else { value };
    }
}

#[inline(always)]
fn pair(low: u32, high: u32) -> [u8; 8] {
    (u64::from(low) | (u64::from(high) << 32)).to_le_bytes()
}

/// Decode a block to integers; the formats are described at
/// [`dequantize_block`](crate::quant::dequantize_block).
#[inline(always)]
fn decode_portable(ty: GgmlType, block: &[u8], out: &mut [i16; BLOCK]) -> Scales {
    let mut scales = NO_SCALES;
    let first = f16_to_f32(u16_at(block, 0));
    match ty {
        GgmlType::Q2_K => {
            scales.scale = f16_to_f32(u16_at(block, 80));
            let offset_scale = f16_to_f32(u16_at(block, 82));
            for g in 0..16 {
                let scale = i16::from(block[g] & 0xF);
                scales.offsets[g] = f32::from(block[g] >> 4) * offset_scale;
                let q = &block[16 + 32 * (g / 8) + 16 * (g % 2)..][..16];
                for (out, q) in out[16 * g..][..16].iter_mut().zip(q) {
                    *out = scale * i16::from(q >> (2 * (g / 2 % 4)) & 3);
                }
            }
        }
        GgmlType::Q3_K => {
            scales.scale = f16_to_f32(u16_at(block, 108));
            let factors = scales_q3_k(&block[96..108]);
            for g in 0..16 {
                let high = &block[16 * (g % 2)..][..16];
                let q = &block[32 + 32 * (g / 8) + 16 * (g % 2)..][..16];
                for l in 0..16 {
                    let set = i16::from(high[l] >> (g / 2) & 1);
                    let value = i16::from(q[l] >> (2 * (g / 2 % 4)) & 3) + 4 * set - 4;
                    out[16 * g + l] = factors[g] * value;
                }
            }
        }
        GgmlType::Q4_K | GgmlType::Q5_K => {
            scales.scale = first;
            offsets_k4(block, &mut scales);
            let steps = scales_offsets_k4(&block[4..16]).0.to_le_bytes();
            let five = ty == GgmlType::Q5_K;
            let nibbles = if five {
                &block[48..176]
            } else {
                &block[16..144]
            };
            for j in 0..8 {
                let scale = i16::from(steps[j]);
                let q = &nibbles[32 * (j / 2)..][..32];
                let out = &mut out[32 * j..][..32];
                for (out, q) in out.iter_mut().zip(q) {
                    *out = scale * i16::from(q >> (4 * (j % 2)) & 0xF);
                }
                if five {
                    for (out, high) in out.iter_mut().zip(&block[16..48]) {
                        *out += scale * 16 * i16::from(high >> j & 1);
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            scales.scale = f16_to_f32(u16_at(block, 208));
            for g in 0..16 {
                let (half, part, l0) = (g / 8, g % 8 / 2, 16 * (g % 2));
                let low = &block[64 * half + 32 * (part % 2) + l0..][..16];
                let high = &block[128 + 32 * half + l0..][..16];
                let scale = i16::from(block[192 + g] as i8);
                for l in 0..16 {
                    let q = (low[l] >> (4 * (part / 2)) & 0xF) | (high[l] >> (2 * part) & 3) << 4;
                    out[16 * g + l] = scale * (i16::from(q) - 32);
                }
            }
        }
        GgmlType::IQ4_XS => {
            scales.scale = first;
            let high = u16_at(block, 2);
            for j in 0..8 {
                let scale = (block[4 + j / 2] >> (4 * (j % 2))) & 0xF;
                let scale = i16::from(scale | ((high >> (2 * j)) as u8 & 3) << 4) - 32;
                let q = &block[8 + 16 * j..][..16];
                for (l, q) in q.iter().enumerate() {
                    let value = |nibble: u8| {
                        scale * i16::from(crate::quant::KVALUES_IQ4NL[usize::from(nibble)])
                    };
                    out[32 * j + l] = value(q & 0xF);
                    out[32 * j + 16 + l] = value(q >> 4);
                }
            }
        }
        GgmlType::IQ2_XXS => {
            scales.scale = first * 0.125;
            for j in 0..8 {
                let (index, aux) = (&block[2 + 8 * j..][..4], u32_at(block, 6 + 8 * j));
                let scale = 2 * (aux >> 28) as i16 + 1;
                for (l, &index) in index.iter().enumerate() {
                    let signs = KSIGNS_IQ2XS[(aux >> (7 * l) & 127) as usize];
                    let grid = IQ2XXS_GRID[usize::from(index)].to_le_bytes();
                    put8(grid, signs, scale, &mut out[32 * j + 8 * l..]);
                }
            }
        }
        GgmlType::IQ2_XS => {
            scales.scale = first * 0.125;
            for i in 0..32 {
                let word = usize::from(u16_at(block, 2 + 2 * i));
                let scale = i16::from(block[66 + i / 4] >> (4 * (i / 2 % 2)) & 0xF);
                let grid = IQ2XS_GRID[word & 511].to_le_bytes();
                let signs = KSIGNS_IQ2XS[word >> 9];
                put8(grid, signs, 2 * scale + 1, &mut out[8 * i..]);
            }
        }
        GgmlType::IQ2_S => {
            scales.scale = first * 0.125;
            for i in 0..32 {
                let high = usize::from(block[66 + i / 4] >> (2 * (i % 4)) & 3);
                let scale = i16::from(block[74 + i / 4] >> (4 * (i / 2 % 2)) & 0xF);
                let grid = IQ2S_GRID[usize::from(block[2 + i]) | high << 8].to_le_bytes();
                put8(grid, block[34 + i], 2 * scale + 1, &mut out[8 * i..]);
            }
        }
        GgmlType::IQ3_XXS => {
            scales.scale = first * 0.25;
            for i in 0..32 {
                let aux = u32_at(block, 66 + 4 * (i / 4));
                let signs = KSIGNS_IQ2XS[(aux >> (7 * (i % 4)) & 127) as usize];
                let grid = |k: usize| IQ3XXS_GRID[usize::from(block[2 + 2 * i + k])];
                let scale = 2 * (aux >> 28) as i16 + 1;
                put8(pair(grid(0), grid(1)), signs, scale, &mut out[8 * i..]);
            }
        }
        GgmlType::IQ3_S => {
            scales.scale = first;
            for i in 0..32 {
                let grid = |k: usize| {
                    let high = usize::from(block[66 + i / 4] >> (2 * (i % 4) + k) & 1);
                    IQ3S_GRID[usize::from(block[2 + 2 * i + k]) | high << 8]
                };
                let scale = i16::from(block[106 + i / 8] >> (4 * (i / 4 % 2)) & 0xF);
                let signs = block[74 + i];
                let scale = 2 * scale + 1;
                put8(pair(grid(0), grid(1)), signs, scale, &mut out[8 * i..]);
            }
        }
        GgmlType::IQ1_S => {
            scales.scale = first * 0.125;
            for i in 0..32 {
                let word = u16_at(block, 34 + 2 * (i / 4));
                let index = usize::from(block[2 + i]) | usize::from(word >> (3 * (i % 4)) & 7) << 8;
                let scale = 2 * (word >> 12 & 7) as i16 + 1;
                put_ternary(IQ1S_GRID[index], word >> 15 != 0, scale, &mut out[8 * i..]);
            }
        }
        GgmlType::IQ1_M => {
            let words: [u16; 4] = std::array::from_fn(|k| u16_at(block, 48 + 2 * k));
            let bits = (words[0] >> 12)
                | (words[1] >> 8 & 0x00f0)
                | (words[2] >> 4 & 0x0f00)
                | (words[3] & 0xf000);
            scales.scale = f16_to_f32(bits) * 0.125;
            for i in 0..32 {
                let extra = block[32 + i / 2] >> (4 * (i % 2)) & 0xF;
                let index = usize::from(block[i]) | usize::from(extra & 7) << 8;
                let scale = 2 * (words[i / 8] >> (3 * (i / 2 % 4)) & 7) as i16 + 1;
                put_ternary(IQ1S_GRID[index], extra & 8 != 0, scale, &mut out[8 * i..]);
            }
        }
        _ => unreachable!("checked by min_vectors"),
    }
    scales
}

/// Eight values -1, 0 or 1, shifted by an eighth, in units of an eighth.
#[inline(always)]
fn put_ternary(grid: u64, down: bool, scale: i16, out: &mut [i16]) {
    let shift = if down { -1 } else { 1 };
    for (out, value) in out[..8].iter_mut().zip(grid.to_le_bytes()) {
        *out = (8 * i16::from(value as i8) + shift) * scale;
    }
}

/// Round a block, return its scale and fill in the sums of its groups.
fn round_block(x: &[f32; BLOCK], out: &mut [i16; BLOCK], sums: &mut [f32; 16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if level() != Level::Portable {
        // SAFETY: every other level implies AVX2.
        return unsafe { round_avx2(x, out, sums) };
    }
    round_portable(x, out, sums)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn round_avx2(x: &[f32; BLOCK], out: &mut [i16; BLOCK], sums: &mut [f32; 16]) -> f32 {
    round_portable(x, out, sums)
}

#[inline(always)]
fn round_portable(x: &[f32; BLOCK], out: &mut [i16; BLOCK], sums: &mut [f32; 16]) -> f32 {
    // Whole arrays keep the bounds checks out of the loops.
    let (x, _) = x.as_chunks::<GROUP>();
    let (out, _) = out.as_chunks_mut::<GROUP>();
    let mut lanes = [0f32; GROUP];
    let mut poison = [0f32; GROUP];
    for x in x {
        for l in 0..GROUP {
            let size = x[l].abs();
            lanes[l] = if size > lanes[l] { size } else { lanes[l] };
            // NaN if any value is not finite.
            poison[l] += x[l] * 0.0;
        }
    }
    if poison.iter().sum::<f32>() != 0.0 {
        out.fill([0; GROUP]);
        sums.fill(0.0);
        return f32::NAN;
    }
    let max = lanes.into_iter().fold(0.0, f32::max);
    // The inverse of a subnormal number may be infinite.
    let max = if max < 1e-30 { 0.0 } else { max };
    let inverse = if max > 0.0 { 32767.0 / max } else { 0.0 };
    let step = max / 32767.0;
    for ((x, out), sum) in x.iter().zip(out).zip(sums.iter_mut()) {
        let mut values = [0i32; GROUP];
        for l in 0..GROUP {
            let value = x[l] * inverse;
            // Half away from zero, without a call to the maths library.
            let value = value + f32::copysign(0.5, value);
            // SAFETY: all values are finite and at most 32767.5 plus rounding.
            values[l] = unsafe { value.to_int_unchecked::<i32>() };
        }
        for l in 0..GROUP {
            out[l] = values[l] as i16;
        }
        *sum = values.iter().sum::<i32>() as f32 * step;
    }
    step
}

/// Add the products of all rows with up to [`TILE`] vectors to `sums`.
fn dot_blocks(
    level: Level,
    weights: &Weights<'_>,
    vectors: &[Vector<'_>],
    sums: &mut [[Line<f32, LANES>; BATCH_ROWS]],
) {
    assert_eq!(vectors.len(), sums.len());
    match level {
        // SAFETY: the level implies the instruction sets, and all pointers cover
        // `vector.scales.len()` blocks.
        #[cfg(target_arch = "x86_64")]
        Level::Vnni => unsafe { x86::dot_vnni(weights, vectors, sums) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { x86::dot_avx512(weights, vectors, sums) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { x86::dot_avx2(weights, vectors, sums) },
        #[cfg(target_arch = "aarch64")]
        Level::Bytes => dot_blocks(Level::Portable, weights, vectors, sums),
        Level::Portable => {
            for (vector, sums) in vectors.iter().zip(sums) {
                dot_portable(weights, vector, sums);
            }
        }
    }
}

/// The products of two blocks, summed by lane.
#[cfg(target_arch = "x86_64")]
fn lane_sums(w: &[i16; BLOCK], x: &[i16; BLOCK]) -> [i32; LANES] {
    use std::arch::x86_64::*;
    let mut lanes = [0i32; LANES];
    // SAFETY: SSE2 is part of the architecture; all accesses are in bounds.
    unsafe {
        let mut sums = [_mm_setzero_si128(); 4];
        for at in (0..BLOCK).step_by(32) {
            for k in 0..4 {
                let w = _mm_loadu_si128(w.as_ptr().add(at + 8 * k).cast());
                let x = _mm_loadu_si128(x.as_ptr().add(at + 8 * k).cast());
                sums[k] = _mm_add_epi32(sums[k], _mm_madd_epi16(w, x));
            }
        }
        for k in 0..4 {
            _mm_storeu_si128(lanes.as_mut_ptr().add(4 * k).cast(), sums[k]);
        }
    }
    lanes
}

/// The products of two blocks, summed by lane.
#[cfg(target_arch = "aarch64")]
fn lane_sums(w: &[i16; BLOCK], x: &[i16; BLOCK]) -> [i32; LANES] {
    use std::arch::aarch64::*;
    let mut lanes = [0i32; LANES];
    // SAFETY: NEON is part of the architecture; all accesses are in bounds.
    unsafe {
        // Even and odd halves of the lanes, added in pairs at the end.
        let mut low = [vdupq_n_s32(0); 4];
        let mut high = [vdupq_n_s32(0); 4];
        for at in (0..BLOCK).step_by(32) {
            for k in 0..4 {
                let w = vld1q_s16(w.as_ptr().add(at + 8 * k));
                let x = vld1q_s16(x.as_ptr().add(at + 8 * k));
                low[k] = vmlal_s16(low[k], vget_low_s16(w), vget_low_s16(x));
                high[k] = vmlal_high_s16(high[k], w, x);
            }
        }
        for k in 0..4 {
            vst1q_s32(lanes.as_mut_ptr().add(4 * k), vpaddq_s32(low[k], high[k]));
        }
    }
    lanes
}

/// The products of two blocks, summed by lane.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn lane_sums(w: &[i16; BLOCK], x: &[i16; BLOCK]) -> [i32; LANES] {
    let mut lanes = [0i32; LANES];
    for (i, (&w, &x)) in w.iter().zip(x).enumerate() {
        lanes[i % 32 / 2] += i32::from(w) * i32::from(x);
    }
    lanes
}

fn dot_portable(
    weights: &Weights<'_>,
    vector: &Vector<'_>,
    sums: &mut [Line<f32, LANES>; BATCH_ROWS],
) {
    for b in 0..vector.scales.len() {
        // SAFETY: the pointers cover all blocks.
        let x = unsafe { &*vector.values.add(b) };
        for r in 0..BATCH_ROWS {
            // SAFETY: as above.
            let w = unsafe { &*weights.values[r].add(b) };
            let scales = &weights.scales[r][b];
            let lanes = lane_sums(w, x);
            let scale = scales.scale * vector.scales[b];
            for l in 0..LANES {
                sums[r].0[l] += lanes[l] as f32 * scale;
                if weights.offsets {
                    sums[r].0[l] -= scales.offsets[l] * vector.sums[b].0[l];
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Line, Vector, Weights, BATCH_ROWS, BLOCK, LANES};
    use std::arch::x86_64::*;

    macro_rules! dot_512 {
        ($name:ident, $tile:ident, $features:literal, $add:expr) => {
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $name(
                weights: &Weights<'_>,
                vectors: &[Vector<'_>],
                sums: &mut [[Line<f32, LANES>; BATCH_ROWS]],
            ) {
                match (vectors.len(), weights.offsets) {
                    (4, false) => $tile::<4, false>(weights, vectors, sums),
                    (4, true) => $tile::<4, true>(weights, vectors, sums),
                    (3, false) => $tile::<3, false>(weights, vectors, sums),
                    (3, true) => $tile::<3, true>(weights, vectors, sums),
                    (2, false) => $tile::<2, false>(weights, vectors, sums),
                    (2, true) => $tile::<2, true>(weights, vectors, sums),
                    (_, false) => $tile::<1, false>(weights, vectors, sums),
                    (_, true) => $tile::<1, true>(weights, vectors, sums),
                }
            }

            #[target_feature(enable = $features)]
            unsafe fn $tile<const V: usize, const OFFSETS: bool>(
                weights: &Weights<'_>,
                vectors: &[Vector<'_>],
                sums: &mut [[Line<f32, LANES>; BATCH_ROWS]],
            ) {
                let blocks = vectors[0].scales.len();
                let mut total = [[_mm512_setzero_ps(); BATCH_ROWS]; V];
                for v in 0..V {
                    for r in 0..BATCH_ROWS {
                        total[v][r] = _mm512_load_ps(sums[v][r].0.as_ptr());
                    }
                }
                for b in 0..blocks {
                    let mut lanes = [[_mm512_setzero_si512(); BATCH_ROWS]; V];
                    let mut i = 0;
                    while i < BLOCK {
                        let mut x = [_mm512_setzero_si512(); V];
                        for v in 0..V {
                            let at = vectors.get_unchecked(v).values.add(b).cast::<i16>();
                            x[v] = _mm512_load_si512(at.add(i).cast());
                        }
                        for r in 0..BATCH_ROWS {
                            let at = weights.values[r].add(b).cast::<i16>();
                            let w = _mm512_load_si512(at.add(i).cast());
                            for v in 0..V {
                                lanes[v][r] = $add(lanes[v][r], x[v], w);
                            }
                        }
                        i += 32;
                    }
                    for v in 0..V {
                        let vector = vectors.get_unchecked(v);
                        let x_scale = *vector.scales.get_unchecked(b);
                        for r in 0..BATCH_ROWS {
                            let scales = weights.scales[r].get_unchecked(b);
                            let sum = _mm512_cvtepi32_ps(lanes[v][r]);
                            let scale = _mm512_set1_ps(scales.scale * x_scale);
                            total[v][r] = _mm512_add_ps(total[v][r], _mm512_mul_ps(sum, scale));
                            if OFFSETS {
                                let sum = _mm512_load_ps(vector.sums.as_ptr().add(b).cast());
                                let offset = _mm512_load_ps(scales.offsets.as_ptr());
                                total[v][r] =
                                    _mm512_sub_ps(total[v][r], _mm512_mul_ps(offset, sum));
                            }
                        }
                    }
                }
                for v in 0..V {
                    for r in 0..BATCH_ROWS {
                        _mm512_store_ps(sums[v][r].0.as_mut_ptr(), total[v][r]);
                    }
                }
            }
        };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn add_vnni(mut sum: __m512i, x: __m512i, w: __m512i) -> __m512i {
        // LLVM turns the intrinsic into a multiplication and an addition, which
        // takes 1.5 times as long here.
        std::arch::asm!(
            "vpdpwssd {}, {}, {}",
            inout(zmm_reg) sum,
            in(zmm_reg) x,
            in(zmm_reg) w,
            options(pure, nomem, nostack, preserves_flags),
        );
        sum
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn add_bw(sum: __m512i, x: __m512i, w: __m512i) -> __m512i {
        _mm512_add_epi32(sum, _mm512_madd_epi16(x, w))
    }

    dot_512!(dot_vnni, tile_vnni, "avx512f,avx512bw,avx512vnni", add_vnni);
    dot_512!(dot_avx512, tile_avx512, "avx512f,avx512bw", add_bw);

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_avx2(
        weights: &Weights<'_>,
        vectors: &[Vector<'_>],
        sums: &mut [[Line<f32, LANES>; BATCH_ROWS]],
    ) {
        for (vectors, sums) in vectors.chunks(2).zip(sums.chunks_mut(2)) {
            match (vectors.len(), weights.offsets) {
                (2, false) => tile_avx2::<2, false>(weights, vectors, sums),
                (2, true) => tile_avx2::<2, true>(weights, vectors, sums),
                (_, false) => tile_avx2::<1, false>(weights, vectors, sums),
                (_, true) => tile_avx2::<1, true>(weights, vectors, sums),
            }
        }
    }

    /// Half of the lanes at a time, for the sixteen registers of AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn tile_avx2<const V: usize, const OFFSETS: bool>(
        weights: &Weights<'_>,
        vectors: &[Vector<'_>],
        sums: &mut [[Line<f32, LANES>; BATCH_ROWS]],
    ) {
        for b in 0..vectors[0].scales.len() {
            for h in 0..2 {
                let mut lanes = [[_mm256_setzero_si256(); BATCH_ROWS]; V];
                let mut i = 16 * h;
                while i < BLOCK {
                    let mut x = [_mm256_setzero_si256(); V];
                    for v in 0..V {
                        let at = vectors.get_unchecked(v).values.add(b).cast::<i16>();
                        x[v] = _mm256_load_si256(at.add(i).cast());
                    }
                    for r in 0..BATCH_ROWS {
                        let at = weights.values[r].add(b).cast::<i16>();
                        let w = _mm256_load_si256(at.add(i).cast());
                        for v in 0..V {
                            lanes[v][r] = _mm256_add_epi32(lanes[v][r], _mm256_madd_epi16(x[v], w));
                        }
                    }
                    i += 32;
                }
                for v in 0..V {
                    let vector = vectors.get_unchecked(v);
                    let x_scale = *vector.scales.get_unchecked(b);
                    for r in 0..BATCH_ROWS {
                        let scales = weights.scales[r].get_unchecked(b);
                        let at = sums[v][r].0.as_mut_ptr().add(8 * h);
                        let scale = _mm256_set1_ps(scales.scale * x_scale);
                        let sum = _mm256_mul_ps(_mm256_cvtepi32_ps(lanes[v][r]), scale);
                        let mut total = _mm256_add_ps(_mm256_load_ps(at), sum);
                        if OFFSETS {
                            let sums = vector.sums.as_ptr().add(b).cast::<f32>();
                            let sum = _mm256_load_ps(sums.add(8 * h));
                            let offset = _mm256_load_ps(scales.offsets.as_ptr().add(8 * h));
                            total = _mm256_sub_ps(total, _mm256_mul_ps(offset, sum));
                        }
                        _mm256_store_ps(at, total);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::quant::{dequantize_block, dot_row};

    pub(super) const TYPES: [GgmlType; 13] = [
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::IQ4_XS,
        GgmlType::IQ3_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_S,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
    ];

    fn levels() -> Vec<Level> {
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut levels = vec![Level::Portable];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                levels.push(Level::Avx2);
            }
            let avx512 = level() == Level::Avx512 || level() == Level::Vnni;
            levels.extend(avx512.then_some(Level::Avx512));
            levels.extend((level() == Level::Vnni).then_some(Level::Vnni));
        }
        levels
    }

    pub(crate) struct Noise(pub(crate) u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Random blocks with finite scales.
        pub(crate) fn row(&mut self, ty: GgmlType, blocks: usize) -> Vec<u8> {
            let size = ty.type_size();
            let mut row: Vec<u8> = (0..blocks * size)
                .map(|_| (self.next() >> 32) as u8)
                .collect();
            for block in row.chunks_exact_mut(size) {
                let mut scale = |at: usize| {
                    let bits = 0x1800 | (self.next() as u16 & 0x83ff);
                    block[at..at + 2].copy_from_slice(&bits.to_le_bytes());
                };
                match ty {
                    GgmlType::Q2_K => [80, 82].map(&mut scale),
                    GgmlType::Q4_K | GgmlType::Q5_K => [0, 2].map(&mut scale),
                    GgmlType::Q3_K => [108, 108].map(&mut scale),
                    GgmlType::Q6_K => [208, 208].map(&mut scale),
                    GgmlType::IQ1_M => {
                        // The scale is spread over the top bits of four words.
                        block[49] = block[49] & 0x0f | 0x10;
                        block[55] = block[55] & 0x0f | 0x20;
                        [(); 2]
                    }
                    GgmlType::Q4_1 | GgmlType::Q5_1 => [0, 2].map(&mut scale),
                    GgmlType::MXFP4 => {
                        block[0] = 120 + block[0] % 8;
                        [(); 2]
                    }
                    GgmlType::F32 => {
                        let value = self.vector(1)[0];
                        block.copy_from_slice(&value.to_le_bytes());
                        [(); 2]
                    }
                    GgmlType::BF16 => {
                        let value = self.vector(1)[0];
                        block.copy_from_slice(&value.to_le_bytes()[2..]);
                        [(); 2]
                    }
                    _ => [0, 0].map(&mut scale),
                };
            }
            row
        }

        pub(crate) fn vector(&mut self, len: usize) -> Vec<f32> {
            (0..len)
                .map(|_| (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.0)
                .collect()
        }
    }

    #[test]
    fn blocks_decode_without_loss() {
        let mut noise = Noise(0x2545_f491_4f6c_dd1d);
        for ty in TYPES {
            for _ in 0..200 {
                let block = noise.row(ty, 1);
                let mut want = [0f32; BLOCK];
                dequantize_block(ty, &block, &mut want).unwrap();
                for level in levels() {
                    let mut got = Line([0i16; BLOCK]);
                    let scales = decode_block(level, ty, &block, &mut got.0);
                    for (i, (&got, &want)) in got.0.iter().zip(&want).enumerate() {
                        assert!(i32::from(got).abs() <= MAX_WEIGHT);
                        let value = f32::from(got) * scales.scale - scales.offsets[i / GROUP];
                        assert_eq!(value, want, "{ty:?} {level:?} value {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn products_agree_with_dot_row_on_every_instruction_set() {
        const LEN: usize = 11 * BLOCK;
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        let mut xs: Vec<Vec<f32>> = (0..5).map(|_| noise.vector(LEN)).collect();
        // One huge value must not blur the other blocks; a block may be empty.
        xs[1][300] = 500.0;
        xs[2][512..768].fill(0.0);
        let mut vectors = VectorBatch::default();
        vectors.resize(xs.len(), LEN);
        for (i, x) in xs.iter().enumerate() {
            unsafe { vectors.set(i, x) };
        }
        let members = [4, 1, 2, 0];
        for ty in TYPES {
            let rows: Vec<Vec<u8>> = (0..BATCH_ROWS).map(|_| noise.row(ty, 11)).collect();
            let rows: [&[u8]; BATCH_ROWS] = std::array::from_fn(|r| &rows[r][..]);
            let mut scratch = BatchScratch::default();
            let mut calls = 0;
            dot_rows(
                ty,
                rows,
                rows,
                &vectors,
                &members,
                &mut scratch,
                |at, got| {
                    calls += 1;
                    let x = &xs[members[at]];
                    for (row, got) in rows.iter().zip(got) {
                        let want = dot_row(ty, row, x).unwrap();
                        let mut weights = vec![0f32; LEN];
                        crate::quant::dequantize_row(ty, row, &mut weights).unwrap();
                        // Half a step of every block, and the rounding of the sums.
                        let bound: f32 = weights
                            .chunks(BLOCK)
                            .zip(x.chunks(BLOCK))
                            .map(|(w, x)| {
                                let step = x.iter().fold(0.0, |m: f32, x| m.max(x.abs())) / 32767.0;
                                let size =
                                    |(w, x): (&f32, &f32)| w.abs() * (0.5 * step + 2e-6 * x.abs());
                                w.iter().zip(x).map(size).sum::<f32>()
                            })
                            .sum();
                        assert!(
                            (got - want).abs() <= bound,
                            "{ty:?} vector {at}: {got} instead of {want}"
                        );
                    }
                },
            )
            .unwrap();
            assert_eq!(calls, members.len());

            let blocks: Vec<Line<i16, BLOCK>> = vec![Line([0; BLOCK]); BATCH_ROWS * 11];
            // Every instruction set and tile size gives the same bits.
            let results: Vec<Vec<[[f32; LANES]; BATCH_ROWS]>> = levels()
                .into_iter()
                .flat_map(|level| (1..=TILE).map(move |tile| (level, tile)))
                .map(|(level, tile)| {
                    let mut blocks = blocks.clone();
                    let scales: Vec<Scales> = blocks
                        .iter_mut()
                        .enumerate()
                        .map(|(i, out)| {
                            let block = &rows[i / 11][i % 11 * ty.type_size()..][..ty.type_size()];
                            decode_block(level, ty, block, &mut out.0)
                        })
                        .collect();
                    let weights = Weights {
                        values: std::array::from_fn(|r| blocks[r * 11..].as_ptr().cast()),
                        scales: std::array::from_fn(|r| &scales[r * 11..(r + 1) * 11]),
                        offsets: true,
                    };
                    let tiles = [0, 1, 2, 3].map(|i| {
                        let first = i % members.len() * 11;
                        Vector {
                            values: vectors.block(first).cast(),
                            scales: &vectors.scales[first..first + 11],
                            sums: &vectors.sums[first..first + 11],
                        }
                    });
                    let mut sums = [[Line([0.0; LANES]); BATCH_ROWS]; 4];
                    for (vectors, sums) in tiles.chunks(tile).zip(sums.chunks_mut(tile)) {
                        dot_blocks(level, &weights, vectors, sums);
                    }
                    sums.iter().map(|rows| rows.map(|line| line.0)).collect()
                })
                .collect();
            for result in &results {
                assert_eq!(result, &results[0], "{ty:?}: {:?}", levels());
            }
        }
    }

    #[test]
    fn invalid_values_are_not_hidden() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = [1.0; BLOCK];
            x[77] = bad;
            let mut out = [0; BLOCK];
            assert!(round_block(&x, &mut out, &mut [0.0; 16]).is_nan());
        }
        let mut out = [1; BLOCK];
        assert_eq!(round_block(&[0.0; BLOCK], &mut out, &mut [1.0; 16]), 0.0);
        assert_eq!(out, [0; BLOCK]);
    }

    /// `cargo test --release -p loki-gguf batch_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn batch_speed() {
        const LEN: usize = 4096;
        const ROWS: usize = 512;
        let mut noise = Noise(1);
        for ty in TYPES {
            let data = noise.row(ty, ROWS * LEN / BLOCK);
            let row = |r: usize| &data[r * data.len() / ROWS..(r + 1) * data.len() / ROWS];
            let mut line = format!("{ty:?}:");
            for count in [1usize, 2, 4, 8, 32, 64, 128] {
                let xs: Vec<Vec<f32>> = (0..count).map(|_| noise.vector(LEN)).collect();
                let start = std::time::Instant::now();
                let mut sum = 0.0;
                for r in 0..ROWS {
                    for x in &xs {
                        sum += dot_row(ty, row(r), x).unwrap();
                    }
                }
                let one = start.elapsed().as_secs_f64();
                let mut vectors = VectorBatch::default();
                let mut scratch = BatchScratch::default();
                let members: Vec<usize> = (0..count).collect();
                vectors.resize(count, LEN);
                let start = std::time::Instant::now();
                for (i, x) in xs.iter().enumerate() {
                    unsafe { vectors.set(i, x) };
                }
                for r in (0..ROWS).step_by(BATCH_ROWS) {
                    let rows = std::array::from_fn(|k| row(r + k));
                    dot_rows(ty, rows, rows, &vectors, &members, &mut scratch, |_, p| {
                        sum += p[0] + p[1] + p[2] + p[3]
                    })
                    .unwrap();
                }
                let batch = start.elapsed().as_secs_f64();
                std::hint::black_box(sum);
                let work = (ROWS * LEN * count) as f64 / 1e9;
                line += &format!("  {count}: {:.0} -> {:.0}", work / one, work / batch);
            }
            println!("{line} billion products per second");
        }
        // All cores at once with weights from memory, as in an engine.
        const MANY: usize = 1 << 16;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get() / 2);
        for ty in [GgmlType::Q3_K, GgmlType::Q4_K] {
            let bytes = LEN / BLOCK * ty.type_size();
            let mut data = noise.row(ty, 64 * LEN / BLOCK);
            data = data.repeat(threads * MANY / 64 / 8);
            let rows = data.len() / bytes;
            let row = |r: usize| &data[r % rows * bytes..(r % rows + 1) * bytes];
            for count in [8usize, 64] {
                let mut vectors = VectorBatch::default();
                vectors.resize(2048, LEN);
                for i in 0..2048 {
                    unsafe { vectors.set(i, &noise.vector(LEN)) };
                }
                let start = std::time::Instant::now();
                std::thread::scope(|scope| {
                    for thread in 0..threads {
                        let vectors = &vectors;
                        let members: Vec<usize> =
                            (0..count).map(|i| (i * 31 + thread * 7) % 2048).collect();
                        scope.spawn(move || {
                            let mut scratch = BatchScratch::default();
                            let first = thread * rows / threads;
                            for r in (first..first + rows / threads).step_by(BATCH_ROWS) {
                                let rows = std::array::from_fn(|k| row(r + k));
                                let next = std::array::from_fn(|k| row(r + BATCH_ROWS + k));
                                let sink = |_, p| {
                                    std::hint::black_box(p);
                                };
                                dot_rows(ty, rows, next, vectors, &members, &mut scratch, sink)
                                    .unwrap();
                            }
                        });
                    }
                });
                let work = (rows * LEN * count) as f64 / 1e9;
                let speed = work / start.elapsed().as_secs_f64();
                println!("{ty:?}, {threads} threads, {count} vectors: {speed:.0}");
            }
        }
    }
}
