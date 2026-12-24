//! ggml quantization types and block dequantization kernels.
//!
//! Block layouts mirror `ggml-common.h` / `ggml-quants.c` from llama.cpp so that
//! GGUF files produced for llama.cpp are decoded bit-for-bit identically.

use thiserror::Error;

use crate::quant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_FP4,
};

/// Maximum number of values in one ggml quantization block (QK_K).
pub const MAX_BLOCK_VALUES: usize = 256;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum QuantError {
    #[error("unsupported ggml type: {0}")]
    UnsupportedType(u32),
    #[error("ggml type {0:?} cannot be dequantized on this build")]
    NotDequantizable(GgmlType),
    #[error("ggml type {0:?} cannot be encoded on this build")]
    NotQuantizable(GgmlType),
    #[error("row length {len} is not a multiple of block size {block} for {ty:?}")]
    MisalignedRow {
        ty: GgmlType,
        len: usize,
        block: usize,
    },
    #[error("byte length {actual} does not match expected {expected} for {ty:?} ({numel} values)")]
    SizeMismatch {
        ty: GgmlType,
        numel: usize,
        expected: usize,
        actual: usize,
    },
    #[error("byte size overflow for {ty:?} with {numel} values")]
    SizeOverflow { ty: GgmlType, numel: u64 },
}

/// ggml tensor element/block types (ids from `enum ggml_type`).
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    Q4_0_4_4 = 31,
    Q4_0_4_8 = 32,
    Q4_0_8_8 = 33,
    TQ1_0 = 34,
    TQ2_0 = 35,
    IQ4_NL_4_4 = 36,
    IQ4_NL_4_8 = 37,
    IQ4_NL_8_8 = 38,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    /// PrismML ternary PTQ1_0 (group 128), GGUF type id 143.
    PTQ1_0 = 143,
}

impl GgmlType {
    pub fn from_u32(id: u32) -> Result<Self, QuantError> {
        use GgmlType::*;
        Ok(match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2_K,
            11 => Q3_K,
            12 => Q4_K,
            13 => Q5_K,
            14 => Q6_K,
            15 => Q8_K,
            16 => IQ2_XXS,
            17 => IQ2_XS,
            18 => IQ3_XXS,
            19 => IQ1_S,
            20 => IQ4_NL,
            21 => IQ3_S,
            22 => IQ2_S,
            23 => IQ4_XS,
            24 => I8,
            25 => I16,
            26 => I32,
            27 => I64,
            28 => F64,
            29 => IQ1_M,
            30 => BF16,
            31 => Q4_0_4_4,
            32 => Q4_0_4_8,
            33 => Q4_0_8_8,
            34 => TQ1_0,
            35 => TQ2_0,
            36 => IQ4_NL_4_4,
            37 => IQ4_NL_4_8,
            38 => IQ4_NL_8_8,
            39 => MXFP4,
            40 => NVFP4,
            41 => Q1_0,
            42 => Q2_0,
            143 => PTQ1_0,
            other => return Err(QuantError::UnsupportedType(other)),
        })
    }

    pub fn id(self) -> u32 {
        self as u32
    }

    /// Short canonical name (matching llama.cpp's `ggml_type_name`).
    pub fn name(self) -> &'static str {
        use GgmlType::*;
        match self {
            F32 => "f32",
            F16 => "f16",
            Q4_0 => "q4_0",
            Q4_1 => "q4_1",
            Q5_0 => "q5_0",
            Q5_1 => "q5_1",
            Q8_0 => "q8_0",
            Q8_1 => "q8_1",
            Q2_K => "q2_K",
            Q3_K => "q3_K",
            Q4_K => "q4_K",
            Q5_K => "q5_K",
            Q6_K => "q6_K",
            Q8_K => "q8_K",
            IQ2_XXS => "iq2_xxs",
            IQ2_XS => "iq2_xs",
            IQ3_XXS => "iq3_xxs",
            IQ1_S => "iq1_s",
            IQ4_NL => "iq4_nl",
            IQ3_S => "iq3_s",
            IQ2_S => "iq2_s",
            IQ4_XS => "iq4_xs",
            I8 => "i8",
            I16 => "i16",
            I32 => "i32",
            I64 => "i64",
            F64 => "f64",
            IQ1_M => "iq1_m",
            BF16 => "bf16",
            Q4_0_4_4 => "q4_0_4_4",
            Q4_0_4_8 => "q4_0_4_8",
            Q4_0_8_8 => "q4_0_8_8",
            TQ1_0 => "tq1_0",
            TQ2_0 => "tq2_0",
            IQ4_NL_4_4 => "iq4_nl_4_4",
            IQ4_NL_4_8 => "iq4_nl_4_8",
            IQ4_NL_8_8 => "iq4_nl_8_8",
            MXFP4 => "mxfp4",
            NVFP4 => "nvfp4",
            Q1_0 => "q1_0",
            Q2_0 => "q2_0",
            PTQ1_0 => "ptq1_0",
        }
    }

    /// Number of values in one block.
    pub const fn block_size(self) -> usize {
        use GgmlType::*;
        match self {
            F32 | F16 | BF16 | I8 | I16 | I32 | I64 | F64 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_1 | IQ4_NL | MXFP4 | Q4_0_4_4 | Q4_0_4_8
            | Q4_0_8_8 | IQ4_NL_4_4 | IQ4_NL_4_8 | IQ4_NL_8_8 => 32,
            Q2_0 | NVFP4 => 64,
            Q1_0 | PTQ1_0 => 128,
            Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | Q8_K | IQ2_XXS | IQ2_XS | IQ3_XXS | IQ1_S
            | IQ3_S | IQ2_S | IQ4_XS | IQ1_M | TQ1_0 | TQ2_0 => 256,
        }
    }

    /// Number of bytes in one block.
    pub const fn type_size(self) -> usize {
        use GgmlType::*;
        match self {
            F32 => 4,
            F16 | BF16 | I16 => 2,
            I8 => 1,
            I32 => 4,
            I64 | F64 => 8,
            Q4_0 => 18,
            Q4_1 => 20,
            Q5_0 => 22,
            Q5_1 => 24,
            Q8_0 => 34,
            Q8_1 => 36,
            Q2_K => 84,
            Q3_K => 110,
            Q4_K => 144,
            Q5_K => 176,
            Q6_K => 210,
            Q8_K => 292,
            IQ2_XXS => 66,
            IQ2_XS => 74,
            IQ3_XXS => 98,
            IQ1_S => 50,
            IQ4_NL => 18,
            IQ3_S => 110,
            IQ2_S => 82,
            IQ4_XS => 136,
            IQ1_M => 56,
            Q4_0_4_4 => 18,
            Q4_0_4_8 => 18,
            Q4_0_8_8 => 18,
            TQ1_0 => 54,
            TQ2_0 => 66,
            IQ4_NL_4_4 => 18,
            IQ4_NL_4_8 => 18,
            IQ4_NL_8_8 => 18,
            MXFP4 => 17,
            NVFP4 => 36,
            Q1_0 => 18,
            Q2_0 => 18,
            PTQ1_0 => 28,
        }
    }

    /// Whether this build implements the dequantization kernel for `self`.
    pub const fn is_supported(self) -> bool {
        use GgmlType::*;
        matches!(
            self,
            F32 | F16
                | BF16
                | Q4_0
                | Q4_1
                | Q5_0
                | Q5_1
                | Q8_0
                | Q8_1
                | Q2_K
                | Q3_K
                | Q4_K
                | Q5_K
                | Q6_K
                | Q8_K
                | IQ2_XXS
                | IQ2_XS
                | IQ3_XXS
                | IQ1_S
                | IQ4_NL
                | IQ3_S
                | IQ2_S
                | IQ4_XS
                | I8
                | I16
                | I32
                | I64
                | F64
                | IQ1_M
                | TQ1_0
                | TQ2_0
                | MXFP4
                | NVFP4
                | Q1_0
                | Q2_0
                | PTQ1_0
        )
    }
}

impl std::fmt::Display for GgmlType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Bytes required to store `numel` values of `ty`.
pub fn tensor_byte_len(ty: GgmlType, numel: u64) -> Result<u64, QuantError> {
    let bs = ty.block_size() as u64;
    if numel % bs != 0 {
        return Err(QuantError::MisalignedRow {
            ty,
            len: usize::try_from(numel).unwrap_or(usize::MAX),
            block: bs as usize,
        });
    }
    (numel / bs)
        .checked_mul(ty.type_size() as u64)
        .ok_or(QuantError::SizeOverflow { ty, numel })
}

/// Checked byte length for an in-memory element count.
fn expected_byte_len(ty: GgmlType, numel: usize) -> Result<usize, QuantError> {
    let bs = ty.block_size();
    if numel % bs != 0 {
        return Err(QuantError::MisalignedRow {
            ty,
            len: numel,
            block: bs,
        });
    }
    (numel / bs)
        .checked_mul(ty.type_size())
        .ok_or(QuantError::SizeOverflow {
            ty,
            numel: numel as u64,
        })
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    half::f16::from_f32(value).to_bits()
}

#[inline]
fn u16_at(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn i8_at(b: &[u8], off: usize) -> i8 {
    b[off] as i8
}

#[inline]
fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// E8M0 exponent byte (bias 127) converted to `2^(x-128)` (ggml `e8m0_to_fp32_half`).
#[inline]
pub(crate) fn e8m0_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        ((x - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

/// Unsigned UE4M3 scale (bias 7, 3 mantissa bits), returned scaled by 0.5 to match
/// the doubled E2M1 table used by MXFP4/NVFP4.
#[inline]
pub(crate) fn ue4m3_to_fp32(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 0x7) as f32;
    let raw = if exp == 0 {
        man * 2.0f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
    };
    raw * 0.5
}

/// Sign multiplier for bit `j` of a ggml IQ sign byte.
#[inline]
fn sign_iq(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// One byte of a little-endian packed grid word.
#[inline]
fn grid_byte_u64(word: u64, j: usize) -> u8 {
    ((word >> (8 * j)) & 0xFF) as u8
}

#[inline]
fn grid_byte_u32(word: u32, j: usize) -> u8 {
    ((word >> (8 * j)) & 0xFF) as u8
}

/// Unpack one ternary trit from a base-3 packed byte scaled by `pow3`.
/// Returns the value in `-1..=1` before multiplying by the block scale `d`.
#[inline]
fn trit_value(byte: u8, pow3: u8) -> f32 {
    let q = byte.wrapping_mul(pow3);
    let xi = ((q as u16 * 3) >> 8) as i32;
    (xi - 1) as f32
}

/// 6-bit scale/min unpacking shared by Q4_K and Q5_K.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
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

/// `kvalues_iq4nl` from ggml-common.h.
pub(crate) const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
fn iq4nl_value(nibble: u8) -> f32 {
    KVALUES_IQ4NL[(nibble & 0xF) as usize] as f32
}

/// Dequantize one block of `ty` into `out[..ty.block_size()]`.
pub fn dequantize_block(ty: GgmlType, block: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let bs = ty.block_size();
    if block.len() != ty.type_size() {
        return Err(QuantError::SizeMismatch {
            ty,
            numel: bs,
            expected: ty.type_size(),
            actual: block.len(),
        });
    }
    if out.len() < bs {
        return Err(QuantError::SizeMismatch {
            ty,
            numel: bs,
            expected: bs,
            actual: out.len(),
        });
    }
    let out = &mut out[..bs];
    match ty {
        GgmlType::F32 => {
            out[0] = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
        }
        GgmlType::F16 => out[0] = f16_to_f32(u16_at(block, 0)),
        GgmlType::BF16 => out[0] = f32::from_bits((u16_at(block, 0) as u32) << 16),
        GgmlType::I8 => out[0] = i8_at(block, 0) as f32,
        GgmlType::I16 => out[0] = i16::from_le_bytes([block[0], block[1]]) as f32,
        GgmlType::I32 => {
            out[0] = i32::from_le_bytes([block[0], block[1], block[2], block[3]]) as f32
        }
        GgmlType::I64 => {
            let mut b = [0u8; 8];
            b.copy_from_slice(&block[..8]);
            out[0] = i64::from_le_bytes(b) as f32;
        }
        GgmlType::F64 => {
            let mut b = [0u8; 8];
            b.copy_from_slice(&block[..8]);
            out[0] = f64::from_le_bytes(b) as f32;
        }
        GgmlType::Q4_0 => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..18];
            for j in 0..16 {
                out[j] = ((qs[j] & 0xF) as i32 - 8) as f32 * d;
                out[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
            }
        }
        GgmlType::Q4_1 => {
            let d = f16_to_f32(u16_at(block, 0));
            let m = f16_to_f32(u16_at(block, 2));
            let qs = &block[4..20];
            for j in 0..16 {
                out[j] = (qs[j] & 0xF) as f32 * d + m;
                out[j + 16] = (qs[j] >> 4) as f32 * d + m;
            }
        }
        GgmlType::Q5_0 => {
            let d = f16_to_f32(u16_at(block, 0));
            let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
            let qs = &block[6..22];
            for j in 0..16 {
                let xh0 = (((qh >> j) & 1) as u8) << 4;
                let xh1 = (((qh >> (j + 16)) & 1) as u8) << 4;
                let q0 = ((qs[j] & 0xF) | xh0) as i32 - 16;
                let q1 = ((qs[j] >> 4) | xh1) as i32 - 16;
                out[j] = q0 as f32 * d;
                out[j + 16] = q1 as f32 * d;
            }
        }
        GgmlType::Q5_1 => {
            let d = f16_to_f32(u16_at(block, 0));
            let m = f16_to_f32(u16_at(block, 2));
            let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
            let qs = &block[8..24];
            for j in 0..16 {
                let xh0 = (((qh >> j) & 1) as u8) << 4;
                let xh1 = (((qh >> (j + 16)) & 1) as u8) << 4;
                let q0 = (qs[j] & 0xF) | xh0;
                let q1 = (qs[j] >> 4) | xh1;
                out[j] = q0 as f32 * d + m;
                out[j + 16] = q1 as f32 * d + m;
            }
        }
        GgmlType::Q8_0 => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..34];
            for j in 0..32 {
                out[j] = i8_at(qs, j) as f32 * d;
            }
        }
        GgmlType::Q8_1 => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[4..36];
            for j in 0..32 {
                out[j] = i8_at(qs, j) as f32 * d;
            }
        }
        GgmlType::Q8_K => {
            let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
            let qs = &block[4..260];
            for j in 0..256 {
                out[j] = d * i8_at(qs, j) as f32;
            }
        }
        GgmlType::Q2_K => {
            let scales = &block[0..16];
            let qs = &block[16..80];
            let d = f16_to_f32(u16_at(block, 80));
            let dmin = f16_to_f32(u16_at(block, 82));
            let mut is = 0usize;
            let mut qoff = 0usize;
            let mut y = 0usize;
            for _n in 0..2 {
                let mut shift = 0u32;
                let q = &qs[qoff..qoff + 32];
                for _j in 0..4 {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for l in 0..16 {
                        out[y + l] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                    }
                    y += 16;
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for l in 0..16 {
                        out[y + l] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                    }
                    y += 16;
                    shift += 2;
                }
                qoff += 32;
            }
        }
        GgmlType::Q3_K => {
            let hm = &block[0..32];
            let qs = &block[32..96];
            let raw = &block[96..108];
            let d_all = f16_to_f32(u16_at(block, 108));
            // Unpack 16 signed 6-bit scales exactly like ggml's aux word shuffle.
            let mut aux = [0u32; 4];
            for k in 0..3 {
                aux[k] = u32::from_le_bytes([
                    raw[4 * k],
                    raw[4 * k + 1],
                    raw[4 * k + 2],
                    raw[4 * k + 3],
                ]);
            }
            let tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4);
            aux[0] = (aux[0] & 0x0f0f_0f0f) | ((tmp & 0x0303_0303) << 4);
            aux[1] = (aux[1] & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4);
            let mut scales = [0i8; 16];
            for (k, word) in aux.iter().enumerate() {
                for b in 0..4 {
                    scales[k * 4 + b] = ((word >> (8 * b)) & 0xFF) as u8 as i8;
                }
            }
            let mut m: u8 = 1;
            let mut is = 0usize;
            let mut y = 0usize;
            let mut qoff = 0usize;
            for _n in 0..2 {
                let mut shift = 0u32;
                let q = &qs[qoff..qoff + 32];
                for _j in 0..4 {
                    let dl = d_all * (scales[is] as i32 - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let hb = if hm[l] & m != 0 { 0 } else { 4 };
                        out[y + l] = dl * (((q[l] >> shift) & 3) as i32 - hb) as f32;
                    }
                    y += 16;
                    let dl = d_all * (scales[is] as i32 - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let hb = if hm[l + 16] & m != 0 { 0 } else { 4 };
                        out[y + l] = dl * (((q[l + 16] >> shift) & 3) as i32 - hb) as f32;
                    }
                    y += 16;
                    shift += 2;
                    m <<= 1;
                }
                qoff += 32;
            }
        }
        GgmlType::Q4_K => {
            let d = f16_to_f32(u16_at(block, 0));
            let dmin = f16_to_f32(u16_at(block, 2));
            let scales = &block[4..16];
            let qs = &block[16..144];
            let mut y = 0usize;
            for j in 0..8 {
                let (sc, m) = get_scale_min_k4(j, scales);
                let d1 = d * sc;
                let m1 = dmin * m;
                let q = &qs[32 * (j / 2)..32 * (j / 2) + 32];
                let shift = 4 * (j & 1);
                for l in 0..32 {
                    out[y + l] = d1 * ((q[l] >> shift) & 0xF) as f32 - m1;
                }
                y += 32;
            }
        }
        GgmlType::Q5_K => {
            let d = f16_to_f32(u16_at(block, 0));
            let dmin = f16_to_f32(u16_at(block, 2));
            let scales = &block[4..16];
            let qh = &block[16..48];
            let qs = &block[48..176];
            let mut y = 0usize;
            for j in 0..8 {
                let (sc, m) = get_scale_min_k4(j, scales);
                let d1 = d * sc;
                let m1 = dmin * m;
                let q = &qs[32 * (j / 2)..32 * (j / 2) + 32];
                let shift = 4 * (j & 1);
                // All eight sub-block high bits live in the 32-byte `qh` array,
                // one bit per sub-block.
                let hmask = 1u8 << j;
                for l in 0..32 {
                    let nib = (q[l] >> shift) & 0xF;
                    let hi = if qh[l] & hmask != 0 { 16 } else { 0 };
                    out[y + l] = d1 * (nib + hi) as f32 - m1;
                }
                y += 32;
            }
        }
        GgmlType::Q6_K => {
            let ql = &block[0..128];
            let qh = &block[128..192];
            let sc = &block[192..208];
            let d = f16_to_f32(u16_at(block, 208));
            for half in 0..2 {
                let ql = &ql[half * 64..half * 64 + 64];
                let qh = &qh[half * 32..half * 32 + 32];
                let sc = &sc[half * 8..half * 8 + 8];
                let y = half * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    out[y + l] = d * (sc[is] as i8 as f32) * q1 as f32;
                    out[y + l + 32] = d * (sc[is + 2] as i8 as f32) * q2 as f32;
                    out[y + l + 64] = d * (sc[is + 4] as i8 as f32) * q3 as f32;
                    out[y + l + 96] = d * (sc[is + 6] as i8 as f32) * q4 as f32;
                }
            }
        }
        GgmlType::IQ4_NL => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..18];
            for j in 0..16 {
                out[j] = d * iq4nl_value(qs[j] & 0xF);
                out[j + 16] = d * iq4nl_value(qs[j] >> 4);
            }
        }
        GgmlType::IQ4_XS => {
            let d = f16_to_f32(u16_at(block, 0));
            let scales_h = u16_at(block, 2);
            let scales_l = &block[4..8];
            let qs = &block[8..136];
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as u32
                    | (((scales_h as u32 >> (2 * ib)) & 3) << 4);
                let dl = d * (ls as i32 - 32) as f32;
                let q = &qs[ib * 16..ib * 16 + 16];
                for j in 0..16 {
                    out[ib * 32 + j] = dl * iq4nl_value(q[j] & 0xF);
                    out[ib * 32 + j + 16] = dl * iq4nl_value(q[j] >> 4);
                }
            }
        }
        GgmlType::Q1_0 => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..18];
            for j in 0..128 {
                let bit = (qs[j / 8] >> (j % 8)) & 1;
                out[j] = if bit != 0 { d } else { -d };
            }
        }
        GgmlType::Q2_0 => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..18];
            for j in 0..64 {
                let q = (qs[j / 4] >> (2 * (j % 4))) & 3;
                out[j] = (q as i32 - 1) as f32 * d;
            }
        }
        GgmlType::MXFP4 => {
            let d = e8m0_half(block[0]);
            let qs = &block[1..17];
            for j in 0..16 {
                out[j] = KVALUES_FP4[(qs[j] & 0xF) as usize] as f32 * d;
                out[j + 16] = KVALUES_FP4[(qs[j] >> 4) as usize] as f32 * d;
            }
        }
        GgmlType::NVFP4 => {
            let qs = &block[4..36];
            for s in 0..4 {
                let d = ue4m3_to_fp32(block[s]);
                for j in 0..8 {
                    let q = qs[s * 8 + j];
                    out[s * 16 + j] = KVALUES_FP4[(q & 0xF) as usize] as f32 * d;
                    out[s * 16 + j + 8] = KVALUES_FP4[(q >> 4) as usize] as f32 * d;
                }
            }
        }
        GgmlType::TQ1_0 => {
            const POW3: [u8; 5] = [1, 3, 9, 27, 81];
            let qs = &block[0..48];
            let qh = &block[48..52];
            let d = f16_to_f32(u16_at(block, 52));
            let mut y = 0usize;
            // First stage: qs[0..32) with 32 elements per trit position.
            for &p in &POW3 {
                for m in 0..32 {
                    out[y] = trit_value(qs[m], p) * d;
                    y += 1;
                }
            }
            // Second stage: qs[32..48) with 16 elements per trit position.
            for &p in &POW3 {
                for m in 0..16 {
                    out[y] = trit_value(qs[32 + m], p) * d;
                    y += 1;
                }
            }
            // Tail: qh[0..4) with 4 elements per trit position.
            for &p in &POW3[..4] {
                for &h in qh {
                    out[y] = trit_value(h, p) * d;
                    y += 1;
                }
            }
            debug_assert_eq!(y, 256);
        }
        GgmlType::TQ2_0 => {
            let qs = &block[0..64];
            let d = f16_to_f32(u16_at(block, 64));
            let mut y = 0usize;
            for chunk in qs.chunks_exact(32) {
                for l in 0..4 {
                    for m in 0..32 {
                        let q = (chunk[m] >> (2 * l)) & 3;
                        out[y] = (q as i32 - 1) as f32 * d;
                        y += 1;
                    }
                }
            }
            debug_assert_eq!(y, 256);
        }
        GgmlType::PTQ1_0 => {
            const POW3: [u8; 5] = [1, 3, 9, 27, 81];
            const STAGES: [usize; 3] = [32, 16, 8];
            let qs = &block[0..24];
            let qh = &block[24..26];
            let d = f16_to_f32(u16_at(block, 26));
            let mut y = 0usize;
            let mut j = 0usize;
            for c in STAGES {
                while j + c <= qs.len() {
                    for &p in &POW3 {
                        for m in 0..c {
                            out[y] = trit_value(qs[j + m], p) * d;
                            y += 1;
                        }
                    }
                    j += c;
                }
            }
            for &p in &POW3[..4] {
                for &h in qh {
                    out[y] = trit_value(h, p) * d;
                    y += 1;
                }
            }
            debug_assert_eq!(y, 128);
        }
        GgmlType::IQ2_XXS => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..66];
            for ib32 in 0..8 {
                let a0 = u32_at(qs, ib32 * 8);
                let a1 = u32_at(qs, ib32 * 8 + 4);
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let idx = ((a0 >> (8 * l)) & 0xFF) as usize;
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    let grid = IQ2XXS_GRID[idx];
                    let base = ib32 * 32 + l * 8;
                    for j in 0..8 {
                        out[base + j] = db * grid_byte_u64(grid, j) as f32 * sign_iq(signs, j);
                    }
                }
            }
        }
        GgmlType::IQ2_XS => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..66];
            let scales = &block[66..74];
            for ib32 in 0..8 {
                let sc = scales[ib32];
                let db = [
                    d * (0.5 + (sc & 0xF) as f32) * 0.25,
                    d * (0.5 + (sc >> 4) as f32) * 0.25,
                ];
                for l in 0..4 {
                    let w = u16_at(qs, (4 * ib32 + l) * 2);
                    let idx = (w & 511) as usize;
                    let signs = KSIGNS_IQ2XS[(w >> 9) as usize];
                    let grid = IQ2XS_GRID[idx];
                    let base = ib32 * 32 + l * 8;
                    for j in 0..8 {
                        out[base + j] =
                            db[l / 2] * grid_byte_u64(grid, j) as f32 * sign_iq(signs, j);
                    }
                }
            }
        }
        GgmlType::IQ2_S => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..66];
            let qh = &block[66..74];
            let scales = &block[74..82];
            for ib32 in 0..8 {
                let sc = scales[ib32];
                let db = [
                    d * (0.5 + (sc & 0xF) as f32) * 0.25,
                    d * (0.5 + (sc >> 4) as f32) * 0.25,
                ];
                for l in 0..4 {
                    let idx =
                        qs[4 * ib32 + l] as usize | ((((qh[ib32] as usize) >> (2 * l)) & 3) << 8);
                    // Signs live in the upper half of `qs`.
                    let signs = qs[32 + 4 * ib32 + l];
                    let grid = IQ2S_GRID[idx];
                    let base = ib32 * 32 + l * 8;
                    for j in 0..8 {
                        out[base + j] =
                            db[l / 2] * grid_byte_u64(grid, j) as f32 * sign_iq(signs, j);
                    }
                }
            }
        }
        GgmlType::IQ3_XXS => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..98];
            // qs[0..64): grid indices; qs[64..96): scales_and_signs.
            for ib32 in 0..8 {
                let aux = u32_at(qs, 64 + 4 * ib32);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let grid1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize];
                    let grid2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize];
                    let base = ib32 * 32 + l * 8;
                    for j in 0..4 {
                        out[base + j] = db * grid_byte_u32(grid1, j) as f32 * sign_iq(signs, j);
                        out[base + j + 4] =
                            db * grid_byte_u32(grid2, j) as f32 * sign_iq(signs, j + 4);
                    }
                }
            }
        }
        GgmlType::IQ3_S => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..66];
            let qh = &block[66..74];
            let signs = &block[74..106];
            let scales = &block[106..110];
            for g in 0..8 {
                let sc = (scales[g / 2] >> (4 * (g % 2))) & 0xF;
                let db = d * (1 + 2 * sc as i32) as f32;
                let qhb = qh[g];
                for l in 0..4 {
                    let idx1 =
                        qs[8 * g + 2 * l] as usize | ((((qhb >> (2 * l)) & 1) as usize) << 8);
                    let idx2 = qs[8 * g + 2 * l + 1] as usize
                        | ((((qhb >> (2 * l + 1)) & 1) as usize) << 8);
                    let g1 = IQ3S_GRID[idx1];
                    let g2 = IQ3S_GRID[idx2];
                    let sgn = signs[4 * g + l];
                    let base = g * 32 + l * 8;
                    for j in 0..4 {
                        out[base + j] = db * grid_byte_u32(g1, j) as f32 * sign_iq(sgn, j);
                        out[base + j + 4] = db * grid_byte_u32(g2, j) as f32 * sign_iq(sgn, j + 4);
                    }
                }
            }
        }
        GgmlType::IQ1_S => {
            let d = f16_to_f32(u16_at(block, 0));
            let qs = &block[2..34];
            let qh = &block[34..50];
            for ib in 0..8 {
                let qhw = u16_at(qh, 2 * ib);
                let dl = d * (2 * ((qhw >> 12) & 7) + 1) as f32;
                let delta = if qhw & 0x8000 != 0 {
                    -0.125f32
                } else {
                    0.125f32
                };
                for l in 0..4 {
                    let idx = qs[4 * ib + l] as usize | ((((qhw >> (3 * l)) & 7) as usize) << 8);
                    let grid = IQ1S_GRID[idx];
                    let base = ib * 32 + l * 8;
                    for j in 0..8 {
                        let v = grid_byte_u64(grid, j) as i8 as f32;
                        out[base + j] = dl * (v + delta);
                    }
                }
            }
        }
        GgmlType::IQ1_M => {
            let qs = &block[0..32];
            let qh = &block[32..48];
            let scales = &block[48..56];
            let sc = [
                u16_at(scales, 0),
                u16_at(scales, 2),
                u16_at(scales, 4),
                u16_at(scales, 6),
            ];
            let scale_bits = (sc[0] >> 12)
                | ((sc[1] >> 8) & 0x00f0)
                | ((sc[2] >> 4) & 0x0f00)
                | (sc[3] & 0xf000);
            let d = f16_to_f32(scale_bits);
            for ib in 0..8 {
                let scw = sc[ib / 2];
                let sh = 6 * (ib % 2);
                let dl1 = d * (2 * ((scw >> sh) & 7) + 1) as f32;
                let dl2 = d * (2 * ((scw >> (sh + 3)) & 7) + 1) as f32;
                let qh0 = qh[2 * ib];
                let qh1 = qh[2 * ib + 1];
                let idx = [
                    qs[4 * ib] as usize | ((qh0 & 7) as usize) << 8,
                    qs[4 * ib + 1] as usize | (((qh0 >> 4) & 7) as usize) << 8,
                    qs[4 * ib + 2] as usize | ((qh1 & 7) as usize) << 8,
                    qs[4 * ib + 3] as usize | (((qh1 >> 4) & 7) as usize) << 8,
                ];
                let delta = [
                    if qh0 & 0x08 != 0 { -0.125f32 } else { 0.125f32 },
                    if qh0 & 0x80 != 0 { -0.125f32 } else { 0.125f32 },
                    if qh1 & 0x08 != 0 { -0.125f32 } else { 0.125f32 },
                    if qh1 & 0x80 != 0 { -0.125f32 } else { 0.125f32 },
                ];
                for l in 0..4 {
                    let dl = if l < 2 { dl1 } else { dl2 };
                    let grid = IQ1S_GRID[idx[l]];
                    let base = ib * 32 + l * 8;
                    for j in 0..8 {
                        let v = grid_byte_u64(grid, j) as i8 as f32;
                        out[base + j] = dl * (v + delta[l]);
                    }
                }
            }
        }
        _ => return Err(QuantError::NotDequantizable(ty)),
    }
    Ok(())
}

/// Convert as many whole groups of 8 values as both slices hold, and return the
/// number of converted values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f16_row_f16c(data: &[u8], out: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let groups = out.chunks_exact_mut(8).zip(data.chunks_exact(16));
    let mut done = 0;
    for (dst, src) in groups {
        let half = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_cvtph_ps(half));
        done += 8;
    }
    done
}

/// Dequantize a contiguous row/tensor of `ty` into `out`.
pub fn dequantize_row(ty: GgmlType, data: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    if !ty.is_supported() {
        return Err(QuantError::NotDequantizable(ty));
    }
    let bs = ty.block_size();
    let ts = ty.type_size();
    let numel = out.len();
    let expected = expected_byte_len(ty, numel)?;
    if data.len() != expected {
        return Err(QuantError::SizeMismatch {
            ty,
            numel,
            expected,
            actual: data.len(),
        });
    }

    // Fast paths for element-wise formats.
    match ty {
        GgmlType::F32 => {
            for (dst, src) in out.iter_mut().zip(data.chunks_exact(4)) {
                *dst = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            }
            return Ok(());
        }
        GgmlType::F16 => {
            #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
            let mut done = 0;
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("f16c") {
                // SAFETY: the CPU has F16C, which implies AVX.
                done = unsafe { f16_row_f16c(data, out) };
            }
            for (dst, src) in out[done..].iter_mut().zip(data[done * 2..].chunks_exact(2)) {
                *dst = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
            }
            return Ok(());
        }
        GgmlType::BF16 => {
            for (dst, src) in out.iter_mut().zip(data.chunks_exact(2)) {
                *dst = f32::from_bits((u16::from_le_bytes([src[0], src[1]]) as u32) << 16);
            }
            return Ok(());
        }
        _ => {}
    }

    let nb = numel / bs;
    for b in 0..nb {
        let block = &data[b * ts..(b + 1) * ts];
        dequantize_block(ty, block, &mut out[b * bs..(b + 1) * bs])?;
    }
    Ok(())
}

/// CPU SIMD instruction-set backend used by the quantized dot/dequant kernels.
///
/// Selected once per process from runtime CPU feature detection, with an
/// optional `LOKI_SIMD=avx512|avx2|scalar` override for benchmarking and
/// parity testing. An invalid or unsupported override falls back to automatic
/// selection (AVX-512 when supported, else AVX2+FMA, else scalar; NEON on ARM).
///
/// In automatic AVX-512 mode, a small set of types that measured equal or
/// slower with 512-bit kernels on Zen 4 (`NVFP4`, `IQ2_XXS`, `IQ2_XS`,
/// `IQ3_XXS`, `IQ1_M`, `F16`, `BF16`, `I16`, `I32`) dispatch to AVX2+FMA
/// instead; `LOKI_SIMD=avx512` forces AVX-512 for all 34 types. Use
/// [`simd_backend_for`] to query the concrete backend for a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdBackend {
    /// Portable scalar fallback.
    Scalar,
    /// 128-bit kernels of 64-bit ARM processors, with dot products of bytes where the
    /// processor has them.
    Neon,
    /// AVX2+FMA 256-bit kernels (the historical x86_64 baseline).
    Avx2,
    /// AVX-512 kernels requiring `avx512f`, `avx512bw`, `avx512dq`, `avx512vl`,
    /// plus AVX2+FMA for shared 256-bit helpers.
    Avx512,
}

/// The active CPU SIMD backend for quantized dot/dequant kernels.
///
/// Resolved lazily once from CPU features and `LOKI_SIMD`. Under automatic
/// AVX-512 selection this reports `Avx512`; individual types may still use
/// AVX2+FMA via the auto-fallback list — use [`simd_backend_for`] for the
/// concrete per-type backend. See [`SimdBackend`].
pub fn simd_backend() -> SimdBackend {
    #[cfg(target_arch = "x86_64")]
    {
        crate::quant_simd::active_backend()
    }
    #[cfg(target_arch = "aarch64")]
    if crate::quant_neon::enabled() {
        return SimdBackend::Neon;
    }
    #[cfg(not(target_arch = "x86_64"))]
    SimdBackend::Scalar
}

/// Concrete backend that [`dot_row`] dispatches to for `ty` under the active
/// mode, or [`SimdBackend::Scalar`] when no SIMD kernel applies.
///
/// Matches [`simd_backend`] except in automatic AVX-512 mode, where
/// `NVFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_M`, `BF16`, `I16`, `I32`, and
/// `F16` (when F16C is available) use AVX2+FMA. `LOKI_SIMD=avx512` makes every
/// supported type dispatch to AVX-512; `LOKI_SIMD=scalar` makes every type
/// scalar.
pub fn simd_backend_for(ty: GgmlType) -> SimdBackend {
    #[cfg(target_arch = "x86_64")]
    {
        crate::quant_simd::active_backend_for(ty)
    }
    #[cfg(target_arch = "aarch64")]
    if crate::quant_neon::supports(ty) {
        return simd_backend();
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ty;
        SimdBackend::Scalar
    }
}

/// Dequantize a contiguous row/tensor of `ty` into `out` using the active
/// backend's wideners when available and supported for `ty`. Returns `true` on
/// success; `false` means the caller must fall back to [`dequantize_row`].
/// Values are identical to the scalar path.
pub fn dequantize_row_simd(ty: GgmlType, data: &[u8], out: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::quant_simd::try_dequantize_row(ty, data, out) {
            return true;
        }
    }
    let _ = (ty, data, out);
    false
}

/// Dequantize a full tensor into a freshly allocated vector.
pub fn dequantize_tensor(ty: GgmlType, data: &[u8], numel: usize) -> Result<Vec<f32>, QuantError> {
    if !ty.is_supported() {
        return Err(QuantError::NotDequantizable(ty));
    }
    // Validate before allocating so a bogus element count cannot trigger a
    // capacity-overflow panic or a huge allocation.
    let expected = expected_byte_len(ty, numel)?;
    if data.len() != expected {
        return Err(QuantError::SizeMismatch {
            ty,
            numel,
            expected,
            actual: data.len(),
        });
    }
    let mut out = Vec::new();
    out.try_reserve_exact(numel)
        .map_err(|_| QuantError::SizeOverflow {
            ty,
            numel: numel as u64,
        })?;
    out.resize(numel, 0.0);
    dequantize_row(ty, data, &mut out)?;
    Ok(out)
}

/// Whether [`dot_row`] dispatches to a runtime SIMD kernel (per [`simd_backend`])
/// for `ty`.
///
/// Always `false` on CPUs without SIMD support and when `LOKI_SIMD=scalar`; under
/// AVX2, `F16` also requires F16C.
pub fn dot_simd_supported(ty: GgmlType) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::quant_simd::dot_simd_supported(ty)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        simd_backend_for(ty) != SimdBackend::Scalar
    }
}

/// Dot product of a single quantized row with an f32 vector, decoding on the fly.
///
/// `row` must hold exactly `x.len()` values worth of blocks.
pub fn dot_row(ty: GgmlType, row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    if !ty.is_supported() {
        return Err(QuantError::NotDequantizable(ty));
    }
    let bs = ty.block_size();
    let ts = ty.type_size();
    if x.len() % bs != 0 {
        return Err(QuantError::MisalignedRow {
            ty,
            len: x.len(),
            block: bs,
        });
    }
    let expected = expected_byte_len(ty, x.len())?;
    if row.len() != expected {
        return Err(QuantError::SizeMismatch {
            ty,
            numel: x.len(),
            expected,
            actual: row.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if let Some(v) = crate::quant_simd::try_dot(ty, row, x) {
        return Ok(v);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(v) = crate::quant_neon::try_dot(ty, row, x) {
        return Ok(v);
    }

    match ty {
        GgmlType::F32 => {
            let mut acc = 0f32;
            for (s, xv) in row.chunks_exact(4).zip(x) {
                acc += f32::from_le_bytes([s[0], s[1], s[2], s[3]]) * xv;
            }
            return Ok(acc);
        }
        GgmlType::F16 => {
            let mut acc = 0f32;
            for (s, xv) in row.chunks_exact(2).zip(x) {
                acc += f16_to_f32(u16::from_le_bytes([s[0], s[1]])) * xv;
            }
            return Ok(acc);
        }
        GgmlType::BF16 => {
            let mut acc = 0f32;
            for (s, xv) in row.chunks_exact(2).zip(x) {
                acc += f32::from_bits((u16::from_le_bytes([s[0], s[1]]) as u32) << 16) * xv;
            }
            return Ok(acc);
        }
        GgmlType::Q8_0 => {
            // Specialized int8 x f32 kernel over 32-value blocks.
            let mut acc = 0f32;
            for (s, xb) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(u16_at(s, 0));
                let mut block_acc = 0f32;
                for j in 0..32 {
                    block_acc += i8_at(s, 2 + j) as f32 * xb[j];
                }
                acc += d * block_acc;
            }
            return Ok(acc);
        }
        GgmlType::Q4_0 => {
            let mut acc = 0f32;
            for (s, xb) in row.chunks_exact(18).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(u16_at(s, 0));
                let mut block_acc = 0f32;
                for j in 0..16 {
                    let q = &s[2 + j];
                    let q0 = ((q & 0xF) as i32 - 8) as f32;
                    let q1 = ((q >> 4) as i32 - 8) as f32;
                    block_acc += q0 * xb[j] + q1 * xb[j + 16];
                }
                acc += d * block_acc;
            }
            return Ok(acc);
        }
        _ => {}
    }

    let mut buf = [0f32; MAX_BLOCK_VALUES];
    let mut acc = 0f32;
    for (b, xb) in x.chunks_exact(bs).enumerate() {
        let block = &row[b * ts..(b + 1) * ts];
        dequantize_block(ty, block, &mut buf)?;
        let mut block_acc = 0f32;
        for j in 0..bs {
            block_acc += buf[j] * xb[j];
        }
        acc += block_acc;
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bytes(v: f32) -> [u8; 2] {
        f32_to_f16(v).to_le_bytes()
    }

    #[test]
    fn q4_0_known_values() {
        // 32 values, d = 0.5, nibbles 0..15 low and high.
        let mut block = Vec::new();
        block.extend_from_slice(&f16_bytes(0.5));
        for i in 0..16u8 {
            block.push(i | ((15 - i) << 4));
        }
        let mut out = [0f32; 32];
        dequantize_block(GgmlType::Q4_0, &block, &mut out).unwrap();
        for j in 0..16 {
            assert_eq!(out[j], (j as i32 - 8) as f32 * 0.5);
            assert_eq!(out[j + 16], ((15 - j) as i32 - 8) as f32 * 0.5);
        }
    }

    #[test]
    fn q8_0_roundtrip_and_dot() {
        let mut block = Vec::new();
        block.extend_from_slice(&f16_bytes(0.25));
        for i in 0..32i8 {
            block.push((i - 16) as u8);
        }
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1).collect();
        let mut out = [0f32; 32];
        dequantize_block(GgmlType::Q8_0, &block, &mut out).unwrap();
        let expected: f32 = out.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = dot_row(GgmlType::Q8_0, &block, &x).unwrap();
        assert!((expected - got).abs() < 1e-4);
    }

    #[test]
    fn q4_k_scale_unpack() {
        // scales[0..4] hold low 6 bits of scale; scales[4..8] hold low 6 bits of min.
        let mut q = [0u8; 12];
        q[0] = 10;
        q[4] = 3;
        q[8] = (5 & 0xF) | ((2 & 3) << 6); // high scale bits for j=4 (q[j-4]=q[0]>>6=0)
        q[9] = (7 & 0xF) | ((3 & 3) << 6);
        assert_eq!(get_scale_min_k4(0, &q), (10.0, 3.0));
    }

    #[test]
    fn q4_k_all_zero_min() {
        // d=1, dmin=0, all scales = 1, all nibbles = 1 -> every value 1.0
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&f16_bytes(1.0));
        block[2..4].copy_from_slice(&f16_bytes(0.0));
        // scales[0..4] (block[4..8]) = 1, mins[0..4] (block[8..12]) = 0,
        // packed high bits (block[12..16]) = 0x11 -> scale[4..8] = 1, min[4..8] = 0.
        for j in 0..4 {
            block[4 + j] = 1;
            block[8 + j] = 0;
            block[12 + j] = 0x11;
        }
        for b in block[16..144].iter_mut() {
            *b = 0x11;
        }
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::Q4_K, &block, &mut out).unwrap();
        assert!(out.iter().all(|v| (*v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn q6_k_negative_scales_are_signed() {
        // ql nibbles = 8 -> q = 8 - 32 = -24; scales = -1 (i8); d = 0.5.
        // Expected value: 0.5 * (-1) * (-24) = 12.0 everywhere.
        let mut block = vec![0u8; 210];
        for b in block[0..128].iter_mut() {
            *b = 0x88;
        }
        for b in block[192..208].iter_mut() {
            *b = 0xFF;
        }
        block[208..210].copy_from_slice(&f16_bytes(0.5));
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::Q6_K, &block, &mut out).unwrap();
        for (i, v) in out.iter().enumerate() {
            assert!((*v - 12.0).abs() < 1e-4, "value {i} = {v}");
        }
    }

    #[test]
    fn q6_k_constant_one() {
        // Construct a Q6_K block where every value equals 1.0:
        // d=1, all scales=1, all 6-bit quants = 33 (value 1).
        let mut block = vec![0u8; 210];
        // ql, qh: set low 4 bits = 1, high 2 bits = 2 -> 33 -> q=1, for all four positions
        for b in block[0..128].iter_mut() {
            *b = 0x11;
        }
        for b in block[128..192].iter_mut() {
            *b = 0b10_10_10_10; // each 2-bit field = 2
        }
        for b in block[192..208].iter_mut() {
            *b = 1;
        }
        block[208..210].copy_from_slice(&f16_bytes(1.0));
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::Q6_K, &block, &mut out).unwrap();
        assert!(
            out.iter().all(|v| (*v - 1.0).abs() < 1e-6),
            "sample: {:?}",
            &out[..8]
        );
    }

    #[test]
    fn q5_k_high_bits_use_all_groups() {
        // d = 1, dmin = 0, every scale = 1, all 5-bit quants = 18 (0x22 low nibble
        // + high bit), so every output must be 18.0. Exercises qh bit indexing for
        // all eight 32-value sub-blocks.
        let mut block = vec![0u8; 176];
        block[0..2].copy_from_slice(&f16_bytes(1.0));
        block[2..4].copy_from_slice(&f16_bytes(0.0));
        let scales = [1u8, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1];
        block[4..16].copy_from_slice(&scales);
        block[16..48].fill(0xFF);
        block[48..176].fill(0x22);
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::Q5_K, &block, &mut out).unwrap();
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, 18.0, "i={i}");
        }
    }

    #[test]
    fn unsupported_type_reports_error() {
        let err = dequantize_row(GgmlType::Q4_0_4_4, &[0u8; 18], &mut [0f32; 32]).unwrap_err();
        assert!(matches!(
            err,
            QuantError::NotDequantizable(GgmlType::Q4_0_4_4)
        ));
    }

    #[test]
    fn q8_1_known_values() {
        let mut block = vec![0u8; 36];
        block[0..2].copy_from_slice(&f16_bytes(0.5));
        block[2..4].copy_from_slice(&f16_bytes(-4.0)); // s is not used by dequantization
        for j in 0..32 {
            block[4 + j] = (j as i32 - 16) as i8 as u8;
        }
        let mut out = [0f32; 32];
        dequantize_block(GgmlType::Q8_1, &block, &mut out).unwrap();
        for j in 0..32 {
            assert_eq!(out[j], (j as i32 - 16) as f32 * 0.5);
        }
        assert_eq!(out[0], -8.0);
        assert_eq!(out[16], 0.0);
        assert_eq!(out[31], 7.5);
    }

    #[test]
    fn q8_k_known_values() {
        let d = -0.25f32;
        let mut block = vec![0u8; 292];
        block[0..4].copy_from_slice(&d.to_le_bytes());
        for j in 0..256 {
            block[4 + j] = (j as i32 - 128) as i8 as u8;
        }
        // Bytes 260..292 are bsums and are ignored by dequantization.
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::Q8_K, &block, &mut out).unwrap();
        for j in 0..256 {
            assert_eq!(out[j], d * (j as i32 - 128) as f32);
        }
        assert_eq!(out[0], 32.0);
        assert_eq!(out[128], 0.0);
        assert_eq!(out[255], -31.75);
    }

    #[test]
    fn q1_0_known_values() {
        let mut block = vec![0u8; 18];
        block[0..2].copy_from_slice(&f16_bytes(1.5));
        // 0xAA sets bits 1, 3, 5, 7 -> odd j decode to +d, even j to -d.
        for b in block[2..18].iter_mut() {
            *b = 0xAA;
        }
        let mut out = [0f32; 128];
        dequantize_block(GgmlType::Q1_0, &block, &mut out).unwrap();
        for j in 0..128 {
            let expected = if j % 2 == 1 { 1.5 } else { -1.5 };
            assert_eq!(out[j], expected, "j={j}");
        }
        assert_eq!(out[0], -1.5);
        assert_eq!(out[1], 1.5);
        assert_eq!(out[126], -1.5);
        assert_eq!(out[127], 1.5);
    }

    #[test]
    fn q2_0_known_values() {
        let d = 2.0f32;
        let mut block = vec![0u8; 18];
        block[0..2].copy_from_slice(&f16_bytes(d));
        for j in 0..2 {
            block[2 + j] = 0xE4; // lanes: -1, 0, +1, +2
        }
        for j in 2..16 {
            block[2 + j] = 0x1B; // lanes: +2, +1, 0, -1
        }
        let mut out = [0f32; 64];
        dequantize_block(GgmlType::Q2_0, &block, &mut out).unwrap();
        assert_eq!(&out[0..8], &[-2.0, 0.0, 2.0, 4.0, -2.0, 0.0, 2.0, 4.0]);
        assert_eq!(&out[8..12], &[4.0, 2.0, 0.0, -2.0]);
        assert_eq!(&out[60..64], &[4.0, 2.0, 0.0, -2.0]);
        for j in 0..64 {
            let byte = block[2 + j / 4];
            let q = (byte >> (2 * (j % 4))) & 3;
            assert_eq!(out[j], (q as i32 - 1) as f32 * d, "j={j}");
        }
    }

    #[test]
    fn fp4_scale_helpers() {
        assert_eq!(e8m0_half(0).to_bits(), 0x0020_0000); // 2^-128
        assert_eq!(e8m0_half(1).to_bits(), 0x0040_0000); // 2^-127
        assert_eq!(e8m0_half(2).to_bits(), 1u32 << 23); // 2^-126
        assert_eq!(e8m0_half(127), 0.5); // 2^(127-128)
        assert_eq!(e8m0_half(128), 1.0);
        assert_eq!(e8m0_half(254).to_bits(), 253u32 << 23); // 2^126
        assert_eq!(e8m0_half(255).to_bits(), 254u32 << 23); // 2^127

        assert_eq!(ue4m3_to_fp32(0x00), 0.0);
        assert_eq!(ue4m3_to_fp32(0x7F), 0.0);
        assert_eq!(ue4m3_to_fp32(0x38), 0.5); // exp=7, man=0
        assert_eq!(ue4m3_to_fp32(0x08), 1.0 / 128.0); // 2^-6 * 0.5
        assert_eq!(ue4m3_to_fp32(0x01), 1.0 / 1024.0); // subnormal 1 * 2^-9 * 0.5
        assert_eq!(ue4m3_to_fp32(0x07), 7.0 / 1024.0);
        assert_eq!(ue4m3_to_fp32(0x40), 1.0);
        assert_eq!(ue4m3_to_fp32(0x78), 128.0);
        assert_eq!(ue4m3_to_fp32(0x7E), 224.0);
    }

    #[test]
    fn mxfp4_known_values() {
        const KV: [f32; 16] = [
            0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
        ];
        let mut block = vec![0u8; 17];
        block[0] = 128; // d = 1.0
        for j in 0..16u8 {
            block[1 + j as usize] = j | ((15 - j) << 4);
        }
        let mut out = [0f32; 32];
        dequantize_block(GgmlType::MXFP4, &block, &mut out).unwrap();
        for j in 0..16 {
            assert_eq!(out[j], KV[j]);
            assert_eq!(out[j + 16], KV[15 - j]);
        }
        assert_eq!(out[0], 0.0);
        assert_eq!(out[3], 3.0);
        assert_eq!(out[5], 6.0);
        assert_eq!(out[15], -12.0);
        assert_eq!(out[16], -12.0);
        assert_eq!(out[24], 12.0);
        assert_eq!(out[31], 0.0);

        // e = 127 -> d = 0.5, nibble 1 selects kvalues_fp4[1] = 1.
        let mut half = vec![0u8; 17];
        half[0] = 127;
        for b in half[1..].iter_mut() {
            *b = 0x11;
        }
        dequantize_block(GgmlType::MXFP4, &half, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.5));
    }

    #[test]
    fn nvfp4_known_values() {
        const KV: [f32; 16] = [
            0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
        ];
        let scales = [0x38u8, 0x40, 0x00, 0x7F]; // 0.5, 1.0, 0.0, 0.0
        let scales_f = [0.5f32, 1.0, 0.0, 0.0];
        let mut block = vec![0u8; 36];
        block[0..4].copy_from_slice(&scales);
        for s in 0..4 {
            for j in 0..8u8 {
                block[4 + s * 8 + j as usize] = j | ((15 - j) << 4);
            }
        }
        let mut out = [0f32; 64];
        dequantize_block(GgmlType::NVFP4, &block, &mut out).unwrap();
        for s in 0..4 {
            for j in 0..8 {
                assert_eq!(out[s * 16 + j], KV[j] * scales_f[s]);
                assert_eq!(out[s * 16 + j + 8], KV[15 - j] * scales_f[s]);
            }
        }
        assert_eq!(&out[0..8], &[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);
        assert_eq!(
            &out[8..16],
            &[-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0]
        );
        assert_eq!(&out[16..24], &[0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]);
        assert_eq!(
            &out[24..32],
            &[-12.0, -8.0, -6.0, -4.0, -3.0, -2.0, -1.0, 0.0]
        );
        assert!(out[32..64].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn tq2_0_known_values() {
        let mut block = vec![0u8; 66];
        block[0..32].fill(0xE4); // lanes: -1, 0, +1, +2
        block[32..64].fill(0x1B); // lanes: +2, +1, 0, -1
        block[64..66].copy_from_slice(&f16_bytes(2.0));
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::TQ2_0, &block, &mut out).unwrap();
        for k in 0..256 {
            let chunk = k / 128;
            let lane = (k % 128) / 32;
            let expected = if chunk == 0 {
                (lane as i32 - 1) as f32 * 2.0
            } else {
                (2 - lane as i32) as f32 * 2.0
            };
            assert_eq!(out[k], expected, "k={k}");
        }
        assert_eq!(&out[0..32], &[-2.0; 32]);
        assert_eq!(&out[32..64], &[0.0; 32]);
        assert_eq!(&out[64..96], &[2.0; 32]);
        assert_eq!(&out[96..128], &[4.0; 32]);
        assert_eq!(&out[128..160], &[4.0; 32]);
        assert_eq!(&out[160..192], &[2.0; 32]);
        assert_eq!(&out[192..224], &[0.0; 32]);
        assert_eq!(&out[224..256], &[-2.0; 32]);
    }

    #[test]
    fn tq1_0_zero_pattern_and_single_byte() {
        let mut block = vec![0u8; 54];
        block[52..54].copy_from_slice(&f16_bytes(1.5));
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::TQ1_0, &block, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == -1.5));

        // 0x40 * {1,3,9,27,81} mod 256 = {64,192,64,192,64} -> trits {-1,+1,-1,+1,-1}.
        let mut block = vec![0x40u8; 54];
        block[52..54].copy_from_slice(&f16_bytes(1.0));
        dequantize_block(GgmlType::TQ1_0, &block, &mut out).unwrap();
        let mut k = 0usize;
        for (width, rounds) in [(32usize, 5usize), (16, 5), (4, 4)] {
            for n in 0..rounds {
                let expected = if n % 2 == 0 { -1.0 } else { 1.0 };
                for _ in 0..width {
                    assert_eq!(out[k], expected, "k={k}");
                    k += 1;
                }
            }
        }
        assert_eq!(k, 256);

        // Single active byte qs[5] = 0x40 affects outputs 5 + 32*n for n in 0..5.
        let mut block = vec![0u8; 54];
        block[5] = 0x40;
        block[52..54].copy_from_slice(&f16_bytes(1.0));
        dequantize_block(GgmlType::TQ1_0, &block, &mut out).unwrap();
        let trits = [-1.0f32, 1.0, -1.0, 1.0, -1.0];
        for k in 0..256 {
            let expected = if k >= 5 && (k - 5) % 32 == 0 && (k - 5) / 32 < 5 {
                trits[(k - 5) / 32]
            } else {
                -1.0
            };
            assert_eq!(out[k], expected, "k={k}");
        }
    }

    #[test]
    fn ptq1_0_zero_pattern_and_single_byte() {
        let mut block = vec![0u8; 28];
        block[26..28].copy_from_slice(&f16_bytes(2.0));
        let mut out = [0f32; 128];
        dequantize_block(GgmlType::PTQ1_0, &block, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == -2.0));

        let mut block = vec![0x40u8; 28];
        block[26..28].copy_from_slice(&f16_bytes(1.0));
        dequantize_block(GgmlType::PTQ1_0, &block, &mut out).unwrap();
        let mut k = 0usize;
        for (width, rounds) in [(16usize, 5usize), (8, 5), (2, 4)] {
            for n in 0..rounds {
                let expected = if n % 2 == 0 { -1.0 } else { 1.0 };
                for _ in 0..width {
                    assert_eq!(out[k], expected, "k={k}");
                    k += 1;
                }
            }
        }
        assert_eq!(k, 128);

        // Single active byte qs[3] = 0x40 affects outputs 3 + 16*n for n in 0..5.
        let mut block = vec![0u8; 28];
        block[3] = 0x40;
        block[26..28].copy_from_slice(&f16_bytes(1.0));
        dequantize_block(GgmlType::PTQ1_0, &block, &mut out).unwrap();
        let trits = [-1.0f32, 1.0, -1.0, 1.0, -1.0];
        for k in 0..128 {
            let expected = if k >= 3 && (k - 3) % 16 == 0 && (k - 3) / 16 < 5 {
                trits[(k - 3) / 16]
            } else {
                -1.0
            };
            assert_eq!(out[k], expected, "k={k}");
        }
    }

    #[test]
    fn iq2_xxs_known_and_oracle() {
        let mut block = vec![0u8; 66];
        block[0..2].copy_from_slice(&f16_bytes(1.0));
        let sign_ids = [0u8, 1, 3, 0x0f];
        let sign_bits: u32 = ((sign_ids[1] as u32) << 7)
            | ((sign_ids[2] as u32) << 14)
            | ((sign_ids[3] as u32) << 21);
        for ib32 in 0..8 {
            let scale = (2 + (ib32 as u32 % 3)) as u32; // 2, 3, 4, 2, ...
            let a0_bytes = [
                (ib32 * 4) as u8,
                (ib32 * 4 + 1) as u8,
                (ib32 * 4 + 2) as u8,
                (ib32 * 4 + 3) as u8,
            ];
            let a1 = (scale << 28) | sign_bits;
            let off = 2 + ib32 * 8;
            block[off..off + 4].copy_from_slice(&a0_bytes);
            block[off + 4..off + 8].copy_from_slice(&a1.to_le_bytes());
        }
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::IQ2_XXS, &block, &mut out).unwrap();
        // ib32 = 0: db = 0.625. Grid 0 = eight 8s; grid 1 = [0x2b, 8...];
        // grid 2 = [0x19, 0x19, 8...]; grid 3 = [8, 0x2b, 8...].
        let expected_first32: [f32; 32] = [
            5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, // signs 0x00
            -26.875, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, -5.0, // signs 0x81
            -15.625, -15.625, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, // signs 0x03
            -5.0, -26.875, -5.0, -5.0, 5.0, 5.0, 5.0, 5.0, // signs 0x0f
        ];
        assert_eq!(&out[0..32], &expected_first32);
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let a0 =
                u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
            let a1 = u32::from_le_bytes([
                block[off + 4],
                block[off + 5],
                block[off + 6],
                block[off + 7],
            ]);
            let db = 1.0f32 * (0.5 + (a1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let idx = ((a0 >> (8 * l)) & 0xFF) as usize;
                let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                let grid = IQ2XXS_GRID[idx];
                for j in 0..8 {
                    let g = ((grid >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                    assert_eq!(
                        out[ib32 * 32 + l * 8 + j],
                        db * g * s,
                        "ib32={ib32} l={l} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn iq2_xs_known_and_oracle() {
        let mut block = vec![0u8; 74];
        block[0..2].copy_from_slice(&f16_bytes(1.0));
        let sign_ids = [0u8, 1, 3, 0x0f];
        for ib32 in 0..8 {
            let low = (2 + (ib32 % 3)) as u8;
            let high = (4 + (ib32 % 4)) as u8;
            block[66 + ib32] = low | (high << 4);
            for l in 0..4 {
                let idx = ((ib32 * 4 + l) as u16) & 511;
                let w = idx | ((sign_ids[l] as u16) << 9);
                let off = 2 + (4 * ib32 + l) * 2;
                block[off..off + 2].copy_from_slice(&w.to_le_bytes());
            }
        }
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::IQ2_XS, &block, &mut out).unwrap();
        // ib32 = 0: db[0] = 0.625 (l=0,1), db[1] = 1.125 (l=2,3).
        let expected_first32: [f32; 32] = [
            5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, // idx 0, signs 0
            -26.875, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, -5.0, // idx 1, signs 0x81
            -28.125, -28.125, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, // idx 2, signs 0x03
            -9.0, -48.375, -9.0, -9.0, 9.0, 9.0, 9.0, 9.0, // idx 3, signs 0x0f
        ];
        assert_eq!(&out[0..32], &expected_first32);
        for ib32 in 0..8 {
            let sc = block[66 + ib32];
            let db = [
                1.0f32 * (0.5 + (sc & 0xF) as f32) * 0.25,
                1.0f32 * (0.5 + (sc >> 4) as f32) * 0.25,
            ];
            for l in 0..4 {
                let off = 2 + (4 * ib32 + l) * 2;
                let w = u16::from_le_bytes([block[off], block[off + 1]]);
                let grid = IQ2XS_GRID[(w & 511) as usize];
                let signs = KSIGNS_IQ2XS[(w >> 9) as usize];
                for j in 0..8 {
                    let g = ((grid >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                    assert_eq!(
                        out[ib32 * 32 + l * 8 + j],
                        db[l / 2] * g * s,
                        "ib32={ib32} l={l} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn iq2_s_known_and_oracle() {
        let mut block = vec![0u8; 82];
        block[0..2].copy_from_slice(&f16_bytes(1.0));
        // ib32 = 0: qh = 0, low bytes 0..3, scales low=1 high=7, hand sign masks.
        block[66] = 0x00;
        block[74] = 0x71; // low nibble 1, high nibble 7
        let hand_signs = [0x00u8, 0x81, 0x03, 0x0f];
        for l in 0..4 {
            block[2 + l] = l as u8;
            block[2 + 32 + l] = hand_signs[l]; // signs live in the upper half of qs
        }
        for ib32 in 1..8 {
            block[74 + ib32] = ((1 + ib32 % 4) as u8) | (((7 - ib32 % 4) as u8) << 4);
            block[66 + ib32] = 0xE4; // high index bits for l = 0..3 are 0,1,2,3
            for l in 0..4 {
                block[2 + 4 * ib32 + l] = ((ib32 * 4 + l) * 3 % 256) as u8;
                block[2 + 32 + 4 * ib32 + l] = [0x81u8, 0x42, 0x24, 0x18][l];
            }
        }
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::IQ2_S, &block, &mut out).unwrap();
        // ib32 = 0: db0 = 0.375 (l=0,1), db1 = 1.875 (l=2,3).
        let expected_first32: [f32; 32] = [
            3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, -16.125, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, -3.0,
            -46.875, -46.875, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, -15.0, -80.625, -15.0, -15.0,
            15.0, 15.0, 15.0, 15.0,
        ];
        assert_eq!(&out[0..32], &expected_first32);
        for ib32 in 0..8 {
            let sc = block[74 + ib32];
            let db = [
                1.0f32 * (0.5 + (sc & 0xF) as f32) * 0.25,
                1.0f32 * (0.5 + (sc >> 4) as f32) * 0.25,
            ];
            let qhb = block[66 + ib32];
            for l in 0..4 {
                let idx =
                    block[2 + 4 * ib32 + l] as usize | ((((qhb as usize) >> (2 * l)) & 3) << 8);
                let signs = block[2 + 32 + 4 * ib32 + l];
                let grid = IQ2S_GRID[idx];
                for j in 0..8 {
                    let g = ((grid >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                    assert_eq!(
                        out[ib32 * 32 + l * 8 + j],
                        db[l / 2] * g * s,
                        "ib32={ib32} l={l} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn iq3_xxs_known_and_oracle() {
        let mut block = vec![0u8; 98];
        block[0..2].copy_from_slice(&f16_bytes(1.0));
        let sign_ids = [0u8, 1, 3, 0x0f];
        let sign_bits: u32 = ((sign_ids[1] as u32) << 7)
            | ((sign_ids[2] as u32) << 14)
            | ((sign_ids[3] as u32) << 21);
        // ib32 = 0: grid indices 0..7, scale nibble 3 (db = 1.75).
        for k in 0..8 {
            block[2 + k] = k as u8;
        }
        let aux0 = (3u32 << 28) | sign_bits;
        block[66..70].copy_from_slice(&aux0.to_le_bytes());
        for ib32 in 1..8 {
            for k in 0..8 {
                block[2 + 8 * ib32 + k] = ((ib32 * 8 + k) * 11 % 256) as u8;
            }
            let scale = (2 + (ib32 % 5)) as u32;
            let aux = (scale << 28) | sign_bits;
            let off = 66 + 4 * ib32;
            block[off..off + 4].copy_from_slice(&aux.to_le_bytes());
        }
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::IQ3_XXS, &block, &mut out).unwrap();
        let expected_first32: [f32; 32] = [
            7.0, 7.0, 7.0, 7.0, 35.0, 7.0, 7.0, 7.0, // l=0, signs 0x00
            -63.0, 7.0, 7.0, 7.0, 21.0, 21.0, 7.0, -7.0, // l=1, signs 0x81
            -49.0, -21.0, 7.0, 7.0, 108.5, 21.0, 7.0, 7.0, // l=2, signs 0x03
            -7.0, -35.0, -7.0, -7.0, 35.0, 35.0, 7.0, 7.0, // l=3, signs 0x0f
        ];
        assert_eq!(&out[0..32], &expected_first32);
        for ib32 in 0..8 {
            let off = 66 + 4 * ib32;
            let aux =
                u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
            let db = 1.0f32 * (0.5 + (aux >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[block[2 + 8 * ib32 + 2 * l] as usize];
                let grid2 = IQ3XXS_GRID[block[2 + 8 * ib32 + 2 * l + 1] as usize];
                for j in 0..4 {
                    let g1 = ((grid1 >> (8 * j)) & 0xFF) as f32;
                    let g2 = ((grid2 >> (8 * j)) & 0xFF) as f32;
                    let s1 = if signs & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                    let s2 = if signs & (1u8 << (j + 4)) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    let base = ib32 * 32 + l * 8;
                    assert_eq!(out[base + j], db * g1 * s1, "j={j}");
                    assert_eq!(out[base + j + 4], db * g2 * s2, "j={j}");
                }
            }
        }
    }

    #[test]
    fn iq3_s_known_and_oracle() {
        let mut block = vec![0u8; 110];
        block[0..2].copy_from_slice(&f16_bytes(1.0));
        // Group 2p uses the low nibble of scales[p], group 2p+1 the high nibble.
        let scales = [0x31u8, 0x42, 0x53, 0x64];
        block[106..110].copy_from_slice(&scales);
        // g = 0: qh = 0, qs[0..8] = 0..7, hand sign masks.
        block[66] = 0x00;
        for k in 0..8 {
            block[2 + k] = k as u8;
        }
        let hand_signs = [0x00u8, 0x81, 0x03, 0x0f];
        block[74..78].copy_from_slice(&hand_signs);
        for g in 1..8 {
            block[66 + g] = 0xE4 ^ ((g as u8).wrapping_mul(0x1B));
            for k in 0..8 {
                block[2 + 8 * g + k] = ((g * 8 + k) * 7 + 3) as u8;
            }
            for l in 0..4 {
                block[74 + 4 * g + l] =
                    0xA5u8.wrapping_add((g as u8 * 4 + l as u8).wrapping_mul(17));
            }
        }
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::IQ3_S, &block, &mut out).unwrap();
        // g = 0: sc = 1 -> db = 3.0.
        let expected_first32: [f32; 32] = [
            3.0, 3.0, 3.0, 3.0, 9.0, 3.0, 3.0, 3.0, -15.0, 3.0, 3.0, 3.0, 33.0, 3.0, 3.0, -3.0,
            -45.0, -3.0, 3.0, 3.0, 3.0, 9.0, 3.0, 3.0, -9.0, -9.0, -3.0, -3.0, 15.0, 9.0, 3.0, 3.0,
        ];
        assert_eq!(&out[0..32], &expected_first32);
        for g in 0..8 {
            let sc = (scales[g / 2] >> (4 * (g % 2))) & 0xF;
            let db = 1.0f32 * (1 + 2 * sc as i32) as f32;
            let qhb = block[66 + g];
            for l in 0..4 {
                let idx1 =
                    block[2 + 8 * g + 2 * l] as usize | ((((qhb >> (2 * l)) & 1) as usize) << 8);
                let idx2 = block[2 + 8 * g + 2 * l + 1] as usize
                    | ((((qhb >> (2 * l + 1)) & 1) as usize) << 8);
                let g1 = IQ3S_GRID[idx1];
                let g2 = IQ3S_GRID[idx2];
                let sgn = block[74 + 4 * g + l];
                for j in 0..4 {
                    let v1 = ((g1 >> (8 * j)) & 0xFF) as f32;
                    let v2 = ((g2 >> (8 * j)) & 0xFF) as f32;
                    let s1 = if sgn & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                    let s2 = if sgn & (1u8 << (j + 4)) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    let base = g * 32 + l * 8;
                    assert_eq!(out[base + j], db * v1 * s1, "g={g} l={l} j={j}");
                    assert_eq!(out[base + j + 4], db * v2 * s2, "g={g} l={l} j={j}");
                }
            }
        }
    }

    #[test]
    fn iq1_s_known_and_oracle() {
        let mut block = vec![0u8; 50];
        block[0..2].copy_from_slice(&f16_bytes(1.0));
        // ib = 0: scale 3 (dl = 7.0), negative delta, high index bits 0.
        let qhw0: u16 = (3 << 12) | 0x8000;
        block[34..36].copy_from_slice(&qhw0.to_le_bytes());
        for l in 0..4 {
            block[2 + l] = l as u8;
        }
        // ib = 1: scale 0 (dl = 1.0), positive delta, high index bits 1,2,3,4.
        let qhw1: u16 = 1 | (2 << 3) | (3 << 6) | (4 << 9);
        block[36..38].copy_from_slice(&qhw1.to_le_bytes());
        for l in 0..4 {
            block[6 + l] = l as u8;
        }
        // ib = 2..7: deterministic mixed high index bits, scale, and delta sign.
        for ib in 2..8 {
            let high = ((ib as u16).wrapping_mul(0x249)) & 0x0FFF;
            let qhw = (((ib as u16 % 7) << 12) | if ib % 2 == 0 { 0x8000 } else { 0 }) | high;
            block[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&qhw.to_le_bytes());
            for l in 0..4 {
                block[2 + 4 * ib + l] = ((ib * 4 + l) * 13 % 256) as u8;
            }
        }
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::IQ1_S, &block, &mut out).unwrap();
        // ib = 0: dl = 7.0, delta = -0.125, grids 0..3.
        let expected_first32: [f32; 32] = [
            -7.875, -7.875, -7.875, -7.875, -7.875, -7.875, -7.875, -7.875, 6.125, -7.875, -7.875,
            -7.875, -7.875, -7.875, -7.875, -7.875, -0.875, -0.875, -7.875, -7.875, -7.875, -7.875,
            -7.875, -7.875, -7.875, 6.125, -7.875, -7.875, -7.875, -7.875, -7.875, -7.875,
        ];
        assert_eq!(&out[0..32], &expected_first32);
        for ib in 0..8 {
            let off = 34 + 2 * ib;
            let qhw = u16::from_le_bytes([block[off], block[off + 1]]);
            let dl = 1.0f32 * (2 * ((qhw >> 12) & 7) + 1) as f32;
            let delta = if qhw & 0x8000 != 0 {
                -0.125f32
            } else {
                0.125f32
            };
            for l in 0..4 {
                let idx = block[2 + 4 * ib + l] as usize | ((((qhw >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx];
                for j in 0..8 {
                    let v = ((grid >> (8 * j)) & 0xFF) as u8 as i8 as f32;
                    assert_eq!(
                        out[ib * 32 + l * 8 + j],
                        dl * (v + delta),
                        "ib={ib} l={l} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn iq1_m_known_and_oracle() {
        let mut block = vec![0u8; 56];
        // d = f16(1.0) = 0x3C00: nibbles [0, 0, 0xC, 0x3] go into scales[0..4]
        // top nibbles. Low 12 bits of each word hold four 3-bit scales.
        let sc = [
            0x0000u16 | 1 | (2 << 3) | (3 << 6) | (4 << 9), // 0x08D1
            0x0000u16 | 5 | (6 << 3) | (7 << 6) | (0 << 9), // 0x01F5
            0xC000u16 | 0 | (1 << 3) | (2 << 6) | (3 << 9), // 0xC688
            0x3000u16 | 4 | (5 << 3) | (6 << 6) | (7 << 9), // 0x3FAC
        ];
        for (i, &w) in sc.iter().enumerate() {
            block[48 + 2 * i..50 + 2 * i].copy_from_slice(&w.to_le_bytes());
        }
        // ib = 0: qh[0] = 0x88 -> high index bits 0, deltas 0,1 negative;
        // qh[1] = 0x08 -> high index bits 0, delta 2 negative, delta 3 positive.
        block[32] = 0x88;
        block[33] = 0x08;
        for l in 0..4 {
            block[l] = l as u8;
        }
        // ib = 1: qh[2] = qh[3] = 0 -> all deltas positive, zero high bits.
        for l in 0..4 {
            block[4 + l] = l as u8;
        }
        // ib = 2..7: deterministic mixed high index bits and delta signs.
        for ib in 2..8 {
            block[32 + 2 * ib] = 0x21u8.wrapping_add((ib as u8).wrapping_mul(0x11));
            block[32 + 2 * ib + 1] = 0x43u8.wrapping_add((ib as u8).wrapping_mul(0x13));
            for l in 0..4 {
                block[4 * ib + l] = ((ib * 4 + l) * 9 + 5) as u8;
            }
        }
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::IQ1_M, &block, &mut out).unwrap();
        // ib = 0: dl1 = 3.0 (l=0,1), dl2 = 5.0 (l=2,3), deltas [-,-,-,+].
        let expected_ib0: [f32; 32] = [
            -3.375, -3.375, -3.375, -3.375, -3.375, -3.375, -3.375, -3.375, 2.625, -3.375, -3.375,
            -3.375, -3.375, -3.375, -3.375, -3.375, -0.625, -0.625, -5.625, -5.625, -5.625, -5.625,
            -5.625, -5.625, -4.375, 5.625, -4.375, -4.375, -4.375, -4.375, -4.375, -4.375,
        ];
        assert_eq!(&out[0..32], &expected_ib0);
        // ib = 1: dl1 = 7.0 (l=0,1), dl2 = 9.0 (l=2,3), all deltas +0.125.
        let expected_ib1: [f32; 32] = [
            -6.125, -6.125, -6.125, -6.125, -6.125, -6.125, -6.125, -6.125, 7.875, -6.125, -6.125,
            -6.125, -6.125, -6.125, -6.125, -6.125, 1.125, 1.125, -7.875, -7.875, -7.875, -7.875,
            -7.875, -7.875, -7.875, 10.125, -7.875, -7.875, -7.875, -7.875, -7.875, -7.875,
        ];
        assert_eq!(&out[32..64], &expected_ib1);
        for ib in 0..8 {
            let scw = sc[ib / 2];
            let sh = 6 * (ib % 2);
            let dl1 = 1.0f32 * (2 * ((scw >> sh) & 7) + 1) as f32;
            let dl2 = 1.0f32 * (2 * ((scw >> (sh + 3)) & 7) + 1) as f32;
            let qh0 = block[32 + 2 * ib];
            let qh1 = block[32 + 2 * ib + 1];
            let idx = [
                block[4 * ib] as usize | ((qh0 & 7) as usize) << 8,
                block[4 * ib + 1] as usize | (((qh0 >> 4) & 7) as usize) << 8,
                block[4 * ib + 2] as usize | ((qh1 & 7) as usize) << 8,
                block[4 * ib + 3] as usize | (((qh1 >> 4) & 7) as usize) << 8,
            ];
            let delta = [
                if qh0 & 0x08 != 0 { -0.125f32 } else { 0.125f32 },
                if qh0 & 0x80 != 0 { -0.125f32 } else { 0.125f32 },
                if qh1 & 0x08 != 0 { -0.125f32 } else { 0.125f32 },
                if qh1 & 0x80 != 0 { -0.125f32 } else { 0.125f32 },
            ];
            for l in 0..4 {
                let dl = if l < 2 { dl1 } else { dl2 };
                let grid = IQ1S_GRID[idx[l]];
                for j in 0..8 {
                    let v = ((grid >> (8 * j)) & 0xFF) as u8 as i8 as f32;
                    assert_eq!(
                        out[ib * 32 + l * 8 + j],
                        dl * (v + delta[l]),
                        "ib={ib} l={l} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn iq1_m_scale_packing_uses_all_four_words() {
        let mut block = vec![0u8; 56];
        // Zero low scales; top nibbles 1,2,3,4 -> scale bits 0x4321.
        let sc = [0x1000u16, 0x2000, 0x3000, 0x4000];
        for (i, &w) in sc.iter().enumerate() {
            block[48 + 2 * i..50 + 2 * i].copy_from_slice(&w.to_le_bytes());
        }
        let mut out = [0f32; 256];
        dequantize_block(GgmlType::IQ1_M, &block, &mut out).unwrap();
        let d = f16_to_f32(0x4321);
        // dl = d * 1, delta = +0.125, grid index 0 is eight -1s.
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, d * -0.875, "i={i}");
        }
    }

    #[test]
    fn quant_tables_sanity() {
        assert_eq!(
            KVALUES_FP4,
            [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
        );
        assert_eq!(KMASK_IQ2XS, [1, 2, 4, 8, 16, 32, 64, 128]);
        assert_eq!(KSIGNS_IQ2XS.len(), 128);
        assert_eq!(KSIGNS_IQ2XS[0], 0x00);
        assert_eq!(KSIGNS_IQ2XS[1], 0x81);
        assert_eq!(KSIGNS_IQ2XS[3], 0x03);
        assert_eq!(KSIGNS_IQ2XS[0x0f], 0x0f);
        assert_eq!(KSIGNS_IQ2XS[127], 0xff);
        assert_eq!(IQ2XXS_GRID.len(), 256);
        assert_eq!(IQ2XS_GRID.len(), 512);
        assert_eq!(IQ2S_GRID.len(), 1024);
        assert_eq!(IQ3XXS_GRID.len(), 256);
        assert_eq!(IQ3S_GRID.len(), 512);
        assert_eq!(IQ1S_GRID.len(), 2048);
        assert_eq!(IQ2XXS_GRID[0], 0x0808_0808_0808_0808);
        assert_eq!(IQ2XXS_GRID[1], 0x0808_0808_0808_082b);
        assert_eq!(IQ2XS_GRID[0], 0x0808_0808_0808_0808);
        assert_eq!(IQ2S_GRID[0], 0x0808_0808_0808_0808);
        assert_eq!(IQ3XXS_GRID[0], 0x0404_0404);
        assert_eq!(IQ3XXS_GRID[1], 0x0404_0414);
        assert_eq!(IQ3S_GRID[0], 0x0101_0101);
        assert_eq!(IQ3S_GRID[1], 0x0101_0103);
        assert_eq!(IQ1S_GRID[0], u64::MAX);
        assert_eq!(IQ1S_GRID[1], 0xffff_ffff_ffff_ff01);
        assert_eq!(IQ1S_GRID[2047], 0x0101_0101_0101_0101);
        for &word in IQ1S_GRID.iter() {
            for j in 0..8 {
                let b = ((word >> (8 * j)) & 0xFF) as u8 as i8;
                assert!(b == -1 || b == 0 || b == 1, "unexpected IQ1S byte {b}");
            }
        }
    }

    #[test]
    fn all_new_types_sizes_and_dequantize_row() {
        let new_types = [
            (GgmlType::Q8_1, 32usize, 36usize),
            (GgmlType::Q8_K, 256, 292),
            (GgmlType::IQ2_XXS, 256, 66),
            (GgmlType::IQ2_XS, 256, 74),
            (GgmlType::IQ3_XXS, 256, 98),
            (GgmlType::IQ1_S, 256, 50),
            (GgmlType::IQ3_S, 256, 110),
            (GgmlType::IQ2_S, 256, 82),
            (GgmlType::IQ1_M, 256, 56),
            (GgmlType::TQ1_0, 256, 54),
            (GgmlType::TQ2_0, 256, 66),
            (GgmlType::MXFP4, 32, 17),
            (GgmlType::NVFP4, 64, 36),
            (GgmlType::Q1_0, 128, 18),
            (GgmlType::Q2_0, 64, 18),
            (GgmlType::PTQ1_0, 128, 28),
        ];
        for (ty, bs, ts) in new_types {
            assert!(ty.is_supported(), "{ty:?} should be supported");
            assert_eq!(ty.block_size(), bs, "{ty:?} block size");
            assert_eq!(ty.type_size(), ts, "{ty:?} type size");
            let data = vec![0u8; ts * 2];
            let mut out = vec![0f32; bs * 2];
            dequantize_row(ty, &data, &mut out).unwrap();
            assert!(
                out.iter().all(|v| v.is_finite()),
                "{ty:?} produced non-finite values"
            );
        }
        for ty in [
            GgmlType::Q4_0_4_4,
            GgmlType::Q4_0_4_8,
            GgmlType::Q4_0_8_8,
            GgmlType::IQ4_NL_4_4,
            GgmlType::IQ4_NL_4_8,
            GgmlType::IQ4_NL_8_8,
        ] {
            assert!(!ty.is_supported(), "{ty:?} should be unsupported");
            let mut out = vec![0f32; ty.block_size()];
            let err = dequantize_row(ty, &vec![0u8; ty.type_size()], &mut out).unwrap_err();
            assert!(matches!(err, QuantError::NotDequantizable(t) if t == ty));
        }
    }

    #[test]
    fn dot_row_parity_new_types() {
        fn lcg(state: &mut u64) -> u64 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *state
        }
        let cases = [
            (GgmlType::TQ2_0, 2usize),
            (GgmlType::MXFP4, 3),
            (GgmlType::IQ3_S, 2),
            (GgmlType::IQ1_M, 2),
            (GgmlType::Q8_K, 1),
        ];
        for (ty, blocks) in cases {
            let bs = ty.block_size();
            let ts = ty.type_size();
            let mut state = 0x1234_5678_9abc_def0u64 ^ ty.id() as u64;
            let mut row = vec![0u8; blocks * ts];
            for b in 0..blocks {
                for i in 0..ts {
                    row[b * ts + i] = (lcg(&mut state) >> 33) as u8;
                }
                let base = b * ts;
                match ty {
                    GgmlType::TQ2_0 => {
                        row[base + 64..base + 66].copy_from_slice(&f16_bytes(0.03125))
                    }
                    GgmlType::MXFP4 => row[base] = 126 + (b as u8 % 4),
                    GgmlType::IQ3_S => row[base..base + 2].copy_from_slice(&f16_bytes(0.015625)),
                    GgmlType::IQ1_M => {
                        // d = 0.03125 (f16 0x2800) with nonzero 3-bit scales.
                        row[base + 48..base + 56]
                            .copy_from_slice(&[0x11, 0x00, 0x22, 0x00, 0x33, 0x80, 0x44, 0x20]);
                    }
                    GgmlType::Q8_K => {
                        row[base..base + 4].copy_from_slice(&0.00390625f32.to_le_bytes())
                    }
                    _ => {}
                }
            }
            let x: Vec<f32> = (0..blocks * bs)
                .map(|i| ((i as f32) * 0.37).sin() * 0.5)
                .collect();
            let mut deq = vec![0f32; x.len()];
            dequantize_row(ty, &row, &mut deq).unwrap();
            let expected: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
            let got = dot_row(ty, &row, &x).unwrap();
            let tol = 1e-4 * (1.0 + expected.abs());
            assert!(
                (got - expected).abs() <= tol,
                "{ty:?}: got={got} expected={expected} diff={}",
                (got - expected).abs()
            );
        }
    }

    #[test]
    fn tensor_byte_len_and_dequantize_reject_size_overflow() {
        let cases = [
            (GgmlType::F32, 1u64 << 62),
            (GgmlType::F16, 1u64 << 63),
            (GgmlType::F64, 1u64 << 61),
            (
                GgmlType::Q8_0,
                u64::MAX - (u64::MAX % GgmlType::Q8_0.block_size() as u64),
            ),
            (
                GgmlType::Q8_K,
                u64::MAX - (u64::MAX % GgmlType::Q8_K.block_size() as u64),
            ),
        ];
        for (ty, numel) in cases {
            match tensor_byte_len(ty, numel) {
                Err(QuantError::SizeOverflow {
                    ty: got_ty,
                    numel: got_numel,
                }) => {
                    assert_eq!(got_ty, ty);
                    assert_eq!(got_numel, numel);
                }
                other => panic!("{ty:?} {numel}: expected SizeOverflow, got {other:?}"),
            }
        }

        // Valid sizes still work, including sub-byte block formats.
        assert_eq!(tensor_byte_len(GgmlType::F32, 8).unwrap(), 32);
        assert_eq!(tensor_byte_len(GgmlType::Q4_0, 32).unwrap(), 18);
        assert_eq!(tensor_byte_len(GgmlType::Q4_0, 0).unwrap(), 0);

        // Misalignment is still reported before overflow handling.
        assert!(matches!(
            tensor_byte_len(GgmlType::Q4_0, 31),
            Err(QuantError::MisalignedRow {
                ty: GgmlType::Q4_0,
                ..
            })
        ));

        // Whole-tensor dequantization validates element counts/byte sizes
        // before allocating, so bogus counts return an error rather than
        // panicking in the allocator.
        assert!(matches!(
            dequantize_tensor(GgmlType::F32, &[], 1usize << 62),
            Err(QuantError::SizeOverflow {
                ty: GgmlType::F32,
                ..
            })
        ));
        assert!(matches!(
            dequantize_tensor(GgmlType::Q4_0, &[], 1usize << 62),
            Err(QuantError::SizeMismatch {
                ty: GgmlType::Q4_0,
                ..
            })
        ));
        assert!(matches!(
            dequantize_tensor(GgmlType::Q4_0_4_4, &[], 32),
            Err(QuantError::NotDequantizable(GgmlType::Q4_0_4_4))
        ));
    }
}
