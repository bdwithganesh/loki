//! ggml quantization types and block dequantization kernels.
//!
//! Block layouts mirror `ggml-common.h` / `ggml-quants.c` from llama.cpp so that
//! GGUF files produced for llama.cpp are decoded bit-for-bit identically.

use thiserror::Error;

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
        }
    }

    /// Number of values in one block.
    pub const fn block_size(self) -> usize {
        use GgmlType::*;
        match self {
            F32 | F16 | BF16 | I8 | I16 | I32 | I64 | F64 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_1 | IQ4_NL | MXFP4 | Q4_0_4_4 | Q4_0_4_8
            | Q4_0_8_8 | IQ4_NL_4_4 | IQ4_NL_4_8 | IQ4_NL_8_8 => 32,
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
                | Q2_K
                | Q3_K
                | Q4_K
                | Q5_K
                | Q6_K
                | IQ4_NL
                | IQ4_XS
                | I8
                | I16
                | I32
                | I64
                | F64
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
            len: numel as usize,
            block: bs as usize,
        });
    }
    Ok(numel / bs * ty.type_size() as u64)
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

#[inline]
fn iq4nl_value(nibble: u8) -> f32 {
    const TABLE: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    TABLE[(nibble & 0xF) as usize] as f32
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
                let h = &qh[32 * (j / 2)..32 * (j / 2) + 32];
                let shift = 4 * (j & 1);
                let hmask = 1u8 << j;
                for l in 0..32 {
                    let nib = (q[l] >> shift) & 0xF;
                    let hi = if h[l] & hmask != 0 { 16 } else { 0 };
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
        _ => return Err(QuantError::NotDequantizable(ty)),
    }
    Ok(())
}

/// Dequantize a contiguous row/tensor of `ty` into `out`.
pub fn dequantize_row(ty: GgmlType, data: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    if !ty.is_supported() {
        return Err(QuantError::NotDequantizable(ty));
    }
    let bs = ty.block_size();
    let ts = ty.type_size();
    if out.len() % bs != 0 {
        return Err(QuantError::MisalignedRow {
            ty,
            len: out.len(),
            block: bs,
        });
    }
    let numel = out.len();
    let expected = numel / bs * ts;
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
            for (dst, src) in out.iter_mut().zip(data.chunks_exact(2)) {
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

/// Dequantize a full tensor into a freshly allocated vector.
pub fn dequantize_tensor(ty: GgmlType, data: &[u8], numel: usize) -> Result<Vec<f32>, QuantError> {
    let mut out = vec![0.0f32; numel];
    dequantize_row(ty, data, &mut out)?;
    Ok(out)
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
    let expected = x.len() / bs * ts;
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
    fn unsupported_type_reports_error() {
        let err = dequantize_row(GgmlType::IQ2_XXS, &[0u8; 66], &mut [0f32; 256]).unwrap_err();
        assert!(matches!(
            err,
            QuantError::NotDequantizable(GgmlType::IQ2_XXS)
        ));
    }
}
