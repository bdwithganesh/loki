//! Simple f32 → ggml block encoders used by synthetic fixtures and tooling.
//!
//! These encoders favour clarity over compression quality; they are not the
//! imatrix-style quantizers of llama.cpp, but they produce valid blocks for
//! every supported type.

use crate::quant::{f16_to_f32, f32_to_f16, GgmlType, QuantError};

#[inline]
fn push_f16(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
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

fn encode_i8(values: &[f32]) -> Result<Vec<u8>, QuantError> {
    let _ = f16_to_f32(0);
    Ok(values
        .iter()
        .map(|v| v.round().clamp(-128.0, 127.0) as i8 as u8)
        .collect())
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
        GgmlType::Q4_0 => encode_q4_0(values),
        GgmlType::Q4_1 => encode_q4_1(values),
        GgmlType::Q5_0 => encode_q5_0(values),
        GgmlType::Q5_1 => encode_q5_1(values),
        GgmlType::I8 => encode_i8(values)?,
        other => return Err(QuantError::NotQuantizable(other)),
    })
}
