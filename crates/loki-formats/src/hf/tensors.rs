//! Hugging Face tensor-name -> Loki GGUF tensor mapping and zero-copy plan.
//!
//! HF Linear weights are stored row-major `[out, in]`; GGML dims `[ne0, ne1]`
//! describe the same bytes as `[in, out]` with the dimensions reversed, so a
//! dense checkpoint maps to a zero-copy virtual GGUF view. The only planned
//! copies are gathers: MoE expert stacking when the per-expert tensors are not
//! adjacent in the shard, and splitting a fused `gate_up_proj` tensor.

use std::collections::{BTreeMap, HashSet};

use loki_gguf::{tensor_byte_len, GgmlType};

use super::config::HfConfig;
use crate::error::FormatError;
use crate::safetensors::{ggml_type_for, is_prequantized_tensor_name, SafeTensorInfo};
use crate::weights::HfWeights;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    pub shard: usize,
    /// Absolute byte offset in the shard's mmap backing.
    pub offset: u64,
    pub len: u64,
}

/// Element-level F32 synthesis operations used by legacy v3 containers whose
/// stored tensor layout differs from the canonical GGUF tensor layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum F32Op {
    /// BF16 vector -> F32 with +1.0 added to every element (normalized gains).
    Bf16AddOne,
    /// F16 vector -> F32 with +1.0 added to every element (centered HF norms).
    F16AddOne,
    /// F32 vector -> F32 with +1.0 added to every element (centered HF norms).
    F32AddOne,
    /// BF16 vector -> F32 with no change in value (norm cast).
    Bf16ToF32,
    /// F16 vector -> F32 with no change in value (norm cast).
    F16ToF32,
    /// 32-value F32 vector: read even positions first, then odd positions, and
    /// compute `-exp(x)` in F32 for each value.
    F32NegExpDeinterleave,
    /// BF16 `[4, 8192]` tap-major convolution -> F32 GGUF linear order
    /// (`channel * 4 + tap`) with the value-channel permutation applied to
    /// channels `4096..8192`.
    GdnConv1d,
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = match exp {
        0 if frac == 0 => sign,
        0 => {
            let mut e = -14i32;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
        0x1f => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | (((exp + 112) as u32) << 23) | (frac << 13),
    };
    f32::from_bits(out)
}

impl F32Op {
    /// Evaluate the operation over the raw source bytes, returning F32 output
    /// values in canonical GGUF order.
    pub fn eval(self, input: &[u8]) -> Result<Vec<f32>, String> {
        match self {
            F32Op::Bf16AddOne => {
                if input.len() % 2 != 0 {
                    return Err(format!(
                        "BF16 input length {} is not a multiple of 2 bytes",
                        input.len()
                    ));
                }
                let mut out = Vec::with_capacity(input.len() / 2);
                for chunk in input.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f32::from_bits((bits as u32) << 16) + 1.0);
                }
                Ok(out)
            }
            F32Op::F16AddOne => {
                if input.len() % 2 != 0 {
                    return Err(format!(
                        "F16 input length {} is not a multiple of 2 bytes",
                        input.len()
                    ));
                }
                let mut out = Vec::with_capacity(input.len() / 2);
                for chunk in input.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f16_bits_to_f32(bits) + 1.0);
                }
                Ok(out)
            }
            F32Op::F32AddOne => {
                if input.len() % 4 != 0 {
                    return Err(format!(
                        "F32 input length {} is not a multiple of 4 bytes",
                        input.len()
                    ));
                }
                let mut out = Vec::with_capacity(input.len() / 4);
                for chunk in input.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push(v + 1.0);
                }
                Ok(out)
            }
            F32Op::Bf16ToF32 => {
                if input.len() % 2 != 0 {
                    return Err(format!(
                        "BF16 input length {} is not a multiple of 2 bytes",
                        input.len()
                    ));
                }
                let mut out = Vec::with_capacity(input.len() / 2);
                for chunk in input.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f32::from_bits((bits as u32) << 16));
                }
                Ok(out)
            }
            F32Op::F16ToF32 => {
                if input.len() % 2 != 0 {
                    return Err(format!(
                        "F16 input length {} is not a multiple of 2 bytes",
                        input.len()
                    ));
                }
                let mut out = Vec::with_capacity(input.len() / 2);
                for chunk in input.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f16_bits_to_f32(bits));
                }
                Ok(out)
            }
            F32Op::F32NegExpDeinterleave => {
                if input.len() != 32 * 4 {
                    return Err(format!(
                        "expected {} source bytes, found {}",
                        32 * 4,
                        input.len()
                    ));
                }
                let mut values = [0f32; 32];
                for (i, slot) in values.iter_mut().enumerate() {
                    let b = &input[i * 4..i * 4 + 4];
                    *slot = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
                let mut out = Vec::with_capacity(32);
                for i in 0..16 {
                    out.push(-values[2 * i].exp());
                }
                for i in 0..16 {
                    out.push(-values[2 * i + 1].exp());
                }
                Ok(out)
            }
            F32Op::GdnConv1d => {
                if input.len() != 4 * 8192 * 2 {
                    return Err(format!(
                        "expected {} source bytes, found {}",
                        4 * 8192 * 2,
                        input.len()
                    ));
                }
                let mut bf = [0f32; 4 * 8192];
                for (i, slot) in bf.iter_mut().enumerate() {
                    let b = &input[i * 2..i * 2 + 2];
                    let bits = u16::from_le_bytes([b[0], b[1]]);
                    *slot = f32::from_bits((bits as u32) << 16);
                }
                let mut out = vec![0f32; 4 * 8192];
                for tap in 0..4 {
                    for channel in 0..8192 {
                        let channel_out = map_gdn_qkv_channel(channel);
                        out[channel_out * 4 + tap] = bf[tap * 8192 + channel];
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Maps a legacy v3 GDN packed channel (`[q | k | v | z]`, with the 32 value
/// heads stored as interleaved 16-head halves) to the canonical GGUF channel.
pub fn map_gdn_qkv_channel(channel: usize) -> usize {
    if channel < 4096 {
        return channel;
    }
    let v = channel - 4096;
    let block = v / 128;
    let offset = v % 128;
    let head = block / 2 + (block % 2) * 16;
    4096 + head * 128 + offset
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct F32OpPlan {
    pub op: F32Op,
    /// Source byte range in the container backing.
    pub range: ByteRange,
}

#[derive(Debug, Clone)]
pub enum PlannedData {
    /// One contiguous zero-copy range.
    Range(ByteRange),
    /// Materialized by concatenating these ranges in order.
    Copy(Vec<ByteRange>),
    /// Materialized F32 output computed by an element-level operation.
    F32Op(F32OpPlan),
    /// Synthesized constant F32 vector (for example Muse-Glimmer's
    /// `attn_q_norm.weight = 3.87` and `attn_k_norm.weight = 1.0`).
    ConstF32 { value: f32, len: u64 },
    /// A 2-D matrix whose rows must be reordered from HF split-half rotary
    /// order to the interleaved adjacent-pair GGML-NORM layout. `row_bytes`
    /// is the source and output row byte length, `heads * head_dim` rows.
    RotaryRowInterleave {
        range: ByteRange,
        row_bytes: u64,
        heads: u64,
        head_dim: u64,
    },
}

impl PlannedData {
    pub fn is_copy(&self) -> bool {
        matches!(
            self,
            PlannedData::Copy(_)
                | PlannedData::F32Op(_)
                | PlannedData::ConstF32 { .. }
                | PlannedData::RotaryRowInterleave { .. }
        )
    }

    /// Source byte ranges consumed by this tensor (in order). Synthesized
    /// constants have no source ranges.
    pub fn ranges(&self) -> &[ByteRange] {
        match self {
            PlannedData::Range(r) => std::slice::from_ref(r),
            PlannedData::Copy(v) => v,
            PlannedData::F32Op(p) => std::slice::from_ref(&p.range),
            PlannedData::ConstF32 { .. } => &[],
            PlannedData::RotaryRowInterleave { range, .. } => std::slice::from_ref(range),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PlannedTensor {
    pub name: String,
    pub dims: Vec<u64>,
    /// Canonical GGUF output storage type.
    pub ty: GgmlType,
    /// Storage type of the raw source bytes (`Range`/`Copy`). Equal to `ty`
    /// unless the container stores the tensor in another type that is cast to
    /// `ty` during synthesis (for example BF16 router rows mapped to F32).
    pub source_ty: GgmlType,
    pub numel: u64,
    /// Byte length of the canonical output tensor (`ty`).
    pub byte_len: u64,
    pub data: PlannedData,
    /// Source container parameter name(s) for diagnostics.
    pub source: String,
}

#[derive(Debug, Clone)]
pub struct TensorPlan {
    pub tensors: Vec<PlannedTensor>,
    pub materialize_bytes: u64,
    pub warnings: Vec<String>,
    pub tied_output: bool,
    /// Dedicated layouts whose norm tensors must remain F32 even when a
    /// `loki convert --quant` target would otherwise quantize a block-aligned
    /// row (Muse-Glimmer validates every norm tensor as F32).
    pub preserve_f32_norms: bool,
}

fn layout_err(detail: impl Into<String>) -> FormatError {
    FormatError::UnsupportedLayout {
        detail: detail.into(),
    }
}

fn corrupt(name: &str, detail: impl Into<String>) -> FormatError {
    FormatError::CorruptTensor {
        name: name.to_string(),
        detail: detail.into(),
    }
}

fn prod(dims: &[u64]) -> Result<u64, FormatError> {
    let mut n = 1u64;
    for &d in dims {
        n = n
            .checked_mul(d)
            .ok_or_else(|| layout_err(format!("tensor shape {dims:?} overflows u64")))?;
    }
    Ok(n)
}

fn reject_feature_or_layout(raw: &str, fallback: &str) -> FormatError {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("shared_expert")
        || lower.contains("e_score_correction")
        || lower.ends_with(".sinks")
        || lower.contains("gate.bias")
    {
        return FormatError::UnsupportedFormat {
            detail: format!(
                "tensor '{raw}' (shared expert / router bias / attention sink) is not supported"
            ),
            hint: Some(
                "only plain dense/MoE checkpoints without shared experts, router biases or attention sinks can be loaded directly"
                    .into(),
            ),
        };
    }
    FormatError::UnsupportedLayout {
        detail: fallback.to_string(),
    }
}

const OUTER_WRAPPERS: &[&str] = &["language_model.", "model.language_model."];

fn strip_outer_wrapper(name: &str) -> (&'static str, &str) {
    for w in OUTER_WRAPPERS {
        if let Some(rest) = name.strip_prefix(w) {
            return (w, rest);
        }
    }
    ("", name)
}

#[derive(Clone)]
struct SourceTensor<'a> {
    raw: String,
    shard: usize,
    info: &'a SafeTensorInfo,
}

fn take_required<'a>(
    map: &mut BTreeMap<String, SourceTensor<'a>>,
    hf_key: &str,
    gguf_name: &str,
) -> Result<SourceTensor<'a>, FormatError> {
    map.remove(hf_key)
        .ok_or_else(|| FormatError::MissingTensor(gguf_name.to_string()))
}

fn absolute_range(model: &dyn HfWeights, src: &SourceTensor) -> Result<(u64, u64), FormatError> {
    model.abs_range(src.shard, src.info)
}

fn expected_bytes(ty: GgmlType, numel: u64, _raw: &str) -> Result<u64, FormatError> {
    tensor_byte_len(ty, numel).map_err(|e| FormatError::Gguf(loki_gguf::GgufError::Quant(e)))
}

fn plan_matrix(
    model: &dyn HfWeights,
    src: &SourceTensor,
    expected_hf_shape: &[u64],
    gguf_name: &str,
) -> Result<PlannedTensor, FormatError> {
    if src.info.shape.as_slice() != expected_hf_shape {
        return Err(corrupt(
            &src.raw,
            format!(
                "shape {:?} does not match expected {:?} for {gguf_name}",
                src.info.shape, expected_hf_shape
            ),
        ));
    }
    let ty = ggml_type_for(src.info.dtype, &src.raw)?;
    let byte_len = expected_bytes(ty, src.info.numel, &src.raw)?;
    let (start, end) = absolute_range(model, src)?;
    if end - start != byte_len || src.info.byte_len != byte_len {
        return Err(corrupt(
            &src.raw,
            format!(
                "byte length {} does not match expected {byte_len} for {gguf_name}",
                end - start
            ),
        ));
    }
    let dims: Vec<u64> = src.info.shape.iter().rev().copied().collect();
    Ok(PlannedTensor {
        name: gguf_name.to_string(),
        dims,
        ty,
        source_ty: ty,
        numel: src.info.numel,
        byte_len,
        data: PlannedData::Range(ByteRange {
            shard: src.shard,
            offset: start,
            len: byte_len,
        }),
        source: src.raw.clone(),
    })
}

fn plan_vector(
    model: &dyn HfWeights,
    src: &SourceTensor,
    expected_len: u64,
    gguf_name: &str,
) -> Result<PlannedTensor, FormatError> {
    plan_matrix(model, src, &[expected_len], gguf_name)
}

/// Mark the Q/K rows (or bias values) of an architecture whose GGUF files order
/// them in adjacent rotation pairs, while the checkpoint has split halves.
fn rotary_rows(
    mut tensor: PlannedTensor,
    heads: u64,
    head_dim: u64,
) -> Result<PlannedTensor, FormatError> {
    let PlannedData::Range(range) = tensor.data else {
        return Err(layout_err(format!(
            "'{}' is not one contiguous matrix",
            tensor.name
        )));
    };
    tensor.data = PlannedData::RotaryRowInterleave {
        row_bytes: range.len / (heads * head_dim),
        range,
        heads,
        head_dim,
    };
    Ok(tensor)
}

fn check_shape_only(
    src: &SourceTensor,
    expected_hf_shape: &[u64],
    what: &str,
) -> Result<(), FormatError> {
    if src.info.shape.as_slice() != expected_hf_shape {
        return Err(corrupt(
            &src.raw,
            format!(
                "shape {:?} does not match expected {:?} for {what}",
                src.info.shape, expected_hf_shape
            ),
        ));
    }
    Ok(())
}

fn plan_stacked_3d(
    model: &dyn HfWeights,
    src: &SourceTensor,
    expected_hf_shape: &[u64],
    gguf_name: &str,
    gguf_dims: Vec<u64>,
) -> Result<PlannedTensor, FormatError> {
    if src.info.shape.as_slice() != expected_hf_shape {
        return Err(corrupt(
            &src.raw,
            format!(
                "shape {:?} does not match expected {:?} for stacked expert tensor {gguf_name}",
                src.info.shape, expected_hf_shape
            ),
        ));
    }
    let ty = ggml_type_for(src.info.dtype, &src.raw)?;
    let numel = prod(&gguf_dims)?;
    if numel != src.info.numel {
        return Err(corrupt(
            &src.raw,
            format!(
                "stacked expert element count {numel} does not match source {}",
                src.info.numel
            ),
        ));
    }
    let byte_len = expected_bytes(ty, numel, &src.raw)?;
    let (start, end) = absolute_range(model, src)?;
    if end - start != byte_len {
        return Err(corrupt(
            &src.raw,
            format!(
                "stacked expert byte length {} does not match expected {byte_len}",
                end - start
            ),
        ));
    }
    Ok(PlannedTensor {
        name: gguf_name.to_string(),
        dims: gguf_dims,
        ty,
        source_ty: ty,
        numel,
        byte_len,
        data: PlannedData::Range(ByteRange {
            shard: src.shard,
            offset: start,
            len: byte_len,
        }),
        source: src.raw.clone(),
    })
}

fn plan_stacked_experts(
    model: &dyn HfWeights,
    sources: &[SourceTensor],
    expected_hf_shape: &[u64],
    gguf_name: &str,
    gguf_dims: Vec<u64>,
    materialize_bytes: &mut u64,
) -> Result<PlannedTensor, FormatError> {
    if sources.is_empty() {
        return Err(FormatError::MissingTensor(gguf_name.to_string()));
    }
    let first = &sources[0];
    let dtype = first.info.dtype;
    let ty = ggml_type_for(dtype, &first.raw)?;
    let mut ranges = Vec::with_capacity(sources.len());
    for src in sources {
        if src.info.shape.as_slice() != expected_hf_shape {
            return Err(corrupt(
                &src.raw,
                format!(
                    "shape {:?} does not match expected {:?} for {gguf_name}",
                    src.info.shape, expected_hf_shape
                ),
            ));
        }
        if src.info.dtype != dtype {
            return Err(layout_err(format!(
                "experts for {gguf_name} have mixed dtypes ({} vs {})",
                dtype.name(),
                src.info.dtype.name()
            )));
        }
        let len = expected_bytes(ty, src.info.numel, &src.raw)?;
        let (start, end) = absolute_range(model, src)?;
        if end - start != len {
            return Err(corrupt(
                &src.raw,
                format!(
                    "expert byte length {} does not match expected {len}",
                    end - start
                ),
            ));
        }
        ranges.push(ByteRange {
            shard: src.shard,
            offset: start,
            len,
        });
    }
    let numel = prod(&gguf_dims)?;
    let expected_numel = first.info.numel.saturating_mul(sources.len() as u64);
    if numel != expected_numel {
        return Err(layout_err(format!(
            "stacked expert dims {gguf_dims:?} ({numel} elements) do not match {expected_numel} source elements"
        )));
    }
    let byte_len = expected_bytes(ty, numel, &first.raw)?;
    let sum: u64 = ranges.iter().map(|r| r.len).sum();
    if sum != byte_len {
        return Err(layout_err(format!(
            "stacked expert bytes {sum} do not match expected {byte_len} for {gguf_name}"
        )));
    }
    let coalesced = ranges
        .windows(2)
        .all(|w| w[0].shard == w[1].shard && w[0].offset + w[0].len == w[1].offset);
    let data = if coalesced {
        PlannedData::Range(ByteRange {
            shard: ranges[0].shard,
            offset: ranges[0].offset,
            len: byte_len,
        })
    } else {
        *materialize_bytes = materialize_bytes
            .checked_add(byte_len)
            .ok_or_else(|| layout_err("materialization byte count overflows u64"))?;
        PlannedData::Copy(ranges)
    };
    Ok(PlannedTensor {
        name: gguf_name.to_string(),
        dims: gguf_dims,
        ty,
        source_ty: ty,
        numel,
        byte_len,
        data,
        source: format!("{gguf_name} <- {} expert tensors", sources.len()),
    })
}

/// Split a fused `[E, 2*ff, H]` gate_up tensor into per-expert gate and up
/// slices, returning `(gate_plan, up_plan)`.
fn plan_fused_gate_up(
    model: &dyn HfWeights,
    src: &SourceTensor,
    n_expert: usize,
    ff: usize,
    hidden: usize,
    gate_name: &str,
    up_name: &str,
    materialize_bytes: &mut u64,
) -> Result<(PlannedTensor, PlannedTensor), FormatError> {
    let expected_hf = [n_expert as u64, 2 * ff as u64, hidden as u64];
    if src.info.shape.as_slice() != expected_hf {
        return Err(layout_err(format!(
            "fused tensor '{}' has shape {:?}, expected {:?} ([experts, 2*ff, hidden]) for {gate_name}/{up_name}",
            src.raw, src.info.shape, expected_hf
        )));
    }
    let ty = ggml_type_for(src.info.dtype, &src.raw)?;
    let esize = src.info.dtype.size();
    let (start, end) = absolute_range(model, src)?;
    let per_expert = (2 * ff as u64)
        .checked_mul(hidden as u64)
        .and_then(|v| v.checked_mul(esize))
        .ok_or_else(|| layout_err("fused gate_up byte size overflows u64"))?;
    let half = per_expert / 2;
    let total = per_expert
        .checked_mul(n_expert as u64)
        .ok_or_else(|| layout_err("fused gate_up byte size overflows u64"))?;
    if end - start != total || src.info.byte_len != total {
        return Err(corrupt(
            &src.raw,
            format!(
                "fused tensor byte length {} does not match expected {total}",
                end - start
            ),
        ));
    }
    let numel = (n_expert as u64)
        .checked_mul(ff as u64)
        .and_then(|v| v.checked_mul(hidden as u64))
        .ok_or_else(|| layout_err("fused gate_up element count overflows u64"))?;
    let byte_len = expected_bytes(ty, numel, &src.raw)?;
    if byte_len != half * n_expert as u64 {
        return Err(layout_err(format!(
            "fused gate_up per-projection bytes {} do not match expected {byte_len}",
            half * n_expert as u64
        )));
    }
    let dims = vec![hidden as u64, ff as u64, n_expert as u64];
    let mut gate_ranges = Vec::with_capacity(n_expert);
    let mut up_ranges = Vec::with_capacity(n_expert);
    for e in 0..n_expert as u64 {
        let base = start + e * per_expert;
        gate_ranges.push(ByteRange {
            shard: src.shard,
            offset: base,
            len: half,
        });
        up_ranges.push(ByteRange {
            shard: src.shard,
            offset: base + half,
            len: half,
        });
    }
    let added = byte_len
        .checked_mul(2)
        .ok_or_else(|| layout_err("materialization byte count overflows u64"))?;
    *materialize_bytes = materialize_bytes
        .checked_add(added)
        .ok_or_else(|| layout_err("materialization byte count overflows u64"))?;
    let gate = PlannedTensor {
        name: gate_name.to_string(),
        dims: dims.clone(),
        ty,
        source_ty: ty,
        numel,
        byte_len,
        data: PlannedData::Copy(gate_ranges),
        source: format!("{} (fused gate half)", src.raw),
    };
    let up = PlannedTensor {
        name: up_name.to_string(),
        dims,
        ty,
        source_ty: ty,
        numel,
        byte_len,
        data: PlannedData::Copy(up_ranges),
        source: format!("{} (fused up half)", src.raw),
    };
    Ok((gate, up))
}

/// Plan one F32 vector derived by an element-level operation from one source
/// vector (norm gains: centered `+1` or plain cast to F32).
fn plan_f32op_vector(
    model: &dyn HfWeights,
    src: &SourceTensor,
    expected_len: u64,
    op: F32Op,
    gguf_name: &str,
    materialize_bytes: &mut u64,
) -> Result<PlannedTensor, FormatError> {
    if src.info.shape.as_slice() != [expected_len] {
        return Err(corrupt(
            &src.raw,
            format!(
                "shape {:?} does not match expected [{expected_len}] for {gguf_name}",
                src.info.shape
            ),
        ));
    }
    let source_ty = ggml_type_for(src.info.dtype, &src.raw)?;
    let expected_src = match op {
        F32Op::Bf16AddOne | F32Op::Bf16ToF32 => GgmlType::BF16,
        F32Op::F16AddOne | F32Op::F16ToF32 => GgmlType::F16,
        F32Op::F32AddOne => GgmlType::F32,
        F32Op::F32NegExpDeinterleave | F32Op::GdnConv1d => {
            return Err(layout_err(format!(
                "internal error: {gguf_name} uses an unrelated element transform"
            )))
        }
    };
    if source_ty != expected_src {
        return Err(FormatError::UnsupportedDType {
            tensor: src.raw.clone(),
            dtype: format!(
                "{} (expected {} for F32 transform on {gguf_name})",
                src.info.dtype.name(),
                expected_src.name()
            ),
        });
    }
    let src_bytes = expected_bytes(source_ty, expected_len, &src.raw)?;
    let (start, end) = absolute_range(model, src)?;
    if end - start != src_bytes || src.info.byte_len != src_bytes {
        return Err(corrupt(
            &src.raw,
            format!(
                "byte length {} does not match expected {src_bytes} for {gguf_name}",
                end - start
            ),
        ));
    }
    let byte_len = expected_bytes(GgmlType::F32, expected_len, &src.raw)?;
    *materialize_bytes = materialize_bytes
        .checked_add(byte_len)
        .ok_or_else(|| layout_err("materialization byte count overflows u64"))?;
    Ok(PlannedTensor {
        name: gguf_name.to_string(),
        dims: vec![expected_len],
        ty: GgmlType::F32,
        source_ty,
        numel: expected_len,
        byte_len,
        data: PlannedData::F32Op(F32OpPlan {
            op,
            range: ByteRange {
                shard: src.shard,
                offset: start,
                len: src_bytes,
            },
        }),
        source: src.raw.clone(),
    })
}

fn plan_muse_glimmer_tensors(
    cfg: &HfConfig,
    model: &dyn HfWeights,
    all_tensors: &[(usize, &SafeTensorInfo)],
) -> Result<TensorPlan, FormatError> {
    struct Norm<'a> {
        raw: String,
        shard: usize,
        info: &'a SafeTensorInfo,
        rel: String,
    }
    let mut normalized: Vec<Norm> = Vec::with_capacity(all_tensors.len());
    let mut skipped_vision = 0usize;
    let mut skipped_rotary = 0usize;
    for &(shard, info) in all_tensors {
        let raw = info.name.as_str();
        let base = raw.strip_prefix("module.").unwrap_or(raw);
        if base.ends_with(".rotary_emb.inv_freq")
            || base.ends_with(".rotary_emb.cos_cached")
            || base.ends_with(".rotary_emb.sin_cached")
        {
            skipped_rotary += 1;
            continue;
        }
        // Multimodal Muse-Glimmer checkpoints carry a vision tower/projection
        // next to the language model; this build converts the text model only.
        let vis = base
            .strip_prefix("model.")
            .unwrap_or(base)
            .strip_prefix("language_model.")
            .unwrap_or_else(|| base.strip_prefix("model.").unwrap_or(base));
        if vis.starts_with("vision_tower.")
            || vis == "vision_tower"
            || vis.starts_with("vision_adapter.")
            || vis.starts_with("vision_projection.")
            || vis.starts_with("perception_emb_norm")
        {
            skipped_vision += 1;
            continue;
        }
        let mut rest = base;
        for w in ["model.language_model.", "language_model.", "model."] {
            if let Some(r) = rest.strip_prefix(w) {
                rest = r;
                if !rest.starts_with("language_model.") && !rest.starts_with("model.") {
                    break;
                }
            }
        }
        // Handle nested wrappers such as `model.language_model.model.layers...`.
        for _ in 0..2 {
            if let Some(r) = rest.strip_prefix("model.") {
                rest = r;
            } else if let Some(r) = rest.strip_prefix("language_model.") {
                rest = r;
            } else {
                break;
            }
        }
        normalized.push(Norm {
            raw: raw.to_string(),
            shard,
            info,
            rel: rest.to_string(),
        });
    }

    let mut globals: BTreeMap<String, SourceTensor> = BTreeMap::new();
    let mut layers: BTreeMap<usize, BTreeMap<String, SourceTensor>> = BTreeMap::new();
    for n in normalized {
        let src = SourceTensor {
            raw: n.raw,
            shard: n.shard,
            info: n.info,
        };
        if matches!(
            n.rel.as_str(),
            "embed_tokens.weight" | "norm.weight" | "lm_head.weight"
        ) {
            if let Some(prev) = globals.insert(n.rel.clone(), src) {
                return Err(layout_err(format!(
                    "duplicate tensor mapping for '{}' ('{}')",
                    n.rel, prev.raw
                )));
            }
            continue;
        }
        if let Some(rest) = n.rel.strip_prefix("layers.") {
            let Some((idx_str, sub)) = rest.split_once('.') else {
                return Err(layout_err(format!(
                    "unrecognized Muse-Glimmer tensor name '{}'",
                    src.raw
                )));
            };
            let Ok(l) = idx_str.parse::<usize>() else {
                return Err(layout_err(format!(
                    "unrecognized Muse-Glimmer tensor name '{}'",
                    src.raw
                )));
            };
            if l >= cfg.n_layer {
                return Err(layout_err(format!(
                    "tensor '{}' references layer {l}, but the model has {} layers",
                    src.raw, cfg.n_layer
                )));
            }
            if let Some(prev) = layers.entry(l).or_default().insert(sub.to_string(), src) {
                return Err(layout_err(format!(
                    "duplicate tensor in layer {l}: '{}' and '{}'",
                    prev.raw, n.rel
                )));
            }
            continue;
        }
        return Err(layout_err(format!(
            "unsupported Muse-Glimmer tensor '{}' (unrecognized model tensor name)",
            src.raw
        )));
    }

    const MAX_MUSE_LAYERS: usize = 512;
    if cfg.n_layer > MAX_MUSE_LAYERS {
        return Err(layout_err(format!(
            "Muse-Glimmer block_count {} exceeds the supported maximum {MAX_MUSE_LAYERS}",
            cfg.n_layer
        )));
    }
    let expected_count = cfg
        .n_layer
        .checked_mul(14)
        .and_then(|v| v.checked_add(3))
        .ok_or_else(|| layout_err("Muse-Glimmer tensor inventory size overflows usize"))?;
    let hidden = u64::try_from(cfg.n_embd)
        .map_err(|_| layout_err("Muse-Glimmer embedding_length exceeds u64"))?;
    let vocab = u64::try_from(cfg.vocab_size)
        .map_err(|_| layout_err("Muse-Glimmer vocab_size exceeds u64"))?;
    let n_head =
        u64::try_from(cfg.n_head).map_err(|_| layout_err("Muse-Glimmer head_count exceeds u64"))?;
    let n_head_kv = u64::try_from(cfg.n_head_kv)
        .map_err(|_| layout_err("Muse-Glimmer head_count_kv exceeds u64"))?;
    let head_dim =
        u64::try_from(cfg.key_len).map_err(|_| layout_err("Muse-Glimmer head_dim exceeds u64"))?;
    let q_dim = n_head
        .checked_mul(head_dim)
        .ok_or_else(|| layout_err("Muse-Glimmer query projection dimension overflows u64"))?;
    let kv_dim = n_head_kv
        .checked_mul(head_dim)
        .ok_or_else(|| layout_err("Muse-Glimmer key/value projection dimension overflows u64"))?;
    let ff = u64::try_from(cfg.n_ff)
        .map_err(|_| layout_err("Muse-Glimmer feed_forward_length exceeds u64"))?;
    let qk_scale = cfg
        .muse_qk_scale
        .ok_or_else(|| layout_err("Muse-Glimmer config is missing qk_scale_factor metadata"))?;

    let mut planned: Vec<PlannedTensor> = Vec::new();
    planned.try_reserve_exact(expected_count).map_err(|_| {
        layout_err(format!(
            "cannot allocate Muse-Glimmer tensor plan for {expected_count} tensors"
        ))
    })?;
    let mut materialize_bytes = 0u64;
    let mut warnings = Vec::new();

    let embed = globals
        .remove("embed_tokens.weight")
        .ok_or_else(|| FormatError::MissingTensor("token_embd.weight".into()))?;
    planned.push(plan_matrix(
        model,
        &embed,
        &[vocab, hidden],
        "token_embd.weight",
    )?);
    let norm = globals
        .remove("norm.weight")
        .ok_or_else(|| FormatError::MissingTensor("output_norm.weight".into()))?;
    // `output_norm.weight` is an ordinary RMSNorm gain (no +1 shift) and the
    // loader requires F32 storage.
    let norm_ty = ggml_type_for(norm.info.dtype, &norm.raw)?;
    match norm_ty {
        GgmlType::F32 => planned.push(plan_vector(model, &norm, hidden, "output_norm.weight")?),
        GgmlType::BF16 => planned.push(plan_f32op_vector(
            model,
            &norm,
            hidden,
            F32Op::Bf16ToF32,
            "output_norm.weight",
            &mut materialize_bytes,
        )?),
        GgmlType::F16 => planned.push(plan_f32op_vector(
            model,
            &norm,
            hidden,
            F32Op::F16ToF32,
            "output_norm.weight",
            &mut materialize_bytes,
        )?),
        other => {
            return Err(FormatError::UnsupportedDType {
                tensor: norm.raw.clone(),
                dtype: format!(
                    "{} (Muse-Glimmer norms must be BF16, F16 or F32, not {})",
                    norm.info.dtype.name(),
                    other.name()
                ),
            })
        }
    }
    let lm_head = globals
        .remove("lm_head.weight")
        .ok_or_else(|| FormatError::MissingTensor("output.weight".into()))?;
    planned.push(plan_matrix(
        model,
        &lm_head,
        &[vocab, hidden],
        "output.weight",
    )?);

    let centered_norm_op = |ty: GgmlType| -> Option<F32Op> {
        match ty {
            GgmlType::BF16 => Some(F32Op::Bf16AddOne),
            GgmlType::F16 => Some(F32Op::F16AddOne),
            GgmlType::F32 => Some(F32Op::F32AddOne),
            _ => None,
        }
    };

    for l in 0..cfg.n_layer {
        let mut lm = layers.remove(&l).ok_or_else(|| {
            FormatError::MissingTensor(format!("blk.{l}.* (layer {l} tensors are missing)"))
        })?;
        let p = |s: &str| format!("blk.{l}.{s}");
        let centered = |lm: &mut BTreeMap<String, SourceTensor>,
                        key: &str,
                        out_suffix: &str,
                        materialize_bytes: &mut u64|
         -> Result<PlannedTensor, FormatError> {
            let src = take_required(lm, key, &p(out_suffix))?;
            let ty = ggml_type_for(src.info.dtype, &src.raw)?;
            let op = centered_norm_op(ty).ok_or_else(|| FormatError::UnsupportedDType {
                tensor: src.raw.clone(),
                dtype: format!(
                    "{} (centered Muse-Glimmer norms must be BF16, F16 or F32, not {})",
                    src.info.dtype.name(),
                    ty.name()
                ),
            })?;
            plan_f32op_vector(model, &src, hidden, op, &p(out_suffix), materialize_bytes)
        };

        planned.push(centered(
            &mut lm,
            "input_layernorm.weight",
            "attn_norm.weight",
            &mut materialize_bytes,
        )?);
        planned.push(centered(
            &mut lm,
            "post_attention_layernorm.weight",
            "post_attention_norm.weight",
            &mut materialize_bytes,
        )?);
        planned.push(centered(
            &mut lm,
            "pre_feedforward_layernorm.weight",
            "ffn_norm.weight",
            &mut materialize_bytes,
        )?);
        planned.push(centered(
            &mut lm,
            "post_feedforward_layernorm.weight",
            "post_ffw_norm.weight",
            &mut materialize_bytes,
        )?);

        // Q/K projections: the HF checkpoint stores split-half rotate_half
        // rows. Direct HF loading keeps the source bytes zero-copy and marks
        // `muse-glimmer.source_rotary_split_half` so the engine applies the
        // interleave to projection outputs; `loki convert` streams row
        // reordering into the canonical interleaved GGML-NORM layout.
        let rotary_matrix = |lm: &mut BTreeMap<String, SourceTensor>,
                             key: &str,
                             out_name: String,
                             rows: u64,
                             heads: u64|
         -> Result<PlannedTensor, FormatError> {
            let src = take_required(lm, key, &out_name)?;
            if src.info.shape.as_slice() != [rows, hidden] {
                return Err(corrupt(
                    &src.raw,
                    format!(
                        "shape {:?} does not match expected [{rows}, {hidden}] for {out_name}",
                        src.info.shape
                    ),
                ));
            }
            let ty = ggml_type_for(src.info.dtype, &src.raw)?;
            let row_bytes = src
                .info
                .dtype
                .size()
                .checked_mul(hidden)
                .ok_or_else(|| layout_err("Muse-Glimmer projection row bytes overflow"))?;
            let byte_len = rows
                .checked_mul(row_bytes)
                .ok_or_else(|| layout_err("Muse-Glimmer projection bytes overflow"))?;
            let (start, end) = absolute_range(model, &src)?;
            if end - start != byte_len || src.info.byte_len != byte_len {
                return Err(corrupt(
                    &src.raw,
                    format!(
                        "byte length {} does not match expected {byte_len} for {out_name}",
                        end - start
                    ),
                ));
            }
            Ok(PlannedTensor {
                name: out_name,
                dims: vec![hidden, rows],
                ty,
                source_ty: ty,
                numel: rows * hidden,
                byte_len,
                data: PlannedData::RotaryRowInterleave {
                    range: ByteRange {
                        shard: src.shard,
                        offset: start,
                        len: byte_len,
                    },
                    row_bytes,
                    heads,
                    head_dim,
                },
                source: src.raw.clone(),
            })
        };
        planned.push(rotary_matrix(
            &mut lm,
            "self_attn.q_proj.weight",
            p("attn_q.weight"),
            q_dim,
            n_head,
        )?);
        planned.push(rotary_matrix(
            &mut lm,
            "self_attn.k_proj.weight",
            p("attn_k.weight"),
            kv_dim,
            n_head_kv,
        )?);

        let v = take_required(&mut lm, "self_attn.v_proj.weight", &p("attn_v.weight"))?;
        planned.push(plan_matrix(
            model,
            &v,
            &[kv_dim, hidden],
            &p("attn_v.weight"),
        )?);
        let o = take_required(&mut lm, "self_attn.o_proj.weight", &p("attn_output.weight"))?;
        planned.push(plan_matrix(
            model,
            &o,
            &[hidden, q_dim],
            &p("attn_output.weight"),
        )?);
        let gate = take_required(
            &mut lm,
            "self_attn.gate_proj.weight",
            &p("attn_gate.weight"),
        )?;
        planned.push(plan_matrix(
            model,
            &gate,
            &[q_dim, hidden],
            &p("attn_gate.weight"),
        )?);

        // Synthesized Q/K normalization gain vectors. The runner applies a
        // scaleless per-head RMSNorm followed by these plain multiplicative
        // gains: query qk_scale_factor (3.87), key 1.0.
        for (value, suffix) in [
            (qk_scale, "attn_q_norm.weight"),
            (1.0f32, "attn_k_norm.weight"),
        ] {
            let byte_len = expected_bytes(GgmlType::F32, head_dim, suffix)?;
            materialize_bytes = materialize_bytes
                .checked_add(byte_len)
                .ok_or_else(|| layout_err("materialization byte count overflows u64"))?;
            planned.push(PlannedTensor {
                name: p(suffix),
                dims: vec![head_dim],
                ty: GgmlType::F32,
                source_ty: GgmlType::F32,
                numel: head_dim,
                byte_len,
                data: PlannedData::ConstF32 {
                    value,
                    len: head_dim,
                },
                source: format!("synthesized Muse-Glimmer {suffix} = {value}"),
            });
        }

        let mlp_gate = take_required(&mut lm, "mlp.gate_proj.weight", &p("ffn_gate.weight"))?;
        planned.push(plan_matrix(
            model,
            &mlp_gate,
            &[ff, hidden],
            &p("ffn_gate.weight"),
        )?);
        let mlp_up = take_required(&mut lm, "mlp.up_proj.weight", &p("ffn_up.weight"))?;
        planned.push(plan_matrix(
            model,
            &mlp_up,
            &[ff, hidden],
            &p("ffn_up.weight"),
        )?);
        let mlp_down = take_required(&mut lm, "mlp.down_proj.weight", &p("ffn_down.weight"))?;
        planned.push(plan_matrix(
            model,
            &mlp_down,
            &[hidden, ff],
            &p("ffn_down.weight"),
        )?);

        if let Some((_, src)) = lm.iter().next() {
            return Err(reject_feature_or_layout(
                &src.raw,
                &format!(
                    "unsupported Muse-Glimmer tensor '{}' in layer {l}: only the dense text layout (no biases, MoE or extra norms) is implemented",
                    src.raw
                ),
            ));
        }
    }
    if let Some((l, lm)) = layers.iter().next() {
        let src = lm.values().next().map(|s| s.raw.as_str()).unwrap_or("?");
        return Err(layout_err(format!(
            "tensor '{src}' belongs to out-of-range layer {l}"
        )));
    }
    if let Some((_, src)) = globals.iter().next() {
        return Err(layout_err(format!(
            "unsupported Muse-Glimmer tensor '{}' (unrecognized model tensor name)",
            src.raw
        )));
    }

    if skipped_vision > 0 {
        warnings.push(format!(
            "ignored {skipped_vision} Muse-Glimmer vision/audio tower tensors; only the text language model is converted"
        ));
    }
    if skipped_rotary > 0 {
        warnings.push(format!(
            "ignored {skipped_rotary} non-persistent rotary embedding buffers"
        ));
    }

    if planned.len() != expected_count {
        return Err(layout_err(format!(
            "Muse-Glimmer tensor plan has {} tensors, expected {expected_count} (3 + 14 * {})",
            planned.len(),
            cfg.n_layer
        )));
    }
    let mut seen = HashSet::new();
    seen.try_reserve(planned.len())
        .map_err(|_| layout_err("cannot allocate Muse-Glimmer duplicate-name set"))?;
    for t in &planned {
        if !seen.insert(t.name.clone()) {
            return Err(layout_err(format!(
                "duplicate GGUF tensor name '{}' produced by mapping",
                t.name
            )));
        }
    }
    Ok(TensorPlan {
        tensors: planned,
        materialize_bytes,
        warnings,
        tied_output: false,
        preserve_f32_norms: true,
    })
}

/// Plan the complete GGUF tensor set for a validated HF config and weights.
pub fn plan_tensors(cfg: &HfConfig, model: &dyn HfWeights) -> Result<TensorPlan, FormatError> {
    let mut warnings = Vec::new();

    // Pre-quantized checkpoints (GPTQ/AWQ/bitsandbytes/FP8) must be rejected
    // before dtype mapping so the message explains the real problem.
    let all_tensors = model.tensors();
    for (_, info) in &all_tensors {
        if is_prequantized_tensor_name(&info.name) {
            return Err(FormatError::PreQuantized {
                reason: format!(
                    "tensor '{}' is a GPTQ/AWQ/bitsandbytes/FP8 pre-quantized parameter; only dense f16/bf16/f32 or plain integer checkpoints can be loaded directly",
                    info.name
                ),
            });
        }
    }
    if cfg.arch == "muse-glimmer" {
        return plan_muse_glimmer_tensors(cfg, model, &all_tensors);
    }

    struct Norm<'a> {
        raw: String,
        shard: usize,
        info: &'a SafeTensorInfo,
        rel: String,
    }
    let mut normalized: Vec<Norm> = Vec::with_capacity(model.tensor_count());
    let mut wrapper: Option<&'static str> = None;
    let mut tower_style: Option<bool> = None;
    for (shard, info) in &all_tensors {
        let shard = *shard;
        let raw = info.name.as_str();
        // DataParallel-saved PyTorch state dicts wrap every parameter in
        // `module.`; strip one leading wrapper before scheme detection.
        let base = raw.strip_prefix("module.").unwrap_or(raw);
        if base.ends_with(".rotary_emb.inv_freq")
            || base.ends_with(".rotary_emb.cos_cached")
            || base.ends_with(".rotary_emb.sin_cached")
        {
            continue;
        }
        let (w, mut rest) = strip_outer_wrapper(base);
        match wrapper {
            None => wrapper = Some(w),
            Some(prev) if prev == w => {}
            Some(prev) => {
                return Err(layout_err(format!(
                    "mixed prefix schemes: tensor '{raw}' uses wrapper '{w}' but earlier tensors used '{prev}'"
                )))
            }
        }
        if rest.starts_with("lm_head.") {
            if rest != "lm_head.weight" {
                return Err(layout_err(format!(
                    "unsupported output-head tensor '{raw}'"
                )));
            }
            normalized.push(Norm {
                raw: raw.to_string(),
                shard,
                info,
                rel: "lm_head.weight".to_string(),
            });
            continue;
        }
        let style = if let Some(s) = rest.strip_prefix("model.") {
            rest = s;
            true
        } else {
            false
        };
        match tower_style {
            None => tower_style = Some(style),
            Some(prev) if prev == style => {}
            Some(prev) => {
                return Err(layout_err(format!(
                    "mixed prefix schemes: tensor '{raw}' uses the {} tower form but earlier tensors use the {} form",
                    if style { "'model.'-prefixed" } else { "bare" },
                    if prev { "'model.'-prefixed" } else { "bare" }
                )))
            }
        }
        normalized.push(Norm {
            raw: raw.to_string(),
            shard,
            info,
            rel: rest.to_string(),
        });
    }

    let mut globals: BTreeMap<String, SourceTensor> = BTreeMap::new();
    let mut layers: BTreeMap<usize, BTreeMap<String, SourceTensor>> = BTreeMap::new();
    for n in normalized {
        let src = SourceTensor {
            raw: n.raw,
            shard: n.shard,
            info: n.info,
        };
        if matches!(
            n.rel.as_str(),
            "embed_tokens.weight" | "norm.weight" | "lm_head.weight"
        ) {
            if let Some(prev) = globals.insert(n.rel.clone(), src) {
                return Err(layout_err(format!(
                    "duplicate tensor mapping for '{}' ('{}')",
                    n.rel, prev.raw
                )));
            }
            continue;
        }
        if let Some(rest) = n.rel.strip_prefix("layers.") {
            let Some((idx_str, sub)) = rest.split_once('.') else {
                return Err(layout_err(format!(
                    "unrecognized tensor name '{}'",
                    src.raw
                )));
            };
            let Ok(l) = idx_str.parse::<usize>() else {
                return Err(layout_err(format!(
                    "unrecognized tensor name '{}'",
                    src.raw
                )));
            };
            if l >= cfg.n_layer {
                return Err(layout_err(format!(
                    "tensor '{}' references layer {l}, but the model has {} layers",
                    src.raw, cfg.n_layer
                )));
            }
            if let Some(prev) = layers.entry(l).or_default().insert(sub.to_string(), src) {
                return Err(layout_err(format!(
                    "duplicate tensor in layer {l}: '{}' and '{}'",
                    prev.raw, n.rel
                )));
            }
            continue;
        }
        return Err(layout_err(format!(
            "unsupported tensor '{}' (unrecognized model tensor name)",
            src.raw
        )));
    }

    let e = cfg.n_embd as u64;
    let n_expert = cfg.n_expert;
    let ff = cfg.n_ff as u64;
    let ffe = cfg.n_ff_expert as u64;
    let vocab = cfg.vocab_size as u64;
    let mut planned: Vec<PlannedTensor> = Vec::new();
    let mut materialize_bytes = 0u64;

    let embed = globals
        .remove("embed_tokens.weight")
        .ok_or_else(|| FormatError::MissingTensor("token_embd.weight".into()))?;
    planned.push(plan_matrix(
        model,
        &embed,
        &[vocab, e],
        "token_embd.weight",
    )?);
    let norm = globals
        .remove("norm.weight")
        .ok_or_else(|| FormatError::MissingTensor("output_norm.weight".into()))?;
    planned.push(plan_vector(model, &norm, e, "output_norm.weight")?);

    let lm_head = globals.remove("lm_head.weight");
    let tied_output = match lm_head {
        Some(src) => {
            check_shape_only(&src, &[vocab, e], "output.weight")?;
            if cfg.tie_word_embeddings {
                warnings.push(format!(
                    "tie_word_embeddings=true: ignoring duplicate tensor '{}'",
                    src.raw
                ));
                true
            } else {
                planned.push(plan_matrix(model, &src, &[vocab, e], "output.weight")?);
                false
            }
        }
        None => {
            warnings.push(
                "lm_head.weight is missing: the output head reuses token_embd.weight".to_string(),
            );
            true
        }
    };

    let qd = (cfg.n_head * cfg.key_len) as u64;
    let kvd = (cfg.n_head_kv * cfg.key_len) as u64;
    let vd = (cfg.n_head_kv * cfg.value_len) as u64;
    let od = (cfg.n_head * cfg.value_len) as u64;

    for l in 0..cfg.n_layer {
        let mut lm = layers.remove(&l).ok_or_else(|| {
            FormatError::MissingTensor(format!("blk.{l}.* (layer {l} tensors are missing)"))
        })?;
        let p = |s: &str| format!("blk.{l}.{s}");

        let attn_norm = take_required(&mut lm, "input_layernorm.weight", &p("attn_norm.weight"))?;
        planned.push(plan_vector(model, &attn_norm, e, &p("attn_norm.weight"))?);
        let ffn_norm = take_required(
            &mut lm,
            "post_attention_layernorm.weight",
            &p("ffn_norm.weight"),
        )?;
        planned.push(plan_vector(model, &ffn_norm, e, &p("ffn_norm.weight"))?);

        let q = take_required(&mut lm, "self_attn.q_proj.weight", &p("attn_q.weight"))?;
        let rotary = |planned: PlannedTensor, heads: usize| {
            if matches!(cfg.arch.as_str(), "llama" | "mistral" | "mixtral") {
                rotary_rows(planned, heads as u64, cfg.key_len as u64)
            } else {
                Ok(planned)
            }
        };
        let q = plan_matrix(model, &q, &[qd, e], &p("attn_q.weight"))?;
        planned.push(rotary(q, cfg.n_head)?);
        let k = take_required(&mut lm, "self_attn.k_proj.weight", &p("attn_k.weight"))?;
        let k = plan_matrix(model, &k, &[kvd, e], &p("attn_k.weight"))?;
        planned.push(rotary(k, cfg.n_head_kv)?);
        let v = take_required(&mut lm, "self_attn.v_proj.weight", &p("attn_v.weight"))?;
        planned.push(plan_matrix(model, &v, &[vd, e], &p("attn_v.weight"))?);
        let o = take_required(&mut lm, "self_attn.o_proj.weight", &p("attn_output.weight"))?;
        planned.push(plan_matrix(model, &o, &[e, od], &p("attn_output.weight"))?);

        for (hf_key, gguf_suffix, len) in [
            ("self_attn.q_proj.bias", "attn_q.bias", qd),
            ("self_attn.k_proj.bias", "attn_k.bias", kvd),
            ("self_attn.v_proj.bias", "attn_v.bias", vd),
            ("self_attn.o_proj.bias", "attn_output.bias", e),
        ] {
            if let Some(src) = lm.remove(hf_key) {
                let bias = plan_vector(model, &src, len, &p(gguf_suffix))?;
                planned.push(match gguf_suffix {
                    "attn_q.bias" => rotary(bias, cfg.n_head)?,
                    "attn_k.bias" => rotary(bias, cfg.n_head_kv)?,
                    _ => bias,
                });
            }
        }
        for (hf_key, gguf_suffix) in [
            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
            ("self_attn.k_norm.weight", "attn_k_norm.weight"),
        ] {
            if let Some(src) = lm.remove(hf_key) {
                planned.push(plan_vector(
                    model,
                    &src,
                    cfg.key_len as u64,
                    &p(gguf_suffix),
                )?);
            }
        }

        if cfg.is_moe() {
            let (router_key, expert_projs): (&str, [(&str, &str); 3]) = if cfg.arch == "mixtral" {
                (
                    "block_sparse_moe.gate.weight",
                    [
                        ("w1", "ffn_gate_exps.weight"),
                        ("w3", "ffn_up_exps.weight"),
                        ("w2", "ffn_down_exps.weight"),
                    ],
                )
            } else {
                (
                    "mlp.gate.weight",
                    [
                        ("gate_proj", "ffn_gate_exps.weight"),
                        ("up_proj", "ffn_up_exps.weight"),
                        ("down_proj", "ffn_down_exps.weight"),
                    ],
                )
            };
            let router = take_required(&mut lm, router_key, &p("ffn_gate_inp.weight"))?;
            planned.push(plan_matrix(
                model,
                &router,
                &[n_expert as u64, e],
                &p("ffn_gate_inp.weight"),
            )?);

            let has_fused_qwen = cfg.arch == "qwen3moe"
                && (lm.contains_key("mlp.experts.gate_up_proj.weight")
                    || lm.contains_key("mlp.experts.gate_up_proj"));
            let has_stacked3d_qwen = cfg.arch == "qwen3moe"
                && [
                    "mlp.experts.gate_proj.weight",
                    "mlp.experts.up_proj.weight",
                    "mlp.experts.down_proj.weight",
                ]
                .iter()
                .any(|k| lm.contains_key(*k));
            if has_fused_qwen {
                if lm.contains_key("mlp.experts.gate_up_proj.weight")
                    && lm.contains_key("mlp.experts.gate_up_proj")
                {
                    return Err(layout_err(format!(
                        "layer {l}: both 'mlp.experts.gate_up_proj' and 'mlp.experts.gate_up_proj.weight' are present"
                    )));
                }
                if lm.contains_key("mlp.experts.gate_proj.weight")
                    || lm.contains_key("mlp.experts.up_proj.weight")
                {
                    return Err(layout_err(format!(
                        "layer {l}: fused mlp.experts.gate_up_proj cannot be mixed with stacked gate_proj/up_proj"
                    )));
                }
                let key = if lm.contains_key("mlp.experts.gate_up_proj.weight") {
                    "mlp.experts.gate_up_proj.weight"
                } else {
                    "mlp.experts.gate_up_proj"
                };
                let src = lm.remove(key).expect("checked presence");
                let (gate, up) = plan_fused_gate_up(
                    model,
                    &src,
                    n_expert,
                    cfg.n_ff_expert,
                    cfg.n_embd,
                    &p("ffn_gate_exps.weight"),
                    &p("ffn_up_exps.weight"),
                    &mut materialize_bytes,
                )?;
                planned.push(gate);
                planned.push(up);
                // Fused gate_up_proj must still supply down experts: a stacked
                // 3-D tensor named `down_proj` or `down_proj.weight` (newer
                // Transformers/VeOmni-style raw parameters omit `.weight`), or
                // per-expert `experts.{e}.down_proj.weight` tensors.
                let has_down_weight = lm.contains_key("mlp.experts.down_proj.weight");
                let has_down_raw = lm.contains_key("mlp.experts.down_proj");
                if has_down_weight && has_down_raw {
                    return Err(layout_err(format!(
                        "layer {l}: both 'mlp.experts.down_proj' and 'mlp.experts.down_proj.weight' are present"
                    )));
                }
                let down_plan = if has_down_weight || has_down_raw {
                    let key = if has_down_weight {
                        "mlp.experts.down_proj.weight"
                    } else {
                        "mlp.experts.down_proj"
                    };
                    let src = lm.remove(key).expect("checked presence");
                    plan_stacked_3d(
                        model,
                        &src,
                        &[n_expert as u64, e, ffe],
                        &p("ffn_down_exps.weight"),
                        vec![ffe, e, n_expert as u64],
                    )?
                } else {
                    let mut sources = Vec::with_capacity(n_expert);
                    for expert in 0..n_expert {
                        let key = format!("mlp.experts.{expert}.down_proj.weight");
                        sources.push(take_required(&mut lm, &key, &p("ffn_down_exps.weight"))?);
                    }
                    plan_stacked_experts(
                        model,
                        &sources,
                        &[e, ffe],
                        &p("ffn_down_exps.weight"),
                        vec![ffe, e, n_expert as u64],
                        &mut materialize_bytes,
                    )?
                };
                planned.push(down_plan);
            } else if has_stacked3d_qwen {
                // Stacked [E, out, in] tensors map zero-copy (bytes equal GGUF layout).
                let gate = lm
                    .remove("mlp.experts.gate_proj.weight")
                    .ok_or_else(|| FormatError::MissingTensor(p("ffn_gate_exps.weight")))?;
                planned.push(plan_stacked_3d(
                    model,
                    &gate,
                    &[n_expert as u64, ffe, e],
                    &p("ffn_gate_exps.weight"),
                    vec![e, ffe, n_expert as u64],
                )?);
                let up = lm
                    .remove("mlp.experts.up_proj.weight")
                    .ok_or_else(|| FormatError::MissingTensor(p("ffn_up_exps.weight")))?;
                planned.push(plan_stacked_3d(
                    model,
                    &up,
                    &[n_expert as u64, ffe, e],
                    &p("ffn_up_exps.weight"),
                    vec![e, ffe, n_expert as u64],
                )?);
                let down = lm
                    .remove("mlp.experts.down_proj.weight")
                    .ok_or_else(|| FormatError::MissingTensor(p("ffn_down_exps.weight")))?;
                planned.push(plan_stacked_3d(
                    model,
                    &down,
                    &[n_expert as u64, e, ffe],
                    &p("ffn_down_exps.weight"),
                    vec![ffe, e, n_expert as u64],
                )?);
            } else {
                // Per-expert HF tensors: gate/up are [ff, H], down is [H, ff].
                for (proj, gguf_suffix, hf_shape, gguf_dims) in [
                    (
                        expert_projs[0].0,
                        expert_projs[0].1,
                        vec![ffe, e],
                        vec![e, ffe, n_expert as u64],
                    ),
                    (
                        expert_projs[1].0,
                        expert_projs[1].1,
                        vec![ffe, e],
                        vec![e, ffe, n_expert as u64],
                    ),
                    (
                        expert_projs[2].0,
                        expert_projs[2].1,
                        vec![e, ffe],
                        vec![ffe, e, n_expert as u64],
                    ),
                ] {
                    let prefix = if cfg.arch == "mixtral" {
                        format!("block_sparse_moe.experts.")
                    } else {
                        "mlp.experts.".to_string()
                    };
                    let mut sources = Vec::with_capacity(n_expert);
                    for expert in 0..n_expert {
                        let key = format!("{prefix}{expert}.{proj}.weight");
                        sources.push(take_required(&mut lm, &key, &p(gguf_suffix))?);
                    }
                    planned.push(plan_stacked_experts(
                        model,
                        &sources,
                        &hf_shape,
                        &p(gguf_suffix),
                        gguf_dims,
                        &mut materialize_bytes,
                    )?);
                }
            }
        } else {
            let gate = take_required(&mut lm, "mlp.gate_proj.weight", &p("ffn_gate.weight"))?;
            planned.push(plan_matrix(model, &gate, &[ff, e], &p("ffn_gate.weight"))?);
            let up = take_required(&mut lm, "mlp.up_proj.weight", &p("ffn_up.weight"))?;
            planned.push(plan_matrix(model, &up, &[ff, e], &p("ffn_up.weight"))?);
            let down = take_required(&mut lm, "mlp.down_proj.weight", &p("ffn_down.weight"))?;
            planned.push(plan_matrix(model, &down, &[e, ff], &p("ffn_down.weight"))?);
        }

        if let Some((_, src)) = lm.iter().next() {
            return Err(reject_feature_or_layout(
                &src.raw,
                &format!("unsupported tensor '{}' in layer {l}", src.raw),
            ));
        }
    }
    if let Some((l, lm)) = layers.iter().next() {
        let src = lm.values().next().map(|s| s.raw.as_str()).unwrap_or("?");
        return Err(layout_err(format!(
            "tensor '{src}' belongs to out-of-range layer {l}"
        )));
    }

    // Guard against accidental duplicate output names.
    let mut seen = HashSet::with_capacity(planned.len());
    for t in &planned {
        if !seen.insert(t.name.clone()) {
            return Err(layout_err(format!(
                "duplicate GGUF tensor name '{}' produced by mapping",
                t.name
            )));
        }
    }

    Ok(TensorPlan {
        tensors: planned,
        materialize_bytes,
        warnings,
        tied_output,
        preserve_f32_norms: false,
    })
}
