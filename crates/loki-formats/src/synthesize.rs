//! Hugging Face checkpoint (SafeTensors or PyTorch `.bin`) -> virtual GGUF
//! synthesis.

use std::collections::BTreeMap;
use std::path::Path;

use loki_gguf::{
    dequantize_row, tensor_byte_len, Backing, GgmlType, GgufFile, Value, VirtualTensorData,
    VirtualTensorSpec,
};

use crate::error::{io_at, FormatError};
use crate::hf::config::{load_config, HfConfig};
use crate::hf::tensors::{plan_tensors, ByteRange, PlannedData, PlannedTensor, TensorPlan};
use crate::hf::tokenizer::{synthesize_tokenizer, SynthTokenizer, SynthTokenizerKind};
use crate::weights::{open_hf_weights, HfWeights};
use crate::{OpenOptions, OpenedModel};

/// Result of validating config, tokenizer and tensor mapping without copying
/// any tensor data. Used by `loki inspect`, direct loading and `loki convert`.
pub struct HfAnalysis {
    pub config: HfConfig,
    pub tokenizer: SynthTokenizer,
    pub plan: TensorPlan,
    pub warnings: Vec<String>,
    /// Total bytes that must be materialized to load directly: planned gathers
    /// plus any bytes already materialized while opening the container
    /// (non-contiguous PyTorch views).
    pub materialized_bytes: u64,
}

pub fn analyze_hf(model: &dyn HfWeights) -> Result<HfAnalysis, FormatError> {
    let dir = model.dir();
    let mut cfg = load_config(dir)?;
    // Stabilize slot-cache fingerprints and report the real container.
    cfg.metadata.insert(
        "general.source_format".into(),
        Value::String(model.format().as_str().to_string()),
    );
    let mut tok = synthesize_tokenizer(dir, &cfg)?;
    if cfg.arch == "muse-glimmer" {
        if tok.kind != SynthTokenizerKind::Gpt2Bpe {
            return Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "muse-glimmer requires a GPT-2 byte-level BPE tokenizer.json (found model '{}')",
                    tok.kind.as_str()
                ),
                hint: Some(
                    "provide a tokenizer.json with the llama4 / GPT-4o pre-tokenizer; SentencePiece tokenizer.model is not supported for muse-glimmer".into(),
                ),
            });
        }
        if tok.pre_type.as_deref() != Some("llama4") {
            return Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "muse-glimmer requires tokenizer.ggml.pre=llama4 but the tokenizer.json pre-tokenizer classified as {:?}",
                    tok.pre_type
                ),
                hint: Some(
                    "use the checkpoint's llama4 / GPT-4o (o200k) pre-tokenizer (tokenizer.json Split regex), not GPT-2 or llama-bpe".into(),
                ),
            });
        }
    }
    if tok.vocab_size > cfg.vocab_size {
        return Err(FormatError::InvalidConfig {
            path: cfg.config_path.clone(),
            detail: format!(
                "tokenizer vocabulary size {} exceeds config vocab_size {}",
                tok.vocab_size, cfg.vocab_size
            ),
        });
    }
    // Hugging Face checkpoints (notably Qwen2.5) may have embedding/output
    // rows beyond the tokenizer vocabulary. Pad the tokenizer with UNUSED
    // `[PAD{id}]` entries so both sides agree on `n_vocab`; UNUSED tokens are
    // excluded from BPE merges, specials and encoding.
    let pad_note = if tok.vocab_size < cfg.vocab_size {
        let real_vocab = tok.vocab_size;
        let padded = tok.pad_vocab(cfg.vocab_size)?;
        Some(format!(
            "tokenizer vocabulary ({real_vocab} tokens) padded with {padded} UNUSED [PAD#] entries to match config vocab_size {}",
            cfg.vocab_size
        ))
    } else {
        None
    };
    let plan = plan_tensors(&cfg, model)?;
    let extra_materialized = model.extra_materialized_bytes();
    let materialized_bytes = plan
        .materialize_bytes
        .checked_add(extra_materialized)
        .ok_or_else(|| FormatError::Limits {
            what: "materialized byte count".into(),
            limit: u64::MAX,
        })?;
    let mut warnings = Vec::new();
    warnings.extend(cfg.warnings.iter().cloned());
    warnings.extend(plan.warnings.iter().cloned());
    warnings.extend(tok.warnings.iter().cloned());
    warnings.extend(model.warnings().iter().cloned());
    if extra_materialized > 0 && !model.is_metadata_only() {
        warnings.push(format!(
            "materialized {extra_materialized} bytes for PyTorch deflated storage / non-contiguous tensor views"
        ));
    }
    if let Some(note) = pad_note {
        warnings.push(note);
    }
    Ok(HfAnalysis {
        config: cfg,
        tokenizer: tok,
        plan,
        warnings,
        materialized_bytes,
    })
}

pub fn open_hf_model(
    path: &Path,
    _is_dir: bool,
    opts: &OpenOptions,
) -> Result<OpenedModel, FormatError> {
    let _ = std::fs::metadata(path).map_err(|e| io_at(path, e))?;
    let (format, is_dir, model) = open_hf_weights(path, opts.max_materialize_bytes)?;
    let analysis = analyze_hf(model.as_ref())?;
    if analysis.materialized_bytes > opts.max_materialize_bytes {
        return Err(FormatError::MaterializationRequired {
            needed: analysis.materialized_bytes,
            budget: opts.max_materialize_bytes,
        });
    }

    let metadata: BTreeMap<String, Value> = analysis
        .config
        .metadata
        .iter()
        .chain(analysis.tokenizer.metadata.iter())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let warnings = analysis.warnings;

    // `analysis.warnings` already includes the container's own warnings
    // (model.warnings() is merged once in `analyze_hf`).
    let (backings, source_bytes, _model_warnings, extra_mat) = model.into_backings();
    let mut materialized_bytes = extra_mat;
    let specs = materialize_tensors(&analysis.plan, &backings, &mut materialized_bytes)?;

    let gguf = GgufFile::from_virtual(backings, metadata, specs)?;
    Ok(OpenedModel {
        gguf,
        format,
        is_dir,
        source_bytes,
        materialized_bytes,
        warnings,
        engram_companion: None,
    })
}

fn backing_slice<'a>(
    backings: &'a [Backing],
    r: &ByteRange,
    name: &str,
) -> Result<&'a [u8], FormatError> {
    let backing = backings
        .get(r.shard)
        .ok_or_else(|| FormatError::CorruptTensor {
            name: name.to_string(),
            detail: "shard index out of range while materializing".into(),
        })?;
    let start = usize::try_from(r.offset).map_err(|_| FormatError::Limits {
        what: format!("source offset for tensor '{name}'"),
        limit: usize::MAX as u64,
    })?;
    let len = usize::try_from(r.len).map_err(|_| FormatError::Limits {
        what: format!("source length for tensor '{name}'"),
        limit: usize::MAX as u64,
    })?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| FormatError::CorruptTensor {
            name: name.to_string(),
            detail: "source range overflow while materializing".into(),
        })?;
    backing
        .as_slice()
        .get(start..end)
        .ok_or_else(|| FormatError::CorruptTensor {
            name: name.to_string(),
            detail: "source range outside backing buffer while materializing".into(),
        })
}

/// Convert raw contiguous bytes of `source_ty` to F32 bytes.
fn cast_raw_to_f32(
    name: &str,
    source_ty: GgmlType,
    numel: u64,
    raw: &[u8],
) -> Result<Vec<u8>, FormatError> {
    let expected = tensor_byte_len(source_ty, numel).map_err(|e| FormatError::CorruptTensor {
        name: name.to_string(),
        detail: format!("invalid source type {} for cast: {e}", source_ty.name()),
    })?;
    if raw.len() as u64 != expected {
        return Err(FormatError::CorruptTensor {
            name: name.to_string(),
            detail: format!(
                "source cast needs {expected} bytes for {} values of {}, found {}",
                numel,
                source_ty.name(),
                raw.len()
            ),
        });
    }
    let n = usize::try_from(numel).map_err(|_| FormatError::Limits {
        what: format!("element count for tensor '{name}'"),
        limit: usize::MAX as u64,
    })?;
    let mut values = vec![0f32; n];
    dequantize_row(source_ty, raw, &mut values).map_err(|e| FormatError::CorruptTensor {
        name: name.to_string(),
        detail: format!("cast from {} failed: {e}", source_ty.name()),
    })?;
    let mut out = Vec::with_capacity(n * 4);
    for v in &values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn tensor_numel(t: &PlannedTensor) -> Result<u64, FormatError> {
    t.dims
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| FormatError::Limits {
            what: format!("element count of tensor '{}'", t.name),
            limit: u64::MAX,
        })
}

/// Materialize a synthesis plan into virtual GGUF tensor specs.
///
/// Zero-copy `Range` tensors become `VirtualTensorData::Range` slices of
/// `backings`; `Copy` ranges are concatenated; `F32Op` tensors evaluate their
/// element-level transform; and ranges whose `source_ty` differs from `ty`
/// are cast to F32. Every owned output adds its byte length to
/// `materialized_bytes`.
pub fn materialize_tensors(
    plan: &TensorPlan,
    backings: &[Backing],
    materialized_bytes: &mut u64,
) -> Result<Vec<VirtualTensorSpec>, FormatError> {
    let mut specs = Vec::with_capacity(plan.tensors.len());
    for t in &plan.tensors {
        let data = match &t.data {
            PlannedData::Range(r) => {
                let slice = backing_slice(backings, r, &t.name)?;
                if t.source_ty == t.ty {
                    if slice.len() as u64 != t.byte_len {
                        return Err(FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: format!(
                                "source length {} does not match expected {} bytes",
                                slice.len(),
                                t.byte_len
                            ),
                        });
                    }
                    let buffer = u32::try_from(r.shard).map_err(|_| FormatError::Limits {
                        what: "shard index".into(),
                        limit: u32::MAX as u64,
                    })?;
                    VirtualTensorData::Range {
                        buffer,
                        offset: r.offset,
                        len: r.len,
                    }
                } else {
                    if t.ty != GgmlType::F32 {
                        return Err(FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: format!(
                                "unsupported source cast {} -> {}",
                                t.source_ty.name(),
                                t.ty.name()
                            ),
                        });
                    }
                    let numel = tensor_numel(t)?;
                    let bytes = cast_raw_to_f32(&t.name, t.source_ty, numel, slice)?;
                    if bytes.len() as u64 != t.byte_len {
                        return Err(FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: format!(
                                "materialized {} bytes but expected {}",
                                bytes.len(),
                                t.byte_len
                            ),
                        });
                    }
                    *materialized_bytes =
                        materialized_bytes.checked_add(t.byte_len).ok_or_else(|| {
                            FormatError::Limits {
                                what: "materialized byte count".into(),
                                limit: u64::MAX,
                            }
                        })?;
                    VirtualTensorData::Owned(bytes)
                }
            }
            PlannedData::Copy(ranges) => {
                let source_len = ranges
                    .iter()
                    .try_fold(0u64, |acc, r| acc.checked_add(r.len))
                    .ok_or_else(|| FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: "source byte count overflows u64".into(),
                    })?;
                let cap = usize::try_from(source_len.max(t.byte_len)).map_err(|_| {
                    FormatError::Limits {
                        what: format!("materialized tensor '{}' size", t.name),
                        limit: usize::MAX as u64,
                    }
                })?;
                let mut buf = Vec::with_capacity(cap);
                for r in ranges {
                    buf.extend_from_slice(backing_slice(backings, r, &t.name)?);
                }
                let bytes = if t.source_ty == t.ty {
                    if buf.len() as u64 != t.byte_len {
                        return Err(FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: format!(
                                "materialized {} bytes but expected {}",
                                buf.len(),
                                t.byte_len
                            ),
                        });
                    }
                    buf
                } else {
                    if t.ty != GgmlType::F32 {
                        return Err(FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: format!(
                                "unsupported source cast {} -> {}",
                                t.source_ty.name(),
                                t.ty.name()
                            ),
                        });
                    }
                    cast_raw_to_f32(&t.name, t.source_ty, tensor_numel(t)?, &buf)?
                };
                *materialized_bytes =
                    materialized_bytes.checked_add(t.byte_len).ok_or_else(|| {
                        FormatError::Limits {
                            what: "materialized byte count".into(),
                            limit: u64::MAX,
                        }
                    })?;
                VirtualTensorData::Owned(bytes)
            }
            PlannedData::F32Op(op) => {
                if t.ty != GgmlType::F32 {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "F32 element transform produced non-F32 type {}",
                            t.ty.name()
                        ),
                    });
                }
                let slice = backing_slice(backings, &op.range, &t.name)?;
                let values = op.op.eval(slice).map_err(|e| FormatError::CorruptTensor {
                    name: t.name.clone(),
                    detail: format!("element transform failed: {e}"),
                })?;
                if values.len() as u64 != t.numel || tensor_numel(t)? != t.numel {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "element transform produced {} values, expected {}",
                            values.len(),
                            t.numel
                        ),
                    });
                }
                let mut bytes = Vec::with_capacity(values.len() * 4);
                for v in &values {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                if bytes.len() as u64 != t.byte_len {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "materialized {} bytes but expected {}",
                            bytes.len(),
                            t.byte_len
                        ),
                    });
                }
                *materialized_bytes =
                    materialized_bytes.checked_add(t.byte_len).ok_or_else(|| {
                        FormatError::Limits {
                            what: "materialized byte count".into(),
                            limit: u64::MAX,
                        }
                    })?;
                VirtualTensorData::Owned(bytes)
            }
            PlannedData::ConstF32 { value, len } => {
                if t.ty != GgmlType::F32 || t.numel != *len || tensor_numel(t)? != *len {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "synthesized constant has {len} elements but tensor expects {} {} values",
                            t.numel,
                            t.ty.name()
                        ),
                    });
                }
                let expected = len.checked_mul(4).ok_or_else(|| FormatError::Limits {
                    what: "constant tensor byte length".into(),
                    limit: u64::MAX,
                })?;
                if expected != t.byte_len {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "constant tensor byte length {expected} does not match expected {}",
                            t.byte_len
                        ),
                    });
                }
                let n = usize::try_from(*len).map_err(|_| FormatError::Limits {
                    what: format!("constant tensor '{}' length", t.name),
                    limit: usize::MAX as u64,
                })?;
                let mut bytes = Vec::with_capacity(n * 4);
                for _ in 0..n {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                *materialized_bytes =
                    materialized_bytes.checked_add(t.byte_len).ok_or_else(|| {
                        FormatError::Limits {
                            what: "materialized byte count".into(),
                            limit: u64::MAX,
                        }
                    })?;
                VirtualTensorData::Owned(bytes)
            }
            PlannedData::RotaryRowInterleave {
                range,
                row_bytes,
                heads,
                head_dim,
            } => {
                if t.source_ty != t.ty {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "row-interleave transform requires equal source/target types ({} vs {})",
                            t.source_ty.name(),
                            t.ty.name()
                        ),
                    });
                }
                if *head_dim == 0 || head_dim % 2 != 0 || *row_bytes == 0 {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: "invalid rotary row-interleave geometry".into(),
                    });
                }
                let rows = heads
                    .checked_mul(*head_dim)
                    .ok_or_else(|| FormatError::Limits {
                        what: "row-interleave row count".into(),
                        limit: u64::MAX,
                    })?;
                let expected = rows
                    .checked_mul(*row_bytes)
                    .ok_or_else(|| FormatError::Limits {
                        what: "row-interleave byte length".into(),
                        limit: u64::MAX,
                    })?;
                if expected != t.byte_len || range.len != expected {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "row-interleave needs {expected} bytes but plan has {} (range {})",
                            t.byte_len, range.len
                        ),
                    });
                }
                let slice = backing_slice(backings, range, &t.name)?;
                let rb = usize::try_from(*row_bytes).map_err(|_| FormatError::Limits {
                    what: "row bytes".into(),
                    limit: usize::MAX as u64,
                })?;
                let rows_usize = usize::try_from(rows).map_err(|_| FormatError::Limits {
                    what: "row count".into(),
                    limit: usize::MAX as u64,
                })?;
                let mut out = vec![0u8; rows_usize * rb];
                let half = (*head_dim / 2) as usize;
                let hd = *head_dim as usize;
                for head in 0..*heads as usize {
                    for i in 0..half {
                        let out_lo = head * hd + 2 * i;
                        let out_hi = out_lo + 1;
                        let src_lo = head * hd + i;
                        let src_hi = head * hd + half + i;
                        let lo = src_lo * rb;
                        let hi = src_hi * rb;
                        let dlo = out_lo * rb;
                        let dhi = out_hi * rb;
                        out[dlo..dlo + rb].copy_from_slice(&slice[lo..lo + rb]);
                        out[dhi..dhi + rb].copy_from_slice(&slice[hi..hi + rb]);
                    }
                }
                *materialized_bytes =
                    materialized_bytes.checked_add(t.byte_len).ok_or_else(|| {
                        FormatError::Limits {
                            what: "materialized byte count".into(),
                            limit: u64::MAX,
                        }
                    })?;
                VirtualTensorData::Owned(out)
            }
        };
        specs.push(VirtualTensorSpec {
            name: t.name.clone(),
            dims: t.dims.clone(),
            ty: t.ty,
            data,
        });
    }
    Ok(specs)
}
