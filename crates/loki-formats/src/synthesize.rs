//! Hugging Face checkpoint (SafeTensors or PyTorch `.bin`) -> virtual GGUF
//! synthesis.

use std::collections::BTreeMap;
use std::path::Path;

use loki_gguf::{GgufFile, Value, VirtualTensorData, VirtualTensorSpec};

use crate::error::{io_at, FormatError};
use crate::hf::config::{load_config, HfConfig};
use crate::hf::tensors::{plan_tensors, PlannedData, TensorPlan};
use crate::hf::tokenizer::{synthesize_tokenizer, SynthTokenizer};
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

    let mut metadata: BTreeMap<String, Value> = analysis.config.metadata.clone();
    for (k, v) in analysis.tokenizer.metadata {
        metadata.insert(k, v);
    }
    let warnings = analysis.warnings;

    // `analysis.warnings` already includes the container's own warnings
    // (model.warnings() is merged once in `analyze_hf`).
    let (backings, source_bytes, _model_warnings, extra_mat) = model.into_backings();

    let mut specs = Vec::with_capacity(analysis.plan.tensors.len());
    let mut materialized_bytes = extra_mat;
    for t in analysis.plan.tensors {
        let data = match t.data {
            PlannedData::Range(r) => {
                let buffer = u32::try_from(r.shard).map_err(|_| FormatError::Limits {
                    what: "shard index".into(),
                    limit: u32::MAX as u64,
                })?;
                VirtualTensorData::Range {
                    buffer,
                    offset: r.offset,
                    len: r.len,
                }
            }
            PlannedData::Copy(ranges) => {
                let byte_len = usize::try_from(t.byte_len).map_err(|_| FormatError::Limits {
                    what: format!("materialized tensor '{}' size", t.name),
                    limit: usize::MAX as u64,
                })?;
                let mut buf = Vec::with_capacity(byte_len);
                for r in &ranges {
                    let backing =
                        backings
                            .get(r.shard)
                            .ok_or_else(|| FormatError::CorruptTensor {
                                name: t.name.clone(),
                                detail: "shard index out of range while materializing".into(),
                            })?;
                    let start = usize::try_from(r.offset).map_err(|_| FormatError::Limits {
                        what: format!("source offset for tensor '{}'", t.name),
                        limit: usize::MAX as u64,
                    })?;
                    let end = start
                        .checked_add(usize::try_from(r.len).map_err(|_| FormatError::Limits {
                            what: format!("source length for tensor '{}'", t.name),
                            limit: usize::MAX as u64,
                        })?)
                        .ok_or_else(|| FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: "source range overflow while materializing".into(),
                        })?;
                    let slice = backing.as_slice().get(start..end).ok_or_else(|| {
                        FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: "source range outside backing buffer while materializing"
                                .into(),
                        }
                    })?;
                    buf.extend_from_slice(slice);
                }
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
                materialized_bytes =
                    materialized_bytes.checked_add(t.byte_len).ok_or_else(|| {
                        FormatError::Limits {
                            what: "materialized byte count".into(),
                            limit: u64::MAX,
                        }
                    })?;
                VirtualTensorData::Owned(buf)
            }
        };
        specs.push(VirtualTensorSpec {
            name: t.name,
            dims: t.dims,
            ty: t.ty,
            data,
        });
    }

    let gguf = GgufFile::from_virtual(backings, metadata, specs)?;
    Ok(OpenedModel {
        gguf,
        format,
        is_dir,
        source_bytes,
        materialized_bytes,
        warnings,
    })
}
