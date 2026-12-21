//! Hugging Face SafeTensors -> virtual GGUF synthesis.

use std::collections::BTreeMap;
use std::path::Path;

use loki_gguf::{GgufFile, VirtualTensorData, VirtualTensorSpec};

use crate::error::{io_at, FormatError};
use crate::hf::config::{load_config, HfConfig};
use crate::hf::tensors::{plan_tensors, PlannedData, TensorPlan};
use crate::hf::tokenizer::{synthesize_tokenizer, SynthTokenizer};
use crate::safetensors::SafeTensorsModel;
use crate::{ModelFormat, OpenOptions, OpenedModel};

/// Result of validating config, tokenizer and tensor mapping without copying
/// any tensor data. Used by `loki inspect` and by direct loading.
pub struct HfAnalysis {
    pub config: HfConfig,
    pub tokenizer: SynthTokenizer,
    pub plan: TensorPlan,
    pub warnings: Vec<String>,
    pub materialized_bytes: u64,
}

pub fn analyze_hf(model: &SafeTensorsModel) -> Result<HfAnalysis, FormatError> {
    let dir = model.dir();
    let cfg = load_config(dir)?;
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
    let materialized_bytes = plan.materialize_bytes;
    let mut warnings = Vec::new();
    warnings.extend(cfg.warnings.iter().cloned());
    warnings.extend(plan.warnings.iter().cloned());
    warnings.extend(tok.warnings.iter().cloned());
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
    is_dir: bool,
    opts: &OpenOptions,
) -> Result<OpenedModel, FormatError> {
    let _ = std::fs::metadata(path).map_err(|e| io_at(path, e))?;
    let model = SafeTensorsModel::open(path)?;
    let analysis = analyze_hf(&model)?;
    if analysis.materialized_bytes > opts.max_materialize_bytes {
        return Err(FormatError::MaterializationRequired {
            needed: analysis.materialized_bytes,
            budget: opts.max_materialize_bytes,
        });
    }

    let mut metadata: BTreeMap<String, loki_gguf::Value> = analysis.config.metadata.clone();
    for (k, v) in analysis.tokenizer.metadata {
        metadata.insert(k, v);
    }
    let warnings = analysis.warnings;

    let (backings, source_bytes, model_warnings) = model.into_backings();
    let mut warnings = warnings;
    warnings.extend(model_warnings);

    let mut specs = Vec::with_capacity(analysis.plan.tensors.len());
    let mut materialized_bytes = 0u64;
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
        format: ModelFormat::SafeTensors,
        is_dir,
        source_bytes,
        materialized_bytes,
        warnings,
    })
}
