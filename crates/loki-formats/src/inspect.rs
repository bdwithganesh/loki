//! Header-only model inspection (`loki inspect`) shared by GGUF and
//! SafeTensors/Hugging Face inputs.

use std::collections::BTreeMap;
use std::path::Path;

use loki_gguf::GgufFile;
use serde::{Deserialize, Serialize};

use crate::detect::{detect_format, ModelFormat};
use crate::error::FormatError;
use crate::hf::config::{peek_config_from_json, read_config_lenient};
use crate::safetensors::SafeTensorsModel;
use crate::synthesize::analyze_hf;
use crate::DEFAULT_MAX_MATERIALIZE_BYTES;

/// One weight file/shard in a [`ModelReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardInfo {
    pub file: String,
    pub bytes: u64,
    pub tensor_bytes: u64,
    pub tensors: usize,
}

/// Unified, JSON-serializable inspection summary for any detected format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelReport {
    /// High-level format label: `"gguf"`, `"safetensors"`, `"hf-dir"`, ...
    pub format: String,
    /// Weight container description (`"gguf"`, `"safetensors"`,
    /// `"safetensors-sharded"`).
    pub container: String,
    pub path: String,
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub tensor_count: usize,
    pub total_params: u64,
    pub total_tensor_bytes: u64,
    /// Dtype histogram: dtype name -> tensor count.
    pub dtypes: BTreeMap<String, usize>,
    pub shards: Vec<ShardInfo>,
    /// Sidecar resource files present next to the weights.
    pub resources: Vec<String>,
    pub loadable: bool,
    pub hint: Option<String>,
    pub warnings: Vec<String>,
}

/// Alias matching the user-facing summary name.
pub type ModelSummary = ModelReport;

const RESOURCE_CANDIDATES: &[&str] = &[
    "added_tokens.json",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
];

fn sidecar_resources(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for name in RESOURCE_CANDIDATES {
        if dir.join(name).is_file() {
            out.push((*name).to_string());
        }
    }
    out.sort();
    out
}

fn file_name_of(path: &Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| path.display().to_string())
}

/// Inspect a model file or Hugging Face directory without loading weights.
pub fn inspect(path: &Path) -> Result<ModelReport, FormatError> {
    // Explicit `.gguf` paths use the native reader directly so missing or
    // unreadable files keep the existing GGUF error variant.
    let is_gguf_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf_ext {
        return inspect_gguf(path);
    }
    let detection = detect_format(path)?;
    match detection.format {
        ModelFormat::Gguf => inspect_gguf(&detection.entry),
        ModelFormat::SafeTensors => inspect_safetensors(&detection.entry, detection.is_dir),
        ModelFormat::Unknown => Err(FormatError::UnsupportedFormat {
            detail: format!(
                "{} does not look like a recognized model file",
                path.display()
            ),
            hint: Some(
                "supported formats in this build: GGUF and SafeTensors / Hugging Face directories"
                    .into(),
            ),
        }),
        other => Err(FormatError::UnsupportedFormat {
            detail: format!(
                "inspection for format '{}' is planned for a future release",
                other.as_str()
            ),
            hint: Some(
                "this build inspects GGUF and SafeTensors / Hugging Face directories".into(),
            ),
        }),
    }
}

/// Alias for [`inspect`] matching the summary-oriented API name.
pub fn inspect_model(path: &Path) -> Result<ModelSummary, FormatError> {
    inspect(path)
}

const GGUF_SUPPORTED_ARCHS: &[&str] = &[
    "llama", "mistral", "qwen2", "qwen3", "qwen3moe", "mixtral", "qwen4exp",
];

fn inspect_gguf(path: &Path) -> Result<ModelReport, FormatError> {
    let gguf = GgufFile::open(path)?;
    let architecture = gguf.architecture().map(str::to_string);
    let name = gguf.get_str("general.name").map(str::to_string);
    let tensor_count = gguf.tensors().len();
    let mut total_params = 0u64;
    let mut total_tensor_bytes = 0u64;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    let mut warnings = Vec::new();
    let mut loadable = true;
    let mut hint: Option<String> = None;

    for t in gguf.tensors() {
        total_params = total_params.saturating_add(t.numel);
        total_tensor_bytes = total_tensor_bytes.saturating_add(t.byte_len);
        *dtypes.entry(t.ty.name().to_string()).or_insert(0) += 1;
        if !t.ty.is_supported() {
            loadable = false;
            hint.get_or_insert_with(|| {
                format!(
                    "tensor '{}' uses unsupported quantization type {}",
                    t.name,
                    t.ty.name()
                )
            });
        }
    }
    match architecture.as_deref() {
        None => {
            loadable = false;
            hint.get_or_insert_with(|| "missing general.architecture metadata".to_string());
        }
        Some(arch) if !GGUF_SUPPORTED_ARCHS.contains(&arch) => {
            loadable = false;
            hint.get_or_insert_with(|| {
                format!(
                    "architecture '{arch}' is not supported (supported: {})",
                    GGUF_SUPPORTED_ARCHS.join(", ")
                )
            });
        }
        Some(_) => {}
    }
    if gguf.get("tokenizer.ggml.tokens").is_none() {
        loadable = false;
        warnings.push("missing tokenizer.ggml.tokens metadata".to_string());
        hint.get_or_insert_with(|| {
            "GGUF file has no embedded tokenizer; the engine requires tokenizer metadata".into()
        });
    }
    if let Some(src) = gguf.get_str("general.source_format") {
        warnings.push(format!(
            "synthesized GGUF view (general.source_format={src})"
        ));
    }

    Ok(ModelReport {
        format: "gguf".to_string(),
        container: "gguf".to_string(),
        path: path.display().to_string(),
        architecture,
        name,
        tensor_count,
        total_params,
        total_tensor_bytes,
        dtypes,
        shards: vec![ShardInfo {
            file: file_name_of(path),
            bytes: gguf.file_len(),
            tensor_bytes: total_tensor_bytes,
            tensors: tensor_count,
        }],
        resources: Vec::new(),
        loadable,
        hint,
        warnings,
    })
}

fn error_hint(err: &FormatError) -> String {
    match err {
        FormatError::UnsupportedArchitecture { hint, .. } => hint.clone(),
        FormatError::PreQuantized { reason } => reason.clone(),
        FormatError::UnsupportedDType { tensor, dtype } => {
            format!("tensor '{tensor}' has dtype {dtype}; only F64/F32/F16/BF16/I64/I32/I16/I8 are supported")
        }
        FormatError::MaterializationRequired { needed, budget } => format!(
            "requires materializing {needed} bytes (budget {budget}); increase --max-materialize-mib for direct loading (the planned `loki convert` command is not yet available)"
        ),
        other => other.to_string(),
    }
}

fn inspect_safetensors(path: &Path, is_dir: bool) -> Result<ModelReport, FormatError> {
    let model = SafeTensorsModel::open(path)?;
    let dir = model.dir().to_path_buf();
    let container = if is_dir && model.index_path().is_some() {
        "safetensors-sharded"
    } else {
        "safetensors"
    };
    let format = if is_dir { "hf-dir" } else { "safetensors" };

    let mut total_params = 0u64;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    for (_, info) in model.tensors() {
        total_params = total_params.saturating_add(info.numel);
        *dtypes.entry(info.dtype.name().to_string()).or_insert(0) += 1;
    }

    let mut shards = Vec::with_capacity(model.shards().len());
    for shard in model.shards() {
        let file = if is_dir {
            shard
                .path()
                .strip_prefix(&dir)
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| file_name_of(shard.path()))
        } else {
            file_name_of(shard.path())
        };
        shards.push(ShardInfo {
            file,
            bytes: shard.file_len(),
            tensor_bytes: shard.data_len(),
            tensors: shard.tensors().len(),
        });
    }

    let config_json = read_config_lenient(&dir);
    let peek = config_json.as_ref().map(peek_config_from_json);
    let mut architecture = peek
        .as_ref()
        .and_then(|p| p.architecture.clone())
        .or_else(|| peek.as_ref().and_then(|p| p.model_type.clone()));
    let mut name = peek.as_ref().and_then(|p| p.name.clone()).or_else(|| {
        dir.file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    });

    let analysis = analyze_hf(&model);
    let (loadable, hint, warnings) = match analysis {
        Ok(analysis) => {
            architecture = Some(analysis.config.arch.clone());
            name = Some(analysis.config.name.clone());
            let mut warnings = analysis.warnings;
            if analysis.materialized_bytes > DEFAULT_MAX_MATERIALIZE_BYTES {
                warnings.push(format!(
                    "requires materializing {} bytes, above the default {} byte budget",
                    analysis.materialized_bytes, DEFAULT_MAX_MATERIALIZE_BYTES
                ));
                (
                    false,
                    Some(format!(
                        "raise --max-materialize-mib to at least {} MiB for direct loading (materialization {} bytes); the planned `loki convert` command is not yet available",
                        analysis.materialized_bytes.div_ceil(1024 * 1024),
                        analysis.materialized_bytes
                    )),
                    warnings,
                )
            } else {
                (true, None, warnings)
            }
        }
        Err(err) => {
            let hint = error_hint(&err);
            let mut warnings = vec![format!("not loadable: {err}")];
            if let Some(peek) = &peek {
                if architecture.is_none() {
                    architecture = peek.model_type.clone();
                }
                if let Some(class) = &peek.architecture {
                    warnings.push(format!("model class {class}"));
                }
            }
            (false, Some(hint), warnings)
        }
    };

    let resources = sidecar_resources(&dir);

    Ok(ModelReport {
        format: format.to_string(),
        container: container.to_string(),
        path: path.display().to_string(),
        architecture,
        name,
        tensor_count: model.tensor_count(),
        total_params,
        total_tensor_bytes: model.total_tensor_bytes(),
        dtypes,
        shards,
        resources,
        loadable,
        hint,
        warnings,
    })
}
