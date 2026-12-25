//! Header-only model inspection (`loki inspect`) shared by GGUF, SafeTensors,
//! PyTorch `.bin`, Hugging Face directories, legacy GGML and ONNX inputs.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use loki_gguf::GgufFile;
use serde::{Deserialize, Serialize};

use crate::detect::{detect_format, ModelFormat};
use crate::error::FormatError;
use crate::ggml_legacy::GgmlHeader;
use crate::hf::config::{peek_config_from_json, read_config_lenient};
use crate::legacy_v3::{LegacyV3File, Object};
use crate::legacy_v3_map::{self, LegacyArchitecture};
use crate::onnx::OnnxSummary;
use crate::programs;
use crate::synthesize::analyze_hf;
use crate::weights::open_hf_weights_metadata;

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
    /// `"safetensors-sharded"`, `"torch_bin"`, `"torch_bin-sharded"`, ...).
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
    /// Multimodal projector summary for `clip` mmproj GGUFs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<crate::vision::VisionSummary>,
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
    let mut report = inspect_file(path)?;
    if let Some(elsewhere) = report.architecture.as_deref().and_then(programs::elsewhere) {
        report.loadable = false;
        report.hint = Some(elsewhere);
    }
    Ok(report)
}

fn inspect_file(path: &Path) -> Result<ModelReport, FormatError> {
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
        ModelFormat::SafeTensors | ModelFormat::TorchBin => {
            inspect_hf(path, &detection.entry, detection.is_dir)
        }
        ModelFormat::GgmlLegacy => inspect_ggml(&detection.entry, path),
        ModelFormat::Onnx => inspect_onnx(&detection.entry, path),
        ModelFormat::LegacyV3 => inspect_legacy_v3(&detection.entry, path),
        ModelFormat::Unknown => {
            if let Some(report) = inspect_known_nonloadable(path)? {
                return Ok(report);
            }
            Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "{} does not look like a recognized model file",
                    path.display()
                ),
                hint: Some(
                    "inspectable formats: GGUF, SafeTensors, PyTorch .bin, legacy v3 (.ninfer), legacy GGML, ONNX; Hugging Face directories"
                        .into(),
                ),
            })
        }
    }
}

/// Alias for [`inspect`] matching the summary-oriented API name.
pub fn inspect_model(path: &Path) -> Result<ModelSummary, FormatError> {
    inspect(path)
}

/// Why `gguf` is no model on its own, if it only holds the layers that a model uses
/// for guessing the next tokens. Their metadata is that of the whole model.
pub fn draft_only(gguf: &GgufFile) -> Option<String> {
    let has = |prefix: &str| gguf.tensors().iter().any(|t| t.name.starts_with(prefix));
    (has("blk.") && !has("blk.0.")).then(|| {
        "this file holds only the draft layers of a model (MTP), which do not run on their own; load the file with the whole model".to_string()
    })
}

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
    let mut vision: Option<crate::vision::VisionSummary> = None;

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
        Some("clip") => {
            // Multimodal projector (mmproj) GGUF: summarize and validate the
            // supported vision tower inventory without loading it as a text model.
            loadable = false;
            match crate::vision::MmprojConfig::parse_metadata(&gguf) {
                Ok(cfg) => {
                    warnings.push(format!(
                        "multimodal projector (mmproj): projector_type '{}'",
                        cfg.projector_type.as_str()
                    ));
                    match cfg.validate_tensors(&gguf) {
                        Ok(layout) => {
                            let supported = cfg.require_supported().is_ok();
                            vision = Some(cfg.summary(&layout, path));
                            if supported {
                                hint.get_or_insert_with(|| {
                                    "multimodal projector (mmproj) GGUF; load it with --mmproj PATH (or LOKI_MMPROJ) alongside a compatible text model".into()
                                });
                            } else {
                                hint.get_or_insert_with(|| {
                                    format!(
                                        "vision projector '{}' is not supported for image input in this build (supported: {})",
                                        cfg.projector_type.as_str(),
                                        crate::vision::SUPPORTED_PROJECTORS
                                    )
                                });
                            }
                        }
                        Err(e) => {
                            hint.get_or_insert_with(|| {
                                format!("multimodal projector is not usable for image input: {e}")
                            });
                        }
                    }
                }
                Err(e) => {
                    hint.get_or_insert_with(|| format!("invalid multimodal projector: {e}"));
                }
            }
        }
        Some(arch) if !programs::ARCHITECTURES.contains(&arch) => {
            loadable = false;
            hint.get_or_insert_with(|| {
                format!(
                    "architecture '{arch}' is not supported (supported: {})",
                    programs::ARCHITECTURES.join(", ")
                )
            });
        }
        Some(_) => {}
    }
    if let Some(reason) = draft_only(&gguf) {
        loadable = false;
        hint.get_or_insert(reason);
    }
    if architecture.as_deref() != Some("clip") && gguf.get("tokenizer.ggml.tokens").is_none() {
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

    let shards = if gguf.is_sharded() {
        gguf.shards()
            .iter()
            .map(|s| ShardInfo {
                file: file_name_of(&s.path),
                bytes: s.file_len,
                tensor_bytes: s.tensor_bytes,
                tensors: s.tensor_count,
            })
            .collect()
    } else {
        vec![ShardInfo {
            file: file_name_of(path),
            bytes: gguf.file_len(),
            tensor_bytes: total_tensor_bytes,
            tensors: tensor_count,
        }]
    };

    Ok(ModelReport {
        format: "gguf".to_string(),
        container: if gguf.is_sharded() {
            "gguf-sharded".to_string()
        } else {
            "gguf".to_string()
        },
        path: path.display().to_string(),
        architecture,
        name,
        tensor_count,
        total_params,
        total_tensor_bytes,
        dtypes,
        shards,
        resources: Vec::new(),
        loadable,
        hint,
        warnings,
        vision,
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
            "requires materializing {needed} bytes (budget {budget}); increase --max-materialize-mib for direct loading, or run `loki convert <src> -o model.gguf`"
        ),
        other => other.to_string(),
    }
}

fn inspect_hf(path: &Path, entry: &Path, is_dir: bool) -> Result<ModelReport, FormatError> {
    // Metadata-only for PyTorch (no storage decompression/gathers) and
    // header/mmap-only for SafeTensors.
    let (weight_format, detected_is_dir, model) = open_hf_weights_metadata(entry)?;
    let is_dir = is_dir || detected_is_dir;
    let base = match weight_format {
        ModelFormat::SafeTensors => "safetensors",
        ModelFormat::TorchBin => "torch_bin",
        other => other.as_str(),
    };
    let container = if is_dir && model.index_path().is_some() {
        format!("{base}-sharded")
    } else {
        base.to_string()
    };
    let format = if is_dir { "hf-dir" } else { base };
    let dir = model.dir().to_path_buf();

    let mut total_params = 0u64;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    for (_, info) in model.tensors() {
        total_params = total_params.saturating_add(info.numel);
        *dtypes.entry(info.dtype.name().to_string()).or_insert(0) += 1;
    }

    let shards: Vec<ShardInfo> = model
        .shards()
        .into_iter()
        .map(|s| {
            let file = if is_dir {
                s.path
                    .strip_prefix(&dir)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| file_name_of(s.path))
            } else {
                file_name_of(s.path)
            };
            ShardInfo {
                file,
                bytes: s.file_len,
                tensor_bytes: s.tensor_bytes,
                tensors: s.tensors,
            }
        })
        .collect();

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

    let analysis = analyze_hf(model.as_ref());
    let materialize_default = crate::memory::default_materialize_bytes(false);
    let mut warnings = Vec::new();
    let (loadable, hint) = match analysis {
        Ok(analysis) => {
            architecture = Some(analysis.config.arch.clone());
            name = Some(analysis.config.name.clone());
            // `analysis.warnings` already includes container warnings once.
            warnings = analysis.warnings;
            if analysis.materialized_bytes > materialize_default {
                warnings.push(format!(
                    "requires materializing {} bytes, above the RAM-aware default {} byte budget",
                    analysis.materialized_bytes, materialize_default
                ));
                (
                    false,
                    Some(format!(
                        "raise --max-materialize-mib to at least {} MiB for direct loading (materialization {} bytes), or run `loki convert <src> -o model.gguf`",
                        analysis.materialized_bytes.div_ceil(1024 * 1024),
                        analysis.materialized_bytes
                    )),
                )
            } else {
                (true, None)
            }
        }
        Err(err) => {
            warnings.extend(model.warnings().iter().cloned());
            let hint = error_hint(&err);
            warnings.push(format!("not loadable: {err}"));
            if let Some(value) = &config_json {
                if let Some(canonical) = crate::hf::config::arch_of_config_json(value) {
                    architecture = Some(canonical);
                }
            }
            if let Some(peek) = &peek {
                if architecture.is_none() {
                    architecture = peek.model_type.clone();
                }
                if let Some(class) = &peek.architecture {
                    warnings.push(format!("model class {class}"));
                }
            }
            (false, Some(hint))
        }
    };

    let resources = sidecar_resources(&dir);
    let tensor_count = model.tensor_count();
    let total_tensor_bytes = model
        .shards()
        .iter()
        .map(|s| s.tensor_bytes)
        .fold(0u64, u64::saturating_add);

    Ok(ModelReport {
        format: format.to_string(),
        container,
        path: path.display().to_string(),
        architecture,
        name,
        tensor_count,
        total_params,
        total_tensor_bytes,
        dtypes,
        shards,
        resources,
        loadable,
        hint,
        warnings,
        vision: None,
    })
}

fn inspect_ggml(entry: &Path, path: &Path) -> Result<ModelReport, FormatError> {
    let header = GgmlHeader::parse(entry)?;
    let mut total_params = 0u64;
    let mut total_tensor_bytes = 0u64;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    for t in &header.tensors {
        total_params = total_params.saturating_add(t.numel);
        total_tensor_bytes = total_tensor_bytes.saturating_add(t.byte_len);
        *dtypes.entry(t.ty.name().to_string()).or_insert(0) += 1;
    }
    let mut warnings = vec![
        format!("legacy GGML container: {}", header.format_label()),
        format!(
            "hyperparameters: n_vocab={}, n_embd={}, n_mult={}, n_head={}, n_layer={}, n_rot={}, n_ff={}, ftype={} ({})",
            header.n_vocab,
            header.n_embd,
            header.n_mult,
            header.n_head,
            header.n_layer,
            header.n_rot,
            header.n_ff,
            header.ftype,
            header.ftype_name
        ),
        format!(
            "vocabulary: {} entries{}",
            header.n_vocab,
            if header.vocab_has_scores {
                " with scores"
            } else {
                " without scores"
            }
        ),
        "inspect-only: legacy GGML tensors are not loaded".to_string(),
    ];
    let hint = header.hint();
    warnings.shrink_to_fit();
    Ok(ModelReport {
        format: "ggml_legacy".to_string(),
        container: format!("{}-v{}", header.format.name(), header.version),
        path: path.display().to_string(),
        architecture: Some("llama".to_string()),
        name: None,
        tensor_count: header.tensors.len(),
        total_params,
        total_tensor_bytes,
        dtypes,
        shards: vec![ShardInfo {
            file: file_name_of(path),
            bytes: header.file_len,
            tensor_bytes: total_tensor_bytes,
            tensors: header.tensors.len(),
        }],
        resources: Vec::new(),
        loadable: false,
        hint: Some(hint),
        warnings,
        vision: None,
    })
}

fn inspect_onnx(entry: &Path, path: &Path) -> Result<ModelReport, FormatError> {
    let summary = OnnxSummary::parse(entry)?;
    let mut total_params = 0u64;
    let mut total_tensor_bytes = 0u64;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    let mut unknown_size_count = 0usize;
    for t in &summary.initializers {
        total_params = total_params.saturating_add(t.numel);
        total_tensor_bytes = total_tensor_bytes.saturating_add(t.byte_len);
        if t.unknown_size {
            unknown_size_count += 1;
        }
        *dtypes
            .entry(crate::onnx::dtype_name(t.data_type))
            .or_insert(0) += 1;
    }
    let mut warnings =
        vec!["inspect-only: ONNX graphs and initializer payloads are not loaded".to_string()];
    if unknown_size_count > 0 {
        warnings.push(format!(
            "{unknown_size_count} initializer(s) have variable-width (STRING), sub-byte or external storage; their byte sizes are excluded from total_tensor_bytes"
        ));
    }
    if let Some(v) = summary.ir_version {
        warnings.push(format!("ir_version: {v}"));
    }
    let mut producer = Vec::new();
    if let Some(p) = &summary.producer_name {
        producer.push(p.clone());
    }
    if let Some(v) = &summary.producer_version {
        producer.push(v.clone());
    }
    if !producer.is_empty() {
        warnings.push(format!("producer: {}", producer.join(" ")));
    }
    if let Some(d) = &summary.domain {
        if !d.is_empty() {
            warnings.push(format!("model domain: {d}"));
        }
    }
    if let Some(v) = summary.model_version {
        warnings.push(format!("model_version: {v}"));
    }
    if !summary.opsets.is_empty() {
        let ops: Vec<String> = summary
            .opsets
            .iter()
            .map(|(d, v)| {
                if d.is_empty() {
                    format!("ai.onnx v{v}")
                } else {
                    format!("{d} v{v}")
                }
            })
            .collect();
        warnings.push(format!("opset imports: {}", ops.join(", ")));
    }
    if let Some(g) = &summary.graph_name {
        if !g.is_empty() {
            warnings.push(format!("graph name: {g}"));
        }
    }
    warnings.push(format!("graph nodes: {}", summary.node_count));
    const MAX_IO_LISTED: usize = 32;
    let describe_io = |label: &str, items: &[crate::onnx::OnnxValueInfo]| -> String {
        let shown: Vec<String> = items
            .iter()
            .take(MAX_IO_LISTED)
            .map(|v| v.describe())
            .collect();
        let more = items.len().saturating_sub(shown.len());
        if more > 0 {
            format!(
                "{label} ({}): {} ... and {more} more",
                items.len(),
                shown.join(", ")
            )
        } else {
            format!("{label} ({}): {}", items.len(), shown.join(", "))
        }
    };
    warnings.push(describe_io("inputs", &summary.inputs));
    warnings.push(describe_io("outputs", &summary.outputs));
    if summary.sparse_initializer_count > 0 {
        warnings.push(format!(
            "sparse initializers: {}",
            summary.sparse_initializer_count
        ));
    }
    Ok(ModelReport {
        format: "onnx".to_string(),
        container: "onnx".to_string(),
        path: path.display().to_string(),
        architecture: None,
        name: summary.graph_name.clone().filter(|s| !s.is_empty()),
        tensor_count: summary.initializers.len(),
        total_params,
        total_tensor_bytes,
        dtypes,
        shards: vec![ShardInfo {
            file: file_name_of(path),
            bytes: summary.file_len,
            tensor_bytes: total_tensor_bytes,
            tensors: summary.initializers.len(),
        }],
        resources: Vec::new(),
        loadable: false,
        hint: Some(summary.hint()),
        warnings,
        vision: None,
    })
}

fn inspect_legacy_v3(entry: &Path, path: &Path) -> Result<ModelReport, FormatError> {
    let file = LegacyV3File::open(entry)?;
    let mut total_params = 0u64;
    let mut total_tensor_bytes = 0u64;
    let mut tensor_count = 0usize;
    let mut resource_count = 0usize;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    for obj in file.objects() {
        match obj {
            Object::Tensor(t) => {
                tensor_count += 1;
                total_params = total_params.saturating_add(t.numel);
                total_tensor_bytes = total_tensor_bytes.saturating_add(t.bytes);
                *dtypes.entry(t.ty.name().to_string()).or_insert(0) += 1;
            }
            Object::Resource(_) => resource_count += 1,
        }
    }
    let architecture = legacy_v3_map::architecture_label(&file);
    let name = file.name().map(str::to_string);
    let resources: Vec<String> = file
        .referenced_resources()
        .into_iter()
        .map(str::to_string)
        .collect();

    let mut warnings: Vec<String> = Vec::new();
    let mut comp_desc: Vec<String> = Vec::new();
    for (cname, comp) in file.components() {
        let arch = comp
            .architecture
            .as_deref()
            .or(comp.model_type.as_deref())
            .unwrap_or("(no architecture)");
        comp_desc.push(format!("{cname} ({arch})"));
    }
    warnings.push(format!(
        "components: {}",
        if comp_desc.is_empty() {
            "(none)".to_string()
        } else {
            comp_desc.join(", ")
        }
    ));
    warnings.push(format!(
        "objects: {tensor_count} tensors + {resource_count} resources; bindings: {} ({} with element parts); uses: {}",
        file.bindings().len(),
        file.bindings_with_parts(),
        file.uses_count()
    ));
    warnings.push(format!(
        "container: legacy v3 header, metadata JSON {} bytes, payload starts at byte {} (4 KiB aligned), digest {} (recorded, not verified)",
        file.json_len(),
        file.payload_start(),
        file.digest_hex()
    ));
    match file.self_contained_issue() {
        None => warnings.push(format!(
            "files: 1 inline payload ({} bytes)",
            file.payload_len()
        )),
        Some(issue) => warnings.push(format!("files: {issue}")),
    }

    let class = legacy_v3_map::classify(&file);
    let mut loadable = false;
    let mut hint: Option<String> = None;
    let companion = if file.component("engram").is_some()
        && !file.bindings().keys().any(|k| k.starts_with("engram/"))
    {
        // Main text container declaring an external table: discover and
        // validate a matching sibling companion.
        let dir = entry.parent().unwrap_or_else(|| Path::new("."));
        let found = crate::engram_companion::find_companion_engram(dir, entry, &file, None);
        match found {
            Ok(Some(info)) => {
                warnings.push(format!(
                    "engram component declares an external table; companion component-only container found nearby: {}",
                    info.path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| info.path.display().to_string())
                ));
                Some(info)
            }
            Ok(None) => {
                warnings.push(
                    "engram component declares an external table (stored in a separate component-only container)"
                        .to_string(),
                );
                None
            }
            Err(err) => {
                warnings.push(format!("engram companion validation failed: {err}"));
                None
            }
        }
    } else if matches!(&class, LegacyArchitecture::DeepseekV41Engram) {
        // Standalone component-only Engram container: validate the table
        // binding/shape/type/bytes and hot profile directly so inspect reports
        // real validation (still inspect-only, loadable: false).
        let expected = crate::engram_companion::EngramExpectation::default();
        match crate::engram_companion::validate_engram_container(entry, &file, &expected) {
            Ok(info) => {
                warnings.push(format!(
                    "engram companion container validated: {} rows x {}, {} bytes, format {}",
                    info.rows, info.row_width, info.table_bytes, info.table_format
                ));
                Some(info)
            }
            Err(err) => {
                warnings.push(format!("engram companion validation failed: {err}"));
                None
            }
        }
    } else {
        None
    };
    match &class {
        LegacyArchitecture::Qwen4exp => match legacy_v3_map::build_qwen4_plan(&file) {
            Ok((_metadata, plan)) => {
                let needed = plan.materialize_bytes;
                let total_bindings = file.bindings().len();
                let ignored_bindings = file
                    .bindings()
                    .keys()
                    .filter(|k| k.starts_with("vision/") || k.starts_with("proposal/"))
                    .count();
                let consumed_bindings = total_bindings.saturating_sub(ignored_bindings);
                warnings.push(format!(
                    "qwen4exp adapter: consumed {consumed_bindings} container bindings ({ignored_bindings} vision/proposal bindings ignored) -> {} GGUF tensors; direct loading materializes {} bytes ({:.2} GiB) and keeps the remaining tensors zero-copy",
                    plan.tensors.len(),
                    needed,
                    legacy_v3_map::gib(needed)
                ));
                warnings.extend(plan.warnings.iter().cloned());
                if needed > crate::memory::default_materialize_bytes(false) {
                    hint = Some(format!(
                        "raise --max-materialize-mib to at least {} MiB for direct loading (materialization {needed} bytes), or run `loki convert <src> -o model.gguf`",
                        needed.div_ceil(1024 * 1024)
                    ));
                } else {
                    loadable = true;
                }
            }
            Err(err) => {
                let h = error_hint(&err);
                warnings.push(format!("not loadable: {err}"));
                hint = Some(h);
            }
        },
        LegacyArchitecture::DeepseekV41 => {
            let table = companion.as_ref();
            match crate::legacy_v3_deepseek::build_deepseek_v41_plan(&file, table, table.is_some())
            {
                Ok(analysis) => {
                    let plan = &analysis.plan;
                    warnings.push(format!(
                        "deepseek_v41 adapter: consumed {} container bindings ({} vision bindings apart) -> {} GGUF tensors; direct loading materializes 0 bytes (0.00 GiB) and keeps every tensor zero-copy",
                        analysis.bindings_consumed,
                        analysis.vision_bindings,
                        plan.tensors.len()
                    ));
                    if let Some(info) = table {
                        warnings.push(format!(
                            "deepseek_v41 requirements: Engram companion attached ({} rows x {}, {} bytes, {}){}; DSpark ({} tensors mapped, inert) is not executed",
                            info.rows,
                            info.row_width,
                            info.table_bytes,
                            info.table_format,
                            info.hot_profile
                                .as_ref()
                                .map(|hp| format!(
                                    ", hot_profile {} rows / {} corpus tokens",
                                    hp.count, hp.corpus_tokens
                                ))
                                .unwrap_or_default(),
                            analysis.dspark_tensors
                        ));
                    } else {
                        warnings.push(format!(
                            "deepseek_v41 requirements: Engram companion table NOT attached; the text model needs the sibling Engram container (or --engram-table / LOKI_DEEPSEEK_V41_ENGRAM); degraded --no-engram runs are possible; DSpark ({} tensors mapped, inert) is not executed",
                            analysis.dspark_tensors
                        ));
                    }
                    for w in &plan.warnings {
                        // Companion discovery and adapter summaries above already
                        // report the table; keep the remaining plan notes.
                        warnings.push(w.clone());
                    }
                    if table.is_some() {
                        loadable = true;
                    } else {
                        hint = Some(
                            "DeepSeek-V4.1-Flash requires its Engram companion table container: place the matching Engram .ninfer next to the text container, pass --engram-table <path>, or set LOKI_DEEPSEEK_V41_ENGRAM"
                                .to_string(),
                        );
                    }
                }
                Err(err) => {
                    let h = error_hint(&err);
                    warnings.push(format!("not loadable: {err}"));
                    hint = Some(h);
                }
            }
        }
        LegacyArchitecture::DeepseekV41Engram => {
            let engram_cfg = file.component("engram").and_then(|c| c.config.as_ref());
            let desc = engram_cfg
                .and_then(|c| {
                    let rows = c.get("rows")?.as_u64()?;
                    let width = c.get("row_width")?.as_u64()?;
                    let format = c.get("format").and_then(|f| f.as_str()).unwrap_or("?");
                    Some(format!("{rows} rows x {width}, format {format}"))
                })
                .unwrap_or_else(|| "table config unavailable".to_string());
            warnings.push(format!(
                "DeepSeek-V4.1 Engram companion table container: {desc}; load the text container with this companion (auto-discovered as a sibling or passed via --engram-table)"
            ));
            if let Some(info) = &companion {
                warnings.push(format!(
                    "engram table validated: {} bytes at offset {}, hot_profile {} rows ({} corpus tokens)",
                    info.table_bytes,
                    info.table_abs_offset,
                    info.hot_profile.as_ref().map(|hp| hp.count).unwrap_or(0),
                    info.hot_profile
                        .as_ref()
                        .map(|hp| hp.corpus_tokens)
                        .unwrap_or(0)
                ));
            }
            hint = Some(
                "auxiliary component-only Engram table container: load the DeepSeek-V4.1 text container directly (this companion is discovered next to it or passed via --engram-table)"
                    .to_string(),
            );
        }
        LegacyArchitecture::UnsupportedText { model_type } => {
            warnings.push(format!(
                "text architecture '{model_type}' is inspect-only: no direct-loading architecture adapter exists in this build"
            ));
            hint = Some(format!(
                "legacy v3 architecture '{model_type}' is inspect-only (architecture adapter pending); Qwen4-35B-A3B and DeepSeek-V4.1-Flash containers load directly"
            ));
        }
        LegacyArchitecture::NoTextComponent { components } => {
            warnings.push(format!(
                "container has no text model component (components: {})",
                components.join(", ")
            ));
            hint = Some(format!(
                "auxiliary component-only container ({}) is inspect-only; Qwen4-35B-A3B and DeepSeek-V4.1-Flash containers load directly",
                components.join(", ")
            ));
        }
    }
    Ok(ModelReport {
        format: "legacy_v3".to_string(),
        container: "legacy_v3".to_string(),
        path: path.display().to_string(),
        architecture,
        name,
        tensor_count,
        total_params,
        total_tensor_bytes,
        dtypes,
        shards: vec![ShardInfo {
            file: file_name_of(path),
            bytes: file.file_len(),
            tensor_bytes: total_tensor_bytes,
            tensors: tensor_count,
        }],
        resources,
        loadable,
        hint,
        warnings,
        vision: None,
    })
}

/// Non-loadable containers recognized by extension or magic; `inspect`
/// reports only their kind and file size.
fn inspect_known_nonloadable(path: &Path) -> Result<Option<ModelReport>, FormatError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let mut kind: Option<&str> = match ext.as_str() {
        "tflite" => Some("tflite"),
        "pb" => Some("tensorflow-pb"),
        "h5" | "hdf5" => Some("hdf5"),
        "npz" => Some("numpy-npz"),
        "msgpack" => Some("msgpack"),
        "paddle" | "pdparams" | "pdmodel" => Some("paddle"),
        _ => None,
    };
    if kind.is_none() {
        let mut head = [0u8; 8];
        let n = File::open(path)
            .and_then(|mut f| f.read(&mut head))
            .map_err(|e| crate::error::io_at(path, e))?;
        if n >= 8 && &head[..8] == b"\x89HDF\r\n\x1a\n" {
            kind = Some("hdf5");
        } else if n >= 8 && &head[4..8] == b"TFL3" {
            kind = Some("tflite");
        }
    }
    let Some(kind) = kind else {
        return Ok(None);
    };
    let bytes = std::fs::metadata(path)
        .map_err(|e| crate::error::io_at(path, e))?
        .len();
    Ok(Some(ModelReport {
        format: kind.to_string(),
        container: format!("{kind}-uninspected"),
        path: path.display().to_string(),
        architecture: None,
        name: None,
        tensor_count: 0,
        total_params: 0,
        total_tensor_bytes: 0,
        dtypes: BTreeMap::new(),
        shards: vec![ShardInfo {
            file: file_name_of(path),
            bytes,
            tensor_bytes: 0,
            tensors: 0,
        }],
        resources: Vec::new(),
        loadable: false,
        hint: Some(format!(
            "unrecognized non-loadable model container ({kind}); only file metadata is reported — convert to GGUF or a supported Hugging Face checkpoint"
        )),
        warnings: vec![format!(
            "unsupported container kind '{kind}': no parser is available (inspect-only metadata)"
        )],
        vision: None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use loki_gguf::{GgmlType, GgufBuilder, Value};

    #[test]
    fn a_file_with_only_draft_layers_is_no_model() {
        let with_layer = |layer: usize| {
            let mut builder = GgufBuilder::new();
            builder.add_metadata("general.architecture", Value::String("llama".into()));
            let added = builder.add_f32_tensor(
                format!("blk.{layer}.attn_norm.weight"),
                &[1],
                GgmlType::F32,
                &[1.0],
            );
            added.unwrap();
            GgufFile::from_bytes(builder.build().unwrap()).unwrap()
        };
        assert!(draft_only(&with_layer(40)).is_some());
        assert!(draft_only(&with_layer(0)).is_none());
    }
}
