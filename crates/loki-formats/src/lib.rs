//! Multi-format model support for Loki.
//!
//! This crate detects model container formats, inspects them without loading
//! weights, and synthesizes read-only virtual GGUF views for Hugging Face
//! SafeTensors checkpoints (single file, indexed shards, or a full model
//! directory with `config.json` and tokenizer files). The engine, tokenizer,
//! GPU/MoE paths and caches continue to consume `loki_gguf::GgufFile`.
//!
//! Supported for direct loading in this build: GGUF (unchanged native path)
//! and SafeTensors / Hugging Face directories for `llama`, `mistral`, `qwen2`,
//! `qwen3`, `qwen3moe` and `mixtral`. Other formats (PyTorch `.bin`, legacy v3
//! containers, old GGML, ONNX) are recognized by detection and planned for
//! later phases; see `docs/MODEL_FORMATS.md`.

pub mod detect;
pub mod error;
pub mod hf;
pub mod inspect;
pub mod safetensors;
pub mod synthesize;

use std::path::Path;

use loki_gguf::GgufFile;

pub use detect::{detect_format, Detection, ModelFormat};
pub use error::FormatError;
pub use inspect::{inspect, inspect_model, ModelReport, ModelSummary, ShardInfo};
pub use safetensors::{SafeDType, SafeTensorsFile, SafeTensorsModel};

/// Default materialization budget (16 GiB) for gathers such as MoE expert
/// stacking when the source tensors are not adjacent in a shard.
pub const DEFAULT_MAX_MATERIALIZE_BYTES: u64 = 16 << 30;

#[derive(Debug, Clone, Copy)]
pub struct OpenOptions {
    pub max_materialize_bytes: u64,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            max_materialize_bytes: DEFAULT_MAX_MATERIALIZE_BYTES,
        }
    }
}

/// A loaded model as a `GgufFile` (native contiguous GGUF or synthesized
/// read-only virtual view) plus source metadata.
#[derive(Debug)]
pub struct OpenedModel {
    pub gguf: GgufFile,
    pub format: ModelFormat,
    /// True when the source path was a Hugging Face model directory.
    pub is_dir: bool,
    /// Source size used for slot-cache fingerprints (for GGUF this equals the
    /// file length on disk, unchanged from the native path).
    pub source_bytes: u64,
    /// Bytes copied into owned buffers during synthesis (0 for GGUF and for
    /// zero-copy SafeTensors checkpoints).
    pub materialized_bytes: u64,
    pub warnings: Vec<String>,
}

impl OpenedModel {
    /// Label used by `ModelInfo.format`: `"gguf"`, `"safetensors"` or
    /// `"hf-dir"`.
    pub fn format_label(&self) -> &'static str {
        if self.is_dir {
            "hf-dir"
        } else {
            self.format.as_str()
        }
    }
}

/// Open a model with the default materialization budget.
pub fn open_model(path: &Path) -> Result<OpenedModel, FormatError> {
    open_model_with(path, &OpenOptions::default())
}

/// Open a GGUF, SafeTensors file, or Hugging Face model directory.
///
/// GGUF inputs always go through [`GgufFile::open`] so existing parsing,
/// validation and error behavior are unchanged.
pub fn open_model_with(path: &Path, opts: &OpenOptions) -> Result<OpenedModel, FormatError> {
    // Explicit `.gguf` paths go straight to the native GGUF reader so missing,
    // unreadable and malformed GGUF files keep their existing `GgufError`
    // variants (instead of surfacing a format-layer I/O error from detection).
    let is_gguf_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf_ext {
        let gguf = GgufFile::open(path)?;
        let source_bytes = gguf.file_len();
        return Ok(OpenedModel {
            gguf,
            format: ModelFormat::Gguf,
            is_dir: false,
            source_bytes,
            materialized_bytes: 0,
            warnings: Vec::new(),
        });
    }
    let detection = detect_format(path)?;
    match detection.format {
        ModelFormat::Gguf => {
            let gguf = GgufFile::open(&detection.entry)?;
            let source_bytes = gguf.file_len();
            Ok(OpenedModel {
                gguf,
                format: ModelFormat::Gguf,
                is_dir: false,
                source_bytes,
                materialized_bytes: 0,
                warnings: Vec::new(),
            })
        }
        ModelFormat::SafeTensors => {
            synthesize::open_hf_model(&detection.entry, detection.is_dir, opts)
        }
        other => Err(FormatError::UnsupportedFormat {
            detail: format!(
                "direct loading for format '{}' is planned for a future release",
                other.as_str()
            ),
            hint: Some(
                "this build loads GGUF and SafeTensors / Hugging Face model directories directly"
                    .into(),
            ),
        }),
    }
}

/// Header-only architecture hint used by CLI guards (e.g. explicit GPU-layer
/// rejection for `qwen4exp`). Returns `None` for unknown/unsupported files.
pub fn architecture_of(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.is_dir() {
        let value = hf::config::read_config_lenient(path)?;
        return hf::config::arch_of_config_json(&value);
    }
    let is_gguf_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf_ext {
        return GgufFile::open(path)
            .ok()
            .and_then(|g| g.architecture().map(str::to_string));
    }
    let mut file = std::fs::File::open(path).ok()?;
    let mut magic = [0u8; 4];
    {
        use std::io::Read;
        file.read_exact(&mut magic).ok()?;
    }
    if &magic == b"GGUF" {
        return GgufFile::open(path)
            .ok()
            .and_then(|g| g.architecture().map(str::to_string));
    }
    let dir = path.parent()?;
    let value = hf::config::read_config_lenient(dir)?;
    hf::config::arch_of_config_json(&value)
}
