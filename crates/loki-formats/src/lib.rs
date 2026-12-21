//! Multi-format model support for Loki.
//!
//! This crate detects model container formats, inspects them without loading
//! weights, synthesizes read-only virtual GGUF views for Hugging Face
//! SafeTensors and PyTorch `.bin` checkpoints (single file, indexed shards, or
//! a full model directory with `config.json` and tokenizer files) and for
//! canonical Qwen4-35B-A3B legacy v3 containers (`.ninfer`), converts those
//! checkpoints into canonical GGUF files with streaming writes, and provides
//! inspect-only summaries for legacy v3 containers of other architectures,
//! legacy pre-GGUF GGML and ONNX files. The engine, tokenizer, GPU/MoE paths
//! and caches continue to consume `loki_gguf::GgufFile`.
//!
//! Supported for direct loading: GGUF (unchanged native path), SafeTensors and
//! PyTorch `.bin` / Hugging Face directories for `llama`, `mistral`, `qwen2`,
//! `qwen3`, `qwen3moe` and `mixtral`, and canonical Qwen4-35B-A3B legacy v3
//! containers for `qwen4exp`. Legacy GGML, ONNX and other legacy v3
//! architectures are inspect-only; see `docs/MODEL_FORMATS.md`.

pub mod convert;
pub mod detect;
pub mod error;
pub mod ggml_legacy;
pub mod hf;
pub mod inspect;
pub mod legacy_v3;
pub mod legacy_v3_map;
pub mod onnx;
pub mod pickle;
pub mod safetensors;
pub mod synthesize;
pub mod torch_bin;
pub mod torch_zip;
pub mod weights;

use std::path::Path;

use loki_gguf::GgufFile;

pub use convert::{convert_to_gguf, ConvertFallback, ConvertOptions, ConvertQuant, ConvertReport};
pub use detect::{detect_format, Detection, ModelFormat};
pub use error::FormatError;
pub use inspect::{inspect, inspect_model, ModelReport, ModelSummary, ShardInfo};
pub use legacy_v3::LegacyV3File;
pub use safetensors::{SafeDType, SafeTensorsFile, SafeTensorsModel};
pub use torch_bin::{TorchBinModel, TorchBinTensor, TorchShardFile};
pub use weights::{HfWeights, WeightShardRef};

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
    /// Label used by `ModelInfo.format`: `"gguf"`, `"safetensors"`,
    /// `"torch_bin"`, `"legacy_v3"` or `"hf-dir"`.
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

/// Open a GGUF, SafeTensors or PyTorch `.bin` file, or a Hugging Face model
/// directory (which may contain either weight format).
///
/// GGUF inputs always go through [`GgufFile::open`] so existing parsing,
/// validation and error behavior are unchanged. Legacy GGML and ONNX inputs are
/// validated and rejected as `NotLoadable` (inspect-only).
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
        ModelFormat::SafeTensors | ModelFormat::TorchBin => {
            synthesize::open_hf_model(&detection.entry, detection.is_dir, opts)
        }
        ModelFormat::GgmlLegacy => Err(ggml_legacy::GgmlHeader::parse(&detection.entry)?
            .not_loadable_error()),
        ModelFormat::Onnx => Err(onnx::OnnxSummary::parse(&detection.entry)?
            .not_loadable_error()),
        ModelFormat::LegacyV3 => legacy_v3_map::open_legacy_v3(&detection.entry, opts),
        ModelFormat::Unknown => Err(FormatError::UnsupportedFormat {
            detail: format!(
                "{} does not look like a recognized model file",
                path.display()
            ),
            hint: Some(
                "this build loads GGUF, SafeTensors and PyTorch .bin checkpoints directly; legacy GGML and ONNX are inspect-only"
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
        if loki_gguf::dir_has_split_shards(path) {
            return GgufFile::open(path)
                .ok()
                .and_then(|g| g.architecture().map(str::to_string));
        }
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
    let mut magic = [0u8; 8];
    let read_len = {
        use std::io::Read;
        let mut read = 0usize;
        while read < magic.len() {
            match file.read(&mut magic[read..]) {
                Ok(0) => break,
                Ok(n) => read += n,
                Err(_) => return None,
            }
        }
        read
    };
    if read_len >= 4 && &magic[..4] == b"GGUF" {
        return GgufFile::open(path)
            .ok()
            .and_then(|g| g.architecture().map(str::to_string));
    }
    let is_ninfer_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ninfer"));
    if (read_len >= 8 && &magic == legacy_v3::MAGIC) || is_ninfer_ext {
        let parsed = LegacyV3File::open(path).ok()?;
        return match legacy_v3_map::classify(&parsed) {
            legacy_v3_map::LegacyArchitecture::Qwen4exp => Some("qwen4exp".to_string()),
            _ => None,
        };
    }
    let dir = path.parent()?;
    let value = hf::config::read_config_lenient(dir)?;
    hf::config::arch_of_config_json(&value)
}
