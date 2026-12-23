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
//! `qwen3`, `qwen3moe` and `mixtral`; canonical Qwen4-35B-A3B legacy v3
//! containers for `qwen4exp`; and canonical DeepSeek-V4.1-Flash legacy v3
//! containers (main text + external Engram table companion) for
//! `deepseek_v41`. Legacy GGML, ONNX and other legacy v3 architectures are
//! inspect-only; see `docs/MODEL_FORMATS.md`.

pub mod convert;
pub mod detect;
pub mod engram_companion;
pub mod error;
pub mod ggml_legacy;
pub mod hf;
pub mod inspect;
pub mod legacy_v3;
pub mod legacy_v3_deepseek;
pub mod legacy_v3_map;
pub mod onnx;
pub mod pickle;
pub mod safetensors;
pub mod synthesize;
pub mod torch_bin;
pub mod torch_zip;
pub mod vision;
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
pub use vision::{
    decode_data_url, decode_image, preprocess_minimax, resize_bicubic, MmprojConfig,
    MmprojTensorLayout, PreparedImage, RgbImage, VisionError, VisionProjector, VisionSummary,
};
pub use weights::{HfWeights, WeightShardRef};

/// Default materialization budget (16 GiB) for gathers such as MoE expert
/// stacking when the source tensors are not adjacent in a shard. This is the
/// hard upper bound used by [`default_max_materialize_bytes`].
pub const DEFAULT_MAX_MATERIALIZE_BYTES: u64 = 16 << 30;

/// RAM-aware default materialization budget: the smaller of
/// [`DEFAULT_MAX_MATERIALIZE_BYTES`] (16 GiB) and one quarter of physical RAM,
/// floored at 512 MiB. On a 12 GiB workstation this is ~3 GiB, keeping direct
/// Hugging Face loading (gathers, row reorders, norm casts) from evicting the
/// OS or tripping the OOM killer; `loki convert` streams transforms without
/// charging this budget (only container materialization is charged). Callers
/// can always override it explicitly with `--max-materialize-mib`.
pub fn default_max_materialize_bytes() -> u64 {
    const FLOOR: u64 = 512 << 20;
    physical_ram_bytes()
        .map(|ram| (ram / 4).clamp(FLOOR, DEFAULT_MAX_MATERIALIZE_BYTES))
        .unwrap_or(DEFAULT_MAX_MATERIALIZE_BYTES)
}

#[cfg(windows)]
fn physical_ram_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    // SAFETY: `MemoryStatusEx` is a plain C struct whose size is passed in
    // `dw_length`; the pointer is valid for the call and the API writes only
    // within that struct.
    unsafe {
        let mut status: MemoryStatusEx = std::mem::zeroed();
        status.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut status) != 0 && status.ull_total_phys > 0 {
            Some(status.ull_total_phys)
        } else {
            None
        }
    }
}

#[cfg(target_os = "linux")]
fn physical_ram_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kib.checked_mul(1024).filter(|&v| v > 0);
        }
    }
    None
}

#[cfg(not(any(windows, target_os = "linux")))]
fn physical_ram_bytes() -> Option<u64> {
    None
}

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
    /// Validated Engram companion resolved while opening a DeepSeek-V4.1 text
    /// container (never re-opened or re-validated by the engine).
    pub engram_companion: Option<crate::engram_companion::EngramCompanionInfo>,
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
    open_model_with_engram_opt(path, opts, None, true)
}

/// Open a model like [`open_model_with`], optionally attaching a DeepSeek-V4.1
/// Engram companion table container. When `engram_table` is `None` the
/// companion is auto-discovered next to the text container by its Engram
/// component config (deterministic sorted file-name match).
pub fn open_model_with_engram(
    path: &Path,
    opts: &OpenOptions,
    engram_table: Option<&Path>,
) -> Result<OpenedModel, FormatError> {
    open_model_with_engram_opt(path, opts, engram_table, true)
}

/// Like [`open_model_with_engram`], with an explicit `require_engram` switch.
/// `require_engram == false` allows a degraded DeepSeek-V4.1 load without a
/// companion table (Engram contributions are skipped with a warning).
pub fn open_model_with_engram_opt(
    path: &Path,
    opts: &OpenOptions,
    engram_table: Option<&Path>,
    require_engram: bool,
) -> Result<OpenedModel, FormatError> {
    // Explicit `.gguf` paths go straight to the native GGUF reader so missing,
    // unreadable and malformed GGUF files keep their existing `GgufError`
    // variants (instead of surfacing a format-layer I/O error from detection).
    let is_gguf_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf_ext {
        if let Some(table) = engram_table {
            return Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "--engram-table {} was given, but {} is a GGUF file (Engram companions apply only to DeepSeek-V4.1 legacy v3 containers)",
                    table.display(),
                    path.display()
                ),
                hint: None,
            });
        }
        let gguf = GgufFile::open(path)?;
        let source_bytes = gguf.file_len();
        return Ok(OpenedModel {
            gguf,
            format: ModelFormat::Gguf,
            is_dir: false,
            source_bytes,
            materialized_bytes: 0,
            warnings: Vec::new(),
            engram_companion: None,
        });
    }
    let detection = detect_format(path)?;
    match detection.format {
        ModelFormat::Gguf => {
            if let Some(table) = engram_table {
                return Err(FormatError::UnsupportedFormat {
                    detail: format!(
                        "--engram-table {} was given, but {} is a GGUF file (Engram companions apply only to DeepSeek-V4.1 legacy v3 containers)",
                        table.display(),
                        path.display()
                    ),
                    hint: None,
                });
            }
            let gguf = GgufFile::open(&detection.entry)?;
            let source_bytes = gguf.file_len();
            Ok(OpenedModel {
                gguf,
                format: ModelFormat::Gguf,
                is_dir: false,
                source_bytes,
                materialized_bytes: 0,
                warnings: Vec::new(),
                engram_companion: None,
            })
        }
        ModelFormat::SafeTensors | ModelFormat::TorchBin => {
            if let Some(table) = engram_table {
                return Err(FormatError::UnsupportedFormat {
                    detail: format!(
                        "--engram-table {} was given, but {} is a Hugging Face checkpoint (Engram companions apply only to DeepSeek-V4.1 legacy v3 containers)",
                        table.display(),
                        path.display()
                    ),
                    hint: None,
                });
            }
            synthesize::open_hf_model(&detection.entry, detection.is_dir, opts)
        }
        ModelFormat::GgmlLegacy => Err(ggml_legacy::GgmlHeader::parse(&detection.entry)?
            .not_loadable_error()),
        ModelFormat::Onnx => Err(onnx::OnnxSummary::parse(&detection.entry)?
            .not_loadable_error()),
        ModelFormat::LegacyV3 => legacy_v3_map::open_legacy_v3_with_engram(
            &detection.entry,
            opts,
            engram_table,
            require_engram,
        ),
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
            legacy_v3_map::LegacyArchitecture::DeepseekV41 => Some("deepseek_v41".to_string()),
            legacy_v3_map::LegacyArchitecture::DeepseekV41Engram => {
                Some("deepseek_v41_engram".to_string())
            }
            _ => None,
        };
    }
    let dir = path.parent()?;
    let value = hf::config::read_config_lenient(dir)?;
    hf::config::arch_of_config_json(&value)
}
