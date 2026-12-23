//! Streaming GGUF conversion (`loki convert`).
//!
//! Converts SafeTensors or PyTorch `.bin` checkpoints (single file, sharded or
//! Hugging Face directory) into a canonical GGUF v3 file using the same
//! synthesis plan as direct loading. Output is written through
//! [`GgufStreamBuilder`] to `<output>.partial` in the destination directory,
//! synced, and renamed into place; memory use is bounded per tensor chunk
//! (copy targets stream source ranges directly, cast/quant targets convert
//! in row batches with rayon).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use loki_gguf::quant_convert::encode_f32;
use loki_gguf::{
    dequantize_row, tensor_byte_len, Backing, GgmlType, GgufFile, GgufStreamBuilder, QuantRecipe,
    QuantTarget, Value,
};
use rayon::prelude::*;

use crate::detect::{detect_format, ModelFormat};
use crate::error::{io_at, FormatError};
use crate::hf::tensors::{ByteRange, PlannedData, PlannedTensor, TensorPlan};
use crate::synthesize::analyze_hf;
use crate::weights::open_hf_weights;

/// Target bytes per streamed tensor chunk (also the per-row source/target/scratch
/// limit for cast/quant row conversion).
pub const CONVERT_CHUNK_BYTES: usize = 8 << 20;
/// Maximum accepted source row, target row and f32 scratch bytes per row.
pub const MAX_CONVERT_ROW_BYTES: u64 = CONVERT_CHUNK_BYTES as u64;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
/// Per-tensor progress is printed to stderr by [`convert_to_gguf`].

/// Tensor encoding selected for `loki convert`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertQuant {
    /// Keep each synthesized tensor's source type and bytes unchanged.
    Copy,
    /// Convert every tensor to one GGML type or a built-in mixed recipe.
    Target(QuantTarget),
}

impl ConvertQuant {
    /// Parse `copy`, a single GGML type (`f16`, `bf16`, `f32`, `q8_0`,
    /// `q4_k`, ...), or a mixed recipe (`q4_k_m`, ...).
    pub fn parse(spec: &str) -> Result<Self, FormatError> {
        let trimmed = spec.trim();
        if trimmed.eq_ignore_ascii_case("copy") {
            return Ok(ConvertQuant::Copy);
        }
        if let Some(recipe) = QuantRecipe::parse(trimmed) {
            return Ok(ConvertQuant::Target(QuantTarget::Recipe(recipe)));
        }
        let normalized = trimmed.to_ascii_lowercase().replace('-', "_");
        let mut valid = vec!["copy".to_string()];
        for ty in all_ggml_types() {
            let name = ty.name().to_ascii_lowercase();
            if ty.is_supported() {
                valid.push(name.clone());
            }
            if name == normalized {
                if !ty.is_supported() {
                    return Err(FormatError::UnsupportedFormat {
                        detail: format!(
                            "quantization target '{}' ({}) is a removed legacy GGML type and cannot be produced",
                            spec,
                            ty.name()
                        ),
                        hint: Some(format!(
                            "valid targets: {}",
                            valid.join(", ")
                        )),
                    });
                }
                if encode_f32(&vec![0.0f32; ty.block_size()], ty).is_err() {
                    return Err(FormatError::UnsupportedFormat {
                        detail: format!(
                            "quantization target '{}' ({}) cannot be encoded by this build",
                            spec,
                            ty.name()
                        ),
                        hint: Some(format!("valid targets: {}", valid.join(", "))),
                    });
                }
                return Ok(ConvertQuant::Target(QuantTarget::Single(ty)));
            }
        }
        let recipes: Vec<&str> = QuantRecipe::ALL.iter().map(|r| r.name()).collect();
        Err(FormatError::UnsupportedFormat {
            detail: format!("unknown conversion target '{spec}'"),
            hint: Some(format!(
                "valid targets: {}; recipes: {} (case-insensitive; hyphens accepted in place of underscores)",
                valid.join(", "),
                recipes.join(", ")
            )),
        })
    }

    pub fn name(self) -> String {
        match self {
            ConvertQuant::Copy => "copy".to_string(),
            ConvertQuant::Target(t) => t.name().to_string(),
        }
    }
}

fn all_ggml_types() -> Vec<GgmlType> {
    let mut types = Vec::new();
    for id in 0u32..=42 {
        if let Ok(ty) = GgmlType::from_u32(id) {
            types.push(ty);
        }
    }
    if let Ok(ty) = GgmlType::from_u32(143) {
        types.push(ty);
    }
    types
}

/// Options for [`convert_to_gguf`].
#[derive(Debug, Clone, Copy)]
pub struct ConvertOptions {
    pub quant: ConvertQuant,
    /// Replace an existing output file atomically (a rename over the old target
    /// after the temporary output is completely written and synced; the old
    /// output is never deleted before the replacement is ready).
    pub force: bool,
    /// Budget for bytes that must be materialized while opening the source
    /// container (PyTorch deflated storage decompression and non-contiguous
    /// tensor gathers). Exceeding it fails with `MaterializationRequired`
    /// before the offending allocation. Streamed copy/cast/quant conversion of
    /// planned tensors is not charged to this budget.
    pub max_materialize_bytes: u64,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            quant: ConvertQuant::Copy,
            force: false,
            max_materialize_bytes: crate::memory::default_materialize_bytes(false),
        }
    }
}

/// One tensor whose requested quantization target could not be applied because
/// its row length is not divisible by the target block size. Quantized sources
/// keep their block-aligned source type (for example the Q8_0 PLE table under
/// `--quant q4_k_m`); unquantized sources fall back to F32.
#[derive(Debug, Clone)]
pub struct ConvertFallback {
    pub name: String,
    pub requested: String,
    pub actual: String,
    pub reason: String,
}

/// Summary of a completed [`convert_to_gguf`] run.
#[derive(Debug, Clone)]
pub struct ConvertReport {
    pub input: PathBuf,
    pub output: PathBuf,
    pub input_format: ModelFormat,
    pub quant: String,
    pub tensor_count: usize,
    pub copied_tensors: usize,
    pub converted_tensors: usize,
    pub fallback: Vec<ConvertFallback>,
    pub source_bytes: u64,
    pub output_bytes: u64,
    pub tensor_bytes: u64,
    /// Bytes materialized while opening the container (PyTorch deflated
    /// storage decompression plus non-contiguous tensor gathers); streamed
    /// copy/cast/quant conversion does not materialize whole tensors.
    pub materialized_bytes: u64,
    pub warnings: Vec<String>,
}

/// Create a unique partial file next to `output` with `create_new` so
/// concurrent conversions never share a temporary path.
fn create_partial_file(output: &Path) -> Result<(PathBuf, File), FormatError> {
    let Some(file_name) = output.file_name() else {
        return Err(FormatError::UnsupportedFormat {
            detail: format!("output path {} has no file name", output.display()),
            hint: Some("pass a file path such as model.gguf".into()),
        });
    };
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name = file_name.to_string_lossy();
    for _ in 0..64 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!("{file_name}.{pid}.{nanos}.{seq}.partial"));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_at(&path, e)),
        }
    }
    Err(FormatError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!(
            "could not allocate a unique temporary output next to {}",
            output.display()
        ),
    )))
}

/// Install a finished temporary file at `output`.
///
/// `force` uses an atomic rename/replace (`MoveFileExW(REPLACE_EXISTING)` on
/// Windows, `rename(2)` on Unix); the previous target is never deleted first.
/// Without `force` the file is installed with an atomic no-replace hard link
/// (`link(2)`/`CreateHardLinkW`) followed by unlinking the temporary name, so a
/// target created concurrently after the pre-check is never overwritten.
fn install_partial(partial: &Path, output: &Path, force: bool) -> Result<(), FormatError> {
    if force {
        return fs::rename(partial, output).map_err(|e| io_at(output, e));
    }
    match fs::hard_link(partial, output) {
        Ok(()) => {
            let _ = fs::remove_file(partial);
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(FormatError::OutputExists {
            path: output.to_path_buf(),
        }),
        Err(e) => Err(FormatError::Io(std::io::Error::new(
            e.kind(),
            format!(
                "cannot install {} without overwriting: atomic no-replace hard link failed ({e})",
                output.display()
            ),
        ))),
    }
}

struct PartialGuard {
    path: PathBuf,
    committed: bool,
}

impl Drop for PartialGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Reject cast/quant rows whose source bytes, target bytes or f32 scratch row
/// would exceed the bounded-memory per-row limit.
fn validate_row_limits(
    name: &str,
    row_len: u64,
    src_ty: GgmlType,
    dst_ty: GgmlType,
) -> Result<(), FormatError> {
    let row_src = tensor_byte_len(src_ty, row_len).map_err(|e| FormatError::CorruptTensor {
        name: name.to_string(),
        detail: format!("source row size invalid for {}: {e}", src_ty.name()),
    })?;
    let row_dst = tensor_byte_len(dst_ty, row_len).map_err(|e| FormatError::CorruptTensor {
        name: name.to_string(),
        detail: format!("target row size invalid for {}: {e}", dst_ty.name()),
    })?;
    let scratch = row_len
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .ok_or_else(|| FormatError::CorruptTensor {
            name: name.to_string(),
            detail: "f32 row scratch size overflows u64".into(),
        })?;
    if row_src > MAX_CONVERT_ROW_BYTES
        || row_dst > MAX_CONVERT_ROW_BYTES
        || scratch > MAX_CONVERT_ROW_BYTES
    {
        return Err(FormatError::UnsupportedFormat {
            detail: format!(
                "tensor '{name}' row is too large to convert in bounded memory: source row {row_src} bytes, target row {row_dst} bytes, f32 scratch {scratch} bytes ({} -> {}, limit {MAX_CONVERT_ROW_BYTES} bytes per row)",
                src_ty.name(),
                dst_ty.name()
            ),
            hint: Some(
                "use --quant copy (streams arbitrary tensor sizes unchanged) or convert a model with smaller rows"
                    .into(),
            ),
        });
    }
    Ok(())
}

struct OutTensor {
    name: String,
    dims: Vec<u64>,
    src_ty: GgmlType,
    dst_ty: GgmlType,
    numel: u64,
    src_byte_len: u64,
    /// Target byte length in the output GGUF.
    byte_len: u64,
    data: PlannedData,
    /// True when the output bytes can be copied directly from the source
    /// ranges (no cast, quantization or element transform).
    raw_copy: bool,
}

fn io_invalid(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg.into())
}

/// Cursor over the concatenation of byte ranges in the backing buffers.
struct SourceCursor<'a> {
    backings: &'a [Backing],
    ranges: &'a [ByteRange],
    range_idx: usize,
    range_off: u64,
}

impl<'a> SourceCursor<'a> {
    fn new(backings: &'a [Backing], ranges: &'a [ByteRange]) -> Self {
        Self {
            backings,
            ranges,
            range_idx: 0,
            range_off: 0,
        }
    }

    fn read_exact(&mut self, dst: &mut [u8]) -> Result<(), String> {
        let mut pos = 0usize;
        while pos < dst.len() {
            let Some(r) = self.ranges.get(self.range_idx) else {
                return Err(format!(
                    "source ranges exhausted with {} bytes still needed",
                    dst.len() - pos
                ));
            };
            if self.range_off >= r.len {
                self.range_idx += 1;
                self.range_off = 0;
                continue;
            }
            let backing = self
                .backings
                .get(r.shard)
                .ok_or_else(|| format!("source backing index {} out of range", r.shard))?;
            let abs = r
                .offset
                .checked_add(self.range_off)
                .ok_or_else(|| "source offset overflow".to_string())?;
            let abs = usize::try_from(abs).map_err(|_| "source offset too large".to_string())?;
            let take = ((r.len - self.range_off) as usize).min(dst.len() - pos);
            let slice = backing
                .as_slice()
                .get(abs..abs + take)
                .ok_or_else(|| "source range is outside its backing buffer".to_string())?;
            dst[pos..pos + take].copy_from_slice(slice);
            pos += take;
            self.range_off += take as u64;
            if self.range_off >= r.len {
                self.range_idx += 1;
                self.range_off = 0;
            }
        }
        Ok(())
    }
}

/// Chunk iterator for byte-identical copies of concatenated source ranges.
struct CopyChunks<'a> {
    backings: &'a [Backing],
    ranges: &'a [ByteRange],
    range_idx: usize,
    range_off: u64,
    remaining: u64,
}

impl<'a> Iterator for CopyChunks<'a> {
    type Item = Result<Vec<u8>, std::io::Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let target = CONVERT_CHUNK_BYTES.min(self.remaining as usize);
        let mut out = Vec::with_capacity(target);
        while out.len() < CONVERT_CHUNK_BYTES && self.remaining > 0 {
            let Some(r) = self.ranges.get(self.range_idx) else {
                return Some(Err(io_invalid(
                    "copy source ranges exhausted before declared tensor length",
                )));
            };
            if self.range_off >= r.len {
                self.range_idx += 1;
                self.range_off = 0;
                continue;
            }
            let Some(backing) = self.backings.get(r.shard) else {
                return Some(Err(io_invalid(format!(
                    "source backing index {} out of range",
                    r.shard
                ))));
            };
            let avail = (r.len - self.range_off).min(self.remaining);
            let want = (CONVERT_CHUNK_BYTES - out.len()).min(avail as usize);
            let abs = match r
                .offset
                .checked_add(self.range_off)
                .and_then(|v| usize::try_from(v).ok())
            {
                Some(v) => v,
                None => return Some(Err(io_invalid("copy source offset overflow"))),
            };
            let Some(slice) = backing.as_slice().get(abs..abs + want) else {
                return Some(Err(io_invalid(
                    "copy source range outside its backing buffer",
                )));
            };
            out.extend_from_slice(slice);
            self.range_off += want as u64;
            self.remaining -= want as u64;
            if self.range_off >= r.len {
                self.range_idx += 1;
                self.range_off = 0;
            }
        }
        Some(Ok(out))
    }
}

/// Prepared conversion input shared by Hugging Face checkpoints and legacy v3
/// containers.
struct PreparedConversion {
    input_format: ModelFormat,
    layer_count: usize,
    metadata: BTreeMap<String, Value>,
    plan: TensorPlan,
    backings: Vec<Backing>,
    source_bytes: u64,
    warnings: Vec<String>,
    /// Bytes materialized while opening the container (streamed conversion
    /// transforms are not charged here).
    materialized_bytes: u64,
}

fn prepare_conversion(
    input: &Path,
    format: ModelFormat,
    max_materialize_bytes: u64,
) -> Result<PreparedConversion, FormatError> {
    match format {
        ModelFormat::SafeTensors | ModelFormat::TorchBin => {
            let (input_format, _is_dir, model) =
                open_hf_weights(input, max_materialize_bytes)?;
            let analysis = analyze_hf(model.as_ref())?;
            let mut metadata = analysis.config.metadata.clone();
            for (k, v) in &analysis.tokenizer.metadata {
                metadata.insert(k.clone(), v.clone());
            }
            let layer_count = analysis.config.n_layer;
            let warnings = analysis.warnings;
            let (backings, source_bytes, _model_warnings, extra_materialized) =
                model.into_backings();
            Ok(PreparedConversion {
                input_format,
                layer_count,
                metadata,
                plan: analysis.plan,
                backings,
                source_bytes,
                warnings,
                materialized_bytes: extra_materialized,
            })
        }
        ModelFormat::LegacyV3 => {
            let parsed = crate::legacy_v3::LegacyV3File::open(input)?;
            if crate::legacy_v3_map::classify(&parsed)
                == crate::legacy_v3_map::LegacyArchitecture::DeepseekV41
            {
                return Err(FormatError::UnsupportedFormat {
                    detail: "converting a DeepSeek-V4.1-Flash legacy v3 container to GGUF is not supported: the model is split across two containers (main text+DSpark ~138 GiB plus the Engram table companion ~103 GiB, ~241 GiB total) that the loader keeps as a zero-copy two-mmap virtual view; a single canonical GGUF would require a streaming writer over both containers' Engram/NextN layouts, which is not implemented".to_string(),
                    hint: Some(
                        "load the .ninfer containers directly with Loki (auto-discovered sibling Engram table, --engram-table <path>, or LOKI_DEEPSEEK_V41_ENGRAM; --no-engram allows a degraded load); DeepSeek-V4.1 legacy v3 -> GGUF conversion is deferred".into(),
                    ),
                });
            }
            let analysis = crate::legacy_v3_map::analyze_legacy_v3(input)?;
            let warnings = analysis.plan.warnings.clone();
            let backings = vec![Backing::open(input)?];
            Ok(PreparedConversion {
                input_format: ModelFormat::LegacyV3,
                layer_count: crate::legacy_v3_map::BLOCK_COUNT,
                metadata: analysis.metadata,
                plan: analysis.plan,
                backings,
                source_bytes: analysis.source_bytes,
                warnings,
                materialized_bytes: 0,
            })
        }
        other => Err(FormatError::UnsupportedFormat {
            detail: format!("format '{}' cannot be converted", other.as_str()),
            hint: Some(
                "loki convert accepts SafeTensors, PyTorch .bin, Hugging Face model directories, split GGUF shard sets and Qwen4 legacy v3 containers"
                    .into(),
            ),
        }),
    }
}

fn already_gguf_error(input: &Path) -> FormatError {
    FormatError::UnsupportedFormat {
        detail: format!("{} is already a GGUF file", input.display()),
        hint: Some(
            "use `loki quantize` to re-quantize single GGUF files; `loki convert` also merges split GGUF shard sets (pass any shard or the shard directory), and accepts SafeTensors, PyTorch .bin, Qwen4 legacy v3 containers or Hugging Face model directories"
                .into(),
        ),
    }
}

/// Build a streaming conversion plan for a validated split GGUF: global
/// metadata comes from shard 0 with `split.*` keys removed, and every tensor
/// is a zero-copy range in its owning shard's backing buffer.
fn prepare_split_gguf(gguf: &GgufFile, input: &Path) -> Result<PreparedConversion, FormatError> {
    let mut metadata = gguf.metadata().clone();
    metadata.retain(|key, _| !key.starts_with("split."));
    let shard_infos = gguf.shards();
    let mut backings = Vec::with_capacity(shard_infos.len());
    for shard in shard_infos {
        let backing = Backing::open(&shard.path).map_err(|e| FormatError::Shard {
            file: shard.path.clone(),
            detail: e.to_string(),
        })?;
        if backing.len() as u64 != shard.file_len {
            return Err(FormatError::Shard {
                file: shard.path.clone(),
                detail: format!(
                    "shard size changed from {} to {} bytes while preparing conversion of {}",
                    shard.file_len,
                    backing.len(),
                    input.display()
                ),
            });
        }
        backings.push(backing);
    }
    let mut tensors = Vec::with_capacity(gguf.tensors().len());
    for t in gguf.tensors() {
        let (shard, offset, len) =
            gguf.tensor_backing_range(&t.name)
                .ok_or_else(|| FormatError::CorruptTensor {
                    name: t.name.clone(),
                    detail: "split shard location not found".into(),
                })?;
        if shard >= backings.len() {
            return Err(FormatError::CorruptTensor {
                name: t.name.clone(),
                detail: format!("shard index {shard} is out of range"),
            });
        }
        if len != t.byte_len {
            return Err(FormatError::CorruptTensor {
                name: t.name.clone(),
                detail: format!(
                    "shard {} range length {} does not match tensor size {}",
                    shard, len, t.byte_len
                ),
            });
        }
        tensors.push(PlannedTensor {
            name: t.name.clone(),
            dims: t.dims.clone(),
            ty: t.ty,
            source_ty: t.ty,
            numel: t.numel,
            byte_len: t.byte_len,
            data: PlannedData::Range(ByteRange { shard, offset, len }),
            source: format!("shard {shard}:{}", t.name),
        });
    }
    let layer_count = gguf
        .arch_u32("block_count")
        .map(|n| n as usize)
        .or_else(|| {
            gguf.tensors()
                .iter()
                .filter_map(|t| {
                    let rest = t.name.strip_prefix("blk.")?;
                    let (layer, _) = rest.split_once('.')?;
                    layer.parse::<usize>().ok()
                })
                .max()
                .map(|max| max + 1)
        })
        .unwrap_or(0);
    let source_bytes = gguf.file_len();
    Ok(PreparedConversion {
        input_format: ModelFormat::Gguf,
        layer_count,
        metadata,
        plan: TensorPlan {
            tensors,
            materialize_bytes: 0,
            warnings: Vec::new(),
            tied_output: false,
            preserve_f32_norms: false,
        },
        backings,
        source_bytes,
        warnings: Vec::new(),
        materialized_bytes: 0,
    })
}

/// Convert a SafeTensors or PyTorch `.bin` checkpoint (file or Hugging Face
/// directory), a split GGUF shard set (any shard or directory) or a Qwen4
/// legacy v3 container to a canonical single-file GGUF v3.
pub fn convert_to_gguf(
    input: &Path,
    output: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertReport, FormatError> {
    // Refuse converting a file onto itself (even with --force).
    if input == output {
        return Err(FormatError::UnsupportedFormat {
            detail: format!(
                "input and output refer to the same path: {}",
                input.display()
            ),
            hint: Some("choose a different -o/--output path".into()),
        });
    }
    if output.exists() {
        if output.is_dir() {
            return Err(FormatError::UnsupportedFormat {
                detail: format!("output path {} is a directory", output.display()),
                hint: Some("pass a file path such as model.gguf".into()),
            });
        }
        if !opts.force {
            return Err(FormatError::OutputExists {
                path: output.to_path_buf(),
            });
        }
        if let (Ok(ci), Ok(co)) = (fs::canonicalize(input), fs::canonicalize(output)) {
            if ci == co {
                return Err(FormatError::UnsupportedFormat {
                    detail: format!(
                        "input and output refer to the same file: {}",
                        input.display()
                    ),
                    hint: Some("choose a different -o/--output path".into()),
                });
            }
        }
    }

    let detection = detect_format(input)?;
    let mut split_gguf: Option<GgufFile> = None;
    match detection.format {
        ModelFormat::SafeTensors | ModelFormat::TorchBin | ModelFormat::LegacyV3 => {}
        ModelFormat::Gguf => {
            // Single-file GGUFs keep the existing rejection (without parsing,
            // so malformed single GGUFs still report "already a GGUF"). Split
            // GGUF shard sets are opened and merged into one canonical GGUF.
            let split_candidate = detection.is_dir
                || input
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(loki_gguf::is_split_file_name);
            if !split_candidate {
                return Err(already_gguf_error(input));
            }
            let gguf = GgufFile::open(input)?;
            if !gguf.is_sharded() {
                return Err(already_gguf_error(input));
            }
            split_gguf = Some(gguf);
        }
        ModelFormat::GgmlLegacy => {
            return Err(crate::ggml_legacy::GgmlHeader::parse(&detection.entry)?
                .not_loadable_error())
        }
        ModelFormat::Onnx => {
            return Err(crate::onnx::OnnxSummary::parse(&detection.entry)?
                .not_loadable_error())
        }
        ModelFormat::Unknown => {
            return Err(FormatError::UnsupportedFormat {
                detail: format!("{} is not a convertible model format", input.display()),
                hint: Some(
                    "loki convert accepts SafeTensors, PyTorch .bin, Qwen4 legacy v3 containers, split GGUF shard sets or Hugging Face model directories"
                        .into(),
                ),
            })
        }
    }

    let prepared = if let Some(gguf) = split_gguf.as_ref() {
        prepare_split_gguf(gguf, input)?
    } else {
        prepare_conversion(input, detection.format, opts.max_materialize_bytes)?
    };
    // The split shard backings now live in the streaming plan.
    drop(split_gguf);
    convert_prepared(input, output, opts, prepared)
}

/// Preflight estimate of the GGUF file size, mirroring `GgufStreamBuilder`'s
/// header layout and tensor alignment exactly.
struct PreflightEstimate {
    header_bytes: u64,
    data_bytes: u64,
    total_bytes: u64,
}

/// Default GGUF data-section alignment (mirrors `loki-gguf`'s stream writer).
const PREFLIGHT_DEFAULT_ALIGNMENT: u64 = 32;
/// Maximum accepted `general.alignment` (mirrors `loki-gguf`).
const PREFLIGHT_MAX_ALIGNMENT: u64 = 1 << 20;

fn gguf_coerced_len(ty: u32, value: &Value) -> u64 {
    match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        8 => 8 + value.as_str().unwrap_or_default().len() as u64,
        10 | 11 | 12 => 8,
        _ => 0,
    }
}

fn gguf_value_len(value: &Value) -> u64 {
    match value {
        Value::U8(_) | Value::I8(_) | Value::Bool(_) => 1,
        Value::U16(_) | Value::I16(_) => 2,
        Value::U32(_) | Value::I32(_) | Value::F32(_) => 4,
        Value::String(s) => 8 + s.len() as u64,
        Value::U64(_) | Value::I64(_) | Value::F64(_) => 8,
        Value::Array { ty, values } => {
            let item_ty = *ty;
            let mut total: u64 = 4 + 8;
            for item in values {
                if item.type_id() != item_ty {
                    total = total.saturating_add(gguf_coerced_len(item_ty, item));
                } else {
                    total = total.saturating_add(gguf_value_len(item));
                }
            }
            total
        }
    }
}

fn estimate_gguf_size(
    metadata: &BTreeMap<String, Value>,
    out_tensors: &[OutTensor],
) -> Result<PreflightEstimate, FormatError> {
    let mut alignment: Option<u64> = None;
    for (key, value) in metadata {
        if key != "general.alignment" {
            continue;
        }
        let Some(a) = value
            .as_u64()
            .filter(|a| *a > 0 && a.is_power_of_two() && *a <= PREFLIGHT_MAX_ALIGNMENT)
        else {
            return Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "general.alignment metadata must be a positive power-of-two integer, got {value:?}"
                ),
                hint: None,
            });
        };
        match alignment {
            Some(prev) if prev != a => {
                return Err(FormatError::UnsupportedFormat {
                    detail: format!(
                        "conflicting general.alignment metadata values: {prev} and {a}"
                    ),
                    hint: None,
                });
            }
            _ => alignment = Some(a),
        }
    }
    let alignment = alignment.unwrap_or(PREFLIGHT_DEFAULT_ALIGNMENT);
    let overflow = || FormatError::Limits {
        what: "estimated GGUF output size".into(),
        limit: u64::MAX,
    };
    // magic(4) + version(4) + tensor count(8) + metadata count(8)
    let mut header_len: u64 = 24;
    for (key, value) in metadata {
        let entry = 8u64
            .checked_add(key.len() as u64)
            .and_then(|v| v.checked_add(4))
            .and_then(|v| v.checked_add(gguf_value_len(value)))
            .ok_or_else(overflow)?;
        header_len = header_len.checked_add(entry).ok_or_else(overflow)?;
    }
    for t in out_tensors {
        let name_len = 8u64.checked_add(t.name.len() as u64).ok_or_else(overflow)?;
        let dims_len = (t.dims.len() as u64).checked_mul(8).ok_or_else(overflow)?;
        let entry = name_len
            .checked_add(4)
            .and_then(|v| v.checked_add(dims_len))
            .and_then(|v| v.checked_add(4))
            .and_then(|v| v.checked_add(8))
            .ok_or_else(overflow)?;
        header_len = header_len.checked_add(entry).ok_or_else(overflow)?;
    }
    let pad = (alignment - (header_len % alignment)) % alignment;
    header_len = header_len.checked_add(pad).ok_or_else(overflow)?;

    let mut running = 0u64;
    for t in out_tensors {
        let aligned = running
            .checked_next_multiple_of(alignment)
            .ok_or_else(overflow)?;
        running = aligned.checked_add(t.byte_len).ok_or_else(overflow)?;
    }
    let total_bytes = header_len.checked_add(running).ok_or_else(overflow)?;
    Ok(PreflightEstimate {
        header_bytes: header_len,
        data_bytes: running,
        total_bytes,
    })
}

struct PlannedOutput {
    tensors: Vec<OutTensor>,
    fallback: Vec<ConvertFallback>,
    copied_tensors: usize,
    converted_tensors: usize,
}

/// Decide each output tensor's target type, byte length and copy/convert mode.
fn plan_output_tensors(
    plan: TensorPlan,
    layer_count: usize,
    quant: ConvertQuant,
) -> Result<PlannedOutput, FormatError> {
    let mut out_tensors: Vec<OutTensor> = Vec::with_capacity(plan.tensors.len());
    let mut fallback: Vec<ConvertFallback> = Vec::new();
    let mut copied_tensors = 0usize;
    let mut converted_tensors = 0usize;
    let preserve_f32_norms = plan.preserve_f32_norms;
    for t in plan.tensors {
        let requested = match quant {
            ConvertQuant::Copy => t.ty,
            ConvertQuant::Target(target) => target.target_for_tensor(&t.name, layer_count),
        };
        let row_len = t.dims.first().copied().unwrap_or(0);
        let block_ok = row_len > 0 && row_len % requested.block_size() as u64 == 0;
        let src_bs = t.source_ty.block_size() as u64;
        let source_quantized_aligned =
            t.source_ty == t.ty && src_bs > 1 && row_len > 0 && row_len % src_bs == 0;
        let dst_ty = if preserve_f32_norms
            && t.ty == GgmlType::F32
            && requested != GgmlType::F32
            && t.name.ends_with("_norm.weight")
        {
            fallback.push(ConvertFallback {
                name: t.name.clone(),
                requested: requested.name().to_string(),
                actual: GgmlType::F32.name().to_string(),
                reason: "norm tensor must stay F32 for the dedicated layout".to_string(),
            });
            GgmlType::F32
        } else if requested == t.ty {
            t.ty
        } else if block_ok {
            requested
        } else if source_quantized_aligned {
            // Keep the already-quantized, block-aligned source type instead of
            // inflating it to F32 (e.g. the Q8_0 PLE table [128, 160003584]
            // under a K-quant recipe whose block size is 256).
            fallback.push(ConvertFallback {
                name: t.name.clone(),
                requested: requested.name().to_string(),
                actual: t.source_ty.name().to_string(),
                reason: format!(
                    "row length {row_len} is not divisible by {} block size {}; kept source quantization {}",
                    requested.name(),
                    requested.block_size(),
                    t.source_ty.name()
                ),
            });
            t.source_ty
        } else {
            fallback.push(ConvertFallback {
                name: t.name.clone(),
                requested: requested.name().to_string(),
                actual: GgmlType::F32.name().to_string(),
                reason: format!(
                    "row length {row_len} is not divisible by {} block size {}",
                    requested.name(),
                    requested.block_size()
                ),
            });
            GgmlType::F32
        };
        if !dst_ty.is_supported() {
            return Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "tensor '{}' target type {} is not supported by this build",
                    t.name,
                    dst_ty.name()
                ),
                hint: Some("choose a supported CPU/GPU GGML type".into()),
            });
        }
        let byte_len =
            tensor_byte_len(dst_ty, t.numel).map_err(|e| FormatError::CorruptTensor {
                name: t.name.clone(),
                detail: format!("cannot compute {} tensor size: {e}", dst_ty.name()),
            })?;
        let copy_source = matches!(t.data, PlannedData::Range(_) | PlannedData::Copy(_));
        let raw_copy = copy_source && dst_ty == t.ty && t.source_ty == t.ty;
        if !raw_copy {
            validate_row_limits(&t.name, row_len, t.source_ty, dst_ty)?;
            converted_tensors += 1;
        } else {
            copied_tensors += 1;
        }
        let src_byte_len = match &t.data {
            PlannedData::Range(_) | PlannedData::Copy(_) => t
                .data
                .ranges()
                .iter()
                .try_fold(0u64, |acc, r| acc.checked_add(r.len))
                .ok_or_else(|| FormatError::CorruptTensor {
                    name: t.name.clone(),
                    detail: "source byte count overflows u64".into(),
                })?,
            PlannedData::F32Op(_) => t.byte_len,
            PlannedData::ConstF32 { len, .. } => {
                len.checked_mul(4)
                    .ok_or_else(|| FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: "synthesized constant tensor byte count overflows u64".into(),
                    })?
            }
            PlannedData::RotaryRowInterleave { range, .. } => {
                if range.len != t.byte_len {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "row-interleave source range {} bytes does not match tensor bytes {}",
                            range.len, t.byte_len
                        ),
                    });
                }
                range.len
            }
        };
        out_tensors.push(OutTensor {
            name: t.name,
            dims: t.dims,
            src_ty: t.source_ty,
            dst_ty,
            numel: t.numel,
            src_byte_len,
            byte_len,
            data: t.data,
            raw_copy,
        });
    }
    Ok(PlannedOutput {
        tensors: out_tensors,
        fallback,
        copied_tensors,
        converted_tensors,
    })
}

/// Write a prepared synthesis plan to a canonical GGUF file: raw ranges and
/// concatenations are streamed unchanged for `copy`, casts/quantization are
/// encoded in bounded row batches, and legacy v3 `F32Op` transforms are
/// evaluated per tensor.
fn convert_prepared(
    input: &Path,
    output: &Path,
    opts: &ConvertOptions,
    prepared: PreparedConversion,
) -> Result<ConvertReport, FormatError> {
    let PreparedConversion {
        input_format,
        layer_count,
        metadata,
        plan,
        backings,
        source_bytes,
        warnings,
        materialized_bytes: container_materialized_bytes,
    } = prepared;

    let PlannedOutput {
        tensors: out_tensors,
        fallback,
        copied_tensors,
        converted_tensors,
    } = plan_output_tensors(plan, layer_count, opts.quant)?;

    let mut builder = GgufStreamBuilder::new();
    for (k, v) in &metadata {
        builder.add_metadata(k.clone(), v.clone());
    }
    let mut total_tensor_bytes: u64 = 0;
    for t in &out_tensors {
        builder.add_tensor_header(t.name.clone(), &t.dims, t.dst_ty, t.byte_len)?;
        total_tensor_bytes =
            total_tensor_bytes
                .checked_add(t.byte_len)
                .ok_or_else(|| FormatError::Limits {
                    what: "output tensor bytes".into(),
                    limit: u64::MAX,
                })?;
    }

    // Preflight before creating any output file: estimated size and fallbacks.
    let estimate = estimate_gguf_size(&metadata, &out_tensors)?;
    let preserved_fallbacks = fallback
        .iter()
        .filter(|f| f.actual != GgmlType::F32.name())
        .count();
    let f32_fallbacks = fallback.len() - preserved_fallbacks;
    eprintln!(
        "convert: preflight: {} tensors ({} copied, {} converted), estimated output {} bytes ({:.2} GiB: {} header/metadata + {} tensor bytes), source {} bytes ({})",
        out_tensors.len(),
        copied_tensors,
        converted_tensors,
        estimate.total_bytes,
        estimate.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        estimate.header_bytes,
        estimate.data_bytes,
        source_bytes,
        input_format.as_str(),
    );
    if !fallback.is_empty() {
        eprintln!(
            "convert: preflight fallback: {} tensor(s) ({preserved_fallbacks} kept source quantization, {f32_fallbacks} to f32)",
            fallback.len()
        );
        for f in &fallback {
            eprintln!(
                "convert: preflight fallback: {} requested {} -> {} ({})",
                f.name, f.requested, f.actual, f.reason
            );
        }
    }

    let (partial, partial_file) = create_partial_file(output)?;
    let mut guard = PartialGuard {
        path: partial.clone(),
        committed: false,
    };
    {
        let mut writer = BufWriter::with_capacity(1 << 20, partial_file);
        builder.write_header(&mut writer)?;

        let total = out_tensors.len();
        let mut done_bytes: u64 = 0;
        for (i, t) in out_tensors.iter().enumerate() {
            eprintln!(
                "convert: tensor {}/{} {} ({} -> {}, {} bytes, {:.2}/{:.2} GiB)",
                i + 1,
                total,
                t.name,
                t.src_ty.name(),
                t.dst_ty.name(),
                t.byte_len,
                done_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                total_tensor_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            if t.raw_copy {
                match &t.data {
                    PlannedData::Range(r) => {
                        let backing =
                            backings
                                .get(r.shard)
                                .ok_or_else(|| FormatError::CorruptTensor {
                                    name: t.name.clone(),
                                    detail: "source backing index out of range".into(),
                                })?;
                        let start = usize::try_from(r.offset).map_err(|_| FormatError::Limits {
                            what: format!("offset of tensor '{}'", t.name),
                            limit: usize::MAX as u64,
                        })?;
                        let len = usize::try_from(r.len).map_err(|_| FormatError::Limits {
                            what: format!("length of tensor '{}'", t.name),
                            limit: usize::MAX as u64,
                        })?;
                        let end =
                            start
                                .checked_add(len)
                                .ok_or_else(|| FormatError::CorruptTensor {
                                    name: t.name.clone(),
                                    detail: "source range overflow".into(),
                                })?;
                        let slice = backing.as_slice().get(start..end).ok_or_else(|| {
                            FormatError::CorruptTensor {
                                name: t.name.clone(),
                                detail: "source range is outside its backing buffer".into(),
                            }
                        })?;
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
                        builder.write_tensor(&mut writer, i, slice)?;
                    }
                    PlannedData::Copy(ranges) => {
                        let chunks = CopyChunks {
                            backings: &backings,
                            ranges,
                            range_idx: 0,
                            range_off: 0,
                            remaining: t.byte_len,
                        };
                        builder.write_tensor_chunks(&mut writer, i, chunks)?;
                    }
                    PlannedData::F32Op(_) => {
                        unreachable!("raw_copy excludes element-transform tensors")
                    }
                    PlannedData::ConstF32 { .. } => {
                        unreachable!("raw_copy excludes synthesized constant tensors")
                    }
                    PlannedData::RotaryRowInterleave { .. } => {
                        unreachable!("raw_copy excludes row-interleave tensors")
                    }
                }
            } else if let PlannedData::F32Op(op) = &t.data {
                let range = &op.range;
                let backing =
                    backings
                        .get(range.shard)
                        .ok_or_else(|| FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: "source backing index out of range".into(),
                        })?;
                let start = usize::try_from(range.offset).map_err(|_| FormatError::Limits {
                    what: format!("offset of tensor '{}'", t.name),
                    limit: usize::MAX as u64,
                })?;
                let len = usize::try_from(range.len).map_err(|_| FormatError::Limits {
                    what: format!("length of tensor '{}'", t.name),
                    limit: usize::MAX as u64,
                })?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: "source range overflow".into(),
                    })?;
                let slice = backing.as_slice().get(start..end).ok_or_else(|| {
                    FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: "source range is outside its backing buffer".into(),
                    }
                })?;
                let values = op.op.eval(slice).map_err(|e| FormatError::CorruptTensor {
                    name: t.name.clone(),
                    detail: format!("element transform failed: {e}"),
                })?;
                if values.len() as u64 != t.numel {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "element transform produced {} values, expected {}",
                            values.len(),
                            t.numel
                        ),
                    });
                }
                let bytes: Vec<u8> = if t.dst_ty == GgmlType::F32 {
                    let mut out = Vec::with_capacity(values.len() * 4);
                    for v in &values {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    out
                } else {
                    let row_len = usize::try_from(t.dims[0]).map_err(|_| FormatError::Limits {
                        what: format!("row length of tensor '{}'", t.name),
                        limit: usize::MAX as u64,
                    })?;
                    if row_len == 0 || values.len() % row_len != 0 {
                        return Err(FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: "tensor element count is not a multiple of its row length"
                                .into(),
                        });
                    }
                    let encoded: Result<Vec<Vec<u8>>, String> = values
                        .par_chunks(row_len)
                        .map(|row| {
                            encode_f32(row, t.dst_ty)
                                .map_err(|e| format!("encode {} row failed: {e}", t.dst_ty.name()))
                        })
                        .collect();
                    let parts = encoded.map_err(|e| FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: e,
                    })?;
                    let mut out = Vec::with_capacity(usize::try_from(t.byte_len).unwrap_or(0));
                    for p in parts {
                        out.extend_from_slice(&p);
                    }
                    out
                };
                if bytes.len() as u64 != t.byte_len {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "transformed {} bytes but expected {}",
                            bytes.len(),
                            t.byte_len
                        ),
                    });
                }
                builder.write_tensor(&mut writer, i, &bytes)?;
            } else if let PlannedData::ConstF32 { value, len } = &t.data {
                let expected = len.checked_mul(4).ok_or_else(|| FormatError::Limits {
                    what: "synthesized constant tensor bytes".into(),
                    limit: u64::MAX,
                })?;
                if expected != t.byte_len || t.numel != *len {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "synthesized constant tensor has inconsistent size (len {len}, numel {}, byte_len {})",
                            t.numel, t.byte_len
                        ),
                    });
                }
                if t.dst_ty == GgmlType::F32 {
                    let n = usize::try_from(*len).map_err(|_| FormatError::Limits {
                        what: format!("constant tensor '{}' length", t.name),
                        limit: usize::MAX as u64,
                    })?;
                    let mut bytes = Vec::with_capacity(n * 4);
                    for _ in 0..n {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                    builder.write_tensor(&mut writer, i, &bytes)?;
                } else {
                    let row_len = usize::try_from(t.dims[0]).map_err(|_| FormatError::Limits {
                        what: format!("row length of tensor '{}'", t.name),
                        limit: usize::MAX as u64,
                    })?;
                    if row_len == 0 || (*len as usize) % row_len != 0 {
                        return Err(FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: "synthesized constant tensor element count is not a multiple of its row length".into(),
                        });
                    }
                    let n = usize::try_from(*len).map_err(|_| FormatError::Limits {
                        what: format!("constant tensor '{}' length", t.name),
                        limit: usize::MAX as u64,
                    })?;
                    let values = vec![*value; n];
                    let encoded: Result<Vec<Vec<u8>>, String> = values
                        .par_chunks(row_len)
                        .map(|row| {
                            encode_f32(row, t.dst_ty)
                                .map_err(|e| format!("encode {} row failed: {e}", t.dst_ty.name()))
                        })
                        .collect();
                    let parts = encoded.map_err(|e| FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: e,
                    })?;
                    let mut bytes = Vec::with_capacity(usize::try_from(t.byte_len).unwrap_or(0));
                    for p in parts {
                        bytes.extend_from_slice(&p);
                    }
                    if bytes.len() as u64 != t.byte_len {
                        return Err(FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: format!(
                                "encoded constant tensor is {} bytes but expected {}",
                                bytes.len(),
                                t.byte_len
                            ),
                        });
                    }
                    builder.write_tensor(&mut writer, i, &bytes)?;
                }
            } else if let PlannedData::RotaryRowInterleave {
                range,
                row_bytes,
                heads,
                head_dim,
            } = &t.data
            {
                let backing =
                    backings
                        .get(range.shard)
                        .ok_or_else(|| FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: "source backing index out of range".into(),
                        })?;
                let start = usize::try_from(range.offset).map_err(|_| FormatError::Limits {
                    what: format!("offset of tensor '{}'", t.name),
                    limit: usize::MAX as u64,
                })?;
                let len = usize::try_from(range.len).map_err(|_| FormatError::Limits {
                    what: format!("length of tensor '{}'", t.name),
                    limit: usize::MAX as u64,
                })?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: "source range overflow".into(),
                    })?;
                let slice = backing.as_slice().get(start..end).ok_or_else(|| {
                    FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: "source range is outside its backing buffer".into(),
                    }
                })?;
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
                let rb = usize::try_from(*row_bytes).map_err(|_| FormatError::Limits {
                    what: "row bytes".into(),
                    limit: usize::MAX as u64,
                })?;
                let rows_usize = usize::try_from(rows).map_err(|_| FormatError::Limits {
                    what: "row count".into(),
                    limit: usize::MAX as u64,
                })?;
                let expected = rows
                    .checked_mul(*row_bytes)
                    .ok_or_else(|| FormatError::Limits {
                        what: "row-interleave byte length".into(),
                        limit: u64::MAX,
                    })?;
                if expected != slice.len() as u64 {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "row-interleave needs {expected} source bytes but source range has {}",
                            slice.len()
                        ),
                    });
                }
                if t.dst_ty == t.src_ty && expected != t.byte_len {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "row-interleave source bytes {expected} do not match output bytes {}",
                            t.byte_len
                        ),
                    });
                }
                let half = (*head_dim / 2) as usize;
                let hd = *head_dim as usize;
                let src_row_for = |r: usize| -> usize {
                    let head = r / hd;
                    let within = r % hd;
                    let i = within / 2;
                    head * hd + if within % 2 == 0 { i } else { half + i }
                };
                if t.dst_ty == t.src_ty {
                    let mut out_row = 0usize;
                    let chunks = std::iter::from_fn(|| {
                        if out_row >= rows_usize {
                            return None;
                        }
                        let r = out_row;
                        out_row += 1;
                        let src_row = src_row_for(r);
                        let off = src_row * rb;
                        let row = slice[off..off + rb].to_vec();
                        Some(Ok::<Vec<u8>, std::io::Error>(row))
                    });
                    builder.write_tensor_chunks(&mut writer, i, chunks)?;
                } else {
                    // The rows of a bias vector are its values.
                    let row_len = if t.dims.len() == 1 { 1 } else { t.dims[0] };
                    if row_len == 0 {
                        return Err(FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: "row-interleave tensor has zero row length".into(),
                        });
                    }
                    let row_src_bytes = tensor_byte_len(t.src_ty, row_len).map_err(|e| {
                        FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: format!("source row size invalid for {}: {e}", t.src_ty.name()),
                        }
                    })?;
                    let row_dst_bytes = tensor_byte_len(t.dst_ty, row_len).map_err(|e| {
                        FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: format!("target row size invalid for {}: {e}", t.dst_ty.name()),
                        }
                    })?;
                    if row_src_bytes != *row_bytes {
                        return Err(FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: format!(
                                "row-interleave row size {row_bytes} does not match source {} row size {row_src_bytes}",
                                t.src_ty.name()
                            ),
                        });
                    }
                    let row_len_usize =
                        usize::try_from(row_len).map_err(|_| FormatError::Limits {
                            what: format!("row length of tensor '{}'", t.name),
                            limit: usize::MAX as u64,
                        })?;
                    let row_dst_bytes_usize =
                        usize::try_from(row_dst_bytes).map_err(|_| FormatError::Limits {
                            what: format!("target row length of tensor '{}'", t.name),
                            limit: usize::MAX as u64,
                        })?;
                    let batch_rows = ((CONVERT_CHUNK_BYTES / rb.max(1))
                        .min(CONVERT_CHUNK_BYTES / row_dst_bytes_usize.max(1))
                        .max(1)) as usize;
                    let mut rows_left = rows_usize;
                    let mut next_row = 0usize;
                    let mut batch_src: Vec<u8> = Vec::new();
                    let mut chunks = std::iter::from_fn(|| {
                        if rows_left == 0 {
                            return None;
                        }
                        let n = batch_rows.min(rows_left);
                        let need = n * rb;
                        batch_src.resize(need, 0);
                        for slot in 0..n {
                            let src_row = src_row_for(next_row + slot);
                            let off = src_row * rb;
                            batch_src[slot * rb..(slot + 1) * rb]
                                .copy_from_slice(&slice[off..off + rb]);
                        }
                        next_row += n;
                        rows_left -= n;
                        let encoded: Result<Vec<Vec<u8>>, String> = batch_src[..need]
                            .par_chunks_exact(rb)
                            .map(|row| {
                                let mut f = vec![0f32; row_len_usize];
                                dequantize_row(t.src_ty, row, &mut f).map_err(|e| {
                                    format!("dequantize {} row failed: {e}", t.src_ty.name())
                                })?;
                                encode_f32(&f, t.dst_ty).map_err(|e| {
                                    format!("encode {} row failed: {e}", t.dst_ty.name())
                                })
                            })
                            .collect();
                        match encoded {
                            Ok(parts) => {
                                let mut out = Vec::with_capacity(parts.len() * row_dst_bytes_usize);
                                for p in parts {
                                    out.extend_from_slice(&p);
                                }
                                Some(Ok::<Vec<u8>, std::io::Error>(out))
                            }
                            Err(e) => Some(Err(io_invalid(format!("tensor '{}': {e}", t.name)))),
                        }
                    });
                    builder.write_tensor_chunks(&mut writer, i, &mut chunks)?;
                }
            } else {
                let ranges: &[ByteRange] = t.data.ranges();
                let row_len = t.dims[0];
                let rows = t.numel / row_len;
                if rows * row_len != t.numel {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: "tensor element count is not a multiple of its row length".into(),
                    });
                }
                let row_src_bytes =
                    tensor_byte_len(t.src_ty, row_len).map_err(|e| FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!("source row size invalid for {}: {e}", t.src_ty.name()),
                    })?;
                let row_dst_bytes =
                    tensor_byte_len(t.dst_ty, row_len).map_err(|e| FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!("target row size invalid for {}: {e}", t.dst_ty.name()),
                    })?;
                let src_bytes_expected =
                    rows.checked_mul(row_src_bytes)
                        .ok_or_else(|| FormatError::CorruptTensor {
                            name: t.name.clone(),
                            detail: "source tensor byte size overflows u64".into(),
                        })?;
                if src_bytes_expected != t.src_byte_len {
                    return Err(FormatError::CorruptTensor {
                        name: t.name.clone(),
                        detail: format!(
                            "row layout needs {src_bytes_expected} source bytes but the plan has {}",
                            t.src_byte_len
                        ),
                    });
                }
                let row_src_bytes_usize =
                    usize::try_from(row_src_bytes).map_err(|_| FormatError::Limits {
                        what: format!("row length of tensor '{}'", t.name),
                        limit: usize::MAX as u64,
                    })?;
                let row_len_usize = usize::try_from(row_len).map_err(|_| FormatError::Limits {
                    what: format!("row length of tensor '{}'", t.name),
                    limit: usize::MAX as u64,
                })?;
                let row_dst_bytes_usize =
                    usize::try_from(row_dst_bytes).map_err(|_| FormatError::Limits {
                        what: format!("target row length of tensor '{}'", t.name),
                        limit: usize::MAX as u64,
                    })?;
                // Bound both the source batch and the encoded output batch to
                // <= CONVERT_CHUNK_BYTES (a small source row can expand when
                // cast to f32).
                let batch_rows = ((CONVERT_CHUNK_BYTES / row_src_bytes_usize.max(1))
                    .min(CONVERT_CHUNK_BYTES / row_dst_bytes_usize.max(1))
                    .max(1)) as u64;
                let mut cursor = SourceCursor::new(&backings, ranges);
                let mut batch_src: Vec<u8> = Vec::new();
                let mut rows_left = rows;
                let src_ty = t.src_ty;
                let dst_ty = t.dst_ty;
                let t_name = t.name.clone();
                let chunks = std::iter::from_fn(move || {
                    if rows_left == 0 {
                        return None;
                    }
                    let n = batch_rows.min(rows_left);
                    let need = (n as usize)
                        .checked_mul(row_src_bytes_usize)
                        .expect("batch byte size bounded by chunk target");
                    batch_src.resize(need, 0);
                    if let Err(e) = cursor.read_exact(&mut batch_src[..need]) {
                        rows_left = 0;
                        return Some(Err(io_invalid(format!("tensor '{t_name}': {e}"))));
                    }
                    let encoded: Result<Vec<Vec<u8>>, String> = batch_src[..need]
                        .par_chunks_exact(row_src_bytes_usize)
                        .map(|row| {
                            let mut f = vec![0f32; row_len_usize];
                            dequantize_row(src_ty, row, &mut f).map_err(|e| {
                                format!("dequantize {} row failed: {e}", src_ty.name())
                            })?;
                            encode_f32(&f, dst_ty)
                                .map_err(|e| format!("encode {} row failed: {e}", dst_ty.name()))
                        })
                        .collect();
                    match encoded {
                        Ok(parts) => {
                            rows_left -= n;
                            let mut out = Vec::with_capacity(
                                parts.len() * usize::try_from(row_dst_bytes).unwrap_or(0),
                            );
                            for p in parts {
                                out.extend_from_slice(&p);
                            }
                            Some(Ok(out))
                        }
                        Err(e) => {
                            rows_left = 0;
                            Some(Err(io_invalid(format!("tensor '{t_name}': {e}"))))
                        }
                    }
                });
                builder.write_tensor_chunks(&mut writer, i, chunks)?;
            }
            done_bytes = done_bytes.saturating_add(t.byte_len);
        }
        builder.finish()?;
        writer.flush().map_err(|e| io_at(&partial, e))?;
        let file = writer
            .into_inner()
            .map_err(|e| FormatError::Io(e.into_error()))?;
        file.sync_all().map_err(|e| io_at(&partial, e))?;
        drop(file);

        // Commit: atomic replace (force) or atomic no-replace hard link. The
        // previous output is never removed before the replacement is ready.
        install_partial(&partial, output, opts.force)?;
        guard.committed = true;

        let output_bytes = fs::metadata(output).map_err(|e| io_at(output, e))?.len();
        debug_assert_eq!(
            estimate.total_bytes, output_bytes,
            "preflight estimate must match written GGUF size"
        );
        let tensor_bytes = total_tensor_bytes;
        Ok(ConvertReport {
            input: input.to_path_buf(),
            output: output.to_path_buf(),
            input_format,
            quant: opts.quant.name(),
            tensor_count: out_tensors.len(),
            copied_tensors,
            converted_tensors,
            fallback,
            source_bytes,
            output_bytes,
            tensor_bytes,
            materialized_bytes: container_materialized_bytes,
            warnings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dir(tag: &str) -> PathBuf {
        let n = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "loki-convert-unit-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn install_partial_force_atomically_replaces_existing_target() {
        let dir = test_dir("force");
        let target = dir.join("model.gguf");
        let partial = dir.join("model.gguf.1.2.3.partial");
        fs::write(&target, b"old-model").unwrap();
        fs::write(&partial, b"new-model").unwrap();
        install_partial(&partial, &target, true).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"new-model");
        assert!(!partial.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_partial_no_force_preserves_target_created_after_precheck() {
        // Simulates a concurrent writer creating the target after the early
        // existence check and before commit: the no-replace hard link fails
        // with OutputExists and leaves the target untouched.
        let dir = test_dir("race");
        let target = dir.join("model.gguf");
        let partial = dir.join("model.gguf.1.2.3.partial");
        fs::write(&target, b"concurrent-target").unwrap();
        fs::write(&partial, b"our-output").unwrap();
        let err = install_partial(&partial, &target, false).unwrap_err();
        match err {
            FormatError::OutputExists { path } => assert_eq!(path, target),
            other => panic!("expected OutputExists, got {other:?}"),
        }
        assert_eq!(fs::read(&target).unwrap(), b"concurrent-target");
        assert!(
            partial.exists(),
            "failed install must leave temp for guard cleanup"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_partial_no_force_installs_into_free_name() {
        let dir = test_dir("noforce");
        let target = dir.join("model.gguf");
        let partial = dir.join("model.gguf.1.2.3.partial");
        fs::write(&partial, b"fresh-output").unwrap();
        install_partial(&partial, &target, false).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"fresh-output");
        assert!(!partial.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn partial_files_have_unique_names_and_guard_removes_uncommitted_temp() {
        let dir = test_dir("unique");
        let output = dir.join("model.gguf");
        let (p1, _f1) = create_partial_file(&output).unwrap();
        let (p2, _f2) = create_partial_file(&output).unwrap();
        assert_ne!(p1, p2);
        assert_eq!(p1.parent(), Some(dir.as_path()));
        assert_eq!(p2.parent(), Some(dir.as_path()));
        let name = p1.file_name().unwrap().to_string_lossy().to_string();
        assert!(name.starts_with("model.gguf."), "{name}");
        assert!(name.ends_with(".partial"), "{name}");
        assert!(name.contains(&std::process::id().to_string()), "{name}");
        assert_ne!(p1, output.with_extension("gguf.partial"));
        assert!(p1.exists() && p2.exists());
        // An uncommitted guard removes only its own temp file.
        let mut guard = PartialGuard {
            path: p1.clone(),
            committed: false,
        };
        drop(_f1);
        drop(guard);
        assert!(!p1.exists());
        assert!(p2.exists());
        // A committed guard leaves its file in place.
        drop(_f2);
        guard = PartialGuard {
            path: p2.clone(),
            committed: true,
        };
        drop(guard);
        assert!(p2.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn row_limits_reject_oversized_source_target_or_scratch_rows() {
        let limit = MAX_CONVERT_ROW_BYTES;
        assert_eq!(limit, 8 << 20);
        // 8 MiB f32 row: source 8 MiB, f16 target 4 MiB, f32 scratch 8 MiB: ok.
        let max_f32_row = limit / 4;
        validate_row_limits("ok", max_f32_row, GgmlType::F32, GgmlType::F16).unwrap();
        // One more element exceeds source row and scratch limits.
        let err =
            validate_row_limits("big", max_f32_row + 1, GgmlType::F32, GgmlType::F16).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("big") && msg.contains("too large"), "{msg}");
        assert!(msg.contains(&(limit + 4).to_string()), "{msg}");
        assert!(msg.contains(&limit.to_string()), "{msg}");

        // 8 MiB f16 row has a 16 MiB f32 target row/scratch: rejected even
        // though the source row itself fits.
        let err = validate_row_limits("wide", limit / 2, GgmlType::F16, GgmlType::F32).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("wide") && msg.contains("too large"), "{msg}");
        assert!(msg.contains(&(limit * 2).to_string()), "{msg}");
        // Q8_0 -> f32 with an oversized row is rejected on scratch as well.
        let err = validate_row_limits("q8big", limit / 4 + 32 * 17, GgmlType::Q8_0, GgmlType::F32)
            .unwrap_err();
        assert!(err.to_string().contains("q8big"), "{err}");
    }

    /// Build a tiny plan exercising legacy-v3 streaming: BF16 -> F32 cast
    /// ranges, `F32Op` transforms (`+1`, `-exp` de-interleave, GDN conv
    /// reorder) and a concatenated multi-range copy.
    fn synthetic_legacy_plan() -> (Vec<u8>, TensorPlan) {
        use crate::hf::tensors::{F32Op, F32OpPlan, PlannedTensor};

        let mut bytes: Vec<u8> = Vec::new();
        // 1) BF16 [4, 2] source for a plain BF16 -> F32 cast.
        let cast_off = bytes.len() as u64;
        let cast_vals = [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 0.0, -0.5];
        for v in cast_vals {
            let bits = (v.to_bits() >> 16) as u16;
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        // 2) BF16 8192-vector for the +1 transform.
        let addone_off = bytes.len() as u64;
        for i in 0..8192 {
            let bits: u16 = if i % 2 == 0 { 0x3F80 } else { 0xBF00 }; // 1.0 / -0.5
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        // 3) F32 32-vector for -exp de-interleave.
        let alog_off = bytes.len() as u64;
        let mut alog = [0f32; 32];
        for (i, slot) in alog.iter_mut().enumerate() {
            *slot = if i % 2 == 0 {
                i as f32 * 0.125
            } else {
                -0.5 + i as f32 * 0.0625
            };
            bytes.extend_from_slice(&slot.to_le_bytes());
        }
        // 4) F32 concatenated copy with a gap between the two source ranges.
        let copy_a = bytes.len() as u64;
        for v in [10.0f32, 20.0, 30.0, 40.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&[0xEE; 16]); // never read
        let copy_b = bytes.len() as u64;
        for v in [50.0f32, 60.0, 70.0, 80.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        // 5) BF16 [4, 8192] tap-major convolution for the GDN reorder op.
        let conv_off = bytes.len() as u64;
        for i in 0..4 * 8192 {
            // Integers <= 251 are exact in BF16.
            let bits = (((i % 251) as f32).to_bits() >> 16) as u16;
            bytes.extend_from_slice(&bits.to_le_bytes());
        }

        let span = |offset: u64, len: u64| ByteRange {
            shard: 0,
            offset,
            len,
        };
        let tensor =
            |name: &str, dims: Vec<u64>, ty: GgmlType, source_ty: GgmlType, data: PlannedData| {
                PlannedTensor {
                    numel: dims.iter().product(),
                    byte_len: tensor_byte_len(ty, dims.iter().product::<u64>()).unwrap(),
                    name: name.to_string(),
                    dims,
                    ty,
                    source_ty,
                    data,
                    source: format!("synthetic {name}"),
                }
            };
        let tensors = vec![
            tensor(
                "cast.weight",
                vec![4, 2],
                GgmlType::F32,
                GgmlType::BF16,
                PlannedData::Range(span(cast_off, 16)),
            ),
            tensor(
                "addone.weight",
                vec![8192],
                GgmlType::F32,
                GgmlType::BF16,
                PlannedData::F32Op(F32OpPlan {
                    op: F32Op::Bf16AddOne,
                    range: span(addone_off, 8192 * 2),
                }),
            ),
            tensor(
                "blk.0.ssm_a",
                vec![32],
                GgmlType::F32,
                GgmlType::F32,
                PlannedData::F32Op(F32OpPlan {
                    op: F32Op::F32NegExpDeinterleave,
                    range: span(alog_off, 32 * 4),
                }),
            ),
            tensor(
                "copy.weight",
                vec![8],
                GgmlType::F32,
                GgmlType::F32,
                PlannedData::Copy(vec![span(copy_a, 16), span(copy_b, 16)]),
            ),
            tensor(
                "blk.0.ssm_conv1d.weight",
                vec![4, 8192],
                GgmlType::F32,
                GgmlType::BF16,
                PlannedData::F32Op(F32OpPlan {
                    op: F32Op::GdnConv1d,
                    range: span(conv_off, 4 * 8192 * 2),
                }),
            ),
        ];
        (
            bytes,
            TensorPlan {
                tensors,
                materialize_bytes: 0,
                warnings: Vec::new(),
                tied_output: false,
                preserve_f32_norms: false,
            },
        )
    }

    fn prepared_from_plan(bytes: &[u8], plan: TensorPlan) -> PreparedConversion {
        let mut metadata = std::collections::BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            Value::String("test".into()),
        );
        PreparedConversion {
            input_format: ModelFormat::LegacyV3,
            layer_count: 41,
            metadata,
            plan,
            backings: vec![Backing::from_vec(bytes.to_vec())],
            source_bytes: bytes.len() as u64,
            warnings: Vec::new(),
            materialized_bytes: 0,
        }
    }

    #[test]
    fn legacy_f32_ops_casts_and_copy_ranges_stream_correctly() {
        use crate::hf::tensors::F32Op;
        use loki_gguf::GgufFile;

        let dir = test_dir("legacy-plan");
        let input = dir.join("input.ninfer");
        fs::write(&input, b"placeholder").unwrap();
        let copy_opts = || ConvertOptions {
            quant: ConvertQuant::Copy,
            force: false,
            max_materialize_bytes: crate::DEFAULT_MAX_MATERIALIZE_BYTES,
        };

        // --quant copy: canonical F32 output for every tensor.
        let (bytes, plan) = synthetic_legacy_plan();
        let out = dir.join("copy.gguf");
        let report =
            convert_prepared(&input, &out, &copy_opts(), prepared_from_plan(&bytes, plan)).unwrap();
        assert_eq!(report.input_format, ModelFormat::LegacyV3);
        assert_eq!(report.tensor_count, 5);
        assert_eq!(report.copied_tensors, 1, "only copy.weight is raw copy");
        assert_eq!(report.converted_tensors, 4);
        let gguf = GgufFile::open(&out).unwrap();
        for (name, dims) in [
            ("cast.weight", vec![4u64, 2]),
            ("addone.weight", vec![8192]),
            ("blk.0.ssm_a", vec![32]),
            ("copy.weight", vec![8]),
            ("blk.0.ssm_conv1d.weight", vec![4, 8192]),
        ] {
            let info = gguf.tensor(name).expect(name);
            assert_eq!(info.dims, dims, "{name}");
            assert_eq!(info.ty, GgmlType::F32, "{name}");
        }
        assert_eq!(
            gguf.tensor_f32("cast.weight").unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 0.0, -0.5]
        );
        let addone = gguf.tensor_f32("addone.weight").unwrap();
        assert_eq!(addone.len(), 8192);
        assert!(addone.chunks(2).all(|c| c[0] == 2.0 && c[1] == 0.5));
        assert_eq!(
            gguf.tensor_f32("copy.weight").unwrap(),
            vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
        );
        // F32Op outputs equal direct evaluation of the source bytes from the
        // synthetic backing layout.
        let backing = Backing::from_vec(bytes.clone());
        let raw = backing.as_slice();
        let alog_off = 16 + 8192 * 2;
        let alog_raw = &raw[alog_off..alog_off + 128];
        let expected_alog = F32Op::F32NegExpDeinterleave.eval(alog_raw).unwrap();
        assert_eq!(gguf.tensor_f32("blk.0.ssm_a").unwrap(), expected_alog);
        let conv_off = alog_off + 128 + 16 + 16 + 16;
        let conv_raw = &raw[conv_off..conv_off + 4 * 8192 * 2];
        let expected_conv = F32Op::GdnConv1d.eval(conv_raw).unwrap();
        assert_eq!(
            gguf.tensor_f32("blk.0.ssm_conv1d.weight").unwrap(),
            expected_conv
        );
        // Spot-check the GDN channel/tap mapping in the written file:
        // container channel 1, tap 2 holds bf16((2 * 8192 + 1) % 251) = 70.0.
        let ch1_out = crate::hf::tensors::map_gdn_qkv_channel(1);
        assert_eq!(expected_conv[ch1_out * 4 + 2], 70.0);
        let ch512_out = crate::hf::tensors::map_gdn_qkv_channel(4096 + 128);
        assert_eq!(ch512_out, 4096 + 16 * 128);
        // Container channel 4096 + 128 (v head 16, first channel), tap 0.
        let idx = (4096 + 128) % 251;
        assert_eq!(expected_conv[ch512_out * 4], idx as f32);

        // --quant f16: every tensor is re-encoded per row (including F32Op and
        // cast rows) in bounded memory.
        let (bytes, plan) = synthetic_legacy_plan();
        let out16 = dir.join("f16.gguf");
        let report = convert_prepared(
            &input,
            &out16,
            &ConvertOptions {
                quant: ConvertQuant::Target(loki_gguf::QuantTarget::Single(GgmlType::F16)),
                force: false,
                max_materialize_bytes: crate::DEFAULT_MAX_MATERIALIZE_BYTES,
            },
            prepared_from_plan(&bytes, plan),
        )
        .unwrap();
        assert_eq!(report.tensor_count, 5);
        assert_eq!(report.copied_tensors, 0);
        assert_eq!(report.converted_tensors, 5);
        let gguf = GgufFile::open(&out16).unwrap();
        for info in gguf.tensors() {
            assert_eq!(info.ty, GgmlType::F16, "{}", info.name);
        }
        // All cast values are exact in F16 as well.
        assert_eq!(
            gguf.tensor_f32("cast.weight").unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 0.0, -0.5]
        );
        assert_eq!(
            gguf.tensor_f32("copy.weight").unwrap(),
            vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
        );
        let a_log_f16 = gguf.tensor_f32("blk.0.ssm_a").unwrap();
        // F16 has less precision than F32 but the shape/content order holds.
        assert_eq!(a_log_f16.len(), 32);
        assert!((a_log_f16[0] - expected_alog[0]).abs() < 0.01);

        // F32Op tensors are not accepted as raw copies on a destination-type
        // mismatch beyond supported casts; sanity-check the error path by
        // verifying a malformed F32Op range is rejected during conversion.
        let (_, mut bad_plan) = synthetic_legacy_plan();
        if let PlannedData::F32Op(op) = &mut bad_plan.tensors[2].data {
            op.range.len -= 4;
        }
        let bad_out = dir.join("bad.gguf");
        let err = convert_prepared(
            &input,
            &bad_out,
            &copy_opts(),
            prepared_from_plan(&bytes, bad_plan),
        )
        .unwrap_err();
        assert!(matches!(err, FormatError::CorruptTensor { .. }), "{err:?}");
        assert!(!bad_out.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Synthetic plan with a Q8_0 [128, 2] table (row length 128, like the PLE
    /// table but tiny) and a BF16 [16] norm row (unquantized, small row).
    fn synthetic_quantized_plan() -> (Vec<u8>, TensorPlan) {
        use crate::hf::tensors::PlannedTensor;

        let row: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.05).collect();
        let q8_block = encode_f32(&row, GgmlType::Q8_0).unwrap();
        assert_eq!(q8_block.len(), 136);
        let mut q8_rows = Vec::new();
        for _ in 0..2 {
            q8_rows.extend_from_slice(&q8_block);
        }
        assert_eq!(q8_rows.len(), 272);
        let mut bytes = Vec::new();
        let q8_off = bytes.len() as u64;
        bytes.extend_from_slice(&q8_rows);
        let bf16_off = bytes.len() as u64;
        for i in 0..16u16 {
            bytes.extend_from_slice(&(0x3F80u16.wrapping_add(i)).to_le_bytes());
        }
        let span = |offset: u64, len: u64| ByteRange {
            shard: 0,
            offset,
            len,
        };
        let tensor =
            |name: &str, dims: Vec<u64>, ty: GgmlType, source_ty: GgmlType, data: PlannedData| {
                PlannedTensor {
                    numel: dims.iter().product(),
                    byte_len: tensor_byte_len(ty, dims.iter().product::<u64>()).unwrap(),
                    name: name.to_string(),
                    dims,
                    ty,
                    source_ty,
                    data,
                    source: format!("synthetic {name}"),
                }
            };
        let tensors = vec![
            tensor(
                "per_layer_token_embd.weight",
                vec![128, 2],
                GgmlType::Q8_0,
                GgmlType::Q8_0,
                PlannedData::Range(span(q8_off, q8_rows.len() as u64)),
            ),
            tensor(
                "blk.0.small_norm.weight",
                vec![16],
                GgmlType::F32,
                GgmlType::BF16,
                PlannedData::Range(span(bf16_off, 32)),
            ),
        ];
        (
            bytes,
            TensorPlan {
                tensors,
                materialize_bytes: 0,
                warnings: Vec::new(),
                tied_output: false,
                preserve_f32_norms: false,
            },
        )
    }

    #[test]
    fn kquant_fallback_preserves_quantized_source_and_preflight_is_exact() {
        use loki_gguf::GgufFile;

        let dir = test_dir("quant-fallback");
        let input = dir.join("input.ninfer");
        fs::write(&input, b"placeholder").unwrap();
        let q4 = ConvertQuant::parse("q4_k_m").unwrap();

        // The preflight estimate derived from the planned output tensors
        // matches the GGUF actually written.
        let metadata = {
            let mut m = BTreeMap::new();
            m.insert(
                "general.architecture".to_string(),
                Value::String("test".into()),
            );
            m
        };
        let (_, plan) = synthetic_quantized_plan();
        let planned = plan_output_tensors(plan, 41, q4).unwrap();
        assert_eq!(planned.tensors.len(), 2);
        assert_eq!(planned.copied_tensors, 1, "PLE stays a raw Q8_0 copy");
        assert_eq!(planned.converted_tensors, 1, "BF16 norm row is cast");
        let estimate = estimate_gguf_size(&metadata, &planned.tensors).unwrap();

        let (bytes, plan) = synthetic_quantized_plan();
        let out = dir.join("q4km.gguf");
        let report = convert_prepared(
            &input,
            &out,
            &ConvertOptions {
                quant: q4,
                force: false,
                max_materialize_bytes: crate::DEFAULT_MAX_MATERIALIZE_BYTES,
            },
            prepared_from_plan(&bytes, plan),
        )
        .unwrap();
        assert_eq!(estimate.total_bytes, report.output_bytes);
        assert_eq!(report.tensor_count, 2);
        assert_eq!(report.copied_tensors, 1);
        assert_eq!(report.converted_tensors, 1);
        assert_eq!(report.fallback.len(), 2, "{:?}", report.fallback);
        let ple = report
            .fallback
            .iter()
            .find(|f| f.name == "per_layer_token_embd.weight")
            .unwrap();
        assert_eq!(ple.requested, "q4_K");
        assert_eq!(ple.actual, "q8_0");
        assert!(
            ple.reason
                .contains("row length 128 is not divisible by q4_K block size 256"),
            "{}",
            ple.reason
        );
        assert!(
            ple.reason.contains("kept source quantization q8_0"),
            "{}",
            ple.reason
        );
        let norm = report
            .fallback
            .iter()
            .find(|f| f.name == "blk.0.small_norm.weight")
            .unwrap();
        assert_eq!(norm.requested, "q4_K");
        assert_eq!(norm.actual, "f32");
        assert_eq!(
            norm.reason,
            "row length 16 is not divisible by q4_K block size 256"
        );

        let gguf = GgufFile::open(&out).unwrap();
        let ple_info = gguf.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(ple_info.ty, GgmlType::Q8_0);
        assert_eq!(ple_info.dims, vec![128, 2]);
        assert_eq!(ple_info.byte_len, 272);
        let norm_info = gguf.tensor("blk.0.small_norm.weight").unwrap();
        assert_eq!(norm_info.ty, GgmlType::F32);
        assert_eq!(norm_info.dims, vec![16]);
        // Parity: the preserved PLE rows dequantize to the exact original
        // Q8_0 values; the BF16 norm row is cast to F32 unchanged.
        let vals = gguf.tensor_f32("per_layer_token_embd.weight").unwrap();
        let mut expected_row = vec![0f32; 128];
        loki_gguf::dequantize_row(GgmlType::Q8_0, &bytes[..136], &mut expected_row).unwrap();
        assert_eq!(&vals[..128], &expected_row[..]);
        assert_eq!(&vals[128..], &expected_row[..]);
        let mut expected_norm = vec![0f32; 16];
        loki_gguf::dequantize_row(GgmlType::BF16, &bytes[272..304], &mut expected_norm).unwrap();
        assert_eq!(
            gguf.tensor_f32("blk.0.small_norm.weight").unwrap(),
            expected_norm
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
