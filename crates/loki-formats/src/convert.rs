//! Streaming GGUF conversion (`loki convert`).
//!
//! Converts SafeTensors or PyTorch `.bin` checkpoints (single file, sharded or
//! Hugging Face directory) into a canonical GGUF v3 file using the same
//! synthesis plan as direct loading. Output is written through
//! [`GgufStreamBuilder`] to `<output>.partial` in the destination directory,
//! synced, and renamed into place; memory use is bounded per tensor chunk
//! (copy targets stream source ranges directly, cast/quant targets convert
//! in row batches with rayon).

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use loki_gguf::quant_convert::encode_f32;
use loki_gguf::{
    dequantize_row, tensor_byte_len, Backing, GgmlType, GgufStreamBuilder, QuantRecipe, QuantTarget,
};
use rayon::prelude::*;

use crate::detect::{detect_format, ModelFormat};
use crate::error::{io_at, FormatError};
use crate::hf::tensors::{ByteRange, PlannedData};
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
            max_materialize_bytes: crate::DEFAULT_MAX_MATERIALIZE_BYTES,
        }
    }
}

/// One tensor whose requested quantization target fell back to F32 because its
/// row length is not divisible by the target block size.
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

fn ranges_of(data: &PlannedData) -> &[ByteRange] {
    match data {
        PlannedData::Range(r) => std::slice::from_ref(r),
        PlannedData::Copy(v) => v.as_slice(),
    }
}

/// Convert a SafeTensors or PyTorch `.bin` checkpoint (file or Hugging Face
/// directory) to a canonical GGUF v3 file.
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
    match detection.format {
        ModelFormat::SafeTensors | ModelFormat::TorchBin => {}
        ModelFormat::Gguf => {
            return Err(FormatError::UnsupportedFormat {
                detail: format!(
                    "{} is already a GGUF file",
                    input.display()
                ),
                hint: Some(
                    "use `loki quantize` to re-quantize GGUF files; `loki convert` accepts SafeTensors and PyTorch .bin checkpoints or Hugging Face model directories"
                        .into(),
                ),
            })
        }
        ModelFormat::GgmlLegacy => {
            return Err(crate::ggml_legacy::GgmlHeader::parse(&detection.entry)?
                .not_loadable_error())
        }
        ModelFormat::Onnx => {
            return Err(crate::onnx::OnnxSummary::parse(&detection.entry)?
                .not_loadable_error())
        }
        ModelFormat::LegacyV3 => {
            return Err(FormatError::UnsupportedFormat {
                detail: "conversion from legacy v3 containers is planned for a future release"
                    .to_string(),
                hint: Some(
                    "this build converts SafeTensors and PyTorch .bin checkpoints or Hugging Face model directories"
                        .into(),
                ),
            })
        }
        ModelFormat::Unknown => {
            return Err(FormatError::UnsupportedFormat {
                detail: format!("{} is not a convertible model format", input.display()),
                hint: Some(
                    "loki convert accepts SafeTensors and PyTorch .bin checkpoints or Hugging Face model directories"
                        .into(),
                ),
            })
        }
    }

    let (input_format, _is_dir, model) = open_hf_weights(input, opts.max_materialize_bytes)?;
    let analysis = analyze_hf(model.as_ref())?;
    let layer_count = analysis.config.n_layer;
    let warnings = analysis.warnings;
    let mut metadata = analysis.config.metadata.clone();
    for (k, v) in analysis.tokenizer.metadata {
        metadata.insert(k, v);
    }

    // Decide each output tensor's target type before writing headers.
    let mut out_tensors: Vec<OutTensor> = Vec::with_capacity(analysis.plan.tensors.len());
    let mut fallback: Vec<ConvertFallback> = Vec::new();
    let mut copied_tensors = 0usize;
    let mut converted_tensors = 0usize;
    for t in analysis.plan.tensors {
        let requested = match opts.quant {
            ConvertQuant::Copy => t.ty,
            ConvertQuant::Target(target) => target.target_for_tensor(&t.name, layer_count),
        };
        let row_len = t.dims.first().copied().unwrap_or(0);
        let block_ok = row_len > 0 && row_len % requested.block_size() as u64 == 0;
        let dst_ty = if requested == t.ty {
            t.ty
        } else if block_ok {
            requested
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
        if dst_ty != t.ty {
            validate_row_limits(&t.name, row_len, t.ty, dst_ty)?;
            converted_tensors += 1;
        } else {
            copied_tensors += 1;
        }
        out_tensors.push(OutTensor {
            name: t.name,
            dims: t.dims,
            src_ty: t.ty,
            dst_ty,
            numel: t.numel,
            src_byte_len: t.byte_len,
            byte_len,
            data: t.data,
        });
    }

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

    let (partial, partial_file) = create_partial_file(output)?;
    let mut guard = PartialGuard {
        path: partial.clone(),
        committed: false,
    };
    {
        let mut writer = BufWriter::with_capacity(1 << 20, partial_file);
        builder.write_header(&mut writer)?;

        let (backings, source_bytes, _model_warnings, extra_materialized) = model.into_backings();
        // `warnings` already includes model/container warnings once via
        // `analyze_hf`.
        let warnings = warnings;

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
            if t.dst_ty == t.src_ty {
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
                }
            } else {
                let ranges: &[ByteRange] = ranges_of(&t.data);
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
            materialized_bytes: extra_materialized,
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
}
